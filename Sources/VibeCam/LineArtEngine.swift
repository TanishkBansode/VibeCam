// Sources/VibeCam/LineArtEngine.swift
import CoreML
import CoreVideo
import VideoToolbox
import Metal
import QuartzCore
import Foundation
import os

struct LineArtInferenceResult {
    let valid: Bool
    let inferenceMs: Double
}

final class LineArtEngine {
    static let inputWidth = 512
    static let inputHeight = 288

    private struct LoadedModel {
        let model: MLModel
        let inputName: String
        let outputName: String
    }

    private let stateLock = OSAllocatedUnfairLock<LoadedModel?>(initialState: nil)
    private var transferSession: VTPixelTransferSession?
    private var resizedBuffer: CVPixelBuffer?
    private var loggedBench = false
    private var f16FallbackScratch = [Float16](repeating: 0, count: inputWidth * inputHeight)

    let lineArtTex: MTLTexture

    var isReady: Bool {
        stateLock.withLock { $0 != nil }
    }

    init(device: MTLDevice) {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Float,
            width: Self.inputWidth,
            height: Self.inputHeight,
            mipmapped: false
        )
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        self.lineArtTex = device.makeTexture(descriptor: desc)!

        setupResizePipeline()
        loadModelAsync()
    }

    private func setupResizePipeline() {
        var session: VTPixelTransferSession?
        if VTPixelTransferSessionCreate(allocator: kCFAllocatorDefault, pixelTransferSessionOut: &session) == noErr {
            self.transferSession = session
        }

        var pb: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
            kCVPixelBufferMetalCompatibilityKey: true
        ]
        CVPixelBufferCreate(
            kCFAllocatorDefault,
            Self.inputWidth,
            Self.inputHeight,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &pb
        )
        self.resizedBuffer = pb
    }

    private func loadModelAsync() {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            autoreleasepool {
                do {
                    guard let urlToLoad = try CoreMLModelCache.compiledURL(packageName: "LineArt_512x288", tag: "LineArtEngine") else {
                        print("[LineArtEngine] Model missing. Run ./scripts/fetch_lineart.sh.")
                        return
                    }

                    let candidates: [(MLComputeUnits, String)] = [(.all, ".all"), (.cpuAndGPU, ".cpuAndGPU")]
                    for (units, label) in candidates {
                        do {
                            let config = MLModelConfiguration()
                            config.computeUnits = units
                            let candidateModel = try MLModel(contentsOf: urlToLoad, configuration: config)
                            let inName = candidateModel.modelDescription.inputDescriptionsByName.keys.first ?? "image"
                            let outName = candidateModel.modelDescription.outputDescriptionsByName.keys.first ?? "lineart"

                            if let warmupPB = self.resizedBuffer {
                                let provider = try MLDictionaryFeatureProvider(dictionary: [
                                    inName: MLFeatureValue(pixelBuffer: warmupPB)
                                ])
                                let out = try candidateModel.prediction(from: provider)
                                guard let arr = out.featureValue(for: outName)?.multiArrayValue,
                                      CoreMLModelCache.isOutputFinite(arr) else {
                                    print("[LineArtEngine] computeUnits \(label) produced non-finite output; trying fallback...")
                                    continue
                                }
                            }

                            self.stateLock.withLock {
                                $0 = LoadedModel(model: candidateModel, inputName: inName, outputName: outName)
                            }
                            print("[LineArtEngine] Informative Drawings 512x288 READY (input: '\(inName)', output: '\(outName)', computeUnits: \(label)).")
                            return
                        } catch {
                            print("[LineArtEngine] computeUnits \(label) failed (\(error.localizedDescription)); trying fallback...")
                        }
                    }
                    print("[LineArtEngine] Failed warmup on both .all and .cpuAndGPU.")
                } catch {
                    print("[LineArtEngine] Failed loading LineArt_512x288.mlpackage: \(error)")
                }
            }
        }
    }

    func inferSync(pixelBuffer: CVPixelBuffer) -> LineArtInferenceResult {
        autoreleasepool {
            guard let loaded = stateLock.withLock({ $0 }),
                  let session = transferSession,
                  let resized = resizedBuffer else {
                return LineArtInferenceResult(valid: false, inferenceMs: 0)
            }

            let t0 = CACurrentMediaTime()
            guard VTPixelTransferSessionTransferImage(session, from: pixelBuffer, to: resized) == noErr else {
                return LineArtInferenceResult(valid: false, inferenceMs: 0)
            }

            do {
                let input = try MLDictionaryFeatureProvider(dictionary: [
                    loaded.inputName: MLFeatureValue(pixelBuffer: resized)
                ])
                let output = try loaded.model.prediction(from: input)
                guard let arr = output.featureValue(for: loaded.outputName)?.multiArrayValue else {
                    return LineArtInferenceResult(valid: false, inferenceMs: 0)
                }

                let shape = arr.shape.map { $0.intValue }
                let strides = arr.strides.map { $0.intValue }
                let rank = shape.count
                guard rank >= 2 else { return LineArtInferenceResult(valid: false, inferenceMs: 0) }

                let h = shape[rank - 2]
                let w = shape[rank - 1]
                let rowStride = strides[rank - 2]
                let colStride = strides[rank - 1]
                guard w == Self.inputWidth, h == Self.inputHeight, colStride == 1 else {
                    return LineArtInferenceResult(valid: false, inferenceMs: 0)
                }

                arr.withUnsafeBytes { rawBuf in
                    guard let base = rawBuf.baseAddress else { return }
                    if arr.dataType == .float16 {
                        lineArtTex.replace(
                            region: MTLRegionMake2D(0, 0, Self.inputWidth, Self.inputHeight),
                            mipmapLevel: 0,
                            withBytes: base,
                            bytesPerRow: rowStride * MemoryLayout<Float16>.stride
                        )
                    } else if arr.dataType == .float32 {
                        let f32 = base.assumingMemoryBound(to: Float.self)
                        for y in 0..<Self.inputHeight {
                            let srcRow = y * rowStride
                            let dstRow = y * Self.inputWidth
                            for x in 0..<Self.inputWidth {
                                let v = f32[srcRow + x]
                                f16FallbackScratch[dstRow + x] = v.isFinite ? Float16(v) : 0
                            }
                        }
                        f16FallbackScratch.withUnsafeBytes { bytes in
                            lineArtTex.replace(
                                region: MTLRegionMake2D(0, 0, Self.inputWidth, Self.inputHeight),
                                mipmapLevel: 0,
                                withBytes: bytes.baseAddress!,
                                bytesPerRow: Self.inputWidth * MemoryLayout<Float16>.stride
                            )
                        }
                    }
                }

                let ms = (CACurrentMediaTime() - t0) * 1000.0
                if !loggedBench {
                    loggedBench = true
                    print(String(format: "[LineArtEngine] First live Informative Drawings 512x288 inference: %.1f ms | shape: %@ | strides: %@", ms, "\(shape)", "\(strides)"))
                }
                return LineArtInferenceResult(valid: true, inferenceMs: ms)
            } catch {
                return LineArtInferenceResult(valid: false, inferenceMs: 0)
            }
        }
    }
}
