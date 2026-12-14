// Sources/VibeCam/DepthEngine.swift
import CoreML
import CoreVideo
import VideoToolbox
import Metal
import QuartzCore
import Foundation
import os

struct DepthInferenceResult {
    let valid: Bool
    let dispMin: Float
    let dispMax: Float
    let inferenceMs: Double
}

final class DepthEngine {
    static let inputSize = 504

    private struct LoadedModel {
        let model: MLModel
        let inputName: String
        let outputName: String
    }

    private let stateLock = OSAllocatedUnfairLock<LoadedModel?>(initialState: nil)
    private let boundsResetFlag = OSAllocatedUnfairLock<Bool>(initialState: false)

    private var transferSession: VTPixelTransferSession?
    private var resized504Buffer: CVPixelBuffer?

    private var hasBounds = false
    private var smoothDispMin: Float = 0.1
    private var smoothDispMax: Float = 2.0
    private var sampleScratch = [Float](repeating: 0, count: 1024)
    private var f16FallbackScratch = [Float16](repeating: 0, count: inputSize * inputSize)

    let depthRawTex: MTLTexture

    var isReady: Bool {
        stateLock.withLock { $0 != nil }
    }

    init(device: MTLDevice) {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Float,
            width: Self.inputSize,
            height: Self.inputSize,
            mipmapped: false
        )
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        self.depthRawTex = device.makeTexture(descriptor: desc)!

        setupResizePipeline()
        loadModelAsync()
    }

    func resetBounds() {
        boundsResetFlag.withLock { $0 = true }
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
            Self.inputSize,
            Self.inputSize,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &pb
        )
        self.resized504Buffer = pb
    }

    private func loadModelAsync() {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            autoreleasepool {
                do {
                    guard let urlToLoad = try CoreMLModelCache.compiledURL(
                        packageName: "DepthAnythingV3_small_504",
                        tag: "DepthEngine"
                    ) else {
                        print("[DepthEngine] Model missing. Run ./scripts/fetch_da3.sh. Running in 2D-mask fallback.")
                        return
                    }

                    let config = MLModelConfiguration()
                    config.computeUnits = .all
                    let model = try MLModel(contentsOf: urlToLoad, configuration: config)

                    let inName = model.modelDescription.inputDescriptionsByName.keys.first ?? "image"
                    let outName = model.modelDescription.outputDescriptionsByName.keys.first(where: { $0.lowercased().contains("depth") })
                        ?? model.modelDescription.outputDescriptionsByName.keys.first
                        ?? "depth"

                    self.stateLock.withLock {
                        $0 = LoadedModel(model: model, inputName: inName, outputName: outName)
                    }
                    print("[DepthEngine] Depth Anything 3 Small READY (input: '\(inName)', output: '\(outName)', computeUnits: .all).")
                } catch {
                    print("[DepthEngine] Failed to load DA3-Small CoreML model: \(error)")
                }
            }
        }
    }

    func inferSync(pixelBuffer: CVPixelBuffer) -> DepthInferenceResult {
        autoreleasepool {
            guard let loaded = stateLock.withLock({ $0 }),
                  let session = transferSession,
                  let resized = resized504Buffer else {
                return DepthInferenceResult(valid: false, dispMin: smoothDispMin, dispMax: smoothDispMax, inferenceMs: 0)
            }

            if boundsResetFlag.withLock({ let f = $0; $0 = false; return f }) {
                hasBounds = false
            }

            let t0 = CACurrentMediaTime()
            guard VTPixelTransferSessionTransferImage(session, from: pixelBuffer, to: resized) == noErr else {
                return DepthInferenceResult(valid: false, dispMin: smoothDispMin, dispMax: smoothDispMax, inferenceMs: 0)
            }

            do {
                let input = try MLDictionaryFeatureProvider(dictionary: [
                    loaded.inputName: MLFeatureValue(pixelBuffer: resized)
                ])
                let output = try loaded.model.prediction(from: input)
                guard let depthArray = output.featureValue(for: loaded.outputName)?.multiArrayValue else {
                    return DepthInferenceResult(valid: false, dispMin: smoothDispMin, dispMax: smoothDispMax, inferenceMs: 0)
                }

                let shape = depthArray.shape.map { $0.intValue }
                let strides = depthArray.strides.map { $0.intValue }
                let rank = shape.count
                guard rank >= 2 else {
                    return DepthInferenceResult(valid: false, dispMin: smoothDispMin, dispMax: smoothDispMax, inferenceMs: 0)
                }

                let h = shape[rank - 2]
                let w = shape[rank - 1]
                let rowStride = strides[rank - 2]
                let colStride = strides[rank - 1]
                guard w == Self.inputSize, h == Self.inputSize, colStride == 1 else {
                    return DepthInferenceResult(valid: false, dispMin: smoothDispMin, dispMax: smoothDispMax, inferenceMs: 0)
                }

                let step = Self.inputSize / 32
                var validCount = 0

                depthArray.withUnsafeBytes { rawBuf in
                    guard let basePtr = rawBuf.baseAddress else { return }

                    if depthArray.dataType == .float16 {
                        let f16 = basePtr.assumingMemoryBound(to: Float16.self)
                        for gy in 0..<32 {
                            let y = gy * step + 4
                            let rowBase = y * rowStride
                            for gx in 0..<32 {
                                let x = gx * step + 4
                                let d = Float(f16[rowBase + x])
                                if d.isFinite && d > 1e-3 && d < 1e4 {
                                    sampleScratch[validCount] = 1.0 / d
                                    validCount += 1
                                }
                            }
                        }

                        depthRawTex.replace(
                            region: MTLRegionMake2D(0, 0, Self.inputSize, Self.inputSize),
                            mipmapLevel: 0,
                            withBytes: f16,
                            bytesPerRow: rowStride * MemoryLayout<Float16>.stride
                        )
                    } else if depthArray.dataType == .float32 {
                        let f32 = basePtr.assumingMemoryBound(to: Float.self)
                        for gy in 0..<32 {
                            let y = gy * step + 4
                            let rowBase = y * rowStride
                            for gx in 0..<32 {
                                let x = gx * step + 4
                                let d = f32[rowBase + x]
                                if d.isFinite && d > 1e-3 && d < 1e4 {
                                    sampleScratch[validCount] = 1.0 / d
                                    validCount += 1
                                }
                            }
                        }

                        for y in 0..<Self.inputSize {
                            let srcRow = y * rowStride
                            let dstRow = y * Self.inputSize
                            for x in 0..<Self.inputSize {
                                let d = f32[srcRow + x]
                                f16FallbackScratch[dstRow + x] = (d.isFinite && d > 1e-3) ? Float16(d) : Float16(10.0)
                            }
                        }
                        f16FallbackScratch.withUnsafeBytes { bytes in
                            depthRawTex.replace(
                                region: MTLRegionMake2D(0, 0, Self.inputSize, Self.inputSize),
                                mipmapLevel: 0,
                                withBytes: bytes.baseAddress!,
                                bytesPerRow: Self.inputSize * MemoryLayout<Float16>.stride
                            )
                        }
                    }
                }

                guard validCount >= 32 else {
                    return DepthInferenceResult(valid: false, dispMin: smoothDispMin, dispMax: smoothDispMax, inferenceMs: 0)
                }

                sampleScratch[0..<validCount].sort()
                let p05 = sampleScratch[Int(Double(validCount - 1) * 0.05)]
                let p98 = max(p05 + 0.05, sampleScratch[Int(Double(validCount - 1) * 0.98)])

                if !hasBounds {
                    smoothDispMin = p05
                    smoothDispMax = p98
                    hasBounds = true
                } else {
                    smoothDispMin += (p05 - smoothDispMin) * 0.25
                    smoothDispMax += (p98 - smoothDispMax) * 0.25
                }

                let ms = (CACurrentMediaTime() - t0) * 1000.0
                return DepthInferenceResult(valid: true, dispMin: smoothDispMin, dispMax: smoothDispMax, inferenceMs: ms)
            } catch {
                return DepthInferenceResult(valid: false, dispMin: smoothDispMin, dispMax: smoothDispMax, inferenceMs: 0)
            }
        }
    }
}
