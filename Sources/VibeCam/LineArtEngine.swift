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

/// Frame-locked MIT Informative Drawings (CVPR 2022) neural manga line-art engine.
/// Resizes 1280x720 -> 512x288 (exact 16:9!) in hardware via VTPixelTransferSession (~0.15ms),
/// runs LineArt_512x288.mlpackage, and uploads stride-safe Float16 ink strength (0=paper, 1=ink) to Metal.
final class LineArtEngine {
    static let inputWidth = 512
    static let inputHeight = 288

    private let modelLock = OSAllocatedUnfairLock<MLModel?>(initialState: nil)
    private let readyLock = OSAllocatedUnfairLock<Bool>(initialState: false)

    private var transferSession: VTPixelTransferSession?
    private var resizedBuffer: CVPixelBuffer?
    private var inputFeatureName = "image"
    private var outputFeatureName = "lineart"
    private var loggedBench = false
    private var f16FallbackScratch = [Float16](repeating: 0, count: inputWidth * inputHeight)

    let lineArtTex: MTLTexture

    var isReady: Bool {
        readyLock.withLock { $0 }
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

    private func resolveModelDir() -> URL {
        if let env = ProcessInfo.processInfo.environment["VIBECAM_MODEL_DIR"] {
            return URL(fileURLWithPath: env, isDirectory: true)
        }
        return URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent("Models", isDirectory: true)
    }

    private func loadModelAsync() {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            let dir = self.resolveModelDir()
            let mlpackageURL = dir.appendingPathComponent("LineArt_512x288.mlpackage")
            let cachedCompiledURL = dir.appendingPathComponent("LineArt_512x288.mlmodelc")
            let fm = FileManager.default

            do {
                let urlToLoad: URL
                if fm.fileExists(atPath: cachedCompiledURL.path) {
                    urlToLoad = cachedCompiledURL
                } else if fm.fileExists(atPath: mlpackageURL.path) {
                    print("[LineArtEngine] First-run CoreML compilation of LineArt_512x288.mlpackage (cached afterward)...")
                    let t0 = CACurrentMediaTime()
                    let tempCompiled = try MLModel.compileModel(at: mlpackageURL)
                    try? fm.removeItem(at: cachedCompiledURL)
                    try fm.copyItem(at: tempCompiled, to: cachedCompiledURL)
                    try? fm.removeItem(at: tempCompiled)
                    print(String(format: "[LineArtEngine] Compiled & cached LineArt in %.0f ms.", (CACurrentMediaTime() - t0) * 1000.0))
                    urlToLoad = cachedCompiledURL
                } else {
                    print("[LineArtEngine] Model missing at \(mlpackageURL.path). Run ./scripts/fetch_lineart.sh.")
                    return
                }

                // Probe .all (ANE+GPU) first; fall back cleanly to .cpuAndGPU if ANE rejects InstanceNorm/ReflectionPad
                let candidates: [(MLComputeUnits, String)] = [(.all, ".all"), (.cpuAndGPU, ".cpuAndGPU")]
                for (units, label) in candidates {
                    let config = MLModelConfiguration()
                    config.computeUnits = units
                    guard let candidateModel = try? MLModel(contentsOf: urlToLoad, configuration: config) else { continue }

                    let inName = candidateModel.modelDescription.inputDescriptionsByName.keys.first ?? "image"
                    let outName = candidateModel.modelDescription.outputDescriptionsByName.keys.first ?? "lineart"

                    if let warmupPB = self.resizedBuffer,
                       let provider = try? MLDictionaryFeatureProvider(dictionary: [inName: MLFeatureValue(pixelBuffer: warmupPB)]),
                       (try? candidateModel.prediction(from: provider)) != nil {
                        self.inputFeatureName = inName
                        self.outputFeatureName = outName
                        self.modelLock.withLock { $0 = candidateModel }
                        self.readyLock.withLock { $0 = true }
                        print("[LineArtEngine] Informative Drawings 512x288 READY (input: '\(inName)', output: '\(outName)', computeUnits: \(label)).")
                        return
                    }
                }
                print("[LineArtEngine] Failed warmup on both .all and .cpuAndGPU.")
            } catch {
                print("[LineArtEngine] Failed loading LineArt_512x288.mlpackage: \(error)")
            }
        }
    }

    func inferSync(pixelBuffer: CVPixelBuffer) -> LineArtInferenceResult {
        guard let model = modelLock.withLock({ $0 }),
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
                inputFeatureName: MLFeatureValue(pixelBuffer: resized)
            ])
            let output = try model.prediction(from: input)
            guard let arr = output.featureValue(for: outputFeatureName)?.multiArrayValue else {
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
                            f16FallbackScratch[dstRow + x] = Float16(f32[srcRow + x])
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
