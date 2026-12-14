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

/// Frame-locked Depth Anything 3 Small (504x504, Apache-2.0) Core ML runner.
/// Compiles and caches .mlmodelc on first launch, uses hardware VTPixelTransferSession resize,
/// and honors Core ML's 512-element row stride alignment when uploading to Metal r16Float.
final class DepthEngine {
    static let inputSize = 504

    private let modelLock = OSAllocatedUnfairLock<MLModel?>(initialState: nil)
    private let readyLock = OSAllocatedUnfairLock<Bool>(initialState: false)

    private var transferSession: VTPixelTransferSession?
    private var resized504Buffer: CVPixelBuffer?
    private var inputFeatureName = "image"
    private var outputFeatureName = "depth"

    // Smoothed inverse-depth normalization bounds (prevents depth breathing when moving hands)
    private var hasBounds = false
    private var smoothDispMin: Float = 0.1
    private var smoothDispMax: Float = 2.0
    private var sampleScratch = [Float](repeating: 0, count: 1024)
    private var f16FallbackScratch = [Float16](repeating: 0, count: inputSize * inputSize)

    let depthRawTex: MTLTexture

    var isReady: Bool {
        readyLock.withLock { $0 }
    }

    init(device: MTLDevice) {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Float,
            width: Self.inputSize,
            height: Self.inputSize,
            mipmapped: false
        )
        desc.usage = [.shaderRead]
        desc.storageMode = .shared // Unified memory fast upload via replace()
        self.depthRawTex = device.makeTexture(descriptor: desc)!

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
            Self.inputSize,
            Self.inputSize,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &pb
        )
        self.resized504Buffer = pb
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
            let mlpackageURL = dir.appendingPathComponent("DepthAnythingV3_small_504.mlpackage")
            let cachedCompiledURL = dir.appendingPathComponent("DepthAnythingV3_small_504.mlmodelc")

            let fm = FileManager.default
            do {
                let modelURLToLoad: URL
                if fm.fileExists(atPath: cachedCompiledURL.path) {
                    modelURLToLoad = cachedCompiledURL
                } else if fm.fileExists(atPath: mlpackageURL.path) {
                    print("[DepthEngine] First-run CoreML compilation of DepthAnythingV3_small_504.mlpackage (cached afterward)...")
                    let t0 = CACurrentMediaTime()
                    let tempCompiled = try MLModel.compileModel(at: mlpackageURL)
                    try? fm.removeItem(at: cachedCompiledURL)
                    try fm.copyItem(at: tempCompiled, to: cachedCompiledURL)
                    try? fm.removeItem(at: tempCompiled)
                    let ms = (CACurrentMediaTime() - t0) * 1000.0
                    print(String(format: "[DepthEngine] Compiled & cached DA3-Small in %.0f ms.", ms))
                    modelURLToLoad = cachedCompiledURL
                } else {
                    print("[DepthEngine] Model missing at \(mlpackageURL.path). Run ./scripts/fetch_da3.sh. Running in 2D-mask fallback.")
                    return
                }

                let config = MLModelConfiguration()
                config.computeUnits = .all // Required by DA3-Small CoreML conversion to avoid FP16 overflow
                let model = try MLModel(contentsOf: modelURLToLoad, configuration: config)

                if let inName = model.modelDescription.inputDescriptionsByName.keys.first {
                    self.inputFeatureName = inName
                }
                if let outName = model.modelDescription.outputDescriptionsByName.keys.first(where: { $0.lowercased().contains("depth") })
                    ?? model.modelDescription.outputDescriptionsByName.keys.first {
                    self.outputFeatureName = outName
                }

                self.modelLock.withLock { $0 = model }
                self.readyLock.withLock { $0 = true }
                print("[DepthEngine] Depth Anything 3 Small READY (input: '\(self.inputFeatureName)', output: '\(self.outputFeatureName)', computeUnits: .all).")
            } catch {
                print("[DepthEngine] Failed to load DA3-Small CoreML model: \(error)")
            }
        }
    }

    /// Synchronous frame-locked inference called from MetalRenderer's serial computeQueue (via DispatchGroup).
    func inferSync(pixelBuffer: CVPixelBuffer) -> DepthInferenceResult {
        guard let model = modelLock.withLock({ $0 }),
              let session = transferSession,
              let resized = resized504Buffer else {
            return DepthInferenceResult(valid: false, dispMin: smoothDispMin, dispMax: smoothDispMax, inferenceMs: 0)
        }

        let t0 = CACurrentMediaTime()

        // Hardware 0.2ms resize 1280x720 -> 504x504 BGRA
        guard VTPixelTransferSessionTransferImage(session, from: pixelBuffer, to: resized) == noErr else {
            return DepthInferenceResult(valid: false, dispMin: smoothDispMin, dispMax: smoothDispMax, inferenceMs: 0)
        }

        do {
            let input = try MLDictionaryFeatureProvider(dictionary: [
                inputFeatureName: MLFeatureValue(pixelBuffer: resized)
            ])
            let output = try model.prediction(from: input)
            guard let depthArray = output.featureValue(for: outputFeatureName)?.multiArrayValue else {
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

            let step = Self.inputSize / 32 // 32x32 strided grid = 1024 samples for fast p05/p98 bounds

            depthArray.withUnsafeBytes { rawBuf in
                guard let basePtr = rawBuf.baseAddress else { return }

                if depthArray.dataType == .float16 {
                    let f16 = basePtr.assumingMemoryBound(to: Float16.self)
                    var idx = 0
                    for gy in 0..<32 {
                        let y = gy * step + 4
                        let rowBase = y * rowStride
                        for gx in 0..<32 {
                            let x = gx * step + 4
                            let d = Float(f16[rowBase + x])
                            let invD = (d.isFinite && d > 1e-4) ? (1.0 / d) : 0.0
                            sampleScratch[idx] = invD
                            idx += 1
                        }
                    }

                    // Stride-aware upload (honors Apple Silicon 512-element row padding -> zero diagonal skew!)
                    depthRawTex.replace(
                        region: MTLRegionMake2D(0, 0, Self.inputSize, Self.inputSize),
                        mipmapLevel: 0,
                        withBytes: f16,
                        bytesPerRow: rowStride * MemoryLayout<Float16>.stride
                    )
                } else if depthArray.dataType == .float32 {
                    let f32 = basePtr.assumingMemoryBound(to: Float.self)
                    var idx = 0
                    for gy in 0..<32 {
                        let y = gy * step + 4
                        let rowBase = y * rowStride
                        for gx in 0..<32 {
                            let x = gx * step + 4
                            let d = f32[rowBase + x]
                            let invD = (d.isFinite && d > 1e-4) ? (1.0 / d) : 0.0
                            sampleScratch[idx] = invD
                            idx += 1
                        }
                    }

                    for y in 0..<Self.inputSize {
                        let srcRow = y * rowStride
                        let dstRow = y * Self.inputSize
                        for x in 0..<Self.inputSize {
                            f16FallbackScratch[dstRow + x] = Float16(f32[srcRow + x])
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

            sampleScratch.sort()
            let p05 = sampleScratch[51]   // ~5th percentile (back wall)
            let p98 = max(p05 + 0.05, sampleScratch[1003]) // ~98th percentile (closest face/hand)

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
