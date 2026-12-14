import CoreML
import CoreImage
import CoreVideo
import Metal
import QuartzCore
import Foundation
import os

struct FaceParseResult {
    let valid: Bool
    /// Normalized top-left Metal camera UV rect of the 512x512 square crop: (u0, v0, uSize, vSize)
    let cropRect: SIMD4<Float>
    let parseUniforms: ParseUniforms
    let inferenceMs: Double
}

/// Frame-locked MIT 19-class BiSeNet FaceParsing Core ML runner.
/// Crops a 1:1 square CelebAMask-HQ aligned portrait ROI around the detected face via GPU CoreImage,
/// executes FaceParsing.mlpackage (.all), and copies raw logits into a shared MTLBuffer for 0.1ms GPU softmax.
final class FaceParsingEngine {
    static let inputSize = 512

    private let modelLock = OSAllocatedUnfairLock<MLModel?>(initialState: nil)
    private let readyLock = OSAllocatedUnfairLock<Bool>(initialState: false)

    private let ciContext: CIContext
    private var resized512Buffer: CVPixelBuffer?
    private var inputFeatureName = "image"
    private var outputFeatureName = "mask"
    private var loggedSchema = false

    /// Shared unified-memory buffer holding raw [1, 19, 512, 512] logits (supports FP16 or FP32 + stride padding)
    let logitsBuffer: MTLBuffer

    var isReady: Bool {
        readyLock.withLock { $0 }
    }

    init(device: MTLDevice) {
        self.ciContext = CIContext(mtlDevice: device, options: [
            .cacheIntermediates: false,
            .workingColorSpace: NSNull()
        ])
        // Generous 24 MB shared buffer handles 19 x 512 x 512 in FP16 (~10MB) or FP32 (~20MB) with stride padding
        self.logitsBuffer = device.makeBuffer(length: 24 * 1024 * 1024, options: .storageModeShared)!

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
        self.resized512Buffer = pb

        loadModelAsync()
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
            let mlpackageURL = dir.appendingPathComponent("FaceParsing.mlpackage")
            let cachedCompiledURL = dir.appendingPathComponent("FaceParsing.mlmodelc")
            let fm = FileManager.default

            do {
                let urlToLoad: URL
                if fm.fileExists(atPath: cachedCompiledURL.path) {
                    urlToLoad = cachedCompiledURL
                } else if fm.fileExists(atPath: mlpackageURL.path) {
                    print("[FaceParsingEngine] First-run CoreML compilation of FaceParsing.mlpackage (cached afterward)...")
                    let t0 = CACurrentMediaTime()
                    let tempCompiled = try MLModel.compileModel(at: mlpackageURL)
                    try? fm.removeItem(at: cachedCompiledURL)
                    try fm.copyItem(at: tempCompiled, to: cachedCompiledURL)
                    try? fm.removeItem(at: tempCompiled)
                    print(String(format: "[FaceParsingEngine] Compiled & cached FaceParsing in %.0f ms.", (CACurrentMediaTime() - t0) * 1000.0))
                    urlToLoad = cachedCompiledURL
                } else {
                    print("[FaceParsingEngine] Model missing at \(mlpackageURL.path). Run ./scripts/fetch_faceparsing.sh.")
                    return
                }

                var selectedUnits: MLComputeUnits = .all
                var loadedModel: MLModel? = nil

                var warmupPB: CVPixelBuffer?
                CVPixelBufferCreate(
                    kCFAllocatorDefault,
                    Self.inputSize,
                    Self.inputSize,
                    kCVPixelFormatType_32BGRA,
                    [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
                     kCVPixelBufferMetalCompatibilityKey: true] as CFDictionary,
                    &warmupPB
                )

                for units in [MLComputeUnits.all, .cpuAndGPU] {
                    let config = MLModelConfiguration()
                    config.computeUnits = units
                    let candidate = try MLModel(contentsOf: urlToLoad, configuration: config)
                    let inKey = candidate.modelDescription.inputDescriptionsByName.keys.first ?? self.inputFeatureName
                    if let pb = warmupPB {
                        do {
                            let testIn = try MLDictionaryFeatureProvider(dictionary: [
                                inKey: MLFeatureValue(pixelBuffer: pb)
                            ])
                            _ = try candidate.prediction(from: testIn)
                            loadedModel = candidate
                            selectedUnits = units
                            break
                        } catch {
                            print("[FaceParsingEngine] computeUnits \(units.rawValue) failed warmup (\(error.localizedDescription)); trying fallback...")
                        }
                    } else {
                        loadedModel = candidate
                        selectedUnits = units
                        break
                    }
                }

                guard let model = loadedModel else {
                    print("[FaceParsingEngine] Failed: no compatible MLComputeUnits for FaceParsing.")
                    return
                }

                if let inName = model.modelDescription.inputDescriptionsByName.keys.first {
                    self.inputFeatureName = inName
                }
                if let outName = model.modelDescription.outputDescriptionsByName.keys.first {
                    self.outputFeatureName = outName
                }

                self.modelLock.withLock { $0 = model }
                self.readyLock.withLock { $0 = true }
                let unitsLabel = (selectedUnits == .all) ? ".all" : ".cpuAndGPU"
                print("[FaceParsingEngine] 19-Class BiSeNet READY (input: '\(self.inputFeatureName)', output: '\(self.outputFeatureName)', computeUnits: \(unitsLabel)).")
            } catch {
                print("[FaceParsingEngine] Failed to load FaceParsing.mlpackage: \(error)")
            }
        }
    }

    /// Synchronous frame-locked inference on an exact 1:1 square CelebAMask-HQ crop around `faceBBoxVision`.
    func inferSync(pixelBuffer: CVPixelBuffer, faceBBoxVision: CGRect?) -> FaceParseResult {
        let empty = FaceParseResult(valid: false, cropRect: .zero, parseUniforms: ParseUniforms(), inferenceMs: 0)
        guard let faceBox = faceBBoxVision,
              let model = modelLock.withLock({ $0 }),
              let target512 = resized512Buffer else {
            return empty
        }

        let t0 = CACurrentMediaTime()
        let imgW = CGFloat(CVPixelBufferGetWidth(pixelBuffer))
        let imgH = CGFloat(CVPixelBufferGetHeight(pixelBuffer))

        // Compute 1:1 square portrait crop (~45% face fill + hair + neck) in bottom-left Vision/CoreImage pixels
        let boxW = faceBox.width * imgW
        let boxH = faceBox.height * imgH
        let side = min(min(imgW, imgH), max(220.0, max(boxW, boxH) * 2.35))

        let centerX = faceBox.midX * imgW
        // Shift slightly upward in bottom-left coords so full hair & forehead stay cleanly inside crop
        let centerY = faceBox.midY * imgH + boxH * 0.09

        let cropX = min(max(0.0, centerX - side * 0.5), imgW - side)
        let cropY = min(max(0.0, centerY - side * 0.5), imgH - side)
        let cropRectCI = CGRect(x: cropX, y: cropY, width: side, height: side).integral

        // GPU CoreImage crop + scale -> 512x512 BGRA (~0.3 ms)
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
            .cropped(to: cropRectCI)
            .transformed(by: CGAffineTransform(translationX: -cropRectCI.origin.x, y: -cropRectCI.origin.y))
            .transformed(by: CGAffineTransform(
                scaleX: CGFloat(Self.inputSize) / cropRectCI.width,
                y: CGFloat(Self.inputSize) / cropRectCI.height
            ))
        ciContext.render(ciImage, to: target512)

        // Exact normalized top-left Metal camUV rect for shader sampling
        let u0 = Float(cropRectCI.origin.x / imgW)
        let v0 = Float((imgH - (cropRectCI.origin.y + cropRectCI.height)) / imgH)
        let uSize = Float(cropRectCI.width / imgW)
        let vSize = Float(cropRectCI.height / imgH)
        let uvCrop = SIMD4<Float>(u0, v0, uSize, vSize)

        do {
            let input = try MLDictionaryFeatureProvider(dictionary: [
                inputFeatureName: MLFeatureValue(pixelBuffer: target512)
            ])
            let output = try model.prediction(from: input)
            guard let outArr = output.featureValue(for: outputFeatureName)?.multiArrayValue else {
                return empty
            }

            let shape = outArr.shape.map { $0.intValue }
            let strides = outArr.strides.map { $0.intValue }
            let rank = shape.count

            var uniforms = ParseUniforms()
            uniforms.width = UInt32(Self.inputSize)
            uniforms.height = UInt32(Self.inputSize)

            switch outArr.dataType {
            case .float16: uniforms.dataType = 0
            case .float32: uniforms.dataType = 1
            case .int32:   uniforms.dataType = 2
            default:       return empty
            }

            if rank == 4 && shape[1] >= 19 {
                // [1, 19, H, W] logits
                uniforms.isArgmaxed = 0
                uniforms.channels = UInt32(shape[1])
                uniforms.height = UInt32(shape[2])
                uniforms.width = UInt32(shape[3])
                uniforms.channelStride = UInt32(strides[1])
                uniforms.rowStride = UInt32(strides[2])
            } else if rank >= 2 {
                // [1, H, W] or [H, W] already-argmaxed class IDs
                uniforms.isArgmaxed = 1
                uniforms.channels = 1
                uniforms.height = UInt32(shape[rank - 2])
                uniforms.width = UInt32(shape[rank - 1])
                uniforms.channelStride = 0
                uniforms.rowStride = UInt32(strides[rank - 2])
            } else {
                return empty
            }

            outArr.withUnsafeBytes { rawBuf in
                guard let base = rawBuf.baseAddress else { return }
                let copyCount = min(rawBuf.count, logitsBuffer.length)
                memcpy(logitsBuffer.contents(), base, copyCount)
            }

            let ms = (CACurrentMediaTime() - t0) * 1000.0
            if !loggedSchema {
                loggedSchema = true
                print(String(format: "[FaceParsingEngine] First live BiSeNet inference: %.1f ms | shape: %@ | strides: %@ | dtype: %d | argmaxed: %d", ms, "\(shape)", "\(strides)", uniforms.dataType, uniforms.isArgmaxed))
            }

            return FaceParseResult(valid: true, cropRect: uvCrop, parseUniforms: uniforms, inferenceMs: ms)
        } catch {
            if !loggedSchema {
                loggedSchema = true
                print("[FaceParsingEngine] Prediction error: \(error)")
            }
            return empty
        }
    }
}
