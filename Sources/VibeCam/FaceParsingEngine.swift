// Sources/VibeCam/FaceParsingEngine.swift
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

final class FaceParsingEngine {
    static let inputSize = 512

    private struct LoadedModel {
        let model: MLModel
        let inputName: String
        let outputName: String
    }

    private let device: MTLDevice
    private let stateLock = OSAllocatedUnfairLock<LoadedModel?>(initialState: nil)
    private let ciContext: CIContext
    private var resized512Buffer: CVPixelBuffer?
    private var loggedSchema = false

    /// Shared unified-memory buffer holding raw logits/argmax output; resized automatically if padded strides exceed capacity.
    private(set) var logitsBuffer: MTLBuffer

    var isReady: Bool {
        stateLock.withLock { $0 != nil }
    }

    init(device: MTLDevice) {
        self.device = device
        self.ciContext = CIContext(mtlDevice: device, options: [
            .cacheIntermediates: false,
            .workingColorSpace: NSNull()
        ])
        // Starts at 256 KB (comfortably fits [1, 19, 64, 64] FP16 logits = 155 KB); grows automatically if needed.
        self.logitsBuffer = device.makeBuffer(length: 256 * 1024, options: .storageModeShared)!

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
        if let pb {
            CVPixelBufferLockBaseAddress(pb, [])
            if let base = CVPixelBufferGetBaseAddress(pb) {
                memset(base, 0, CVPixelBufferGetBytesPerRow(pb) * Self.inputSize)
            }
            CVPixelBufferUnlockBaseAddress(pb, [])
        }
        self.resized512Buffer = pb

        loadModelAsync()
    }

    private func loadModelAsync() {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            autoreleasepool {
                do {
                    let preferredPackages: [(String, [(MLComputeUnits, String)])] = [
                        ("FaceParsing_logits64", [(.cpuAndNeuralEngine, ".cpuAndNeuralEngine"), (.all, ".all"), (.cpuAndGPU, ".cpuAndGPU")]),
                        ("FaceParsing", [(.all, ".all"), (.cpuAndGPU, ".cpuAndGPU")])
                    ]

                    var foundAny = false
                    for (pkgName, candidates) in preferredPackages {
                        guard let urlToLoad = try CoreMLModelCache.compiledURL(packageName: pkgName, tag: "FaceParsingEngine") else {
                            continue
                        }
                        foundAny = true
                        for (units, label) in candidates {
                            do {
                                let config = MLModelConfiguration()
                                config.computeUnits = units
                                let candidate = try MLModel(contentsOf: urlToLoad, configuration: config)
                                let inName = candidate.modelDescription.inputDescriptionsByName.keys.sorted().first ?? "image"
                                let outName = candidate.modelDescription.outputDescriptionsByName.keys.sorted().first ?? "logits"

                                if let pb = self.resized512Buffer {
                                    let testIn = try MLDictionaryFeatureProvider(dictionary: [
                                        inName: MLFeatureValue(pixelBuffer: pb)
                                    ])
                                    let out = try candidate.prediction(from: testIn)
                                    guard let arr = out.featureValue(for: outName)?.multiArrayValue,
                                          CoreMLModelCache.isOutputFinite(arr) else {
                                        print("[FaceParsingEngine] \(pkgName) \(label) produced non-finite output; trying fallback...")
                                        continue
                                    }
                                }

                                self.stateLock.withLock {
                                    $0 = LoadedModel(model: candidate, inputName: inName, outputName: outName)
                                }
                                print("[FaceParsingEngine] 19-Class BiSeNet READY (\(pkgName), input: '\(inName)', output: '\(outName)', computeUnits: \(label)).")
                                return
                            } catch {
                                print("[FaceParsingEngine] \(pkgName) \(label) failed (\(error.localizedDescription)); trying fallback...")
                            }
                        }
                    }

                    if !foundAny {
                        print("[FaceParsingEngine] Model missing. Run ./scripts/fetch_faceparsing.sh.")
                    } else {
                        print("[FaceParsingEngine] Failed: no compatible MLComputeUnits for FaceParsing.")
                    }
                } catch {
                    print("[FaceParsingEngine] Failed to compile/load FaceParsing model: \(error)")
                }
            }
        }
    }

    func inferSync(pixelBuffer: CVPixelBuffer, faceBBoxVision: CGRect?) -> FaceParseResult {
        autoreleasepool {
            let empty = FaceParseResult(valid: false, cropRect: .zero, parseUniforms: ParseUniforms(), inferenceMs: 0)
            guard let faceBox = faceBBoxVision,
                  let loaded = stateLock.withLock({ $0 }),
                  let target512 = resized512Buffer else {
                return empty
            }

            let t0 = CACurrentMediaTime()
            let imgW = CGFloat(CVPixelBufferGetWidth(pixelBuffer))
            let imgH = CGFloat(CVPixelBufferGetHeight(pixelBuffer))
            guard imgW >= 64, imgH >= 64 else { return empty }

            // Exact integer-aligned 1:1 square portrait ROI (no .integral non-square distortion!)
            let boxW = faceBox.width * imgW
            let boxH = faceBox.height * imgH
            let sideInt = floor(min(min(imgW, imgH), max(220.0, max(boxW, boxH) * 2.35)))
            guard sideInt >= 32.0 else { return empty }

            let centerX = faceBox.midX * imgW
            let centerY = faceBox.midY * imgH + boxH * 0.09

            let cropX = floor(min(max(0.0, centerX - sideInt * 0.5), imgW - sideInt))
            let cropY = floor(min(max(0.0, centerY - sideInt * 0.5), imgH - sideInt))
            let cropRectCI = CGRect(x: cropX, y: cropY, width: sideInt, height: sideInt)

            // Clamped-to-extent crop eliminates dark alpha bleed along the 512x512 border
            let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
                .cropped(to: cropRectCI)
                .clampedToExtent()
                .transformed(by: CGAffineTransform(translationX: -cropRectCI.origin.x, y: -cropRectCI.origin.y))
                .transformed(by: CGAffineTransform(
                    scaleX: CGFloat(Self.inputSize) / cropRectCI.width,
                    y: CGFloat(Self.inputSize) / cropRectCI.height
                ))
                .cropped(to: CGRect(x: 0, y: 0, width: Self.inputSize, height: Self.inputSize))
            ciContext.render(ciImage, to: target512)

            let u0 = Float(cropRectCI.origin.x / imgW)
            let v0 = Float((imgH - (cropRectCI.origin.y + cropRectCI.height)) / imgH)
            let uSize = Float(cropRectCI.width / imgW)
            let vSize = Float(cropRectCI.height / imgH)
            let uvCrop = SIMD4<Float>(u0, v0, uSize, vSize)

            do {
                let input = try MLDictionaryFeatureProvider(dictionary: [
                    loaded.inputName: MLFeatureValue(pixelBuffer: target512)
                ])
                let output = try loaded.model.prediction(from: input)
                guard let outArr = output.featureValue(for: loaded.outputName)?.multiArrayValue else {
                    return empty
                }

                let shape = outArr.shape.map { $0.intValue }
                let strides = outArr.strides.map { $0.intValue }
                let rank = shape.count
                guard rank >= 2,
                      shape.allSatisfy({ $0 > 0 }),
                      strides.allSatisfy({ $0 >= 0 }),
                      strides[rank - 1] == 1 else {
                    return empty
                }

                var uniforms = ParseUniforms()
                let elemSize: Int
                switch outArr.dataType {
                case .float16: uniforms.dataType = 0; elemSize = MemoryLayout<Float16>.stride
                case .float32: uniforms.dataType = 1; elemSize = MemoryLayout<Float>.stride
                case .int32:   uniforms.dataType = 2; elemSize = MemoryLayout<Int32>.stride
                default:       return empty
                }

                let c: Int
                let h: Int
                let w: Int
                let cStride: Int
                let rStride: Int
                if rank == 4 && shape[1] >= 19 && shape[2] >= 32 && shape[3] >= 32 {
                    uniforms.isArgmaxed = 0
                    c = shape[1]; h = shape[2]; w = shape[3]
                    cStride = strides[1]; rStride = strides[2]
                } else if rank == 3 && shape[0] >= 19 && shape[1] >= 32 && shape[2] >= 32 {
                    uniforms.isArgmaxed = 0
                    c = shape[0]; h = shape[1]; w = shape[2]
                    cStride = strides[0]; rStride = strides[1]
                } else {
                    uniforms.isArgmaxed = 1
                    c = 1; h = shape[rank - 2]; w = shape[rank - 1]
                    cStride = 0; rStride = strides[rank - 2]
                }

                guard w >= 32, w <= Self.inputSize,
                      h >= 32, h <= Self.inputSize,
                      rStride >= w,
                      (uniforms.isArgmaxed != 0 || cStride >= h * rStride) else {
                    return empty
                }

                uniforms.channels = UInt32(c)
                uniforms.height = UInt32(h)
                uniforms.width = UInt32(w)
                uniforms.channelStride = UInt32(cStride)
                uniforms.rowStride = UInt32(rStride)

                var copiedBytes = 0
                outArr.withUnsafeBytes { rawBuf in
                    guard let base = rawBuf.baseAddress, rawBuf.count > 0 else { return }
                    if rawBuf.count > self.logitsBuffer.length {
                        if let grown = self.device.makeBuffer(length: rawBuf.count, options: .storageModeShared) {
                            self.logitsBuffer = grown
                        }
                    }
                    copiedBytes = min(rawBuf.count, self.logitsBuffer.length)
                    memcpy(self.logitsBuffer.contents(), base, copiedBytes)
                }
                uniforms.maxElements = UInt32(copiedBytes / elemSize)

                let ms = (CACurrentMediaTime() - t0) * 1000.0
                if !loggedSchema {
                    loggedSchema = true
                    print(String(format: "[FaceParsingEngine] First live BiSeNet inference: %.1f ms | shape: %@ | strides: %@ | dtype: %d | argmaxed: %d | bytes: %d", ms, "\(shape)", "\(strides)", uniforms.dataType, uniforms.isArgmaxed, copiedBytes))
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
}
