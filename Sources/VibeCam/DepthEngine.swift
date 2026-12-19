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
    /// Native 16:9 widescreen dimensions (both multiples of ViT patch_size=14 -> 36x20=720 tokens).
    /// Matches 1280x720 camera aspect within 1.2% with zero black-bar padding and 1.8x fewer tokens than 504x504.
    static let inputWidth = 504
    static let inputHeight = 280

    private struct LoadedModel {
        let model: MLModel
        let inputName: String
        let depthOutputName: String
        let confOutputName: String?
        let expectedWidth: Int
        let expectedHeight: Int
    }

    private let stateLock = OSAllocatedUnfairLock<LoadedModel?>(initialState: nil)
    private let boundsResetFlag = OSAllocatedUnfairLock<Bool>(initialState: false)

    private var transferSession: VTPixelTransferSession?
    private var resizedBuffer: CVPixelBuffer?

    private var hasBounds = false
    private var smoothDispMin: Float = 0.1
    private var smoothDispMax: Float = 2.0
    private var sampleScratch = [Float](repeating: 0, count: 32 * 20)
    private var f16FallbackScratch = [Float16](repeating: 0, count: inputWidth * inputHeight)
    private let highConfFill = [Float16](repeating: Float16(10.0), count: inputWidth * inputHeight)

    let depthRawTex: MTLTexture
    let depthConfTex: MTLTexture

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
        self.depthRawTex = device.makeTexture(descriptor: desc)!
        self.depthConfTex = device.makeTexture(descriptor: desc)!

        resetConfidenceTexture()
        setupResizePipeline()
        loadModelAsync()
    }

    func resetBounds() {
        boundsResetFlag.withLock { $0 = true }
    }

    private func resetConfidenceTexture() {
        highConfFill.withUnsafeBytes { bytes in
            depthConfTex.replace(
                region: MTLRegionMake2D(0, 0, Self.inputWidth, Self.inputHeight),
                mipmapLevel: 0,
                withBytes: bytes.baseAddress!,
                bytesPerRow: Self.inputWidth * MemoryLayout<Float16>.stride
            )
        }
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
        if let pb {
            CVPixelBufferLockBaseAddress(pb, [])
            if let base = CVPixelBufferGetBaseAddress(pb) {
                memset(base, 0, CVPixelBufferGetBytesPerRow(pb) * Self.inputHeight)
            }
            CVPixelBufferUnlockBaseAddress(pb, [])
        }
        self.resizedBuffer = pb
    }

    private static func validate2DLayout(
        _ arr: MLMultiArray,
        expectedW: Int,
        expectedH: Int
    ) -> (rowStride: Int, elemSize: Int, requiredBytes: Int)? {
        let shape = arr.shape.map { $0.intValue }
        let strides = arr.strides.map { $0.intValue }
        let rank = shape.count
        guard rank >= 2,
              shape.allSatisfy({ $0 > 0 }),
              strides.allSatisfy({ $0 >= 0 }) else {
            return nil
        }

        let h = shape[rank - 2]
        let w = shape[rank - 1]
        let rowStride = strides[rank - 2]
        let colStride = strides[rank - 1]
        guard w == expectedW, h == expectedH, colStride == 1, rowStride >= w else {
            return nil
        }

        let elemSize: Int
        switch arr.dataType {
        case .float16: elemSize = MemoryLayout<Float16>.stride
        case .float32: elemSize = MemoryLayout<Float>.stride
        default:       return nil
        }

        let (span, overflow1) = (h - 1).multipliedReportingOverflow(by: rowStride)
        let (elems, overflow2) = span.addingReportingOverflow(w)
        let (bytes, overflow3) = elems.multipliedReportingOverflow(by: elemSize)
        guard !overflow1, !overflow2, !overflow3 else { return nil }
        return (rowStride, elemSize, bytes)
    }

    private func loadModelAsync() {
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            autoreleasepool {
                do {
                    guard let urlToLoad = try CoreMLModelCache.compiledURL(
                        packageName: "DepthAnythingV3_small_504x280",
                        tag: "DepthEngine"
                    ) else {
                        print("[DepthEngine] Model missing. Run ./scripts/fetch_da3.sh. Running in 2D-mask fallback.")
                        return
                    }

                    // Empirically measured on Apple M5: .cpuAndGPU is 1.7x faster (9.9ms vs 16.7ms)
                    // and 31x faster to load (175ms vs 5,412ms) than .all for DA3-Small ViT-S/14.
                    let candidates: [(MLComputeUnits, String)] = [(.cpuAndGPU, ".cpuAndGPU"), (.all, ".all")]
                    for (units, label) in candidates {
                        do {
                            let config = MLModelConfiguration()
                            config.computeUnits = units
                            let model = try MLModel(contentsOf: urlToLoad, configuration: config)

                            let inName = model.modelDescription.inputDescriptionsByName.keys.sorted().first ?? "image"
                            let outKeys = model.modelDescription.outputDescriptionsByName.keys.sorted()
                            let depthName = outKeys.first(where: { $0.lowercased().contains("depth") })
                                ?? outKeys.first
                                ?? "depth"
                            let confName = outKeys.first(where: { $0.lowercased().contains("conf") })

                            if let pb = self.resizedBuffer {
                                let testIn = try MLDictionaryFeatureProvider(dictionary: [
                                    inName: MLFeatureValue(pixelBuffer: pb)
                                ])
                                let out = try model.prediction(from: testIn)
                                guard let dArr = out.featureValue(for: depthName)?.multiArrayValue,
                                      Self.validate2DLayout(dArr, expectedW: Self.inputWidth, expectedH: Self.inputHeight) != nil,
                                      CoreMLModelCache.isOutputFinite(dArr) else {
                                    print("[DepthEngine] computeUnits \(label) produced invalid/non-finite depth; trying fallback...")
                                    continue
                                }
                                if let confName,
                                   let cArr = out.featureValue(for: confName)?.multiArrayValue,
                                   (Self.validate2DLayout(cArr, expectedW: Self.inputWidth, expectedH: Self.inputHeight) == nil
                                    || !CoreMLModelCache.isOutputFinite(cArr)) {
                                    print("[DepthEngine] computeUnits \(label) produced invalid/non-finite confidence; trying fallback...")
                                    continue
                                }
                            }

                            self.stateLock.withLock {
                                $0 = LoadedModel(
                                    model: model,
                                    inputName: inName,
                                    depthOutputName: depthName,
                                    confOutputName: confName,
                                    expectedWidth: Self.inputWidth,
                                    expectedHeight: Self.inputHeight
                                )
                            }
                            print("[DepthEngine] DA3-Small \(Self.inputWidth)x\(Self.inputHeight) READY (input: '\(inName)', depth: '\(depthName)', conf: '\(confName ?? "none")', computeUnits: \(label)).")
                            return
                        } catch {
                            print("[DepthEngine] computeUnits \(label) failed (\(error.localizedDescription)); trying fallback...")
                        }
                    }

                    print("[DepthEngine] Failed: no compatible MLComputeUnits for DA3-Small.")
                } catch {
                    print("[DepthEngine] Failed to load DA3-Small CoreML model: \(error)")
                }
            }
        }
    }

    private func uploadR16(from arr: MLMultiArray, to texture: MTLTexture, nonFiniteFallback: Float16) -> Bool {
        guard let layout = Self.validate2DLayout(arr, expectedW: Self.inputWidth, expectedH: Self.inputHeight) else {
            return false
        }
        let w = Self.inputWidth
        let h = Self.inputHeight
        let rowStride = layout.rowStride

        var uploaded = false
        arr.withUnsafeBytes { rawBuf in
            guard let basePtr = rawBuf.baseAddress, rawBuf.count >= layout.requiredBytes else { return }
            if arr.dataType == .float16 {
                texture.replace(
                    region: MTLRegionMake2D(0, 0, w, h),
                    mipmapLevel: 0,
                    withBytes: basePtr,
                    bytesPerRow: rowStride * MemoryLayout<Float16>.stride
                )
                uploaded = true
            } else if arr.dataType == .float32 {
                let f32 = basePtr.assumingMemoryBound(to: Float.self)
                for y in 0..<h {
                    let srcRow = y * rowStride
                    let dstRow = y * w
                    for x in 0..<w {
                        let v = f32[srcRow + x]
                        if v.isFinite {
                            let h16 = Float16(v)
                            f16FallbackScratch[dstRow + x] = h16.isFinite ? h16 : nonFiniteFallback
                        } else {
                            f16FallbackScratch[dstRow + x] = nonFiniteFallback
                        }
                    }
                }
                f16FallbackScratch.withUnsafeBytes { bytes in
                    texture.replace(
                        region: MTLRegionMake2D(0, 0, w, h),
                        mipmapLevel: 0,
                        withBytes: bytes.baseAddress!,
                        bytesPerRow: w * MemoryLayout<Float16>.stride
                    )
                }
                uploaded = true
            }
        }
        return uploaded
    }

    func inferSync(pixelBuffer: CVPixelBuffer) -> DepthInferenceResult {
        autoreleasepool {
            guard let loaded = stateLock.withLock({ $0 }),
                  let session = transferSession,
                  let resized = resizedBuffer else {
                return DepthInferenceResult(valid: false, dispMin: smoothDispMin, dispMax: smoothDispMax, inferenceMs: 0)
            }

            if boundsResetFlag.withLock({ let f = $0; $0 = false; return f }) {
                hasBounds = false
            }

            let t0 = CACurrentMediaTime()
            // Note: stretches full sensor frame into 504x280 (~1.2% error for 16:9; 4:3 inputs are squashed proportionally,
            // while DepthPrep.metal camUV mapping keeps spatial alignment intact).
            guard VTPixelTransferSessionTransferImage(session, from: pixelBuffer, to: resized) == noErr else {
                return DepthInferenceResult(valid: false, dispMin: smoothDispMin, dispMax: smoothDispMax, inferenceMs: 0)
            }

            do {
                let input = try MLDictionaryFeatureProvider(dictionary: [
                    loaded.inputName: MLFeatureValue(pixelBuffer: resized)
                ])
                let output = try loaded.model.prediction(from: input)
                guard let depthArray = output.featureValue(for: loaded.depthOutputName)?.multiArrayValue,
                      let layout = Self.validate2DLayout(depthArray, expectedW: loaded.expectedWidth, expectedH: loaded.expectedHeight) else {
                    return DepthInferenceResult(valid: false, dispMin: smoothDispMin, dispMax: smoothDispMax, inferenceMs: 0)
                }

                let w = loaded.expectedWidth
                let h = loaded.expectedHeight
                let rowStride = layout.rowStride
                let gridX = 32
                let gridY = 20
                var validCount = 0

                depthArray.withUnsafeBytes { rawBuf in
                    guard let basePtr = rawBuf.baseAddress, rawBuf.count >= layout.requiredBytes else { return }
                    if depthArray.dataType == .float16 {
                        let f16 = basePtr.assumingMemoryBound(to: Float16.self)
                        for gy in 0..<gridY {
                            let y = (gy * (h - 1)) / (gridY - 1)
                            let rowBase = y * rowStride
                            for gx in 0..<gridX {
                                let x = (gx * (w - 1)) / (gridX - 1)
                                let d = Float(f16[rowBase + x])
                                if d.isFinite && d > 1e-3 && d < 1e4 {
                                    sampleScratch[validCount] = 1.0 / d
                                    validCount += 1
                                }
                            }
                        }
                    } else if depthArray.dataType == .float32 {
                        let f32 = basePtr.assumingMemoryBound(to: Float.self)
                        for gy in 0..<gridY {
                            let y = (gy * (h - 1)) / (gridY - 1)
                            let rowBase = y * rowStride
                            for gx in 0..<gridX {
                                let x = (gx * (w - 1)) / (gridX - 1)
                                let d = f32[rowBase + x]
                                if d.isFinite && d > 1e-3 && d < 1e4 {
                                    sampleScratch[validCount] = 1.0 / d
                                    validCount += 1
                                }
                            }
                        }
                    }
                }

                guard validCount >= 32, uploadR16(from: depthArray, to: depthRawTex, nonFiniteFallback: Float16(10.0)) else {
                    return DepthInferenceResult(valid: false, dispMin: smoothDispMin, dispMax: smoothDispMax, inferenceMs: 0)
                }

                if let confName = loaded.confOutputName,
                   let confArray = output.featureValue(for: confName)?.multiArrayValue {
                    if !uploadR16(from: confArray, to: depthConfTex, nonFiniteFallback: Float16(1.0)) {
                        resetConfidenceTexture()
                    }
                } else {
                    resetConfidenceTexture()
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
