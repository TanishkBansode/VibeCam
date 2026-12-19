// Sources/VibeCam/SharedTypes.swift
import Foundation
import Metal
import CoreMedia
import CoreVideo
import CoreML
import QuartzCore

struct SendablePixelBuffer: @unchecked Sendable {
    let buffer: CVPixelBuffer
}

struct CameraDeviceInfo: Identifiable, Hashable {
    let id: String
    let name: String
}

enum PalettePreset: UInt32, CaseIterable, Identifiable {
    case tokyoNight = 0
    case warmSunset = 1
    case gameBoyWarm = 2
    case lofiCream = 3

    var id: UInt32 { rawValue }
    var displayName: String {
        switch self {
        case .tokyoNight:  return "Tokyo Night"
        case .warmSunset:  return "Warm Sunset"
        case .gameBoyWarm: return "Game Boy Warm"
        case .lofiCream:   return "Lo-Fi Cream"
        }
    }

    var lookName: String {
        switch self {
        case .tokyoNight:  return "Tokyo Lo-Fi 32"
        case .warmSunset:  return "Golden Hour 32"
        case .gameBoyWarm: return "Stardew Oasis 32"
        case .lofiCream:   return "Espresso Cafe 32"
        }
    }
}

/// Strictly 88 bytes (22 x 4-byte scalars). MUST match Common.metal struct ShaderParams identically.
struct ShaderParams: Sendable {
    var paletteIndex: UInt32 = 0
    var mirror: UInt32 = 1
    var roomSplit: UInt32 = 1
    var pixelSize: Float = 4.0

    var ditherStrength: Float = 0.36
    var bgDim: Float = 0.56
    var outlineStrength: Float = 0.85
    var time: Float = 0.0

    var srcWidth: UInt32 = 1280
    var srcHeight: UInt32 = 720
    var hasDepth: UInt32 = 0
    var hasFaceParse: UInt32 = 0

    var zoom: Float = 1.0
    var lightLift: Float = 0.0
    var depthStrength: Float = 0.85
    var dispMin: Float = 0.1

    var dispMax: Float = 2.0
    var portraitBeauty: Float = 0.88
    var camAspect: Float = 16.0 / 9.0
    var faceParseFade: Float = 1.0

    var hasTemporalPrev: UInt32 = 0
    var resetStats: UInt32 = 1   // 1 = snap ScenePhotometry immediately, 0 = smooth temporal EMA
}

/// Strictly 80 bytes (5 x SIMD4<Float>, 16-byte aligned). MUST match Common.metal struct FaceGeomUniforms identically.
/// All coordinates live in raw unmirrored top-left camera UV space [0,1]x[0,1] (matching `zoomedCamUV`).
struct FaceGeomUniforms: Sendable {
    var cropRect: SIMD4<Float>      = .zero // (u0, v0, uSize, vSize) of 512x512 BiSeNet square crop
    var leftEyePupil: SIMD4<Float>  = .zero // (camU, camV, eyeRadiusU, openness 0..1)
    var rightEyePupil: SIMD4<Float> = .zero // (camU, camV, eyeRadiusU, openness 0..1)
    var faceAnchor: SIMD4<Float>    = .zero // (noseU, noseV, faceHalfW, faceHalfH)
    var headPose: SIMD4<Float>      = .zero // (yawRad, rollRad, landmarkWeight 0..1, reserved)
}

/// Strictly 208 bytes per hand (13 x SIMD4<Float>, 16-byte aligned). MUST match Common.metal struct HandPoseData.
/// All coordinates live in raw unmirrored top-left camera UV space [0,1]x[0,1] matching `zoomedCamUV`.
/// Missing/low-confidence joints are encoded as (-10, -10).
struct HandPoseData: Sendable {
    var bbox: SIMD4<Float> = .zero       // (minU, minV, maxU, maxV) expanded for conservative early-out
    var meta: SIMD4<Float> = .zero       // (palmLenPhys, activeFlag, confScore, 0)
    // 20 joints packed 2 per SIMD4 (indices 0..19)
    var j0_1: SIMD4<Float>   = SIMD4(-10, -10, -10, -10)
    var j2_3: SIMD4<Float>   = SIMD4(-10, -10, -10, -10)
    var j4_5: SIMD4<Float>   = SIMD4(-10, -10, -10, -10)
    var j6_7: SIMD4<Float>   = SIMD4(-10, -10, -10, -10)
    var j8_9: SIMD4<Float>   = SIMD4(-10, -10, -10, -10)
    var j10_11: SIMD4<Float> = SIMD4(-10, -10, -10, -10)
    var j12_13: SIMD4<Float> = SIMD4(-10, -10, -10, -10)
    var j14_15: SIMD4<Float> = SIMD4(-10, -10, -10, -10)
    var j16_17: SIMD4<Float> = SIMD4(-10, -10, -10, -10)
    var j18_19: SIMD4<Float> = SIMD4(-10, -10, -10, -10)
    // xy = joint 20 (littleTip), zw = wrist extension point
    var j20_ext: SIMD4<Float> = SIMD4(-10, -10, -10, -10)
}

/// Strictly 432 bytes (27 x SIMD4<Float>, 16-byte aligned). MUST match Common.metal struct HandMaskUniforms.
struct HandMaskUniforms: Sendable {
    var counts: SIMD4<Float> = .zero     // x = active hand count (0..2)
    var hand0: HandPoseData = HandPoseData()
    var hand1: HandPoseData = HandPoseData()
}

/// Strictly 32 bytes (8 x 4-byte scalars). MUST match FaceParsePrep.metal struct ParseUniforms identically.
struct ParseUniforms: Sendable {
    var width: UInt32 = 512
    var height: UInt32 = 512
    var channels: UInt32 = 19
    var channelStride: UInt32 = 262144

    var rowStride: UInt32 = 512
    var dataType: UInt32 = 0     // 0 = Float16, 1 = Float32, 2 = Int32
    var isArgmaxed: UInt32 = 0   // 0 = 19-ch logits (GPU softmax), 1 = class index
    var maxElements: UInt32 = 0  // Hard GPU bounds check against logitsBuffer allocation
}

/// Passed to TemporalSmooth.metal (16 bytes).
struct TemporalUniforms: Sendable {
    var width: UInt32 = 1280
    var height: UInt32 = 720
    var resetHistory: UInt32 = 1
    var stillAlpha: Float = 0.30
}

struct RenderTelemetry: Sendable, Equatable {
    var fps: Double = 0
    var faceParseMs: Double = 0
    var depthMs: Double = 0
    var gpuMs: Double = 0
    var isIdlePaused: Bool = false
}

protocol FrameSink: AnyObject {
    var hasClients: Bool { get }
    func publish(texture: MTLTexture, commandBuffer: MTLCommandBuffer, timestamp: CMTime)
}

/// Shared Core ML compilation cache with automatic mtime invalidation when `.mlpackage` updates.
enum CoreMLModelCache {
    static func resolveModelDir() -> URL {
        if let env = ProcessInfo.processInfo.environment["VIBECAM_MODEL_DIR"] {
            return URL(fileURLWithPath: env, isDirectory: true)
        }
        return URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent("Models", isDirectory: true)
    }

    static func compiledURL(packageName: String, tag: String) throws -> URL? {
        let dir = resolveModelDir()
        let pkgURL = dir.appendingPathComponent("\(packageName).mlpackage")
        let compiledURL = dir.appendingPathComponent("\(packageName).mlmodelc")
        let fm = FileManager.default

        let hasCompiled = fm.fileExists(atPath: compiledURL.path)
        let hasPackage = fm.fileExists(atPath: pkgURL.path)

        if hasCompiled && hasPackage {
            let pkgManifest = pkgURL.appendingPathComponent("Manifest.json")
            let pkgDate = (try? fm.attributesOfItem(atPath: pkgManifest.path)[.modificationDate] as? Date)
                ?? (try? fm.attributesOfItem(atPath: pkgURL.path)[.modificationDate] as? Date)
            let compDate = try? fm.attributesOfItem(atPath: compiledURL.path)[.modificationDate] as? Date
            if let pkgDate, let compDate, compDate >= pkgDate {
                return compiledURL
            }
            print("[\(tag)] Detected updated \(packageName).mlpackage — invalidating stale .mlmodelc cache...")
        } else if hasCompiled {
            return compiledURL
        }

        guard hasPackage else { return nil }

        print("[\(tag)] Compiling \(packageName).mlpackage (cached afterward)...")
        let t0 = CACurrentMediaTime()
        let tempCompiled = try MLModel.compileModel(at: pkgURL)
        let stagingURL = dir.appendingPathComponent("\(packageName).mlmodelc.tmp")
        try? fm.removeItem(at: stagingURL)
        try fm.copyItem(at: tempCompiled, to: stagingURL)
        try? fm.removeItem(at: tempCompiled)
        if fm.fileExists(atPath: compiledURL.path) {
            _ = try fm.replaceItemAt(compiledURL, withItemAt: stagingURL)
        } else {
            try fm.moveItem(at: stagingURL, to: compiledURL)
        }
        print(String(format: "[\(tag)] Compiled & cached \(packageName) in %.0f ms.", (CACurrentMediaTime() - t0) * 1000.0))
        return compiledURL
    }

    /// Validates that sampled elements of an MLMultiArray output are finite (catches silent ANE FP16 NaN),
    /// respecting per-dimension strides so padded ANE buffers never inspect trailing padding bytes.
    static func isOutputFinite(_ arr: MLMultiArray) -> Bool {
        let shape = arr.shape.map { $0.intValue }
        let strides = arr.strides.map { $0.intValue }
        let rank = shape.count
        guard rank >= 2,
              arr.count > 0,
              shape.allSatisfy({ $0 > 0 }),
              strides.allSatisfy({ $0 >= 0 }) else {
            return false
        }

        let h = shape[rank - 2]
        let w = shape[rank - 1]
        let rowStride = strides[rank - 2]
        let colStride = strides[rank - 1]
        guard colStride == 1, rowStride >= w else { return false }

        let yStep = max(1, h / 16)
        let xStep = max(1, w / 16)
        let leadingDims = Array(shape.dropLast(2))
        let leadingStrides = Array(strides.dropLast(2))

        if rank >= 3 && strides[rank - 3] < h * rowStride {
            return false
        }

        return arr.withUnsafeBytes { rawBuf -> Bool in
            guard let base = rawBuf.baseAddress else { return false }

            func checkPlane<T: BinaryFloatingPoint>(ptr: UnsafePointer<T>, limit: Int, baseOffset: Int) -> Bool {
                for y in Swift.stride(from: 0, to: h, by: yStep) {
                    let rBase = baseOffset + y * rowStride
                    for x in Swift.stride(from: 0, to: w, by: xStep) {
                        let idx = rBase + x
                        if idx < 0 || idx >= limit || !ptr[idx].isFinite { return false }
                    }
                }
                return true
            }

            func walk<T: BinaryFloatingPoint>(ptr: UnsafePointer<T>, limit: Int, dim: Int, offset: Int) -> Bool {
                if dim == leadingDims.count {
                    return checkPlane(ptr: ptr, limit: limit, baseOffset: offset)
                }
                let count = leadingDims[dim]
                let stride = leadingStrides[dim]
                for i in 0..<count {
                    if !walk(ptr: ptr, limit: limit, dim: dim + 1, offset: offset + i * stride) {
                        return false
                    }
                }
                return true
            }

            switch arr.dataType {
            case .float16:
                let p = base.assumingMemoryBound(to: Float16.self)
                let limit = rawBuf.count / MemoryLayout<Float16>.stride
                return walk(ptr: p, limit: limit, dim: 0, offset: 0)
            case .float32:
                let p = base.assumingMemoryBound(to: Float.self)
                let limit = rawBuf.count / MemoryLayout<Float>.stride
                return walk(ptr: p, limit: limit, dim: 0, offset: 0)
            case .int32:
                return true
            default:
                return false
            }
        }
    }
}
