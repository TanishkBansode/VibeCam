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

enum VibeMode: UInt32, CaseIterable, Identifiable {
    case cozyPixel = 0
    case spiderPrint = 1
    case inkManga = 2

    var id: UInt32 { rawValue }
    var displayName: String {
        switch self {
        case .cozyPixel:   return "CozyPixel"
        case .spiderPrint: return "Spider-Print"
        case .inkManga:    return "InkManga"
        }
    }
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

    func lookName(for mode: VibeMode) -> String {
        switch (mode, self) {
        case (.cozyPixel, .tokyoNight):    return "Tokyo Lo-Fi 32"
        case (.cozyPixel, .warmSunset):    return "Golden Hour 32"
        case (.cozyPixel, .gameBoyWarm):   return "Stardew Oasis 32"
        case (.cozyPixel, .lofiCream):     return "Espresso Cafe 32"
        case (.spiderPrint, .tokyoNight):  return "Earth-1610 Brooklyn"
        case (.spiderPrint, .warmSunset):  return "Earth-65 Gwen"
        case (.spiderPrint, .gameBoyWarm): return "Mumbattan 70s Pulp"
        case (.spiderPrint, .lofiCream):   return "Risograph Zine"
        case (.inkManga, .tokyoNight):     return "Shonen Midnight"
        case (.inkManga, .warmSunset):     return "Seinen Crimson"
        case (.inkManga, .gameBoyWarm):    return "Cyber Emerald"
        case (.inkManga, .lofiCream):      return "Vintage Tankobon"
        }
    }
}

/// Strictly 112 bytes (28 x 4-byte scalars). MUST match Common.metal struct ShaderParams identically.
struct ShaderParams: Sendable {
    var mode: UInt32 = VibeMode.spiderPrint.rawValue
    var paletteIndex: UInt32 = 0
    var mirror: UInt32 = 1
    var roomSplit: UInt32 = 1

    var pixelSize: Float = 5.0
    var ditherStrength: Float = 0.36
    var bgDim: Float = 0.56
    var outlineStrength: Float = 0.85

    var rimStrength: Float = 0.78
    var halftoneScale: Float = 1.0
    var kuwaharaRadius: Float = 4.2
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
    var inkContrast: Float = 0.85
    var portraitBeauty: Float = 0.88
    var hasLineArt: UInt32 = 0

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
    var lineArtMs: Double = 0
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
        try? fm.removeItem(at: compiledURL)
        try fm.copyItem(at: tempCompiled, to: compiledURL)
        try? fm.removeItem(at: tempCompiled)
        print(String(format: "[\(tag)] Compiled & cached \(packageName) in %.0f ms.", (CACurrentMediaTime() - t0) * 1000.0))
        return compiledURL
    }

    /// Validates that a sample stride of an MLMultiArray output contains finite numbers (catches silent ANE FP16 NaN).
    static func isOutputFinite(_ arr: MLMultiArray) -> Bool {
        let count = arr.count
        guard count > 0 else { return false }
        let strideStep = max(1, count / 1024)
        return arr.withUnsafeBytes { rawBuf -> Bool in
            guard let base = rawBuf.baseAddress else { return false }
            switch arr.dataType {
            case .float16:
                let p = base.assumingMemoryBound(to: Float16.self)
                let limit = min(count, rawBuf.count / MemoryLayout<Float16>.stride)
                for i in Swift.stride(from: 0, to: limit, by: strideStep) {
                    if !p[i].isFinite { return false }
                }
                return true
            case .float32:
                let p = base.assumingMemoryBound(to: Float.self)
                let limit = min(count, rawBuf.count / MemoryLayout<Float>.stride)
                for i in Swift.stride(from: 0, to: limit, by: strideStep) {
                    if !p[i].isFinite { return false }
                }
                return true
            case .int32:
                return true
            default:
                return false
            }
        }
    }
}
