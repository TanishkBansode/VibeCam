import Foundation
import Metal
import CoreMedia
import CoreVideo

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
}

/// Strictly 96 bytes (24 x 4-byte scalars). MUST match Metal struct ShaderParams identically.
struct ShaderParams: Sendable {
    var mode: UInt32 = 0
    var paletteIndex: UInt32 = 0
    var mirror: UInt32 = 1
    var roomSplit: UInt32 = 1

    var pixelSize: Float = 5.0
    var ditherStrength: Float = 0.36
    var bgDim: Float = 0.56
    var outlineStrength: Float = 0.85

    var rimStrength: Float = 0.78
    var halftoneScale: Float = 1.0
    var kuwaharaRadius: Float = 4.0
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
    var portraitBeauty: Float = 0.85
    var hasLineArt: UInt32 = 0
}

/// Strictly 32 bytes (8 x UInt32) passed to FaceParsePrep.metal for GPU softmax decoding.
struct ParseUniforms: Sendable {
    var width: UInt32 = 512
    var height: UInt32 = 512
    var channels: UInt32 = 19
    var channelStride: UInt32 = 262144

    var rowStride: UInt32 = 512
    var dataType: UInt32 = 0   // 0 = Float16, 1 = Float32, 2 = Int32
    var isArgmaxed: UInt32 = 0 // 0 = 19-ch logits (GPU softmax), 1 = class-index map
    var pad0: UInt32 = 0
}

protocol FrameSink: AnyObject {
    func publish(texture: MTLTexture, commandBuffer: MTLCommandBuffer, timestamp: CMTime)
}
