import Foundation
import Metal
import CoreMedia
import CSyphonBridge

final class SyphonSink: FrameSink {
    private let server: VCSyphonServer?

    var isAvailable: Bool { server != nil }
    var hasClients: Bool { server?.hasClients ?? false }

    init(name: String = "VibeCam", device: MTLDevice) {
        let envPath = ProcessInfo.processInfo.environment["VIBECAM_SYPHON_FRAMEWORK"]
        self.server = VCSyphonServer(name: name, device: device, frameworkPath: envPath)
        if self.server != nil {
            print("[SyphonSink] Zero-copy SyphonMetalServer '\(name)' ready for OBS Syphon Client.")
        } else {
            print("[SyphonSink] Syphon.framework not found; running in Window-only mode.")
        }
    }

    func publish(texture: MTLTexture, commandBuffer: MTLCommandBuffer, timestamp: CMTime) {
        guard let server, server.hasClients else { return }
        // Metal origin is top-left; Syphon/OpenGL expects bottom-left -> flipped: true
        server.publishTexture(
            texture,
            on: commandBuffer,
            width: UInt(texture.width),
            height: UInt(texture.height),
            flipped: true
        )
    }

    func stop() {
        server?.stop()
    }
}
