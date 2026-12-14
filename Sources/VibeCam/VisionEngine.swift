// Sources/VibeCam/VisionEngine.swift
import Vision
import CoreVideo
import CoreGraphics
import QuartzCore

struct TrackedFaceBox {
    let rect: CGRect?
    let fadeWeight: Float // Smooth 0..1 weight so entering/leaving/coffee-sip never hard-flashes
}

/// Adaptive One-Euro Filter + Holdover tracker for Vision face rectangles.
/// Eliminates crop jitter when still, tracks fast movement instantly, and holds the last square ROI
/// for 20 frames when you drink coffee or cover your mouth so BiSeNet never snaps off!
final class FaceBoxTracker {
    private var hasBox = false
    private var smoothMidX: Double = 0.5
    private var smoothMidY: Double = 0.5
    private var smoothW: Double = 0.25
    private var smoothH: Double = 0.35
    private var missedFrames: Int = 0
    private var fadeWeight: Float = 0.0
    private var lastTime: CFTimeInterval = 0

    private let holdoverFrames = 20 // ~1.6s at 12fps / ~0.66s at 30fps

    func reset() {
        hasBox = false
        missedFrames = 0
        fadeWeight = 0.0
        lastTime = 0
    }

    func update(detected: CGRect?, now: CFTimeInterval) -> TrackedFaceBox {
        let dt = (lastTime > 0) ? max(1.0 / 60.0, min(0.25, now - lastTime)) : (1.0 / 15.0)
        lastTime = now

        if let box = detected {
            missedFrames = 0
            if !hasBox {
                smoothMidX = Double(box.midX)
                smoothMidY = Double(box.midY)
                smoothW = Double(box.width)
                smoothH = Double(box.height)
                hasBox = true
            } else {
                // Velocity-adaptive smoothing: rock-steady when still, fast tracking on quick head turns
                let dx = Double(box.midX) - smoothMidX
                let dy = Double(box.midY) - smoothMidY
                let speed = hypot(dx, dy) / dt // normalized units / sec
                let cutoffPos = 1.6 + speed * 8.0
                let alphaPos = 1.0 / (1.0 + 1.0 / (2.0 * .pi * cutoffPos * dt))
                let alphaSize = 1.0 / (1.0 + 1.0 / (2.0 * .pi * 1.2 * dt))

                smoothMidX += dx * alphaPos
                smoothMidY += dy * alphaPos
                smoothW += (Double(box.width) - smoothW) * alphaSize
                smoothH += (Double(box.height) - smoothH) * alphaSize
            }
            fadeWeight = min(1.0, fadeWeight + Float(dt * 6.0))
        } else if hasBox {
            missedFrames += 1
            if missedFrames > holdoverFrames {
                fadeWeight = max(0.0, fadeWeight - Float(dt * 3.5))
                if fadeWeight <= 0.001 {
                    hasBox = false
                    fadeWeight = 0.0
                }
            }
        } else {
            fadeWeight = 0.0
        }

        guard hasBox, fadeWeight > 0.001 else {
            return TrackedFaceBox(rect: nil, fadeWeight: 0.0)
        }

        let rect = CGRect(
            x: smoothMidX - smoothW * 0.5,
            y: smoothMidY - smoothH * 0.5,
            width: smoothW,
            height: smoothH
        )
        return TrackedFaceBox(rect: rect, fadeWeight: fadeWeight)
    }
}

/// Frame-locked Apple Neural Engine Vision runner.
/// `detectFaceRectSync` (parseQueue) and `segmentPersonSync` (computeQueue) use disjoint request
/// instances so they execute concurrently in parallel with zero lock contention.
final class VisionEngine {
    private let faceRectRequest: VNDetectFaceRectanglesRequest
    private let segmentationRequest: VNGeneratePersonSegmentationRequest

    init() {
        self.faceRectRequest = VNDetectFaceRectanglesRequest()

        let seg = VNGeneratePersonSegmentationRequest()
        seg.qualityLevel = .balanced
        seg.outputPixelFormat = kCVPixelFormatType_OneComponent8
        self.segmentationRequest = seg
    }

    func detectFaceRectSync(pixelBuffer: CVPixelBuffer) -> CGRect? {
        autoreleasepool {
            let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, options: [:])
            do {
                try handler.perform([faceRectRequest])
                return faceRectRequest.results?.max(by: {
                    ($0.boundingBox.width * $0.boundingBox.height) < ($1.boundingBox.width * $1.boundingBox.height)
                })?.boundingBox
            } catch {
                return nil
            }
        }
    }

    func segmentPersonSync(pixelBuffer: CVPixelBuffer) -> CVPixelBuffer? {
        autoreleasepool {
            let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, options: [:])
            do {
                try handler.perform([segmentationRequest])
                return segmentationRequest.results?.first?.pixelBuffer
            } catch {
                return nil
            }
        }
    }
}
