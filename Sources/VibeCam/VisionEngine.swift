// Sources/VibeCam/VisionEngine.swift
import Vision
import CoreVideo
import CoreGraphics
import QuartzCore

struct FaceLandmarkDetection {
    let boundingBox: CGRect         // Vision bottom-left normalized [0,1]
    let leftEyePupil: SIMD4<Float>  // (camU, camV, eyeRadiusU, openness 0..1)
    let rightEyePupil: SIMD4<Float> // (camU, camV, eyeRadiusU, openness 0..1)
    let faceAnchor: SIMD4<Float>    // (noseU, noseV, faceHalfW, faceHalfH)
    let yawRad: Float
    let rollRad: Float
    let hasLandmarks: Bool
}

struct TrackedFaceState {
    let rect: CGRect?
    let fadeWeight: Float
    let geom: FaceGeomUniforms
}

/// Adaptive One-Euro Filter + Holdover tracker for Vision face boxes & 2D landmarks.
/// Keeps crop & eye catchlights rock-steady when still, locks rapidly on head turns,
/// and smoothly fades during prolonged occlusion.
final class FaceBoxTracker {
    private var hasBox = false
    private var smoothMidX: Double = 0.5
    private var smoothMidY: Double = 0.5
    private var smoothW: Double = 0.25
    private var smoothH: Double = 0.35

    private var hasSmoothLM = false
    private var smoothLeftEye = SIMD4<Float>(0.45, 0.45, 0.015, 0.0)
    private var smoothRightEye = SIMD4<Float>(0.55, 0.45, 0.015, 0.0)
    private var smoothAnchor = SIMD4<Float>(0.5, 0.5, 0.12, 0.18)
    private var smoothYaw: Float = 0.0
    private var smoothRoll: Float = 0.0

    private var missedFrames: Int = 0
    private var fadeWeight: Float = 0.0
    private var lmFadeWeight: Float = 0.0
    private var lastTime: CFTimeInterval = 0

    private let holdoverFrames = 20

    func reset() {
        hasBox = false
        hasSmoothLM = false
        missedFrames = 0
        fadeWeight = 0.0
        lmFadeWeight = 0.0
        lastTime = 0
    }

    private func oneEuroAlpha(cutoff: Double, dt: Double) -> Double {
        1.0 / (1.0 + 1.0 / (2.0 * .pi * max(0.1, cutoff) * dt))
    }

    func update(detected: FaceLandmarkDetection?, now: CFTimeInterval) -> TrackedFaceState {
        let dt = (lastTime > 0) ? max(1.0 / 60.0, min(0.25, now - lastTime)) : (1.0 / 15.0)
        lastTime = now

        if let det = detected {
            let box = det.boundingBox
            missedFrames = 0
            if !hasBox {
                smoothMidX = Double(box.midX)
                smoothMidY = Double(box.midY)
                smoothW = Double(box.width)
                smoothH = Double(box.height)
                hasBox = true
            } else {
                let dx = Double(box.midX) - smoothMidX
                let dy = Double(box.midY) - smoothMidY
                let speed = hypot(dx, dy) / dt
                let alphaPos = oneEuroAlpha(cutoff: 1.6 + speed * 8.0, dt: dt)
                let alphaSize = oneEuroAlpha(cutoff: 1.2, dt: dt)

                smoothMidX += dx * alphaPos
                smoothMidY += dy * alphaPos
                smoothW += (Double(box.width) - smoothW) * alphaSize
                smoothH += (Double(box.height) - smoothH) * alphaSize
            }
            fadeWeight = min(1.0, fadeWeight + Float(dt * 6.0))

            if det.hasLandmarks {
                if !hasSmoothLM {
                    smoothLeftEye = det.leftEyePupil
                    smoothRightEye = det.rightEyePupil
                    smoothAnchor = det.faceAnchor
                    smoothYaw = det.yawRad
                    smoothRoll = det.rollRad
                    hasSmoothLM = true
                } else {
                    let eyeDx = Double(det.leftEyePupil.x - smoothLeftEye.x)
                    let eyeDy = Double(det.leftEyePupil.y - smoothLeftEye.y)
                    let eyeSpeed = hypot(eyeDx, eyeDy) / dt
                    // Pupils track faster than crop box so catchlights never lag behind head turns!
                    let aEye = Float(oneEuroAlpha(cutoff: 3.2 + eyeSpeed * 18.0, dt: dt))
                    let aOpen = Float(oneEuroAlpha(cutoff: 9.0, dt: dt)) // Fast blink response!
                    let aAnchor = Float(oneEuroAlpha(cutoff: 2.2 + eyeSpeed * 10.0, dt: dt))

                    smoothLeftEye.x += (det.leftEyePupil.x - smoothLeftEye.x) * aEye
                    smoothLeftEye.y += (det.leftEyePupil.y - smoothLeftEye.y) * aEye
                    smoothLeftEye.z += (det.leftEyePupil.z - smoothLeftEye.z) * aAnchor
                    smoothLeftEye.w += (det.leftEyePupil.w - smoothLeftEye.w) * aOpen

                    smoothRightEye.x += (det.rightEyePupil.x - smoothRightEye.x) * aEye
                    smoothRightEye.y += (det.rightEyePupil.y - smoothRightEye.y) * aEye
                    smoothRightEye.z += (det.rightEyePupil.z - smoothRightEye.z) * aAnchor
                    smoothRightEye.w += (det.rightEyePupil.w - smoothRightEye.w) * aOpen

                    smoothAnchor += (det.faceAnchor - smoothAnchor) * aAnchor
                    smoothYaw += (det.yawRad - smoothYaw) * aAnchor
                    smoothRoll += (det.rollRad - smoothRoll) * aAnchor
                }
                lmFadeWeight = min(1.0, lmFadeWeight + Float(dt * 7.0))
            } else {
                lmFadeWeight = max(0.0, lmFadeWeight - Float(dt * 4.0))
            }
        } else if hasBox {
            missedFrames += 1
            lmFadeWeight = max(0.0, lmFadeWeight - Float(dt * 5.0))
            if missedFrames > holdoverFrames {
                fadeWeight = max(0.0, fadeWeight - Float(dt * 3.5))
                if fadeWeight <= 0.001 {
                    hasBox = false
                    hasSmoothLM = false
                    fadeWeight = 0.0
                    lmFadeWeight = 0.0
                }
            }
        } else {
            fadeWeight = 0.0
            lmFadeWeight = 0.0
        }

        guard hasBox, fadeWeight > 0.001 else {
            return TrackedFaceState(rect: nil, fadeWeight: 0.0, geom: FaceGeomUniforms())
        }

        let rect = CGRect(
            x: smoothMidX - smoothW * 0.5,
            y: smoothMidY - smoothH * 0.5,
            width: smoothW,
            height: smoothH
        )

        var geom = FaceGeomUniforms()
        geom.leftEyePupil = smoothLeftEye
        geom.rightEyePupil = smoothRightEye
        geom.faceAnchor = smoothAnchor
        geom.headPose = SIMD4<Float>(smoothYaw, smoothRoll, lmFadeWeight * fadeWeight, 0.0)
        return TrackedFaceState(rect: rect, fadeWeight: fadeWeight, geom: geom)
    }
}

/// Frame-locked Apple Neural Engine Vision runner.
/// `detectFaceLandmarksSync` (parseQueue) and `segmentPersonSync` (computeQueue) use disjoint request
/// instances so they execute concurrently in parallel with zero lock contention.
final class VisionEngine {
    private let faceLandmarksRequest: VNDetectFaceLandmarksRequest
    private let segmentationRequest: VNGeneratePersonSegmentationRequest

    init() {
        let lmReq = VNDetectFaceLandmarksRequest()
        lmReq.constellation = .constellation76Points
        self.faceLandmarksRequest = lmReq

        let seg = VNGeneratePersonSegmentationRequest()
        seg.qualityLevel = .balanced
        seg.outputPixelFormat = kCVPixelFormatType_OneComponent8
        self.segmentationRequest = seg
    }

    private static func toCamUV(point: CGPoint, box: CGRect) -> SIMD2<Float> {
        let u = Float(box.minX + point.x * box.width)
        let vBottomUp = Float(box.minY + point.y * box.height)
        return SIMD2<Float>(u, 1.0 - vBottomUp)
    }

    private static func extractEyeState(
        eyeRegion: VNFaceLandmarkRegion2D?,
        pupilRegion: VNFaceLandmarkRegion2D?,
        box: CGRect,
        camAspect: Float
    ) -> SIMD4<Float> {
        guard let eye = eyeRegion, eye.pointCount >= 4 else {
            return .zero
        }
        let pts = eye.normalizedPoints
        var minU: Float = 1e9, maxU: Float = -1e9
        var minV: Float = 1e9, maxV: Float = -1e9
        var sum = SIMD2<Float>.zero
        for pt in pts {
            let uv = toCamUV(point: pt, box: box)
            minU = min(minU, uv.x); maxU = max(maxU, uv.x)
            minV = min(minV, uv.y); maxV = max(maxV, uv.y)
            sum += uv
        }
        var center = sum / Float(pts.count)

        if let pupil = pupilRegion, pupil.pointCount > 0 {
            var pSum = SIMD2<Float>.zero
            for pt in pupil.normalizedPoints {
                pSum += toCamUV(point: pt, box: box)
            }
            center = pSum / Float(pupil.pointCount)
        }

        let eyeW = max(1e-4, maxU - minU)
        let eyeH = max(1e-4, maxV - minV)
        // Correct aspect ratio so EAR is true physical height/width ratio
        let ear = (eyeH / max(camAspect, 0.1)) / eyeW
        // Smooth blink gate: open ~0.24..0.42, closed < 0.14
        let t = max(0.0, min(1.0, (ear - 0.13) / 0.11))
        let openness = t * t * (3.0 - 2.0 * t)
        let radiusU = eyeW * 0.5
        return SIMD4<Float>(center.x, center.y, radiusU, openness)
    }

    func detectFaceLandmarksSync(pixelBuffer: CVPixelBuffer) -> FaceLandmarkDetection? {
        autoreleasepool {
            let w = Float(max(1, CVPixelBufferGetWidth(pixelBuffer)))
            let h = Float(max(1, CVPixelBufferGetHeight(pixelBuffer)))
            let camAspect = w / h

            let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, options: [:])
            do {
                try handler.perform([faceLandmarksRequest])
                guard let face = faceLandmarksRequest.results?.max(by: {
                    ($0.boundingBox.width * $0.boundingBox.height) < ($1.boundingBox.width * $1.boundingBox.height)
                }) else {
                    return nil
                }

                let box = face.boundingBox
                let yaw = face.yaw?.floatValue ?? 0.0
                let roll = face.roll?.floatValue ?? 0.0

                guard let lm = face.landmarks else {
                    let fallbackAnchor = SIMD4<Float>(
                        Float(box.midX),
                        Float(1.0 - box.midY),
                        Float(box.width * 0.5),
                        Float(box.height * 0.5)
                    )
                    return FaceLandmarkDetection(
                        boundingBox: box,
                        leftEyePupil: .zero,
                        rightEyePupil: .zero,
                        faceAnchor: fallbackAnchor,
                        yawRad: yaw,
                        rollRad: roll,
                        hasLandmarks: false
                    )
                }

                let leftEye = Self.extractEyeState(eyeRegion: lm.leftEye, pupilRegion: lm.leftPupil, box: box, camAspect: camAspect)
                let rightEye = Self.extractEyeState(eyeRegion: lm.rightEye, pupilRegion: lm.rightPupil, box: box, camAspect: camAspect)

                var noseUV = SIMD2<Float>(Float(box.midX), Float(1.0 - box.midY))
                if let nose = lm.noseCrest ?? lm.nose, nose.pointCount > 0 {
                    let tipPt = nose.normalizedPoints[nose.pointCount - 1]
                    noseUV = Self.toCamUV(point: tipPt, box: box)
                }

                let anchor = SIMD4<Float>(
                    noseUV.x,
                    noseUV.y,
                    Float(box.width * 0.52),
                    Float(box.height * 0.56)
                )

                let validLM = (leftEye.z > 1e-4 && rightEye.z > 1e-4)
                return FaceLandmarkDetection(
                    boundingBox: box,
                    leftEyePupil: leftEye,
                    rightEyePupil: rightEye,
                    faceAnchor: anchor,
                    yawRad: yaw,
                    rollRad: roll,
                    hasLandmarks: validLM
                )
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
