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

/// Canonical Casiez et al. (CHI 2012) 1€ Filter for scalar signals with smoothed derivative (`dCutoff`).
struct OneEuroFilter {
    private var xPrev: Float = 0.0
    private var dxHat: Float = 0.0
    private var initialized = false
    let minCutoff: Float
    let beta: Float
    let dCutoff: Float

    init(minCutoff: Float, beta: Float, dCutoff: Float = 1.0) {
        self.minCutoff = minCutoff
        self.beta = beta
        self.dCutoff = dCutoff
    }

    mutating func reset() {
        initialized = false
        dxHat = 0.0
    }

    static func alpha(cutoff: Float, dt: Float) -> Float {
        let tau = 1.0 / (2.0 * Float.pi * max(0.05, cutoff))
        return 1.0 / (1.0 + tau / max(1e-5, dt))
    }

    mutating func filter(_ x: Float, dt: Float) -> Float {
        guard initialized else {
            xPrev = x
            dxHat = 0.0
            initialized = true
            return x
        }
        let safeDt = max(1e-4, dt)
        let dx = (x - xPrev) / safeDt
        let aD = Self.alpha(cutoff: dCutoff, dt: safeDt)
        dxHat += (dx - dxHat) * aD
        let cutoff = minCutoff + beta * abs(dxHat)
        let a = Self.alpha(cutoff: cutoff, dt: safeDt)
        let xHat = xPrev + (x - xPrev) * a
        xPrev = xHat
        return xHat
    }
}

/// Coupled isotropic 2D 1€ Filter: smooths velocity vector magnitude so diagonal motion has uniform cutoff.
struct OneEuro2D {
    private var pPrev: SIMD2<Float> = .zero
    private var dVecHat: SIMD2<Float> = .zero
    private var initialized = false
    let minCutoff: Float
    let beta: Float
    let dCutoff: Float

    private(set) var lastSpeed: Float = 0.0

    init(minCutoff: Float, beta: Float, dCutoff: Float = 1.0) {
        self.minCutoff = minCutoff
        self.beta = beta
        self.dCutoff = dCutoff
    }

    mutating func reset() {
        initialized = false
        dVecHat = .zero
        lastSpeed = 0.0
    }

    mutating func filter(_ p: SIMD2<Float>, dt: Float) -> SIMD2<Float> {
        guard initialized else {
            pPrev = p
            dVecHat = .zero
            lastSpeed = 0.0
            initialized = true
            return p
        }
        let safeDt = max(1e-4, dt)
        let dVec = (p - pPrev) / safeDt
        let aD = OneEuroFilter.alpha(cutoff: dCutoff, dt: safeDt)
        dVecHat += (dVec - dVecHat) * aD
        let speed = hypot(dVecHat.x, dVecHat.y)
        lastSpeed = speed
        let cutoff = minCutoff + beta * speed
        let a = OneEuroFilter.alpha(cutoff: cutoff, dt: safeDt)
        let pHat = pPrev + (p - pPrev) * a
        pPrev = pHat
        return pHat
    }
}

/// Adaptive One-Euro Filter + time-based holdover tracker for Vision face boxes & 2D landmarks.
/// Keeps crop & eye catchlights rock-steady when still, locks rapidly on head turns,
/// and smoothly fades during prolonged occlusion identically across 12 FPS and 30 FPS.
final class FaceBoxTracker {
    private var hasBox = false
    private var posFilter = OneEuro2D(minCutoff: 1.6, beta: 8.0, dCutoff: 1.0)
    private var widthFilter = OneEuroFilter(minCutoff: 1.2, beta: 0.0, dCutoff: 1.0)
    private var heightFilter = OneEuroFilter(minCutoff: 1.2, beta: 0.0, dCutoff: 1.0)
    private var smoothMid = SIMD2<Float>(0.5, 0.5)
    private var smoothSize = SIMD2<Float>(0.25, 0.35)

    private var hasSmoothLM = false
    private var leftEyePosFilter = OneEuro2D(minCutoff: 3.2, beta: 18.0, dCutoff: 1.0)
    private var rightEyePosFilter = OneEuro2D(minCutoff: 3.2, beta: 18.0, dCutoff: 1.0)
    private var leftEyeRadiusFilter = OneEuroFilter(minCutoff: 1.8, beta: 0.0, dCutoff: 1.0)
    private var rightEyeRadiusFilter = OneEuroFilter(minCutoff: 1.8, beta: 0.0, dCutoff: 1.0)
    private var leftEyeOpenFilter = OneEuroFilter(minCutoff: 9.0, beta: 0.0, dCutoff: 1.0)
    private var rightEyeOpenFilter = OneEuroFilter(minCutoff: 9.0, beta: 0.0, dCutoff: 1.0)
    private var anchorPosFilter = OneEuro2D(minCutoff: 2.2, beta: 10.0, dCutoff: 1.0)
    private var anchorHalfWFilter = OneEuroFilter(minCutoff: 2.2, beta: 0.0, dCutoff: 1.0)
    private var anchorHalfHFilter = OneEuroFilter(minCutoff: 2.2, beta: 0.0, dCutoff: 1.0)
    private var yawFilter = OneEuroFilter(minCutoff: 2.2, beta: 10.0, dCutoff: 1.0)
    private var rollFilter = OneEuroFilter(minCutoff: 2.2, beta: 10.0, dCutoff: 1.0)

    private var smoothLeftEye = SIMD4<Float>(0.45, 0.45, 0.015, 0.0)
    private var smoothRightEye = SIMD4<Float>(0.55, 0.45, 0.015, 0.0)
    private var smoothAnchor = SIMD4<Float>(0.5, 0.5, 0.12, 0.18)
    private var smoothYaw: Float = 0.0
    private var smoothRoll: Float = 0.0

    private var missedSince: CFTimeInterval?
    private var fadeWeight: Float = 0.0
    private var lmFadeWeight: Float = 0.0
    private var lastTime: CFTimeInterval = 0

    /// Time-based holdover (~10 frames at 12 FPS, ~25 frames at 30 FPS).
    private let holdoverDuration: CFTimeInterval = 0.85

    func reset() {
        hasBox = false
        hasSmoothLM = false
        posFilter.reset()
        widthFilter.reset()
        heightFilter.reset()
        leftEyePosFilter.reset()
        rightEyePosFilter.reset()
        leftEyeRadiusFilter.reset()
        rightEyeRadiusFilter.reset()
        leftEyeOpenFilter.reset()
        rightEyeOpenFilter.reset()
        anchorPosFilter.reset()
        anchorHalfWFilter.reset()
        anchorHalfHFilter.reset()
        yawFilter.reset()
        rollFilter.reset()
        missedSince = nil
        fadeWeight = 0.0
        lmFadeWeight = 0.0
        lastTime = 0
    }

    func update(detected: FaceLandmarkDetection?, now: CFTimeInterval) -> TrackedFaceState {
        let dt = Float((lastTime > 0) ? max(1.0 / 120.0, min(0.25, now - lastTime)) : (1.0 / 15.0))
        lastTime = now

        if let det = detected {
            let box = det.boundingBox
            missedSince = nil
            if !hasBox {
                posFilter.reset()
                widthFilter.reset()
                heightFilter.reset()
                hasBox = true
            }
            smoothMid = posFilter.filter(SIMD2<Float>(Float(box.midX), Float(box.midY)), dt: dt)
            smoothSize = SIMD2<Float>(
                widthFilter.filter(Float(box.width), dt: dt),
                heightFilter.filter(Float(box.height), dt: dt)
            )
            fadeWeight = min(1.0, fadeWeight + dt * 6.0)

            if det.hasLandmarks {
                if !hasSmoothLM {
                    leftEyePosFilter.reset()
                    rightEyePosFilter.reset()
                    leftEyeRadiusFilter.reset()
                    rightEyeRadiusFilter.reset()
                    leftEyeOpenFilter.reset()
                    rightEyeOpenFilter.reset()
                    anchorPosFilter.reset()
                    anchorHalfWFilter.reset()
                    anchorHalfHFilter.reset()
                    yawFilter.reset()
                    rollFilter.reset()
                    hasSmoothLM = true
                }
                let lPos = leftEyePosFilter.filter(SIMD2<Float>(det.leftEyePupil.x, det.leftEyePupil.y), dt: dt)
                let rPos = rightEyePosFilter.filter(SIMD2<Float>(det.rightEyePupil.x, det.rightEyePupil.y), dt: dt)
                smoothLeftEye = SIMD4<Float>(
                    lPos.x, lPos.y,
                    leftEyeRadiusFilter.filter(det.leftEyePupil.z, dt: dt),
                    leftEyeOpenFilter.filter(det.leftEyePupil.w, dt: dt)
                )
                smoothRightEye = SIMD4<Float>(
                    rPos.x, rPos.y,
                    rightEyeRadiusFilter.filter(det.rightEyePupil.z, dt: dt),
                    rightEyeOpenFilter.filter(det.rightEyePupil.w, dt: dt)
                )
                let aPos = anchorPosFilter.filter(SIMD2<Float>(det.faceAnchor.x, det.faceAnchor.y), dt: dt)
                smoothAnchor = SIMD4<Float>(
                    aPos.x, aPos.y,
                    anchorHalfWFilter.filter(det.faceAnchor.z, dt: dt),
                    anchorHalfHFilter.filter(det.faceAnchor.w, dt: dt)
                )
                smoothYaw = yawFilter.filter(det.yawRad, dt: dt)
                smoothRoll = rollFilter.filter(det.rollRad, dt: dt)
                lmFadeWeight = min(1.0, lmFadeWeight + dt * 7.0)
            } else {
                lmFadeWeight = max(0.0, lmFadeWeight - dt * 4.0)
            }
        } else if hasBox {
            if missedSince == nil {
                missedSince = now
            }
            lmFadeWeight = max(0.0, lmFadeWeight - dt * 5.0)
            if let since = missedSince, (now - since) > holdoverDuration {
                fadeWeight = max(0.0, fadeWeight - dt * 3.5)
                if fadeWeight <= 0.001 {
                    reset()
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
            x: Double(smoothMid.x - smoothSize.x * 0.5),
            y: Double(smoothMid.y - smoothSize.y * 0.5),
            width: Double(smoothSize.x),
            height: Double(smoothSize.y)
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
        lmReq.revision = VNDetectFaceLandmarksRequestRevision3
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

    /// Roll-invariant oriented Eye Aspect Ratio using isotropic physical coordinates (`u * camAspect, v`).
    /// Works identically for 6-point and 8-point eye contours without hardcoded landmark indices.
    static func computeOrientedEyeMetrics(contourUVs: [SIMD2<Float>], camAspect: Float) -> (ear: Float, radiusU: Float) {
        let n = contourUVs.count
        guard n >= 4 else { return (0.0, 0.0) }
        let aspect = max(camAspect, 0.1)

        var physPts = [SIMD2<Float>]()
        physPts.reserveCapacity(n)
        for uv in contourUVs {
            physPts.append(SIMD2<Float>(uv.x * aspect, uv.y))
        }

        var bestDist2: Float = 0.0
        var pA = physPts[0]
        var pB = physPts[1]
        for i in 0..<(n - 1) {
            for j in (i + 1)..<n {
                let d = physPts[j] - physPts[i]
                let d2 = d.x * d.x + d.y * d.y
                if d2 > bestDist2 {
                    bestDist2 = d2
                    pA = physPts[i]
                    pB = physPts[j]
                }
            }
        }

        let majorLen = sqrt(bestDist2)
        guard majorLen > 1e-4 else { return (0.0, 0.0) }
        let uHat = (pB - pA) / majorLen
        let vHat = SIMD2<Float>(-uHat.y, uHat.x)

        var minV: Float = 1e9
        var maxV: Float = -1e9
        for pt in physPts {
            let proj = (pt.x - pA.x) * vHat.x + (pt.y - pA.y) * vHat.y
            minV = min(minV, proj)
            maxV = max(maxV, proj)
        }
        let minorSpan = max(0.0, maxV - minV)
        let ear = minorSpan / majorLen
        let radiusU = (majorLen / aspect) * 0.5
        return (ear, radiusU)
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
        var contourUVs = [SIMD2<Float>]()
        contourUVs.reserveCapacity(pts.count)
        var sum = SIMD2<Float>.zero
        for pt in pts {
            let uv = toCamUV(point: pt, box: box)
            contourUVs.append(uv)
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

        let (ear, radiusU) = computeOrientedEyeMetrics(contourUVs: contourUVs, camAspect: camAspect)
        // Smooth blink gate: open ~0.24..0.42, closed < 0.14
        let t = max(0.0, min(1.0, (ear - 0.13) / 0.11))
        let openness = t * t * (3.0 - 2.0 * t)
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
