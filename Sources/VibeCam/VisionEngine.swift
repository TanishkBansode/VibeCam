import Vision
import CoreVideo
import CoreGraphics

/// Frame-locked Apple Neural Engine Vision runner:
/// - detectFaceRectSync (~0.8 ms): provides exact square portrait ROI for 19-class FaceParsing
/// - segmentPersonSync (~7 ms): runs in parallel with FaceParsing on the exact same pixelBuffer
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

    func segmentPersonSync(pixelBuffer: CVPixelBuffer) -> CVPixelBuffer? {
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, options: [:])
        do {
            try handler.perform([segmentationRequest])
            return segmentationRequest.results?.first?.pixelBuffer
        } catch {
            return nil
        }
    }
}
