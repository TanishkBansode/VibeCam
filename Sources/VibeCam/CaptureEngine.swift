import AVFoundation
import CoreVideo
import os

final class CaptureEngine: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let session = AVCaptureSession()
    private let captureQueue = DispatchQueue(label: "com.vibecam.capture", qos: .userInteractive)
    private let frameLock = OSAllocatedUnfairLock<SendablePixelBuffer?>(initialState: nil)
    private var currentInput: AVCaptureDeviceInput?
    private var preferredDeviceID: String?

    var onNewPixelBuffer: ((CVPixelBuffer) -> Void)?

    static func availableCameras() -> [CameraDeviceInfo] {
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera, .external, .continuityCamera, .deskViewCamera],
            mediaType: .video,
            position: .unspecified
        )
        return discovery.devices.map { CameraDeviceInfo(id: $0.uniqueID, name: $0.localizedName) }
    }

    func start(preferredDeviceID: String? = nil) {
        self.preferredDeviceID = preferredDeviceID
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            configureAndRun()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                if granted {
                    self?.configureAndRun()
                } else {
                    print("[CaptureEngine] Camera permission denied.")
                }
            }
        default:
            print("[CaptureEngine] Camera permission unavailable. Enable in System Settings -> Privacy -> Camera.")
        }
    }

    func selectCamera(uniqueID: String) {
        captureQueue.async { [weak self] in
            guard let self else { return }
            self.preferredDeviceID = uniqueID
            guard let device = AVCaptureDevice(uniqueID: uniqueID),
                  let newInput = try? AVCaptureDeviceInput(device: device) else {
                print("[CaptureEngine] Could not open camera \(uniqueID).")
                return
            }

            self.session.beginConfiguration()
            if let old = self.currentInput {
                self.session.removeInput(old)
            }
            if self.session.canAddInput(newInput) {
                self.session.addInput(newInput)
                self.currentInput = newInput
                print("[CaptureEngine] Switched live camera -> \(device.localizedName).")
            } else if let old = self.currentInput, self.session.canAddInput(old) {
                self.session.addInput(old)
            }
            self.session.commitConfiguration()
        }
    }

    func stop() {
        captureQueue.async { [weak self] in
            self?.session.stopRunning()
        }
    }

    func latestPixelBuffer() -> CVPixelBuffer? {
        let wrapped = frameLock.withLock { $0 }
        return wrapped?.buffer
    }

    private func resolveDevice() -> AVCaptureDevice? {
        if let id = preferredDeviceID, let matched = AVCaptureDevice(uniqueID: id) {
            return matched
        }
        return AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .unspecified)
            ?? AVCaptureDevice.default(for: .video)
    }

    private func configureAndRun() {
        captureQueue.async { [weak self] in
            guard let self else { return }
            self.session.beginConfiguration()
            self.session.sessionPreset = .hd1280x720

            guard let device = self.resolveDevice(),
                  let input = try? AVCaptureDeviceInput(device: device),
                  self.session.canAddInput(input) else {
                print("[CaptureEngine] Failed to initialize camera input.")
                self.session.commitConfiguration()
                return
            }
            self.session.addInput(input)
            self.currentInput = input

            let output = AVCaptureVideoDataOutput()
            output.alwaysDiscardsLateVideoFrames = true
            output.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferMetalCompatibilityKey as String: true
            ]
            output.setSampleBufferDelegate(self, queue: self.captureQueue)

            if self.session.canAddOutput(output) {
                self.session.addOutput(output)
            }
            self.session.commitConfiguration()
            self.session.startRunning()
            print("[CaptureEngine] Started 1280x720 BGRA Metal-compatible capture on \(device.localizedName).")
        }
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let wrapped = SendablePixelBuffer(buffer: pixelBuffer)
        frameLock.withLock { $0 = wrapped }
        onNewPixelBuffer?(pixelBuffer)
    }
}
