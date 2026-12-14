// Sources/VibeCam/CaptureEngine.swift
import AVFoundation
import CoreVideo
import os

final class CaptureEngine: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let session = AVCaptureSession()
    private let captureQueue = DispatchQueue(
        label: "com.vibecam.capture",
        qos: .userInteractive,
        autoreleaseFrequency: .workItem
    )
    private let frameLock = OSAllocatedUnfairLock<SendablePixelBuffer?>(initialState: nil)
    private let callbackLock = NSLock()

    private var currentInput: AVCaptureDeviceInput?
    private var preferredDeviceID: String?
    private var observers: [NSObjectProtocol] = []

    private var _onNewPixelBuffer: ((CVPixelBuffer) -> Void)?
    private var _onAuthorizationDenied: (() -> Void)?
    private var _onCamerasChanged: (() -> Void)?
    private var _onCameraSwitched: ((String) -> Void)?

    var onNewPixelBuffer: ((CVPixelBuffer) -> Void)? {
        get {
            callbackLock.lock()
            let cb = _onNewPixelBuffer
            callbackLock.unlock()
            return cb
        }
        set {
            callbackLock.lock()
            _onNewPixelBuffer = newValue
            callbackLock.unlock()
        }
    }

    var onAuthorizationDenied: (() -> Void)? {
        get {
            callbackLock.lock()
            let cb = _onAuthorizationDenied
            callbackLock.unlock()
            return cb
        }
        set {
            callbackLock.lock()
            _onAuthorizationDenied = newValue
            callbackLock.unlock()
        }
    }

    var onCamerasChanged: (() -> Void)? {
        get {
            callbackLock.lock()
            let cb = _onCamerasChanged
            callbackLock.unlock()
            return cb
        }
        set {
            callbackLock.lock()
            _onCamerasChanged = newValue
            callbackLock.unlock()
        }
    }

    var onCameraSwitched: ((String) -> Void)? {
        get {
            callbackLock.lock()
            let cb = _onCameraSwitched
            callbackLock.unlock()
            return cb
        }
        set {
            callbackLock.lock()
            _onCameraSwitched = newValue
            callbackLock.unlock()
        }
    }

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
        installDeviceObservers()

        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            configureAndRun()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                if granted {
                    self?.configureAndRun()
                } else {
                    print("[CaptureEngine] Camera permission denied.")
                    self?.onAuthorizationDenied?()
                }
            }
        default:
            print("[CaptureEngine] Camera permission unavailable. Enable in System Settings -> Privacy & Security -> Camera.")
            onAuthorizationDenied?()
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

            // Try 1280x720 first; gracefully fall back if an external/Continuity camera rejects it.
            let presets: [AVCaptureSession.Preset] = [.hd1280x720, .high, .medium]
            var attached = false
            for preset in presets {
                if self.session.canSetSessionPreset(preset) {
                    self.session.sessionPreset = preset
                }
                if self.session.canAddInput(newInput) {
                    self.session.addInput(newInput)
                    self.currentInput = newInput
                    attached = true
                    print("[CaptureEngine] Switched live camera -> \(device.localizedName) (preset: \(preset.rawValue)).")
                    break
                }
            }

            if !attached, let old = self.currentInput, self.session.canAddInput(old) {
                self.session.addInput(old)
                print("[CaptureEngine] Failed switching to \(device.localizedName); restored previous camera.")
            }
            self.session.commitConfiguration()

            if attached {
                if !self.session.isRunning {
                    self.session.startRunning()
                }
                self.onCameraSwitched?(device.uniqueID)
            }
        }
    }

    func stopSync() {
        callbackLock.lock()
        _onNewPixelBuffer = nil
        _onAuthorizationDenied = nil
        _onCamerasChanged = nil
        _onCameraSwitched = nil
        callbackLock.unlock()
        removeDeviceObservers()
        captureQueue.sync {
            if self.session.isRunning {
                self.session.stopRunning()
            }
        }
    }

    func latestPixelBuffer() -> CVPixelBuffer? {
        frameLock.withLock { $0 }?.buffer
    }

    private func installDeviceObservers() {
        guard observers.isEmpty else { return }
        let nc = NotificationCenter.default

        let connected = nc.addObserver(
            forName: AVCaptureDevice.wasConnectedNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            self?.onCamerasChanged?()
        }

        let disconnected = nc.addObserver(
            forName: AVCaptureDevice.wasDisconnectedNotification,
            object: nil,
            queue: nil
        ) { [weak self] note in
            guard let self else { return }
            self.onCamerasChanged?()
            if let dev = note.object as? AVCaptureDevice,
               dev.uniqueID == self.preferredDeviceID {
                print("[CaptureEngine] Active camera '\(dev.localizedName)' disconnected — falling back to default camera.")
                if let fallback = Self.availableCameras().first {
                    self.selectCamera(uniqueID: fallback.id)
                }
            }
        }

        let runtimeErr = nc.addObserver(
            forName: AVCaptureSession.runtimeErrorNotification,
            object: session,
            queue: nil
        ) { [weak self] note in
            guard let self else { return }
            print("[CaptureEngine] AVCaptureSession runtime error: \(String(describing: note.userInfo))")
            self.captureQueue.async {
                if !self.session.isRunning {
                    self.session.startRunning()
                }
            }
        }

        observers = [connected, disconnected, runtimeErr]
    }

    private func removeDeviceObservers() {
        let nc = NotificationCenter.default
        for obs in observers { nc.removeObserver(obs) }
        observers.removeAll()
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

            guard let device = self.resolveDevice(),
                  let input = try? AVCaptureDeviceInput(device: device) else {
                print("[CaptureEngine] Failed to initialize camera input.")
                self.session.commitConfiguration()
                return
            }

            let presets: [AVCaptureSession.Preset] = [.hd1280x720, .high, .medium]
            var attached = false
            for preset in presets {
                if self.session.canSetSessionPreset(preset) {
                    self.session.sessionPreset = preset
                }
                if self.session.canAddInput(input) {
                    self.session.addInput(input)
                    self.currentInput = input
                    attached = true
                    break
                }
            }

            guard attached else {
                print("[CaptureEngine] Camera input rejected by AVCaptureSession.")
                self.session.commitConfiguration()
                return
            }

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
            print("[CaptureEngine] Started BGRA Metal-compatible capture on \(device.localizedName) (\(self.session.sessionPreset.rawValue)).")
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

        callbackLock.lock()
        let handler = _onNewPixelBuffer
        callbackLock.unlock()
        handler?(pixelBuffer)
    }
}
