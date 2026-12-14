// Sources/VibeCam/AppMain.swift
import SwiftUI
import MetalKit
import AppKit

@MainActor
final class TelemetryStore: ObservableObject {
    @Published var telemetry = RenderTelemetry()
}

@MainActor
final class AppState: ObservableObject {
    static let shared = AppState()

    private enum Keys {
        static let mode          = "vibecam.mode"
        static let palette       = "vibecam.palette"
        static let onTwos        = "vibecam.onTwos"
        static let roomSplit     = "vibecam.roomSplit"
        static let depthEnabled  = "vibecam.depthEnabled.v4"
        static let mirror        = "vibecam.mirror"
        static let pixelSize     = "vibecam.pixelSize"
        static let rimStrength   = "vibecam.rimStrength"
        static let inkContrast   = "vibecam.inkContrast"
        static let zoom          = "vibecam.zoom"
        static let lightLift     = "vibecam.lightLift"
        static let cameraID      = "vibecam.cameraID"
    }

    @Published var mode: VibeMode { didSet { saveAndSync() } }
    @Published var palette: PalettePreset { didSet { saveAndSync() } }
    @Published var onTwos: Bool { didSet { saveAndSync() } }
    @Published var roomSplit: Bool { didSet { saveAndSync() } }
    @Published var depthEnabled: Bool { didSet { saveAndSync() } }
    @Published var mirror: Bool { didSet { saveAndSync() } }
    @Published var pixelSize: Float { didSet { saveAndSync() } }
    @Published var rimStrength: Float { didSet { saveAndSync() } }
    @Published var inkContrast: Float { didSet { saveAndSync() } }
    @Published var zoom: Float { didSet { saveAndSync() } }
    @Published var lightLift: Float { didSet { saveAndSync() } }

    @Published var cameras: [CameraDeviceInfo] = []
    @Published var selectedCameraID: String = ""
    @Published var cameraDenied: Bool = false
    @Published var showHUD: Bool = true
    @Published var isPreviewVisible: Bool = true {
        didSet {
            renderer.setPreviewVisible(isPreviewVisible)
            if isPreviewVisible {
                requestPreviewRedraw()
            }
        }
    }
    @Published var syphonConnected: Bool = false
    @Published var faceParseReady: Bool = false
    @Published var lineArtReady: Bool = false
    @Published var da3Ready: Bool = false
    let telemetryStore = TelemetryStore()

    let capture = CaptureEngine()
    let vision = VisionEngine()
    let renderer: MetalRenderer
    let syphon: SyphonSink

    weak var previewMTKView: MTKView?

    private var keyMonitor: Any?
    private var statusTimer: Timer?
    private var didShutdown = false

    private init() {
        let d = UserDefaults.standard
        if let rawMode = d.object(forKey: Keys.mode) as? NSNumber,
           let parsedMode = VibeMode(rawValue: rawMode.uint32Value) {
            self.mode = parsedMode
        } else {
            self.mode = .spiderPrint
        }

        if let rawPal = d.object(forKey: Keys.palette) as? NSNumber,
           let parsedPal = PalettePreset(rawValue: rawPal.uint32Value) {
            self.palette = parsedPal
        } else {
            self.palette = .tokyoNight
        }

        self.onTwos       = (d.object(forKey: Keys.onTwos) as? NSNumber)?.boolValue ?? true
        self.roomSplit    = (d.object(forKey: Keys.roomSplit) as? NSNumber)?.boolValue ?? true
        self.depthEnabled = (d.object(forKey: Keys.depthEnabled) as? NSNumber)?.boolValue ?? false
        self.mirror       = (d.object(forKey: Keys.mirror) as? NSNumber)?.boolValue ?? true
        let savedPixel    = (d.object(forKey: Keys.pixelSize) as? NSNumber)?.floatValue ?? 5.0
        self.pixelSize    = savedPixel >= 3.0 ? savedPixel : 5.0
        self.rimStrength  = (d.object(forKey: Keys.rimStrength) as? NSNumber)?.floatValue ?? 0.78
        self.inkContrast  = (d.object(forKey: Keys.inkContrast) as? NSNumber)?.floatValue ?? 0.85
        let savedZoom     = (d.object(forKey: Keys.zoom) as? NSNumber)?.floatValue ?? 1.0
        self.zoom         = savedZoom >= 1.0 ? savedZoom : 1.0
        self.lightLift    = (d.object(forKey: Keys.lightLift) as? NSNumber)?.floatValue ?? 0.0

        let discovered = CaptureEngine.availableCameras()
        self.cameras = discovered
        let savedCam = d.string(forKey: Keys.cameraID)
        if let savedCam, discovered.contains(where: { $0.id == savedCam }) {
            self.selectedCameraID = savedCam
        } else {
            self.selectedCameraID = discovered.first?.id ?? ""
        }

        guard let renderer = MetalRenderer(vision: vision) else {
            fatalError("Apple Silicon Metal GPU is required.")
        }
        self.renderer = renderer
        self.syphon = SyphonSink(name: "VibeCam", device: renderer.device)
        self.renderer.frameSink = self.syphon

        let rendererRef = self.renderer
        self.renderer.onFrameReady = { [weak self] in
            DispatchQueue.main.async {
                self?.requestPreviewRedraw()
            }
        }
        self.capture.onNewPixelBuffer = { buffer in
            rendererRef.processCameraFrame(buffer)
        }
        self.capture.onAuthorizationDenied = { [weak self] in
            DispatchQueue.main.async { self?.cameraDenied = true }
        }
        self.capture.onCamerasChanged = { [weak self] in
            DispatchQueue.main.async { self?.refreshCameras() }
        }
        self.capture.onCameraSwitched = { [weak self] activeID in
            rendererRef.notifyCameraSwitched()
            DispatchQueue.main.async {
                guard let self, self.selectedCameraID != activeID else { return }
                self.selectedCameraID = activeID
                UserDefaults.standard.set(activeID, forKey: Keys.cameraID)
            }
        }

        saveAndSync()
        renderer.setPreviewVisible(isPreviewVisible)
        installShortcutsOnce()
        startStatusPolling()
        capture.start(preferredDeviceID: selectedCameraID.isEmpty ? nil : selectedCameraID)
    }

    func requestPreviewRedraw() {
        guard isPreviewVisible, let view = previewMTKView else { return }
        view.setNeedsDisplay(view.bounds)
    }

    func refreshCameras() {
        cameras = CaptureEngine.availableCameras()
    }

    func switchCamera(to id: String) {
        selectedCameraID = id
        UserDefaults.standard.set(id, forKey: Keys.cameraID)
        capture.selectCamera(uniqueID: id)
    }

    func saveAndSync() {
        let d = UserDefaults.standard
        d.set(Int(mode.rawValue), forKey: Keys.mode)
        d.set(Int(palette.rawValue), forKey: Keys.palette)
        d.set(onTwos, forKey: Keys.onTwos)
        d.set(roomSplit, forKey: Keys.roomSplit)
        d.set(depthEnabled, forKey: Keys.depthEnabled)
        d.set(mirror, forKey: Keys.mirror)
        d.set(pixelSize, forKey: Keys.pixelSize)
        d.set(rimStrength, forKey: Keys.rimStrength)
        d.set(inkContrast, forKey: Keys.inkContrast)
        d.set(zoom, forKey: Keys.zoom)
        d.set(lightLift, forKey: Keys.lightLift)

        let m = mode.rawValue
        let pal = palette.rawValue
        let split: UInt32 = roomSplit ? 1 : 0
        let mir: UInt32 = mirror ? 1 : 0
        let px = pixelSize
        let rim = rimStrength
        let ink = inkContrast
        let zm = zoom
        let lift = lightLift
        let twos = onTwos
        let depthOn = depthEnabled

        renderer.updateConfig { params, onTwosFlag, depthFlag in
            params.mode = m
            params.paletteIndex = pal
            params.roomSplit = split
            params.mirror = mir
            params.pixelSize = px
            params.rimStrength = rim
            params.inkContrast = ink
            params.zoom = zm
            params.lightLift = lift
            onTwosFlag = twos
            depthFlag = depthOn
        }
    }

    func cyclePalette() {
        let next = (palette.rawValue + 1) % UInt32(PalettePreset.allCases.count)
        palette = PalettePreset(rawValue: next) ?? .tokyoNight
    }

    func hotReloadShaders() {
        renderer.reloadShaders()
    }

    /// Strict race-free shutdown order:
    /// 1. Stop UI timers/monitors -> 2. Stop camera synchronously -> 3. Drain computeQueue -> 4. Stop Syphon.
    func shutdown() {
        guard !didShutdown else { return }
        didShutdown = true

        statusTimer?.invalidate()
        statusTimer = nil
        if let monitor = keyMonitor {
            NSEvent.removeMonitor(monitor)
            keyMonitor = nil
        }

        capture.stopSync()
        renderer.shutdown()
        syphon.stop()
    }

    private func startStatusPolling() {
        let timer = Timer.scheduledTimer(withTimeInterval: 0.75, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                let connected = self.syphon.hasClients
                if self.syphonConnected != connected { self.syphonConnected = connected }
                let parsed = self.renderer.faceParsingEngine.isReady
                if self.faceParseReady != parsed { self.faceParseReady = parsed }
                let lined = self.renderer.lineArtEngine.isReady
                if self.lineArtReady != lined { self.lineArtReady = lined }
                let ready = self.renderer.depthEngine.isReady
                if self.da3Ready != ready { self.da3Ready = ready }
                let nextTelemetry = self.renderer.telemetry
                if self.telemetryStore.telemetry != nextTelemetry {
                    self.telemetryStore.telemetry = nextTelemetry
                }
            }
        }
        timer.tolerance = 0.2
        statusTimer = timer
    }

    private func installShortcutsOnce() {
        guard keyMonitor == nil else { return }
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard let self,
                  self.isPreviewVisible,
                  event.modifierFlags.intersection([.command, .control, .option]).isEmpty,
                  let chars = event.charactersIgnoringModifiers?.lowercased() else {
                return event
            }
            switch chars {
            case "1": self.mode = .cozyPixel; return nil
            case "2": self.mode = .spiderPrint; return nil
            case "3": self.mode = .inkManga; return nil
            case "p": self.cyclePalette(); return nil
            case "t": self.onTwos.toggle(); return nil
            case "b": self.roomSplit.toggle(); return nil
            case "d": self.depthEnabled.toggle(); return nil
            case "m": self.mirror.toggle(); return nil
            case "h": self.showHUD.toggle(); return nil
            case "r": self.hotReloadShaders(); return nil
            default:  return event
            }
        }
    }
}

struct MetalCanvasView: NSViewRepresentable {
    let state: AppState

    func makeNSView(context: Context) -> MTKView {
        let view = MTKView()
        view.device = state.renderer.device
        view.colorPixelFormat = .bgra8Unorm
        view.colorspace = CGColorSpace(name: CGColorSpace.sRGB)
        view.framebufferOnly = true
        // Demand-driven redraw: zero wasted CVDisplayLink wakeups in 12fps On-Twos mode!
        view.enableSetNeedsDisplay = true
        view.isPaused = true
        view.clearColor = MTLClearColor(red: 0.05, green: 0.05, blue: 0.07, alpha: 1.0)
        view.delegate = state.renderer
        state.previewMTKView = view
        return view
    }

    func updateNSView(_ nsView: MTKView, context: Context) {}
}

struct ContentView: View {
    @ObservedObject var state: AppState

    var body: some View {
        ZStack(alignment: .bottom) {
            MetalCanvasView(state: state)
                .ignoresSafeArea()

            if state.cameraDenied {
                VStack(spacing: 10) {
                    Image(systemName: "video.slash.fill")
                        .font(.largeTitle)
                        .foregroundStyle(.orange)
                    Text("Camera Permission Required")
                        .font(.headline)
                    Text("Enable VibeCam in System Settings → Privacy & Security → Camera, then relaunch.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                    Button("Open Camera Privacy Settings") {
                        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera") {
                            NSWorkspace.shared.open(url)
                        }
                    }
                }
                .padding(24)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }

            if state.showHUD {
                VStack(spacing: 8) {
                    HStack(spacing: 10) {
                        Picker("", selection: $state.mode) {
                            ForEach(VibeMode.allCases) { m in
                                Text(m.displayName).tag(m)
                            }
                        }
                        .pickerStyle(.segmented)
                        .frame(width: 280)

                        Button("Look: \(state.palette.lookName(for: state.mode)) [P]") {
                            state.cyclePalette()
                        }

                        Toggle("3D DA3 [D]", isOn: $state.depthEnabled)
                        Toggle("12fps [T]", isOn: $state.onTwos)
                        Toggle("Room [B]", isOn: $state.roomSplit)
                        Toggle("Mirror [M]", isOn: $state.mirror)
                        Button("Hide [H]") { state.showHUD = false }
                    }
                    .controlSize(.small)

                    HStack(spacing: 14) {
                        if state.mode == .cozyPixel {
                            HStack(spacing: 6) {
                                Text("Pixel \(Int(state.pixelSize))px")
                                    .font(.caption.monospacedDigit())
                                Slider(value: $state.pixelSize, in: 3...10, step: 1)
                                    .frame(width: 90)
                            }
                        } else if state.mode == .spiderPrint {
                            HStack(spacing: 6) {
                                Text("Rim \(Int(state.rimStrength * 100))%")
                                    .font(.caption.monospacedDigit())
                                Slider(value: $state.rimStrength, in: 0...1.4)
                                    .frame(width: 90)
                            }
                        } else {
                            HStack(spacing: 6) {
                                Text("Ink \(Int(state.inkContrast * 100))%")
                                    .font(.caption.monospacedDigit())
                                Slider(value: $state.inkContrast, in: 0.3...1.4)
                                    .frame(width: 90)
                            }
                        }

                        HStack(spacing: 6) {
                            Text(String(format: "Zoom %.1fx", state.zoom))
                                .font(.caption.monospacedDigit())
                            Slider(value: $state.zoom, in: 1.0...1.8, step: 0.05)
                                .frame(width: 85)
                        }

                        HStack(spacing: 6) {
                            Text(String(format: "Light %+.0f%%", state.lightLift * 100))
                                .font(.caption.monospacedDigit())
                            Slider(value: $state.lightLift, in: -0.25...0.35, step: 0.05)
                                .frame(width: 85)
                        }

                        HStack(spacing: 5) {
                            Circle()
                                .fill(state.faceParseReady ? Color.mint : Color.gray)
                                .frame(width: 6, height: 6)
                            Text(state.faceParseReady ? "Face 19c" : "Loading Face...")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }

                        HStack(spacing: 5) {
                            Circle()
                                .fill(state.lineArtReady ? Color.purple : Color.gray)
                                .frame(width: 6, height: 6)
                            Text(state.lineArtReady ? "LineArt" : "Loading Ink...")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }

                        if state.depthEnabled {
                            HStack(spacing: 5) {
                                Circle()
                                    .fill(state.da3Ready ? Color.cyan : Color.gray)
                                    .frame(width: 6, height: 6)
                                Text(state.da3Ready ? "DA3 3D" : "Loading DA3...")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }
                        }

                        HStack(spacing: 5) {
                            Circle()
                                .fill(state.syphonConnected ? Color.green : Color.orange)
                                .frame(width: 6, height: 6)
                            Text(state.syphon.isAvailable
                                 ? (state.syphonConnected ? "OBS Live" : "Syphon")
                                 : "Window")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
                .padding(14)
            }
        }
        .frame(minWidth: 720, minHeight: 405)
    }
}

struct MenuBarControls: View {
    @ObservedObject var state: AppState
    @ObservedObject var telemetryStore: TelemetryStore
    let onTogglePreview: () -> Void

    var body: some View {
        Text(state.syphon.isAvailable
             ? (state.syphonConnected ? "● OBS Connected (Syphon)" : "○ Syphon Ready — Add 'VibeCam' in OBS")
             : "Syphon Unavailable")
            .font(.caption)

        let tel = telemetryStore.telemetry
        if tel.isIdlePaused {
            Text("Idle — 0% GPU/ANE (Preview Hidden, No OBS)")
                .font(.caption2)
                .foregroundStyle(.secondary)
        } else if tel.fps > 0 {
            let neuralParts = [
                state.faceParseReady ? String(format: "Face %.0fms", tel.faceParseMs) : nil,
                (state.mode != .cozyPixel && state.lineArtReady) ? String(format: "Ink %.0fms", tel.lineArtMs) : nil,
                (state.depthEnabled && state.da3Ready) ? String(format: "DA3 %.0fms", tel.depthMs) : nil
            ].compactMap { $0 }.joined(separator: " · ")

            Text(String(
                format: "%.1f FPS · GPU %.1f ms%@",
                tel.fps,
                tel.gpuMs,
                neuralParts.isEmpty ? "" : " · \(neuralParts)"
            ))
            .font(.caption2.monospacedDigit())
            .foregroundStyle(.secondary)
        }

        Divider()

        Button(state.isPreviewVisible ? "Hide Preview Window" : "Open Preview Window") {
            onTogglePreview()
        }

        Divider()

        Picker("Mode", selection: $state.mode) {
            ForEach(VibeMode.allCases) { m in
                Text(m.displayName).tag(m)
            }
        }

        Picker("Look / Palette", selection: $state.palette) {
            ForEach(PalettePreset.allCases) { p in
                Text(p.lookName(for: state.mode)).tag(p)
            }
        }

        Menu("Camera") {
            ForEach(state.cameras) { cam in
                Button {
                    state.switchCamera(to: cam.id)
                } label: {
                    if cam.id == state.selectedCameraID {
                        Label(cam.name, systemImage: "checkmark")
                    } else {
                        Text(cam.name)
                    }
                }
            }
            Divider()
            Button("Refresh Cameras") {
                state.refreshCameras()
            }
        }

        Toggle("3D Depth (DA3-Small)", isOn: $state.depthEnabled)
        Toggle("On Twos (12 FPS)", isOn: $state.onTwos)
        Toggle("Room Balance", isOn: $state.roomSplit)
        Toggle("Mirror Camera", isOn: $state.mirror)

        Divider()

        Button("Reload Shaders [R]") {
            state.hotReloadShaders()
        }

        Button("Quit VibeCam") {
            state.shutdown()
            NSApp.terminate(nil)
        }
        .keyboardShortcut("q")
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private var previewWindow: NSWindow?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        createPreviewWindowIfNeeded()
        showPreviewWindow()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        showPreviewWindow()
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        AppState.shared.shutdown()
    }

    private func createPreviewWindowIfNeeded() {
        guard previewWindow == nil else { return }
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 960, height: 540),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "VibeCam"
        window.contentAspectRatio = NSSize(width: 16, height: 9)
        window.contentMinSize = NSSize(width: 720, height: 405)
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.contentView = NSHostingView(rootView: ContentView(state: AppState.shared))
        window.center()
        self.previewWindow = window
    }

    func showPreviewWindow() {
        createPreviewWindowIfNeeded()
        guard let window = previewWindow else { return }
        AppState.shared.isPreviewVisible = true
        if window.isMiniaturized {
            window.deminiaturize(nil)
        }
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func hidePreviewWindow() {
        AppState.shared.isPreviewVisible = false
        previewWindow?.orderOut(nil)
    }

    func togglePreviewWindow() {
        if AppState.shared.isPreviewVisible,
           let window = previewWindow,
           window.isVisible,
           !window.isMiniaturized {
            hidePreviewWindow()
        } else {
            showPreviewWindow()
        }
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        hidePreviewWindow()
        return false
    }

    func windowDidMiniaturize(_ notification: Notification) {
        AppState.shared.isPreviewVisible = false
    }

    func windowDidDeminiaturize(_ notification: Notification) {
        AppState.shared.isPreviewVisible = true
    }
}

@main
struct VibeCamApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate
    @ObservedObject private var state = AppState.shared

    var body: some Scene {
        MenuBarExtra("VibeCam", systemImage: state.syphonConnected ? "sparkles.tv.fill" : "sparkles.tv") {
            MenuBarControls(
                state: state,
                telemetryStore: state.telemetryStore,
                onTogglePreview: { appDelegate.togglePreviewWindow() }
            )
        }
    }
}
