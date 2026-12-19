// Sources/VibeCam/MetalRenderer.swift
import Metal
import MetalKit
import CoreVideo
import CoreMedia
import Foundation
import os

final class MetalRenderer: NSObject, MTKViewDelegate {
    private struct RenderConfig: Sendable {
        var params = ShaderParams()
        var onTwosEnabled = true
        var depthEnabled = false
        var isPreviewVisible = true
        var forceNextFrame = true
        var resetTemporal = true
    }

    private struct Pipelines: @unchecked Sendable {
        var faceParsePrepPSO: MTLComputePipelineState?
        var faceParseFeatherPSO: MTLComputePipelineState?
        var sceneStatsPSO: MTLComputePipelineState?
        var temporalSmoothPSO: MTLComputePipelineState?
        var portraitBilateralHPSO: MTLComputePipelineState?
        var portraitPrepPSO: MTLComputePipelineState?
        var depthPrepPSO: MTLComputePipelineState?
        var cozyPaletteInitPSO: MTLComputePipelineState?
        var pixelOEPrepPSO: MTLComputePipelineState?
        var cozyCellsPSO: MTLComputePipelineState?
        var cozyStabilizePSO: MTLComputePipelineState?
        var cozyPresentPSO: MTLComputePipelineState?
        var displayPSO: MTLRenderPipelineState?
        var paletteLabBuffer: MTLBuffer?
    }

    let device: MTLDevice
    let faceParsingEngine: FaceParsingEngine
    let depthEngine: DepthEngine

    private let commandQueue: MTLCommandQueue
    private let computeQueue       = DispatchQueue(label: "com.vibecam.metal.compute", qos: .userInteractive, autoreleaseFrequency: .workItem)
    private let parseQueue         = DispatchQueue(label: "com.vibecam.coreml.faceparsing", qos: .userInteractive, autoreleaseFrequency: .workItem)
    private let depthQueue         = DispatchQueue(label: "com.vibecam.coreml.da3", qos: .userInteractive, autoreleaseFrequency: .workItem)
    private let handQueue          = DispatchQueue(label: "com.vibecam.vision.handpose", qos: .userInteractive, autoreleaseFrequency: .workItem)
    private let shaderCompileQueue = DispatchQueue(label: "com.vibecam.metal.shadercompile", qos: .userInitiated, autoreleaseFrequency: .workItem)

    private struct SendableMetalTexture: @unchecked Sendable {
        let texture: CVMetalTexture
    }

    private var textureCache: CVMetalTextureCache!
    private let textureCacheLock = NSLock()

    private let vision: VisionEngine
    private let faceTracker = FaceBoxTracker()

    private let width = 1280
    private let height = 720

    // Dual 512x512 rgba8Unorm face parsing textures (A=Skin/Nose/Neck/Hair, B=Eyes/Brows/Lips/Glasses)
    private var faceParseRawTexA: MTLTexture!
    private var faceParseRawTexB: MTLTexture!
    private var faceParseSmoothTexA: MTLTexture!
    private var faceParseSmoothTexB: MTLTexture!

    // Temporal EMA ping-pong pairs (512x288 person mask, 640x360 cozy pixel grid)
    private var maskSmoothPair: [MTLTexture] = []
    private var cozyCellPair: [MTLTexture] = []
    private var maskPingIdx = 0
    private var cozyPingIdx = 0
    private var hasValidMaskHistory = false
    private var hasValidCozyHistory = false
    private var hasValidSceneStats = false
    private var lastCozyPalette: UInt32 = 99
    private var lastCozyPixelSize: Float = -1.0
    private var needsIdleWakeReset = false

    // Main working textures & GPU buffers
    private var sceneStatsBuffer: MTLBuffer!
    private var portraitHorizTex: MTLTexture!
    private var prepCamTex: MTLTexture!
    private var workTexA: MTLTexture!        // 1280x720 rgba16Float (PixelOE prep)
    private var cozyCellRawTex: MTLTexture!  // 640x360  rgba8Unorm  (CozyPixel raw quantized grid)
    private var depthNormalTex: MTLTexture!  // 640x360  rgba16Float (3D DA3 normals)

    // Triple-buffered 1280x720 outputs (zero display/compute contention)
    private var outputTextures: [MTLTexture] = []
    private var fallbackMaskTex: MTLTexture!

    private let configLock = OSAllocatedUnfairLock<RenderConfig>(initialState: RenderConfig())
    private let computeBusyLock = OSAllocatedUnfairLock<Bool>(initialState: false)
    private let shutdownLock = OSAllocatedUnfairLock<Bool>(initialState: false)
    private let inFlightGroup = DispatchGroup()
    private let displayIndexLock = OSAllocatedUnfairLock<Int?>(initialState: nil)
    private let psoLock = OSAllocatedUnfairLock<Pipelines>(initialState: Pipelines())
    private let telemetryLock = OSAllocatedUnfairLock<RenderTelemetry>(initialState: RenderTelemetry())

    private var nextOutputWriteIndex = 0
    private var depthLoggedBench = false
    private let startTime = CACurrentMediaTime()
    private var lastRenderTime: CFTimeInterval = 0
    private var smoothFps: Double = 0

    var frameSink: FrameSink?
    var onFrameReady: (() -> Void)?

    var telemetry: RenderTelemetry {
        telemetryLock.withLock { $0 }
    }

    init?(vision: VisionEngine) {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            return nil
        }
        self.device = device
        self.commandQueue = queue
        self.vision = vision
        self.faceParsingEngine = FaceParsingEngine(device: device)
        self.depthEngine = DepthEngine(device: device)
        super.init()

        var cache: CVMetalTextureCache?
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache)
        self.textureCache = cache

        allocateTextures()
        reloadShadersSync()
    }

    func updateConfig(_ mutate: (inout ShaderParams, inout Bool, inout Bool) -> Void) {
        let depthTurnedOn = configLock.withLock { cfg -> Bool in
            let wasDepth = cfg.depthEnabled
            mutate(&cfg.params, &cfg.onTwosEnabled, &cfg.depthEnabled)
            cfg.forceNextFrame = true
            return !wasDepth && cfg.depthEnabled
        }
        if depthTurnedOn {
            depthEngine.resetBounds()
        }
    }

    func setPreviewVisible(_ visible: Bool) {
        configLock.withLock { cfg in
            cfg.isPreviewVisible = visible
            if visible { cfg.forceNextFrame = true }
        }
    }

    func notifyCameraSwitched() {
        depthEngine.resetBounds()
        configLock.withLock { cfg in
            cfg.resetTemporal = true
            cfg.forceNextFrame = true
        }
    }

    func shutdown() {
        shutdownLock.withLock { $0 = true }
        computeQueue.sync {}
        shaderCompileQueue.sync {}
        _ = inFlightGroup.wait(timeout: .now() + .seconds(1))
    }

    private func allocateTextures() {
        let parseDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm,
            width: FaceParsingEngine.inputSize,
            height: FaceParsingEngine.inputSize,
            mipmapped: false
        )
        parseDesc.usage = [.shaderRead, .shaderWrite]
        parseDesc.storageMode = .private
        faceParseRawTexA    = device.makeTexture(descriptor: parseDesc)!
        faceParseRawTexB    = device.makeTexture(descriptor: parseDesc)!
        faceParseSmoothTexA = device.makeTexture(descriptor: parseDesc)!
        faceParseSmoothTexB = device.makeTexture(descriptor: parseDesc)!

        let maskTempDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r8Unorm,
            width: 512,
            height: 288,
            mipmapped: false
        )
        maskTempDesc.usage = [.shaderRead, .shaderWrite]
        maskTempDesc.storageMode = .private
        maskSmoothPair = [
            device.makeTexture(descriptor: maskTempDesc)!,
            device.makeTexture(descriptor: maskTempDesc)!
        ]

        let color8Desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm,
            width: width,
            height: height,
            mipmapped: false
        )
        color8Desc.usage = [.shaderRead, .shaderWrite]
        color8Desc.storageMode = .private
        portraitHorizTex = device.makeTexture(descriptor: color8Desc)!
        prepCamTex       = device.makeTexture(descriptor: color8Desc)!

        let tensor16Desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: width,
            height: height,
            mipmapped: false
        )
        tensor16Desc.usage = [.shaderRead, .shaderWrite]
        tensor16Desc.storageMode = .private
        workTexA = device.makeTexture(descriptor: tensor16Desc)!

        let halfDepthDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: width / 2,
            height: height / 2,
            mipmapped: false
        )
        halfDepthDesc.usage = [.shaderRead, .shaderWrite]
        halfDepthDesc.storageMode = .private
        depthNormalTex = device.makeTexture(descriptor: halfDepthDesc)!

        let cellDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm,
            width: width / 2,
            height: height / 2,
            mipmapped: false
        )
        cellDesc.usage = [.shaderRead, .shaderWrite]
        cellDesc.storageMode = .private
        cozyCellRawTex = device.makeTexture(descriptor: cellDesc)!
        cozyCellPair = [
            device.makeTexture(descriptor: cellDesc)!,
            device.makeTexture(descriptor: cellDesc)!
        ]

        let outDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm,
            width: width,
            height: height,
            mipmapped: false
        )
        outDesc.usage = [.shaderRead, .shaderWrite]
        outDesc.storageMode = .private
        outputTextures = (0..<3).map { _ in device.makeTexture(descriptor: outDesc)! }

        sceneStatsBuffer = device.makeBuffer(length: 64, options: .storageModePrivate)!

        let maskDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r8Unorm,
            width: 1,
            height: 1,
            mipmapped: false
        )
        maskDesc.usage = [.shaderRead]
        maskDesc.storageMode = .shared
        fallbackMaskTex = device.makeTexture(descriptor: maskDesc)!
        var white: UInt8 = 255
        fallbackMaskTex.replace(
            region: MTLRegionMake2D(0, 0, 1, 1),
            mipmapLevel: 0,
            withBytes: &white,
            bytesPerRow: 1
        )
    }

    private func threadgroupSize(for pso: MTLComputePipelineState) -> MTLSize {
        if pso.maxTotalThreadsPerThreadgroup >= 256 {
            return MTLSize(width: 16, height: 16, depth: 1)
        }
        let w = min(16, pso.threadExecutionWidth)
        let h = max(1, pso.maxTotalThreadsPerThreadgroup / max(1, w))
        return MTLSize(width: w, height: h, depth: 1)
    }

    private func loadFunction(_ name: String, from library: MTLLibrary) throws -> MTLFunction {
        guard let fn = library.makeFunction(name: name) else {
            throw NSError(
                domain: "com.vibecam.shaders",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Missing Metal kernel function '\(name)'."]
            )
        }
        return fn
    }

    func reloadShaders() {
        shaderCompileQueue.async { [weak self] in
            self?.reloadShadersSync()
        }
    }

    private func reloadShadersSync() {
        guard !shutdownLock.withLock({ $0 }) else { return }
        let shaderDir = resolveShaderDirectory()
        do {
            let commonSrc   = try String(contentsOf: shaderDir.appendingPathComponent("Common.metal"), encoding: .utf8)
            let parseSrc    = try String(contentsOf: shaderDir.appendingPathComponent("FaceParsePrep.metal"), encoding: .utf8)
            let statsSrc    = try String(contentsOf: shaderDir.appendingPathComponent("SceneStatsPrep.metal"), encoding: .utf8)
            let temporalSrc = try String(contentsOf: shaderDir.appendingPathComponent("TemporalSmooth.metal"), encoding: .utf8)
            let portraitSrc = try String(contentsOf: shaderDir.appendingPathComponent("PortraitPrep.metal"), encoding: .utf8)
            let depthSrc    = try String(contentsOf: shaderDir.appendingPathComponent("DepthPrep.metal"), encoding: .utf8)
            let cozySrc     = try String(contentsOf: shaderDir.appendingPathComponent("CozyPixel.metal"), encoding: .utf8)
            let blitSrc     = try String(contentsOf: shaderDir.appendingPathComponent("DisplayBlit.metal"), encoding: .utf8)

            func withCommon(_ name: String, _ body: String) -> String {
                commonSrc + "\n#line 1 \"\(name)\"\n" + body
            }

            let parseLib    = try device.makeLibrary(source: parseSrc, options: nil)
            let statsLib    = try device.makeLibrary(source: withCommon("SceneStatsPrep.metal", statsSrc), options: nil)
            let temporalLib = try device.makeLibrary(source: temporalSrc, options: nil)
            let portraitLib = try device.makeLibrary(source: withCommon("PortraitPrep.metal", portraitSrc), options: nil)
            let depthLib    = try device.makeLibrary(source: withCommon("DepthPrep.metal", depthSrc), options: nil)
            let cozyLib     = try device.makeLibrary(source: withCommon("CozyPixel.metal", cozySrc), options: nil)
            let blitLib     = try device.makeLibrary(source: blitSrc, options: nil)

            var next = Pipelines()
            next.faceParsePrepPSO      = try device.makeComputePipelineState(function: try loadFunction("face_parse_logits", from: parseLib))
            next.faceParseFeatherPSO   = try device.makeComputePipelineState(function: try loadFunction("face_parse_feather_dual", from: parseLib))
            next.sceneStatsPSO         = try device.makeComputePipelineState(function: try loadFunction("scene_photometry_reduce", from: statsLib))
            next.temporalSmoothPSO     = try device.makeComputePipelineState(function: try loadFunction("temporal_smooth_r", from: temporalLib))
            next.portraitBilateralHPSO = try device.makeComputePipelineState(function: try loadFunction("portrait_bilateral_h", from: portraitLib))
            next.portraitPrepPSO       = try device.makeComputePipelineState(function: try loadFunction("portrait_protagonist_prep", from: portraitLib))
            next.depthPrepPSO          = try device.makeComputePipelineState(function: try loadFunction("depth_to_normals", from: depthLib))
            next.cozyPaletteInitPSO    = try device.makeComputePipelineState(function: try loadFunction("cozy_precompute_palettes", from: cozyLib))
            next.pixelOEPrepPSO        = try device.makeComputePipelineState(function: try loadFunction("pixeloe_preprocess", from: cozyLib))
            next.cozyCellsPSO          = try device.makeComputePipelineState(function: try loadFunction("cozy_pixel_cells", from: cozyLib))
            next.cozyStabilizePSO      = try device.makeComputePipelineState(function: try loadFunction("cozy_pixel_stabilize", from: cozyLib))
            next.cozyPresentPSO        = try device.makeComputePipelineState(function: try loadFunction("cozy_pixel_present", from: cozyLib))

            let rpd = MTLRenderPipelineDescriptor()
            rpd.vertexFunction = try loadFunction("display_vertex", from: blitLib)
            rpd.fragmentFunction = try loadFunction("display_fragment", from: blitLib)
            rpd.colorAttachments[0].pixelFormat = .bgra8Unorm
            next.displayPSO = try device.makeRenderPipelineState(descriptor: rpd)

            // One-shot 128-thread (32x4) OKLab + Sel-Out precomputation into private GPU constant buffer
            let newPaletteBuf = device.makeBuffer(
                length: 4 * 32 * MemoryLayout<SIMD4<Float>>.stride,
                options: .storageModePrivate
            )!
            if let initPSO = next.cozyPaletteInitPSO,
               let cb = commandQueue.makeCommandBuffer(),
               let enc = cb.makeComputeCommandEncoder() {
                enc.setComputePipelineState(initPSO)
                enc.setBuffer(newPaletteBuf, offset: 0, index: 0)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
            }
            next.paletteLabBuffer = newPaletteBuf

            let compiled = next
            psoLock.withLock { $0 = compiled }
            configLock.withLock {
                $0.forceNextFrame = true
                $0.resetTemporal = true
            }

            print("[MetalRenderer] Hot-loaded CozyPixel shaders + 4x32 OKLab/Sel-Out palettes cleanly.")
        } catch {
            print("[MetalRenderer] Shader reload failed (keeping previous working pipelines):\n\(error)")
        }
    }

    private func resolveShaderDirectory() -> URL {
        if let envDir = ProcessInfo.processInfo.environment["VIBECAM_SHADER_DIR"] {
            return URL(fileURLWithPath: envDir, isDirectory: true)
        }
        if let resURL = Bundle.main.resourceURL?.appendingPathComponent("Shaders", isDirectory: true),
           FileManager.default.fileExists(atPath: resURL.path) {
            return resURL
        }
        return URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent("Sources/VibeCam/Shaders", isDirectory: true)
    }

    private func wrapTexture(from buffer: CVPixelBuffer, format: MTLPixelFormat) -> (CVMetalTexture, MTLTexture)? {
        let w = CVPixelBufferGetWidth(buffer)
        let h = CVPixelBufferGetHeight(buffer)
        var cvTex: CVMetalTexture?
        textureCacheLock.lock()
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            textureCache,
            buffer,
            nil,
            format,
            w,
            h,
            0,
            &cvTex
        )
        textureCacheLock.unlock()
        guard status == kCVReturnSuccess,
              let cvTex,
              let mtlTex = CVMetalTextureGetTexture(cvTex) else {
            return nil
        }
        return (cvTex, mtlTex)
    }

    func processCameraFrame(_ pixelBuffer: CVPixelBuffer) {
        guard !shutdownLock.withLock({ $0 }) else { return }
        let acquired = computeBusyLock.withLock { busy -> Bool in
            if busy { return false }
            busy = true
            return true
        }
        guard acquired else { return }

        let wrappedFrame = SendablePixelBuffer(buffer: pixelBuffer)
        computeQueue.async { [weak self] in
            guard let self else { return }
            autoreleasepool {
                self.encodeAndPublish(pixelBuffer: wrappedFrame.buffer)
            }
        }
    }

    private func encodeAndPublish(pixelBuffer: CVPixelBuffer) {
        guard !shutdownLock.withLock({ $0 }) else {
            computeBusyLock.withLock { $0 = false }
            return
        }

        let now = CACurrentMediaTime()
        let hasSyphonClients = frameSink?.hasClients ?? false

        let snapshot = configLock.withLock { cfg -> RenderConfig in
            let copy = cfg
            cfg.forceNextFrame = false
            cfg.resetTemporal = false
            return copy
        }

        let hasActiveConsumer = snapshot.isPreviewVisible || hasSyphonClients
        guard hasActiveConsumer else {
            needsIdleWakeReset = true
            hasValidMaskHistory = false
            hasValidCozyHistory = false
            hasValidSceneStats = false
            lastRenderTime = 0
            smoothFps = 0
            telemetryLock.withLock { $0.isIdlePaused = true; $0.fps = 0 }
            computeBusyLock.withLock { $0 = false }
            return
        }

        let minInterval: CFTimeInterval = snapshot.onTwosEnabled ? (1.0 / 12.0) : (1.0 / 30.0)
        guard snapshot.forceNextFrame || (now - lastRenderTime >= minInterval) else {
            computeBusyLock.withLock { $0 = false }
            return
        }

        let resetTracker = snapshot.resetTemporal || needsIdleWakeReset
        needsIdleWakeReset = false
        if resetTracker {
            hasValidMaskHistory = false
            hasValidCozyHistory = false
            hasValidSceneStats = false
        }

        // Parallel frame-locked stage (0.0 ms spatial drift):
        // Landmarks -> FaceTracker -> BiSeNet runs in parallel with DA3 and PersonSeg.
        let needSeg = snapshot.params.roomSplit != 0
        let runParse = faceParsingEngine.isReady
        let runDA3 = snapshot.depthEnabled && depthEngine.isReady

        let parseResultBox = OSAllocatedUnfairLock<(FaceParseResult, Float, FaceGeomUniforms)>(
            initialState: (FaceParseResult(valid: false, cropRect: .zero, parseUniforms: ParseUniforms(), inferenceMs: 0), 0.0, FaceGeomUniforms())
        )
        let depthResultBox = OSAllocatedUnfairLock<DepthInferenceResult>(
            initialState: DepthInferenceResult(valid: false, dispMin: 0.1, dispMax: 2.0, inferenceMs: 0)
        )
        let handUniformsBox = OSAllocatedUnfairLock<HandMaskUniforms>(initialState: HandMaskUniforms())

        let group = DispatchGroup()
        let sendablePB = SendablePixelBuffer(buffer: pixelBuffer)

        // Run ANE hand pose (~3.8-7.7 ms) in parallel with FaceParsing, DA3, and PersonSeg (0.0 ms spatial drift!)
        group.enter()
        handQueue.async { [weak self] in
            defer { group.leave() }
            guard let self else { return }
            let hands = self.vision.detectHandsSync(pixelBuffer: sendablePB.buffer)
            handUniformsBox.withLock { $0 = hands }
        }

        // Always run fast ANE face landmarks (~1.5 ms) so eye catchlights & analytic 3D normal work immediately!
        group.enter()
        parseQueue.async { [weak self] in
            defer { group.leave() }
            guard let self else { return }
            if resetTracker {
                self.faceTracker.reset()
            }
            let rawDet = self.vision.detectFaceLandmarksSync(pixelBuffer: sendablePB.buffer)
            let tracked = self.faceTracker.update(detected: rawDet, now: now)
            if runParse, let stableRect = tracked.rect {
                let res = self.faceParsingEngine.inferSync(pixelBuffer: sendablePB.buffer, faceBBoxVision: stableRect)
                var updatedGeom = tracked.geom
                updatedGeom.cropRect = res.cropRect
                let finalGeom = updatedGeom
                parseResultBox.withLock { $0 = (res, tracked.fadeWeight, finalGeom) }
            } else {
                let fallbackGeom = tracked.geom
                parseResultBox.withLock {
                    $0 = (FaceParseResult(valid: false, cropRect: .zero, parseUniforms: ParseUniforms(), inferenceMs: 0), tracked.fadeWeight, fallbackGeom)
                }
            }
        }

        if runDA3 {
            group.enter()
            depthQueue.async { [weak self] in
                defer { group.leave() }
                guard let self else { return }
                let res = self.depthEngine.inferSync(pixelBuffer: sendablePB.buffer)
                depthResultBox.withLock { $0 = res }
            }
        }

        let personMaskBuf = needSeg ? vision.segmentPersonSync(pixelBuffer: pixelBuffer) : nil
        group.wait()

        let (parseResult, faceFade, faceGeomInit) = parseResultBox.withLock { $0 }
        let depthResult = depthResultBox.withLock { $0 }
        var handUniformsCopy = handUniformsBox.withLock { $0 }

        if depthResult.valid && !depthLoggedBench {
            depthLoggedBench = true
            print(String(format: "[DepthEngine] First live DA3-Small 504x280 inference: %.1f ms (disp bounds: %.2f..%.2f)", depthResult.inferenceMs, depthResult.dispMin, depthResult.dispMax))
        }

        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let (camCV, camTex) = wrapTexture(from: pixelBuffer, format: .bgra8Unorm) else {
            computeBusyLock.withLock { $0 = false }
            return
        }

        let psos = psoLock.withLock { $0 }
        var retainedCVTextures: [SendableMetalTexture] = [SendableMetalTexture(texture: camCV)]

        var rawMaskTex: MTLTexture = fallbackMaskTex
        var hasRealMask = false
        if needSeg,
           let maskBuf = personMaskBuf,
           let (maskCV, wrappedMask) = wrapTexture(from: maskBuf, format: .r8Unorm) {
            retainedCVTextures.append(SendableMetalTexture(texture: maskCV))
            rawMaskTex = wrappedMask
            hasRealMask = true
        }

        let retainedBox = OSAllocatedUnfairLock<[SendableMetalTexture]>(initialState: retainedCVTextures)

        let camW = Float(max(1, CVPixelBufferGetWidth(pixelBuffer)))
        let camH = Float(max(1, CVPixelBufferGetHeight(pixelBuffer)))

        // Invalidate CozyPixel temporal history cleanly if palette or pixelSize changed
        if snapshot.params.paletteIndex != lastCozyPalette
            || abs(snapshot.params.pixelSize - lastCozyPixelSize) > 0.01 {
            hasValidCozyHistory = false
        }

        var uniformCopy = snapshot.params
        uniformCopy.time = Float(now - startTime)
        uniformCopy.srcWidth = UInt32(width)
        uniformCopy.srcHeight = UInt32(height)
        uniformCopy.hasDepth = depthResult.valid ? 1 : 0
        uniformCopy.hasFaceParse = parseResult.valid ? 1 : 0
        uniformCopy.dispMin = depthResult.dispMin
        uniformCopy.dispMax = depthResult.dispMax
        uniformCopy.camAspect = camW / camH
        uniformCopy.faceParseFade = faceFade
        uniformCopy.hasTemporalPrev = hasValidCozyHistory ? 1 : 0
        uniformCopy.resetStats = (resetTracker || !hasValidSceneStats) ? 1 : 0

        var faceGeomCopy = faceGeomInit
        var parseUniformCopy = parseResult.parseUniforms

        let writeIndex = nextOutputWriteIndex
        let targetOutputTex = outputTextures[writeIndex]
        nextOutputWriteIndex = (writeIndex + 1) % outputTextures.count

        let grid = MTLSize(width: width, height: height, depth: 1)

        var activeMaskTex: MTLTexture = rawMaskTex

        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            // Pass 0A: Dual 8-Ch FaceParsing Decode (bilinear 64->512 logit upsample + softmax) + Differential Feathering
            if parseResult.valid,
               let parsePSO = psos.faceParsePrepPSO,
               let featherPSO = psos.faceParseFeatherPSO {
                let parseGrid = MTLSize(width: faceParseRawTexA.width, height: faceParseRawTexA.height, depth: 1)
                encoder.setComputePipelineState(parsePSO)
                encoder.setBuffer(faceParsingEngine.logitsBuffer, offset: 0, index: 0)
                encoder.setBytes(&parseUniformCopy, length: MemoryLayout<ParseUniforms>.stride, index: 1)
                encoder.setTexture(faceParseRawTexA, index: 0)
                encoder.setTexture(faceParseRawTexB, index: 1)
                encoder.dispatchThreads(parseGrid, threadsPerThreadgroup: threadgroupSize(for: parsePSO))

                encoder.setComputePipelineState(featherPSO)
                encoder.setTexture(faceParseRawTexA, index: 0)
                encoder.setTexture(faceParseRawTexB, index: 1)
                encoder.setTexture(faceParseSmoothTexA, index: 2)
                encoder.setTexture(faceParseSmoothTexB, index: 3)
                encoder.dispatchThreads(parseGrid, threadsPerThreadgroup: threadgroupSize(for: featherPSO))
            }

            // Pass 0A-3: Single-TG 256-thread GPU Scene Photometry & Hair/Skin Albedo Reduction (~0.02 ms)
            if let statsPSO = psos.sceneStatsPSO {
                encoder.setComputePipelineState(statsPSO)
                encoder.setTexture(camTex, index: 0)
                encoder.setTexture(faceParseSmoothTexA, index: 1)
                encoder.setBytes(&uniformCopy, length: MemoryLayout<ShaderParams>.stride, index: 0)
                encoder.setBytes(&faceGeomCopy, length: MemoryLayout<FaceGeomUniforms>.stride, index: 1)
                encoder.setBuffer(sceneStatsBuffer, offset: 0, index: 2)
                encoder.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1)
                )
                hasValidSceneStats = true
            }

            // Pass 0B: Motion-Adaptive Temporal EMA for Person Mask (~0.03 ms)
            if let tempPSO = psos.temporalSmoothPSO {
                if hasRealMask {
                    let prevTex = maskSmoothPair[maskPingIdx]
                    let nextIdx = 1 - maskPingIdx
                    let nextTex = maskSmoothPair[nextIdx]
                    var tu = TemporalUniforms(
                        width: UInt32(nextTex.width),
                        height: UInt32(nextTex.height),
                        resetHistory: hasValidMaskHistory ? 0 : 1,
                        stillAlpha: snapshot.onTwosEnabled ? 0.52 : 0.30
                    )
                    encoder.setComputePipelineState(tempPSO)
                    encoder.setTexture(rawMaskTex, index: 0)
                    encoder.setTexture(prevTex, index: 1)
                    encoder.setTexture(nextTex, index: 2)
                    encoder.setBytes(&tu, length: MemoryLayout<TemporalUniforms>.stride, index: 0)
                    encoder.dispatchThreads(
                        MTLSize(width: nextTex.width, height: nextTex.height, depth: 1),
                        threadsPerThreadgroup: threadgroupSize(for: tempPSO)
                    )
                    maskPingIdx = nextIdx
                    hasValidMaskHistory = true
                    activeMaskTex = nextTex
                } else {
                    hasValidMaskHistory = false
                }
            }

            // Pass 0C: 2-Pass Separable 9x9 Bilateral + Studio Protagonist Portrait Prep (~0.44 ms)
            if let bilatHPSO = psos.portraitBilateralHPSO,
               let portraitPSO = psos.portraitPrepPSO {
                encoder.setComputePipelineState(bilatHPSO)
                encoder.setTexture(camTex, index: 0)
                encoder.setTexture(portraitHorizTex, index: 1)
                encoder.setBytes(&uniformCopy, length: MemoryLayout<ShaderParams>.stride, index: 0)
                encoder.setBuffer(sceneStatsBuffer, offset: 0, index: 1)
                encoder.dispatchThreads(grid, threadsPerThreadgroup: threadgroupSize(for: bilatHPSO))

                encoder.setComputePipelineState(portraitPSO)
                encoder.setTexture(camTex, index: 0)
                encoder.setTexture(portraitHorizTex, index: 1)
                encoder.setTexture(faceParseSmoothTexA, index: 2)
                encoder.setTexture(faceParseSmoothTexB, index: 3)
                encoder.setTexture(prepCamTex, index: 4)
                encoder.setTexture(activeMaskTex, index: 5)
                encoder.setBytes(&uniformCopy, length: MemoryLayout<ShaderParams>.stride, index: 0)
                encoder.setBytes(&faceGeomCopy, length: MemoryLayout<FaceGeomUniforms>.stride, index: 1)
                encoder.setBuffer(sceneStatsBuffer, offset: 0, index: 2)
                encoder.setBytes(&handUniformsCopy, length: MemoryLayout<HandMaskUniforms>.stride, index: 3)
                encoder.dispatchThreads(grid, threadsPerThreadgroup: threadgroupSize(for: portraitPSO))
            }

            // Pass 0D: Conditional 640x360 Confidence-Weighted Depth -> Normals (SKIPPED completely when depth OFF!)
            if depthResult.valid, let depthPSO = psos.depthPrepPSO {
                let dGrid = MTLSize(width: depthNormalTex.width, height: depthNormalTex.height, depth: 1)
                encoder.setComputePipelineState(depthPSO)
                encoder.setTexture(depthEngine.depthRawTex, index: 0)
                encoder.setTexture(depthEngine.depthConfTex, index: 1)
                encoder.setTexture(depthNormalTex, index: 2)
                encoder.setBytes(&uniformCopy, length: MemoryLayout<ShaderParams>.stride, index: 0)
                encoder.dispatchThreads(dGrid, threadsPerThreadgroup: threadgroupSize(for: depthPSO))
            }

            // CozyPixel Passes
            if let prepPSO = psos.pixelOEPrepPSO,
               let cellsPSO = psos.cozyCellsPSO,
               let stabPSO = psos.cozyStabilizePSO,
               let presentPSO = psos.cozyPresentPSO,
               let palBuf = psos.paletteLabBuffer {
                encoder.setComputePipelineState(prepPSO)
                encoder.setTexture(prepCamTex, index: 0)
                encoder.setTexture(faceParseSmoothTexA, index: 1)
                encoder.setTexture(faceParseSmoothTexB, index: 2)
                encoder.setTexture(workTexA, index: 3)
                encoder.setBytes(&uniformCopy, length: MemoryLayout<ShaderParams>.stride, index: 0)
                encoder.setBytes(&faceGeomCopy, length: MemoryLayout<FaceGeomUniforms>.stride, index: 1)
                encoder.dispatchThreads(grid, threadsPerThreadgroup: threadgroupSize(for: prepPSO))

                let cell = max(2.0, round(uniformCopy.pixelSize))
                let gridW = min(cozyCellRawTex.width, Int(ceil(Float(width) / cell)))
                let gridH = min(cozyCellRawTex.height, Int(ceil(Float(height) / cell)))
                let coarseGrid = MTLSize(width: gridW, height: gridH, depth: 1)

                encoder.setComputePipelineState(cellsPSO)
                encoder.setTexture(workTexA, index: 0)
                encoder.setTexture(activeMaskTex, index: 1)
                encoder.setTexture(faceParseSmoothTexA, index: 2)
                encoder.setTexture(faceParseSmoothTexB, index: 3)
                encoder.setTexture(depthNormalTex, index: 4)
                encoder.setTexture(cozyCellRawTex, index: 5)
                encoder.setBytes(&uniformCopy, length: MemoryLayout<ShaderParams>.stride, index: 0)
                encoder.setBytes(&faceGeomCopy, length: MemoryLayout<FaceGeomUniforms>.stride, index: 1)
                encoder.setBuffer(palBuf, offset: 0, index: 2)
                encoder.setBuffer(sceneStatsBuffer, offset: 0, index: 3)
                encoder.setBytes(&handUniformsCopy, length: MemoryLayout<HandMaskUniforms>.stride, index: 4)
                encoder.dispatchThreads(coarseGrid, threadsPerThreadgroup: threadgroupSize(for: cellsPSO))

                let prevCozy = cozyCellPair[cozyPingIdx]
                let nextCozyIdx = 1 - cozyPingIdx
                let nextCozy = cozyCellPair[nextCozyIdx]

                encoder.setComputePipelineState(stabPSO)
                encoder.setTexture(cozyCellRawTex, index: 0)
                encoder.setTexture(prevCozy, index: 1)
                encoder.setTexture(activeMaskTex, index: 2)
                encoder.setTexture(faceParseSmoothTexA, index: 3)
                encoder.setTexture(faceParseSmoothTexB, index: 4)
                encoder.setTexture(nextCozy, index: 5)
                encoder.setBytes(&uniformCopy, length: MemoryLayout<ShaderParams>.stride, index: 0)
                encoder.setBytes(&faceGeomCopy, length: MemoryLayout<FaceGeomUniforms>.stride, index: 1)
                encoder.setBuffer(palBuf, offset: 0, index: 2)
                encoder.dispatchThreads(coarseGrid, threadsPerThreadgroup: threadgroupSize(for: stabPSO))

                cozyPingIdx = nextCozyIdx
                hasValidCozyHistory = true
                lastCozyPalette = uniformCopy.paletteIndex
                lastCozyPixelSize = uniformCopy.pixelSize

                encoder.setComputePipelineState(presentPSO)
                encoder.setTexture(nextCozy, index: 0)
                encoder.setTexture(targetOutputTex, index: 1)
                encoder.setBytes(&uniformCopy, length: MemoryLayout<ShaderParams>.stride, index: 0)
                encoder.dispatchThreads(grid, threadsPerThreadgroup: threadgroupSize(for: presentPSO))
            }
            encoder.endEncoding()
        }

        frameSink?.publish(
            texture: targetOutputTex,
            commandBuffer: commandBuffer,
            timestamp: CMClockGetTime(CMClockGetHostTimeClock())
        )

        let dt = (lastRenderTime > 0) ? max(1e-3, now - lastRenderTime) : (1.0 / 12.0)
        lastRenderTime = now
        let instFps = 1.0 / dt
        smoothFps = (smoothFps == 0) ? instFps : (smoothFps * 0.85 + instFps * 0.15)
        let currentFps = smoothFps
        let previewActive = snapshot.isPreviewVisible

        let inFlight = self.inFlightGroup
        inFlight.enter()
        commandBuffer.addCompletedHandler { [weak self] cb in
            defer { inFlight.leave() }
            retainedBox.withLock { $0.removeAll(keepingCapacity: false) }
            guard let self else { return }

            let gpuMs = (cb.gpuEndTime > cb.gpuStartTime) ? (cb.gpuEndTime - cb.gpuStartTime) * 1000.0 : 0.0
            self.telemetryLock.withLock { t in
                t.fps = currentFps
                t.faceParseMs = parseResult.inferenceMs
                t.depthMs = depthResult.inferenceMs
                t.gpuMs = gpuMs
                t.isIdlePaused = false
            }

            if let err = cb.error {
                print("[MetalRenderer] GPU Compute Error: \(err)")
            } else {
                self.displayIndexLock.withLock { $0 = writeIndex }
            }

            self.textureCacheLock.lock()
            CVMetalTextureCacheFlush(self.textureCache, 0)
            self.textureCacheLock.unlock()
            self.computeBusyLock.withLock { $0 = false }

            if cb.error == nil && previewActive {
                self.onFrameReady?()
            }
        }
        commandBuffer.commit()
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        let displayPSO = psoLock.withLock { $0.displayPSO }
        guard let displayPSO,
              let commandBuffer = commandQueue.makeCommandBuffer(),
              let drawable = view.currentDrawable,
              let rpd = view.currentRenderPassDescriptor else {
            return
        }

        let readyIdx = displayIndexLock.withLock { $0 }

        if let renderEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: rpd) {
            if let readyIdx {
                let tex = outputTextures[readyIdx]
                let drawW = max(1.0, Float(view.drawableSize.width))
                let drawH = max(1.0, Float(view.drawableSize.height))
                let viewAspect = drawW / drawH
                let texAspect = Float(width) / Float(height)

                var scale = SIMD2<Float>(1.0, 1.0)
                if viewAspect > texAspect {
                    scale.x = viewAspect / texAspect
                } else {
                    scale.y = texAspect / viewAspect
                }

                renderEncoder.setRenderPipelineState(displayPSO)
                renderEncoder.setVertexBytes(&scale, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
                renderEncoder.setFragmentTexture(tex, index: 0)
                renderEncoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            }
            renderEncoder.endEncoding()
        }

        commandBuffer.present(drawable)
        commandBuffer.commit()
    }
}
