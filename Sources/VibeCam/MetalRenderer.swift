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
        var forceNextFrame = true
    }

    private struct Pipelines: @unchecked Sendable {
        var faceParsePrepPSO: MTLComputePipelineState?
        var portraitPrepPSO: MTLComputePipelineState?
        var depthPrepPSO: MTLComputePipelineState?
        var pixelOEPrepPSO: MTLComputePipelineState?
        var cozyPixelPSO: MTLComputePipelineState?
        var spiderTensorPSO: MTLComputePipelineState?
        var spiderKuwaharaPSO: MTLComputePipelineState?
        var spiderCompositePSO: MTLComputePipelineState?
        var inkMangaCompositePSO: MTLComputePipelineState?
        var displayPSO: MTLRenderPipelineState?
    }

    let device: MTLDevice
    let faceParsingEngine: FaceParsingEngine
    let lineArtEngine: LineArtEngine
    let depthEngine: DepthEngine
    private let commandQueue: MTLCommandQueue
    private let computeQueue = DispatchQueue(label: "com.vibecam.metal.compute", qos: .userInteractive)
    private let parseQueue = DispatchQueue(label: "com.vibecam.coreml.faceparsing", qos: .userInteractive)
    private let lineArtQueue = DispatchQueue(label: "com.vibecam.coreml.lineart", qos: .userInteractive)
    private let depthQueue = DispatchQueue(label: "com.vibecam.coreml.da3", qos: .userInteractive)
    private var textureCache: CVMetalTextureCache!

    private let vision: VisionEngine

    private let width = 1280
    private let height = 720
    private var faceParseTex: MTLTexture!
    private var prepCamTex: MTLTexture!
    private var workTexA: MTLTexture!
    private var workTexB: MTLTexture!
    private var depthNormalTex: MTLTexture!
    private var outputTextures: [MTLTexture] = []
    private var fallbackMaskTex: MTLTexture!

    private let configLock = OSAllocatedUnfairLock<RenderConfig>(initialState: RenderConfig())
    private let computeBusyLock = OSAllocatedUnfairLock<Bool>(initialState: false)
    private let displayIndexLock = OSAllocatedUnfairLock<Int>(initialState: 0)
    private let psoLock = OSAllocatedUnfairLock<Pipelines>(initialState: Pipelines())

    private var nextOutputWriteIndex = 0
    private var depthLoggedBench = false
    private let startTime = CACurrentMediaTime()
    private var lastRenderTime: CFTimeInterval = 0

    var frameSink: FrameSink?

    init?(vision: VisionEngine) {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            return nil
        }
        self.device = device
        self.commandQueue = queue
        self.vision = vision
        self.faceParsingEngine = FaceParsingEngine(device: device)
        self.lineArtEngine = LineArtEngine(device: device)
        self.depthEngine = DepthEngine(device: device)
        super.init()

        var cache: CVMetalTextureCache?
        CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache)
        self.textureCache = cache

        allocateTextures()
        reloadShaders()
    }

    func updateConfig(_ mutate: (inout ShaderParams, inout Bool, inout Bool) -> Void) {
        configLock.withLock { cfg in
            mutate(&cfg.params, &cfg.onTwosEnabled, &cfg.depthEnabled)
            cfg.forceNextFrame = true
        }
    }

    private func allocateTextures() {
        let parseDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: FaceParsingEngine.inputSize,
            height: FaceParsingEngine.inputSize,
            mipmapped: false
        )
        parseDesc.usage = [.shaderRead, .shaderWrite]
        parseDesc.storageMode = .private
        faceParseTex = device.makeTexture(descriptor: parseDesc)

        let scratchDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: width,
            height: height,
            mipmapped: false
        )
        scratchDesc.usage = [.shaderRead, .shaderWrite]
        scratchDesc.storageMode = .private
        prepCamTex = device.makeTexture(descriptor: scratchDesc)
        workTexA = device.makeTexture(descriptor: scratchDesc)
        workTexB = device.makeTexture(descriptor: scratchDesc)
        depthNormalTex = device.makeTexture(descriptor: scratchDesc)

        let outDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm,
            width: width,
            height: height,
            mipmapped: false
        )
        outDesc.usage = [.shaderRead, .shaderWrite]
        outDesc.storageMode = .private
        outputTextures = [
            device.makeTexture(descriptor: outDesc)!,
            device.makeTexture(descriptor: outDesc)!
        ]

        let maskDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r8Unorm,
            width: 1,
            height: 1,
            mipmapped: false
        )
        maskDesc.usage = [.shaderRead]
        maskDesc.storageMode = .shared
        fallbackMaskTex = device.makeTexture(descriptor: maskDesc)
        var white: UInt8 = 255
        fallbackMaskTex.replace(
            region: MTLRegionMake2D(0, 0, 1, 1),
            mipmapLevel: 0,
            withBytes: &white,
            bytesPerRow: 1
        )
    }

    private func threadgroupSize(for pso: MTLComputePipelineState) -> MTLSize {
        let w = pso.threadExecutionWidth
        let h = max(1, min(16, pso.maxTotalThreadsPerThreadgroup / max(1, w)))
        return MTLSize(width: w, height: h, depth: 1)
    }

    func reloadShaders() {
        let shaderDir = resolveShaderDirectory()
        do {
            let parseSrc    = try String(contentsOf: shaderDir.appendingPathComponent("FaceParsePrep.metal"), encoding: .utf8)
            let portraitSrc = try String(contentsOf: shaderDir.appendingPathComponent("PortraitPrep.metal"), encoding: .utf8)
            let depthSrc    = try String(contentsOf: shaderDir.appendingPathComponent("DepthPrep.metal"), encoding: .utf8)
            let cozySrc     = try String(contentsOf: shaderDir.appendingPathComponent("CozyPixel.metal"), encoding: .utf8)
            let spiderSrc   = try String(contentsOf: shaderDir.appendingPathComponent("SpiderPrint.metal"), encoding: .utf8)
            let inkSrc      = try String(contentsOf: shaderDir.appendingPathComponent("InkManga.metal"), encoding: .utf8)
            let blitSrc     = try String(contentsOf: shaderDir.appendingPathComponent("DisplayBlit.metal"), encoding: .utf8)

            let parseLib    = try device.makeLibrary(source: parseSrc, options: nil)
            let portraitLib = try device.makeLibrary(source: portraitSrc, options: nil)
            let depthLib    = try device.makeLibrary(source: depthSrc, options: nil)
            let cozyLib     = try device.makeLibrary(source: cozySrc, options: nil)
            let spiderLib   = try device.makeLibrary(source: spiderSrc, options: nil)
            let inkLib      = try device.makeLibrary(source: inkSrc, options: nil)
            let blitLib     = try device.makeLibrary(source: blitSrc, options: nil)

            var next = Pipelines()
            next.faceParsePrepPSO     = try device.makeComputePipelineState(function: parseLib.makeFunction(name: "face_parse_logits")!)
            next.portraitPrepPSO      = try device.makeComputePipelineState(function: portraitLib.makeFunction(name: "portrait_frequency_prep")!)
            next.depthPrepPSO         = try device.makeComputePipelineState(function: depthLib.makeFunction(name: "depth_to_normals")!)
            next.pixelOEPrepPSO       = try device.makeComputePipelineState(function: cozyLib.makeFunction(name: "pixeloe_preprocess")!)
            next.cozyPixelPSO         = try device.makeComputePipelineState(function: cozyLib.makeFunction(name: "cozy_pixel_render")!)
            next.spiderTensorPSO      = try device.makeComputePipelineState(function: spiderLib.makeFunction(name: "spider_structure_tensor")!)
            next.spiderKuwaharaPSO    = try device.makeComputePipelineState(function: spiderLib.makeFunction(name: "spider_kuwahara")!)
            next.spiderCompositePSO   = try device.makeComputePipelineState(function: spiderLib.makeFunction(name: "spider_composite")!)
            next.inkMangaCompositePSO = try device.makeComputePipelineState(function: inkLib.makeFunction(name: "ink_manga_composite")!)

            let rpd = MTLRenderPipelineDescriptor()
            rpd.vertexFunction = blitLib.makeFunction(name: "display_vertex")
            rpd.fragmentFunction = blitLib.makeFunction(name: "display_fragment")
            rpd.colorAttachments[0].pixelFormat = .bgra8Unorm
            next.displayPSO = try device.makeRenderPipelineState(descriptor: rpd)

            let compiled = next
            psoLock.withLock { $0 = compiled }
            configLock.withLock { $0.forceNextFrame = true }

            print("[MetalRenderer] Compiled FaceParsePrep + PortraitPrep + DepthPrep + CozyPixel + SpiderPrint + InkManga + DisplayBlit cleanly.")
            print("[MetalRenderer] Max threads/TG -> FaceParse: \(compiled.faceParsePrepPSO?.maxTotalThreadsPerThreadgroup ?? 0), PortraitPrep: \(compiled.portraitPrepPSO?.maxTotalThreadsPerThreadgroup ?? 0), CozyPixel: \(compiled.cozyPixelPSO?.maxTotalThreadsPerThreadgroup ?? 0), SpiderKuwahara: \(compiled.spiderKuwaharaPSO?.maxTotalThreadsPerThreadgroup ?? 0), InkManga: \(compiled.inkMangaCompositePSO?.maxTotalThreadsPerThreadgroup ?? 0)")
        } catch {
            print("[MetalRenderer] Shader compilation error:\n\(error)")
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
        guard status == kCVReturnSuccess,
              let cvTex,
              let mtlTex = CVMetalTextureGetTexture(cvTex) else {
            return nil
        }
        return (cvTex, mtlTex)
    }

    func processCameraFrame(_ pixelBuffer: CVPixelBuffer) {
        let acquired = computeBusyLock.withLock { busy -> Bool in
            if busy { return false }
            busy = true
            return true
        }
        guard acquired else { return }

        let wrappedFrame = SendablePixelBuffer(buffer: pixelBuffer)
        computeQueue.async { [weak self] in
            guard let self else { return }
            self.encodeAndPublish(pixelBuffer: wrappedFrame.buffer)
        }
    }

    private func encodeAndPublish(pixelBuffer: CVPixelBuffer) {
        let now = CACurrentMediaTime()
        let snapshot = configLock.withLock { cfg -> RenderConfig in
            let copy = cfg
            cfg.forceNextFrame = false
            return copy
        }

        let minInterval: CFTimeInterval = snapshot.onTwosEnabled ? (1.0 / 12.0) : (1.0 / 30.0)
        guard snapshot.forceNextFrame || (now - lastRenderTime >= minInterval) else {
            computeBusyLock.withLock { $0 = false }
            return
        }

        // Step 1: Fast (~0.8 ms) Face Bounding Box for square 1:1 BiSeNet crop
        let faceBox = vision.detectFaceRectSync(pixelBuffer: pixelBuffer)

        // Step 2: Frame-Locked Parallel Stage (0.0 ms drift!):
        //   • 19-Class BiSeNet FaceParsing (parseQueue)
        //   • Neural Line Art Informative Drawings (lineArtQueue, Spider-Print & InkManga only)
        //   • Optional DA3-Small Depth (depthQueue, default OFF)
        //   • Person Segmentation (current computeQueue)
        let needSeg = snapshot.params.roomSplit != 0
        let runParse = faceParsingEngine.isReady && faceBox != nil
        let runLineArt = (snapshot.params.mode != VibeMode.cozyPixel.rawValue) && lineArtEngine.isReady
        let runDA3 = snapshot.depthEnabled && depthEngine.isReady

        var parseResult = FaceParseResult(valid: false, cropRect: .zero, parseUniforms: ParseUniforms(), inferenceMs: 0)
        var lineArtResult = LineArtInferenceResult(valid: false, inferenceMs: 0)
        var depthResult = DepthInferenceResult(valid: false, dispMin: 0.1, dispMax: 2.0, inferenceMs: 0)

        let group = DispatchGroup()
        let sendablePB = SendablePixelBuffer(buffer: pixelBuffer)

        if runParse {
            group.enter()
            parseQueue.async { [weak self] in
                if let self {
                    parseResult = self.faceParsingEngine.inferSync(pixelBuffer: sendablePB.buffer, faceBBoxVision: faceBox)
                }
                group.leave()
            }
        }

        if runLineArt {
            group.enter()
            lineArtQueue.async { [weak self] in
                if let self {
                    lineArtResult = self.lineArtEngine.inferSync(pixelBuffer: sendablePB.buffer)
                }
                group.leave()
            }
        }

        if runDA3 {
            group.enter()
            depthQueue.async { [weak self] in
                if let self {
                    depthResult = self.depthEngine.inferSync(pixelBuffer: sendablePB.buffer)
                }
                group.leave()
            }
        }

        let personMaskBuf = needSeg ? vision.segmentPersonSync(pixelBuffer: pixelBuffer) : nil
        group.wait()

        if depthResult.valid && !depthLoggedBench {
            depthLoggedBench = true
            print(String(format: "[DepthEngine] First live DA3-Small 504x504 inference: %.1f ms (disp bounds: %.2f..%.2f)", depthResult.inferenceMs, depthResult.dispMin, depthResult.dispMax))
        }

        guard let commandBuffer = commandQueue.makeCommandBuffer(),
              let (camCV, camTex) = wrapTexture(from: pixelBuffer, format: .bgra8Unorm) else {
            computeBusyLock.withLock { $0 = false }
            return
        }

        let psos = psoLock.withLock { $0 }
        var retainedCVTextures: [CVMetalTexture] = [camCV]

        var activeMaskTex: MTLTexture = fallbackMaskTex
        if needSeg,
           let maskBuf = personMaskBuf,
           let (maskCV, wrappedMask) = wrapTexture(from: maskBuf, format: .r8Unorm) {
            retainedCVTextures.append(maskCV)
            activeMaskTex = wrappedMask
        }

        var uniformCopy = snapshot.params
        uniformCopy.time = Float(now - startTime)
        uniformCopy.srcWidth = UInt32(width)
        uniformCopy.srcHeight = UInt32(height)
        uniformCopy.hasDepth = depthResult.valid ? 1 : 0
        uniformCopy.hasFaceParse = parseResult.valid ? 1 : 0
        uniformCopy.dispMin = depthResult.dispMin
        uniformCopy.dispMax = depthResult.dispMax
        uniformCopy.hasLineArt = lineArtResult.valid ? 1 : 0

        var cropRectCopy = parseResult.cropRect
        var parseUniformCopy = parseResult.parseUniforms

        let writeIndex = nextOutputWriteIndex
        let targetOutputTex = outputTextures[writeIndex]
        nextOutputWriteIndex = 1 - writeIndex

        let grid = MTLSize(width: width, height: height, depth: 1)

        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            // Pass 0A: GPU Softmax over 19 BiSeNet face-parsing classes -> 512x512 rgba16Float (0.10 ms!)
            if parseResult.valid, let parsePSO = psos.faceParsePrepPSO {
                let parseGrid = MTLSize(
                    width: Int(parseUniformCopy.width),
                    height: Int(parseUniformCopy.height),
                    depth: 1
                )
                encoder.setComputePipelineState(parsePSO)
                encoder.setBuffer(faceParsingEngine.logitsBuffer, offset: 0, index: 0)
                encoder.setBytes(&parseUniformCopy, length: MemoryLayout<ParseUniforms>.stride, index: 1)
                encoder.setTexture(faceParseTex, index: 0)
                encoder.dispatchThreads(parseGrid, threadsPerThreadgroup: threadgroupSize(for: parsePSO))
            }

            // Pass 0B: Real Frequency-Separation Portrait Pre-Pass -> zoomed+mirrored `prepCamTex`
            if let portraitPSO = psos.portraitPrepPSO {
                encoder.setComputePipelineState(portraitPSO)
                encoder.setTexture(camTex, index: 0)
                encoder.setTexture(faceParseTex, index: 1)
                encoder.setTexture(prepCamTex, index: 2)
                encoder.setBytes(&uniformCopy, length: MemoryLayout<ShaderParams>.stride, index: 0)
                encoder.setBytes(&cropRectCopy, length: MemoryLayout<SIMD4<Float>>.stride, index: 1)
                encoder.dispatchThreads(grid, threadsPerThreadgroup: threadgroupSize(for: portraitPSO))
            }

            // Pass 0C: Optional DA3-Small Linear Depth -> 3D Normals
            if let depthPSO = psos.depthPrepPSO {
                encoder.setComputePipelineState(depthPSO)
                encoder.setTexture(depthEngine.depthRawTex, index: 0)
                encoder.setTexture(depthNormalTex, index: 1)
                encoder.setBytes(&uniformCopy, length: MemoryLayout<ShaderParams>.stride, index: 0)
                encoder.dispatchThreads(grid, threadsPerThreadgroup: threadgroupSize(for: depthPSO))
            }

            if uniformCopy.mode == VibeMode.cozyPixel.rawValue,
               let prepPSO = psos.pixelOEPrepPSO,
               let renderPSO = psos.cozyPixelPSO {
                encoder.setComputePipelineState(prepPSO)
                encoder.setTexture(prepCamTex, index: 0)
                encoder.setTexture(faceParseTex, index: 1)
                encoder.setTexture(workTexA, index: 2)
                encoder.setBytes(&uniformCopy, length: MemoryLayout<ShaderParams>.stride, index: 0)
                encoder.setBytes(&cropRectCopy, length: MemoryLayout<SIMD4<Float>>.stride, index: 1)
                encoder.dispatchThreads(grid, threadsPerThreadgroup: threadgroupSize(for: prepPSO))

                encoder.setComputePipelineState(renderPSO)
                encoder.setTexture(workTexA, index: 0)
                encoder.setTexture(activeMaskTex, index: 1)
                encoder.setTexture(faceParseTex, index: 2)
                encoder.setTexture(depthNormalTex, index: 3)
                encoder.setTexture(targetOutputTex, index: 4)
                encoder.setBytes(&uniformCopy, length: MemoryLayout<ShaderParams>.stride, index: 0)
                encoder.setBytes(&cropRectCopy, length: MemoryLayout<SIMD4<Float>>.stride, index: 1)
                encoder.dispatchThreads(grid, threadsPerThreadgroup: threadgroupSize(for: renderPSO))
            } else if let tensorPSO = psos.spiderTensorPSO,
                      let kuwaharaPSO = psos.spiderKuwaharaPSO {
                encoder.setComputePipelineState(tensorPSO)
                encoder.setTexture(prepCamTex, index: 0)
                encoder.setTexture(workTexA, index: 1)
                encoder.setBytes(&uniformCopy, length: MemoryLayout<ShaderParams>.stride, index: 0)
                encoder.dispatchThreads(grid, threadsPerThreadgroup: threadgroupSize(for: tensorPSO))

                encoder.setComputePipelineState(kuwaharaPSO)
                encoder.setTexture(prepCamTex, index: 0)
                encoder.setTexture(workTexA, index: 1)
                encoder.setTexture(activeMaskTex, index: 2)
                encoder.setTexture(faceParseTex, index: 3)
                encoder.setTexture(workTexB, index: 4)
                encoder.setBytes(&uniformCopy, length: MemoryLayout<ShaderParams>.stride, index: 0)
                encoder.setBytes(&cropRectCopy, length: MemoryLayout<SIMD4<Float>>.stride, index: 1)
                encoder.dispatchThreads(grid, threadsPerThreadgroup: threadgroupSize(for: kuwaharaPSO))

                if uniformCopy.mode == VibeMode.spiderPrint.rawValue,
                   let compPSO = psos.spiderCompositePSO {
                    encoder.setComputePipelineState(compPSO)
                    encoder.setTexture(workTexB, index: 0)
                    encoder.setTexture(activeMaskTex, index: 1)
                    encoder.setTexture(faceParseTex, index: 2)
                    encoder.setTexture(depthNormalTex, index: 3)
                    encoder.setTexture(lineArtEngine.lineArtTex, index: 4)
                    encoder.setTexture(targetOutputTex, index: 5)
                    encoder.setBytes(&uniformCopy, length: MemoryLayout<ShaderParams>.stride, index: 0)
                    encoder.setBytes(&cropRectCopy, length: MemoryLayout<SIMD4<Float>>.stride, index: 1)
                    encoder.dispatchThreads(grid, threadsPerThreadgroup: threadgroupSize(for: compPSO))
                } else if let inkPSO = psos.inkMangaCompositePSO {
                    encoder.setComputePipelineState(inkPSO)
                    encoder.setTexture(workTexB, index: 0)
                    encoder.setTexture(activeMaskTex, index: 1)
                    encoder.setTexture(faceParseTex, index: 2)
                    encoder.setTexture(depthNormalTex, index: 3)
                    encoder.setTexture(lineArtEngine.lineArtTex, index: 4)
                    encoder.setTexture(targetOutputTex, index: 5)
                    encoder.setBytes(&uniformCopy, length: MemoryLayout<ShaderParams>.stride, index: 0)
                    encoder.setBytes(&cropRectCopy, length: MemoryLayout<SIMD4<Float>>.stride, index: 1)
                    encoder.dispatchThreads(grid, threadsPerThreadgroup: threadgroupSize(for: inkPSO))
                }
            }
            encoder.endEncoding()
        }

        frameSink?.publish(
            texture: targetOutputTex,
            commandBuffer: commandBuffer,
            timestamp: CMClockGetTime(CMClockGetHostTimeClock())
        )

        lastRenderTime = now

        commandBuffer.addCompletedHandler { [weak self] cb in
            _ = retainedCVTextures
            if let err = cb.error {
                print("[MetalRenderer] GPU Compute Error: \(err)")
            } else {
                self?.displayIndexLock.withLock { $0 = writeIndex }
            }
            if let cache = self?.textureCache {
                CVMetalTextureCacheFlush(cache, 0)
            }
            self?.computeBusyLock.withLock { $0 = false }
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
        let tex = outputTextures[readyIdx]

        if let renderEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: rpd) {
            let drawW = max(1.0, Float(view.drawableSize.width))
            let drawH = max(1.0, Float(view.drawableSize.height))
            let viewAspect = drawW / drawH
            let texAspect = Float(width) / Float(height)
            var scale = SIMD2<Float>(1.0, 1.0)
            if viewAspect > texAspect {
                scale.y = texAspect / viewAspect
            } else {
                scale.x = viewAspect / texAspect
            }

            renderEncoder.setRenderPipelineState(displayPSO)
            renderEncoder.setVertexBytes(&scale, length: MemoryLayout<SIMD2<Float>>.stride, index: 0)
            renderEncoder.setFragmentTexture(tex, index: 0)
            renderEncoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            renderEncoder.endEncoding()
        }

        commandBuffer.present(drawable)
        commandBuffer.commit()
    }
}
