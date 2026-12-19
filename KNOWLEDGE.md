# VibeCam — Technical Knowledge Base & Research Compendium

> **Scope:** Complete technical documentation of the **VibeCam** repository (both the current `main` branch focused on **CozyPixel** and the preserved `all-styles` branch containing **Spider-Print** and **InkManga**), together with the peer-reviewed research papers, color-science foundations, neural model internals, Apple Silicon / Metal / Core ML systems details, open-source lineage, observed implementation caveats, and related research directions.
>
> **Snapshot:** Initial audit taken at `main` @ `517443d` (`all-styles` @ `8c02108`). See [Section 11](#11-shipped-audit-resolutions--verified-apple-m5-benchmarks) for the subsequent upgrades, Core ML re-exports, audit fixes, and verified Apple M5 benchmarks applied on top of `517443d`.

---

## Table of Contents

1. [Project Overview & Design Philosophy](#1-project-overview--design-philosophy)
2. [Repository Map, Build System & Git Evolution](#2-repository-map-build-system--git-evolution)
3. [End-to-End Architecture & Concurrency Model](#3-end-to-end-architecture--concurrency-model)
4. [Neural Models & Apple Vision Stack](#4-neural-models--apple-vision-stack)
5. [GPU Binary ABI Contracts & Memory Budget](#5-gpu-binary-abi-contracts--memory-budget)
6. [Algorithms, Color Science & Mathematical Foundations](#6-algorithms-color-science--mathematical-foundations)
   - [6.1 OKLab Perceptual Color Space](#61-oklab-perceptual-color-space)
   - [6.2 Shades-of-Gray Automatic White Balance & Noise Estimation](#62-shades-of-gray-automatic-white-balance--noise-estimation)
   - [6.3 LIME Low-Light & Backlight Recovery](#63-lime-low-light--backlight-recovery)
   - [6.4 Separable Bilateral Filtering, Frequency Separation & Glare Control](#64-separable-bilateral-filtering-frequency-separation--glare-control)
   - [6.5 Motion Tracking, Blink Gating & Analytic 3D Head Normals](#65-motion-tracking-blink-gating--analytic-3d-head-normals)
   - [6.6 CozyPixel Pipeline (PixelOE, Bayer Dithering, OKLab Quantization, Sel-Out)](#66-cozypixel-pipeline-pixeloe-bayer-dithering-oklab-quantization-sel-out)
   - [6.7 Preserved `all-styles` Pipelines: Spider-Print & InkManga](#67-preserved-all-styles-pipelines-spider-print--inkmanga)
7. [Apple Silicon, Metal, Core ML & Zero-Copy Syphon Stack](#7-apple-silicon-metal-core-ml--zero-copy-syphon-stack)
8. [Observed Code Details, Discrepancies & Subtle Caveats](#8-observed-code-details-discrepancies--subtle-caveats)
9. [Related Research, Alternatives & Future Directions](#9-related-research-alternatives--future-directions)
10. [Licensing SBOM & Complete Bibliography](#10-licensing-sbom--complete-bibliography)

---

## 1. Project Overview & Design Philosophy

**VibeCam** (*"The camera you never have to get ready for."*) is a native **Swift + Metal + Core ML** macOS camera engine targeting Apple Silicon (M1–M5, macOS 14+). It transforms a live `1280×720` BGRA webcam feed—both the speaker *and* their actual room—into cohesive, flattering, pseudo-anonymous stylized art in real time, publishing zero-copy GPU textures straight into OBS Studio via **Syphon**.

### Core Product Goal & Design Approach

The goal of VibeCam is to make the speaker look polished, flattering, and slightly better than real life while preserving recognizable personal identity (IP). Any rendering or enhancement technique—global stylization, portrait beauty enhancement, face-aware shaders, or future hybrid/mesh methods—is fair game as long as the output stays unmistakably tied to the person.

Current `main` achieves this via:
- **Cohesive frame-locked stylization:** Processing face, hands, clothes, and room together handles occlusion (drinking coffee, covering mouth), head turns, and glasses gracefully.
- **Semantic separation & flattering photometry:** 19-class face parsing, adaptive AWB/LIME, frequency separation, eye/lip refinement, and room dimming keep the speaker crisp and well-lit.
- **Frame-locked `0.0 ms` mask drift:** Every neural estimator (`VNDetectFaceLandmarksRequest`, `BiSeNet`, `VNGeneratePersonSegmentationRequest`, optional `Depth Anything 3 Small`) executes synchronously in parallel on the *exact same* `CVPixelBuffer` that Metal shades—eliminating trailing outline halos during motion.
- **Cool fanless laptop budget:** Engineered for a fanless 16 GB MacBook Air running alongside OBS, VS Code, and browsers. Repo-reported measurements in `README.md` (16 GB MacBook Air M5, macOS 27): `~32 ms` for 19-class BiSeNet (`512×512`, `.cpuAndGPU`) running in parallel with Vision, and `< 3 ms` total GPU compute across all Metal kernels (`1024` max threads/threadgroup, zero register spilling).
- **OS-level privacy isolation:** Because only VibeCam opens the camera and feeds OBS via Syphon, users can revoke Camera permission from OBS Studio in macOS System Settings, making accidental raw-camera leaks impossible at the OS level.
- **Headless Menu Bar mode:** Closing the preview window (`Cmd+W` / red `X`) pauses preview rendering completely (`isPreviewVisible = false`) while Syphon keeps feeding OBS. If neither the preview window nor any Syphon client is active, rendering enters a 0% GPU/ANE idle-paused state (`isIdlePaused = true`).

### Branch Strategy

- **`main` (`517443d`):** Focused exclusively on **CozyPixel** — an indie-game pixel-art world engine with four curated 32-color OKLab palettes, PixelOE outline expansion, adaptive scene photometry, frequency separation, temporal palette hysteresis, and selective outlining ("Sel-Out").
- **`all-styles` (`8c02108`):** Preserves the earlier 3-style architecture adding **Spider-Print** (Sony Imageworks *Spider-Verse*-inspired comic print) and **InkManga** (Deleter screentone + Sumi ink manga), plus the neural **Informative Drawings** line-art model (`LineArtEngine.swift`, `scripts/export_lineart.py`, `scripts/fetch_lineart.sh`). Commit `517443d` removed 1,624 lines on `main` to streamline maintenance around CozyPixel.

---

## 2. Repository Map, Build System & Git Evolution

### Complete Source Inventory (`main` — 4,475 lines total)

| Path | Lines | Role |
| :--- | ---: | :--- |
| `Package.swift` | 42 | SwiftPM 5.10 manifest, macOS 14+, ObjC `CSyphonBridge` + executable `VibeCam` (`exclude: ["Shaders"]`) |
| `Info.plist` | 28 | Bundle metadata (`com.vibecam.studio`, v1.0.0, `LSMinimumSystemVersion` 14.0, `NSCameraUsageDescription`) |
| `README.md` | 118 | Architecture overview, setup, shortcuts, and license SBOM |
| `Sources/CSyphonBridge/include/CSyphonBridge.h` | 25 | Public Objective-C interface for `VCSyphonServer` |
| `Sources/CSyphonBridge/SyphonBridge.m` | 115 | Dynamic `NSBundle` loader & ABI protocol shim for `SyphonMetalServer` (`os_unfair_lock`) |
| `Sources/VibeCam/AppMain.swift` | 560 | `@main` SwiftUI app, `MenuBarExtra`, `AppState`, `TelemetryStore`, `MTKView` wrapper, HUD, shortcuts |
| `Sources/VibeCam/SharedTypes.swift` | 192 | `PalettePreset`, `SendablePixelBuffer`, GPU uniform structs, `RenderTelemetry`, `FrameSink`, `CoreMLModelCache` |
| `Sources/VibeCam/CaptureEngine.swift` | 299 | `AVCaptureSession` BGRA Metal-compatible capture, hot-plug camera discovery/fallback, runtime error recovery |
| `Sources/VibeCam/VisionEngine.swift` | 303 | `FaceBoxTracker` (adaptive 1€-style filter + holdover) and `VisionEngine` (76-pt landmarks + person seg) |
| `Sources/VibeCam/FaceParsingEngine.swift` | 245 | Core ML 19-class BiSeNet runner, 1:1 square `CIImage` ROI crop, `.all` → `.cpuAndGPU` NaN-safe warmup |
| `Sources/VibeCam/DepthEngine.swift` | 244 | Optional Core ML DA3-Small (`504×504`) runner, `VTPixelTransferSession` resize, `p05`/`p98` disparity bounds |
| `Sources/VibeCam/MetalRenderer.swift` | 827 | Orchestrator: 5 GCD queues, texture allocations, shader hot-reload, parallel inference, compute encoding, display blit |
| `Sources/VibeCam/SyphonSink.swift` | 37 | `FrameSink` adapter calling `VCSyphonServer` with `flipped: true` |
| `Sources/VibeCam/Shaders/Common.metal` | 193 | Shared structs (`ShaderParams`, `FaceGeomUniforms`, `ScenePhotometry`, `FaceMasks`), UV/aspect math, OKLab, ACES |
| `Sources/VibeCam/Shaders/FaceParsePrep.metal` | 145 | `face_parse_logits` (19-ch GPU softmax OR argmax decode) + `face_parse_feather_dual` (differential feathering) |
| `Sources/VibeCam/Shaders/SceneStatsPrep.metal` | 147 | `scene_photometry_reduce` (single 256-thread TG reduction: Shades-of-Gray AWB, noise floor, skin/hair stats, LIME) |
| `Sources/VibeCam/Shaders/TemporalSmooth.metal` | 39 | `temporal_smooth_r` (motion-adaptive EMA for person silhouette mask) |
| `Sources/VibeCam/Shaders/PortraitPrep.metal` | 255 | `portrait_bilateral_h` + `portrait_protagonist_prep` (separable bilateral, split chroma denoise, LIME, beauty, catchlights) |
| `Sources/VibeCam/Shaders/DepthPrep.metal` | 48 | `depth_to_normals` (640×360 Sobel gradient normals + smoothed proximity from linear depth) |
| `Sources/VibeCam/Shaders/CozyPixel.metal` | 424 | `cozy_precompute_palettes`, `pixeloe_preprocess`, `cozy_pixel_cells`, `cozy_pixel_stabilize`, `cozy_pixel_present` |
| `Sources/VibeCam/Shaders/DisplayBlit.metal` | 45 | Fullscreen-triangle aspect-fill preview blit (`display_vertex`, `display_fragment`) |
| `scripts/fetch_syphon.sh` | 43 | Copies arm64 `Syphon.framework` from `/Applications/OBS.app` or downloads `obsproject/obs-deps` release tarball |
| `scripts/fetch_faceparsing.sh` | 32 | Downloads `FaceParsing.mlpackage.zip` (~47 MB) from `mlboydaisuke/coreml-zoo` |
| `scripts/fetch_da3.sh` | 32 | Downloads optional `DepthAnythingV3_small_504.mlpackage.zip` (~44 MB) from `mlboydaisuke/coreml-zoo` |
| `scripts/run.sh` | 37 | Fetch deps → `swift build -c release` → assemble `.build/VibeCam.app` → ad-hoc `codesign` → launch with env vars |

### Preserved Files on `all-styles` (`8c02108`)

- `Sources/VibeCam/LineArtEngine.swift` (198 lines) — `512×288` Core ML runner for *Informative Drawings*
- `Sources/VibeCam/Shaders/SpiderPrint.metal` (686 lines) — shared `spider_structure_tensor` + `hybrid_ink_xdog`, `spider_kuwahara8`, `ink_manga_kuwahara8`, and `spider_composite`
- `Sources/VibeCam/Shaders/InkManga.metal` (182 lines) — `ink_manga_composite`
- `scripts/export_lineart.py` (157 lines) — PyTorch → TorchScript → Core ML `MLProgram` exporter with polarity auto-test & FP32 norm/reduction guard
- `scripts/fetch_lineart.sh` (49 lines) — downloads `sk_model.pth` from `lllyasviel/Annotators`, provisions Python 3.12 venv (`.venv-export`) via `uv` or `venv`, exports `LineArt_512x288.mlpackage`

### Cached Local Artifacts (Gitignored)

| Artifact | Size on Disk | Notes |
| :--- | ---: | :--- |
| `Frameworks/Syphon.framework` | 556 KB | BSD-2, arm64-compatible dynamic framework (headers include `SyphonMetalServer.h`) |
| `Models/FaceParsing.mlpackage` / `.mlmodelc` | 51 MB each | Legacy Espresso NeuralNetwork (`format_version: 200`, `model.espresso.weights` = 51 MB) |
| `Models/DepthAnythingV3_small_504.mlpackage` / `.mlmodelc` | 66 MB each | Core ML `MLProgram` (`program(1.0)`, `ios17`, FP16 `weight.bin` = 65 MB) |
| `Models/LineArt_512x288.mlpackage` / `.mlmodelc` | 8.2 MB each | Leftover cached artifact from `all-styles` (`MLProgram`, FP16 + FP32 norm ops) |
| `Models/sk_model.pth` | 16 MB | Leftover PyTorch checkpoint from `all-styles` (`lllyasviel/Annotators`) |

### Git Commit Timeline

| Commit | Date (IST) | Summary |
| :--- | :--- | :--- |
| `cb49e67` | 2026-12-14 15:26 | Initial VibeCam v1.0 release (29 files, 4,106 lines): Swift + Metal + Core ML engine with 3 styles |
| `cd4b2ff` | 2026-12-14 16:43 | Frame synchronization, camera lifecycle, thread safety, `Common.metal`, `TemporalSmooth.metal` |
| `264de79` | 2026-12-14 17:35 | Dual 8-channel face parsing textures, enhanced portrait prep, 76-point landmarks & `FaceBoxTracker` |
| `8c02108` | 2026-12-19 06:52 | `SceneStatsPrep.metal` GPU photometry reduction & adaptive glare/AWB tuning across all 3 styles (`all-styles`) |
| `517443d` | 2026-12-19 06:54 | Pruned `Spider-Print`, `InkManga`, and `LineArtEngine` on `main` to focus exclusively on **CozyPixel** |

### Build & Runtime Configuration

- **App Bundle Assembly (`scripts/run.sh`):** SwiftPM compiles a standalone Mach-O binary (`swift build -c release`). `run.sh` manually constructs `.build/VibeCam.app` (`Contents/MacOS/VibeCam`, `Contents/Info.plist`, `Contents/Resources/Shaders/*.metal`, `Contents/Frameworks/Syphon.framework`), then applies ad-hoc deep signing (`codesign --force --deep --sign -`).
- **Environment Variable Overrides:**
  - `VIBECAM_SHADER_DIR` — path to `.metal` sources for live hot-reload (defaults to `Bundle.main.resourceURL/Shaders`, then `./Sources/VibeCam/Shaders`).
  - `VIBECAM_MODEL_DIR` — path to `Models/` directory (defaults to `./Models`).
  - `VIBECAM_SYPHON_FRAMEWORK` — explicit path to `Syphon.framework`.
- **Persisted `UserDefaults` Keys (`AppMain.swift`):**
  - `vibecam.palette` (`0..3`, default `0` = Tokyo Lo-Fi 32)
  - `vibecam.onTwos` (default `true` = 12 FPS stepped animation)
  - `vibecam.roomSplit` (default `true`)
  - `vibecam.depthEnabled.v4` (default `false` — note `.v4` suffix indicating prior schema/default iterations)
  - `vibecam.mirror` (default `true`)
  - `vibecam.pixelSize` (clamped `>= 3.0`, default `5.0`; HUD slider `3...10` step `1`)
  - `vibecam.zoom` (clamped `>= 1.0`, default `1.0`; HUD slider `1.0...1.8` step `0.05`)
  - `vibecam.lightLift` (default `0.0`; HUD slider `-0.25...0.35` step `0.05`)
  - `vibecam.cameraID` (persisted `AVCaptureDevice.uniqueID`)
- **Keyboard Shortcuts (active when preview window visible, no Cmd/Ctrl/Option modifiers):**
  `P` cycle palette · `T` On Twos (12/30 FPS) · `B` Room Split · `D` DA3 3D Depth · `M` Mirror · `H` HUD · `R` Live shader hot-reload · `Cmd+W` hide preview to Menu Bar · `Cmd+Q` clean shutdown.
- **Note on `MenuBarExtra` & `TelemetryStore`:** Telemetry (`fps`, `gpuMs`, `faceParseMs`, `depthMs`, `isIdlePaused`) lives in a *separate* `ObservableObject` (`TelemetryStore`) polled at `0.75 s` (`tolerance: 0.2 s`) so HUD/telemetry updates never trigger unnecessary re-renders of the entire `AppState` view tree.

---

## 3. End-to-End Architecture & Concurrency Model

```mermaid
flowchart TD
    Cam["AVCaptureSession (1280x720 BGRA, Metal-compatible IOSurface)"] --> Gate["Drop-Frame Backpressure + Clock Gate (12 FPS On Twos / 30 FPS)"]
    Gate --> Split["Parallel Frame-Locked Stage (exact same CVPixelBuffer, 0.0 ms drift)"]

    subgraph Neural["Concurrent Neural Execution (DispatchGroup)"]
        direction LR
        VLM["parseQueue: VNDetectFaceLandmarks (76pt) -> FaceBoxTracker (1€-style)"] --> BiSeNet["BiSeNet 19-class (512x512 square CIImage ROI)"]
        PersonSeg["computeQueue: VNGeneratePersonSegmentation (.balanced ANE)"]
        DA3["depthQueue: DA3-Small (504x504 VTPixelTransfer, optional [D])"]
    end

    Split --> VLM
    Split --> PersonSeg
    Split --> DA3

    BiSeNet --> Join["group.wait() + CVMetalTextureCache zero-copy wrap"]
    PersonSeg --> Join
    DA3 --> Join

    Join --> P0A["Pass 0A: face_parse_logits -> face_parse_feather_dual (512x512)"]
    P0A --> P0A3["Pass 0A-3: scene_photometry_reduce (1 TG x 256 threads, 64B GPU buffer)"]
    P0A3 --> P0B["Pass 0B: temporal_smooth_r (512x288 ping-pong EMA)"]
    P0B --> P0C["Pass 0C: portrait_bilateral_h -> portrait_protagonist_prep (1280x720)"]
    P0C --> P0D["Pass 0D (if depth on): depth_to_normals (640x360)"]
    P0D --> P1["Pass 1: pixeloe_preprocess (1280x720 rgba16Float)"]
    P1 --> P2A["Pass 2A: cozy_pixel_cells (ceil(W/cell) x ceil(H/cell) <= 640x360)"]
    P2A --> P2B["Pass 2B: cozy_pixel_stabilize (orphan cleanup + hysteresis + Sel-Out)"]
    P2B --> P3["Pass 3: cozy_pixel_present (nearest upscale + scanline + vignette)"]

    P3 --> Triple["Triple-Buffered outputTextures[0..2] (1280x720 bgra8Unorm)"]
    Triple --> Syphon["SyphonSink (zero-copy IOSurface -> OBS, flipped: true)"]
    Triple --> Preview["MTKView (demand-driven setNeedsDisplay, DisplayBlit.metal)"]
```

### Threading & Queue Topology

| Dispatch Queue | QoS | `autoreleaseFrequency` | Responsibility |
| :--- | :--- | :--- | :--- |
| `com.vibecam.capture` | `.userInteractive` | `.workItem` | `AVCaptureSession` start/stop/switch and `captureOutput` delegate callback |
| `com.vibecam.metal.compute` | `.userInteractive` | `.workItem` | Frame gating, `VNGeneratePersonSegmentationRequest`, Metal command encoding & commit |
| `com.vibecam.coreml.faceparsing` | `.userInteractive` | `.workItem` | `VNDetectFaceLandmarksRequest` → `FaceBoxTracker` → `FaceParsingEngine.inferSync` |
| `com.vibecam.coreml.da3` | `.userInteractive` | `.workItem` | Optional `DepthEngine.inferSync` |
| `com.vibecam.metal.shadercompile` | `.userInitiated` | `.workItem` | Async runtime Metal source compilation & atomic PSO swap on `[R]` hot-reload |
| Global `.userInitiated` | `.userInitiated` | pool | Async initial Core ML model compilation / warmup at startup |
| Main Actor | Main | RunLoop | SwiftUI state, `MTKView.setNeedsDisplay`, `NSWindow` delegate, shortcuts |

### Synchronization, Memory Safety & Lifetime Guarantees

- **Low-overhead locks:** Uses `OSAllocatedUnfairLock` (Swift wrapper around `os_unfair_lock`) for hot-path state (`frameLock`, `configLock`, `computeBusyLock`, `shutdownLock`, `displayIndexLock`, `psoLock`, `telemetryLock`, `stateLock`, `boundsResetFlag`, `parseResultBox`, `depthResultBox`, `retainedBox`). Uses `NSLock` for `callbackLock` and `textureCacheLock`, and `os_unfair_lock` inside `SyphonBridge.m`.
- **Non-blocking backpressure:** `computeBusyLock` drops incoming webcam frames immediately if a frame is still running through inference or Metal encoding. This enforces a queue depth of at most 1 and bounds end-to-end latency.
- **Zero-copy retention until GPU completion:** `CVMetalTexture` wrappers (`camCV`, `maskCV`) are held in `retainedBox` and cleared inside `commandBuffer.addCompletedHandler` — preventing premature buffer recycling while the GPU is still sampling the `IOSurface`. `CVMetalTextureCacheFlush(textureCache, 0)` runs in the completion handler to reclaim unreferenced cache entries.
- **Triple-buffered outputs:** `outputTextures[0..2]` (`1280×720 bgra8Unorm`, `.private`) rotate via `writeIndex = (writeIndex + 1) % 3`. `displayIndexLock` advances only after `cb.error == nil`, preventing torn frames or GPU compute/display contention.
- **Temporal history invalidation:** `hasValidMaskHistory`, `hasValidCozyHistory`, and `hasValidSceneStats` cleanly reset on camera switch (`notifyCameraSwitched`), idle wake (`needsIdleWakeReset`), shader reload, and palette or `pixelSize` change (`hasValidCozyHistory = false` when `paletteIndex` or `pixelSize` changes).
- **Deterministic shutdown order (`AppState.shutdown()`):** (1) invalidate `statusTimer` & remove keyboard monitor → (2) `capture.stopSync()` (clears callbacks + `captureQueue.sync { session.stopRunning() }`) → (3) `renderer.shutdown()` (sets `shutdownLock`, drains `computeQueue` & `shaderCompileQueue`, waits up to `1 s` on `inFlightGroup`) → (4) `syphon.stop()`.
- **Note on `autoreleaseFrequency: .workItem`:** Essential for high-frequency Objective-C/Core Video/Metal loops (`CMSampleBuffer`, `CVPixelBuffer`, `MTLCommandBuffer`, `CIImage`) to avoid unbounded autorelease-pool memory growth.

### Coordinate Systems & Mirror Alignment (Critical Invariant)

VibeCam spans **four** distinct coordinate conventions and normalizes them carefully:

| Domain | Origin | +Y Direction | Range | Handling in VibeCam |
| :--- | :--- | :--- | :--- | :--- |
| **Metal Textures / Shaders** | Top-left | Down | `[0, 1]²` | Canonical GPU UV space (`uv` = screen, `camUV` = unmirrored raw camera via `zoomedCamUV`) |
| **Vision / Core Image (`CIImage`)** | Bottom-left | Up | `[0, 1]²` / px | `FaceParsingEngine.swift:167` converts `v0 = (imgH - (cropY + cropH)) / imgH`; `VisionEngine.swift:180` flips `v = 1.0 - vBottomUp` |
| **Camera Mirror (`mirror == 1`)** | Top-left | Down | `[0, 1]²` | `zoomedCamUV` flips `zuv.x = 1 - zuv.x`; all screen-space gradient/neighbor ops (`DepthPrep.metal`, `PortraitPrep.metal`, `CozyPixel.metal` Sel-Out, `computeAnalyticFaceNormal`) multiply horizontal offsets by `dxSign = (p.mirror != 0) ? -1.0 : 1.0` |
| **Syphon / OpenGL** | Bottom-left | Up | pixels | `SyphonSink.swift:30` passes `flipped: true` so OBS displays right-side up |

---

## 4. Neural Models & Apple Vision Stack

### 4.1 BiSeNet v1 — 19-Class Face Parsing

- **Original Paper:** Changqian Yu, Jingbo Wang, Chao Peng, Changxin Gao, Gang Yu, Nong Sang, *"BiSeNet: Bilateral Segmentation Network for Real-time Semantic Segmentation"*, **ECCV 2018** (`arXiv:1808.00897`).
- **Dataset & Class Schema:** **CelebAMask-HQ** — Cheng-Han Lee, Ziwei Liu, Lingyun Wu, Ping Luo, *"MaskGAN: Towards Diverse and Interactive Facial Image Manipulation"*, **CVPR 2020** (30,000 `512×512` images, 19 semantic classes).
- **Upstream Weights & Core ML Packaging:** `zllrunning/face-parsing.PyTorch` (**MIT License**) → converted by Daisuke Majima in `mlboydaisuke/coreml-zoo` (`faceparsing/FaceParsing.mlpackage.zip`, ~47 MB zip / 51 MB extracted).

#### Core Architecture (BiSeNet v1)
BiSeNet resolves the real-time segmentation dilemma between *spatial detail* and *receptive field*:
1. **Spatial Path:** Shallow, wide-stride-8 path preserving fine edges (eyebrows, lips, glasses).
2. **Context Path:** Fast downsampling backbone with **global average pooling** and **Attention Refinement Modules (ARM)** at 1/16 and 1/32 scales to capture global semantic context.
3. **Feature Fusion Module (FFM):** Concatenates spatial + context features, applies `1×1` conv, global pooling channel-attention reweighting (`256 → 64 → 256`), and residual addition.

#### Forensic Inspection of Cached `Models/FaceParsing.mlmodelc/model.espresso.net`
- **Format:** Legacy Core ML **Espresso NeuralNetwork** (`format_version: 200`, `storage: model.espresso.weights`, 51 MB).
- **Input Normalization (`transform_params`):** RGB (`is_network_bgr: 0`), `scale = 0.017352074` (`≈ 1 / (255 × 0.226)`), `bias_r = -1.8044`, `bias_g = -2.0357`, `bias_b = -2.1179` (ImageNet mean/std normalization baked in).
- **Layer Topology (75 layers total):** `36` convolutions, `5` pooling, `14` elementwise, `11` activations, `6` upsamples, `1` concat, `1` squeeze, `1` topk.
  - **ResNet-18 backbone:** `7×7` stride-2 conv (`3→64`), maxpool, four 2-block stages (`64`, `128`, `256`, `512`).
  - **Context + FFM:** Global pool + `1×1` (`512→128`), `3×3` convs at 1/16 and 1/32, `concat` (`256`), `1×1` (`256→256`), attention bottleneck (`256→64→256`).
  - **Output heads:** Main head (`256→256 3×3`, `256→19 1×1`) + 2 auxiliary training heads (`128→64→19`), bilinearly upsampled to `512×512`.
  - **Final op (`layer 74`):** `squeeze` → **`topk` (`argmax_out`)**!
  - **Implication:** This cached model outputs **hard argmax class indices** (not raw 19-channel logits), so `FaceParsingEngine.swift` automatically selects `isArgmaxed = 1` at runtime (see [Section 8](#8-observed-code-details-discrepancies--subtle-caveats)). `FaceParsePrep.metal` retains full numerically stable 19-channel softmax (`exp(clamp(v - maxLogit, -30, 0))`) for drop-in compatibility with raw-logit exports.

#### CelebAMask-HQ 19-Class → Dual 8-Channel Texture Mapping (`FaceParsePrep.metal`)

| Class ID | Label (`zllrunning`) | Packed Channel | Purpose in VibeCam |
| ---: | :--- | :--- | :--- |
| `0` | `background` | — | Ignored (uses `VNGeneratePersonSegmentation`) |
| `1` | `skin` | `TexA.r` (`skin`) | Beauty frequency separation, OKLab grade, glare recovery, skin hue guard |
| `2, 3` | `l_brow`, `r_brow` | `TexB.g` (`brows`) | Darkened crisply, protected from dither/smoothing, PixelOE outline boost |
| `4, 5` | `l_eye`, `r_eye` | `TexB.r` (`eyes`) | Sclera clean, iris darken, blink-gated catchlights, zero chroma blur |
| `6` | `eye_g` (glasses) | `TexB.a` (`glasses`) | Sharp detail preservation, orphan-cleanup exclusion, PixelOE boost |
| `7, 8` | `l_ear`, `r_ear` | `TexA.r` (`skin`) | Unified with facial skin |
| `9` | `ear_r` (earring) | — | Ignored |
| `10` | `nose` | `TexA.g` (`nose`) | Weighted skin grade (`0.92×`), sculpting relief, glare pull (`0.7×`) |
| `11` | `mouth` (interior/teeth) | — | **Intentionally excluded** so teeth stay natural white, not tinted pink! |
| `12, 13` | `u_lip`, `l_lip` | `TexB.b` (`lips`) | Subtle rose chroma boost (`×1.14 + 0.014` OKLab `a`), light smoothing |
| `14` | `neck` | `TexA.b` (`neck`) | Blended skin (`0.65×`), gentle chin ambient occlusion (`12%`) |
| `15, 16` | `neck_l`, `cloth` | — | Ignored |
| `17, 18` | `hair`, `hat` | `TexA.a` (`hair`) | LIME dark protection (`78%`), albedo-anchored glare knee, bright-bleed guard (`96%`) |

#### Dynamic ROI Cropping & Differential Feathering
- **Square Integer-Aligned Crop (`FaceParsingEngine.swift:144-164`):** `side = floor(min(min(W, H), max(220, max(boxW, boxH) × 2.35)))`, centered slightly below bbox center (`centerY + 0.09 × boxH`) to capture hair, forehead, chin, and neck. Uses `CIImage.cropped().clampedToExtent()` before scaling to `512×512` to prevent dark transparent edge bleed.
- **Differential Feathering (`face_parse_feather_dual`):**
  - `TexA.rgb` (`skin`, `nose`, `neck`): **9-tap circular kernel** (`r = 2.6 px` cardinals, `4.0 px` diagonals, weights `[4, 2×4, 1×4] / 16`) for seamless beauty blending.
  - `TexA.a` (`hair`) & `TexB` (`eyes`, `brows`, `lips`, `glasses`): **razor-tight 5-tap cross kernel** (`r = 1.4 px`, weights `[4, 1×4] / 8`) so bright walls cannot bleed across hair silhouettes and tiny eyes stay sharp.
  - **Border fade:** `smoothstep(0.005, 0.055, edge)` fades all channels cleanly to 0 at crop borders.

---

### 4.2 Depth Anything 3 Small (Optional 3D Relighting)

- **Original Paper:** Haotong Lin, Sili Chen, Jun Hao Liew, Donny Y. Chen, Zhenyu Li, Guang Shi, Jiashi Feng, Bingyi Kang (ByteDance Seed), *"Depth Anything 3: Recovering the Visual Space from Any Views"*, **arXiv:2511.10647** (Nov 2025).
- **License Split:** **DA3-Small** (~25M actual params; listed as 0.08B class in some multi-view configs) and **DA3-Base** are **Apache-2.0**; larger variants (Large, Giant) are **CC BY-NC 4.0**.
- **Foundational Lineage:**
  - **DINOv2:** Maxime Oquab et al. (Meta AI), *"DINOv2: Learning Robust Visual Features without Supervision"*, 2023 (`arXiv:2304.07193`) — self-supervised ViT trained on curated LVD-142M with DINO + iBOT objectives.
  - **DPT:** René Ranftl, Alexey Bochkovskiy, Vladlen Koltun, *"Vision Transformers for Dense Prediction"*, **ICCV 2021** — reassembles intermediate ViT patch tokens into multi-scale grids fed into a RefineNet-style progressive convolutional decoder with global receptive field at every stage.

#### Evolution Across Depth Anything Generations

| Feature | Depth Anything V1 (CVPR 2024) | Depth Anything V2 (NeurIPS 2024) | Depth Anything 3 (Late 2025) |
| :--- | :--- | :--- | :--- |
| **Input Paradigm** | Single RGB image | Single RGB image | Arbitrary views (1 image, video, multi-view) |
| **Training Data** | Real labeled + 62M unlabeled real | **595K high-quality synthetic** + 62M real | Synthetic + pseudo-label teacher-student keeping DA2 sharpness |
| **Architecture** | DINOv2 + DPT | Scaled DINOv2 teacher + DPT | Plain single ViT (no bespoke 3D modules) + Dual-DPT head |
| **Output Target** | Relative depth (metric fine-tune) | Relative & metric depth (25M–1.3B) | Unified **depth-ray** representation + confidence + poses |
| **Key Strength** | Broad zero-shot robustness | Razor-thin structures, glass, sharp edges | Minimalist unified multi-view / single-view 3D geometry |

#### Forensic Inspection of Cached `Models/DepthAnythingV3_small_504.mlmodelc/model.mil`
- **Format:** Core ML **`MLProgram` `program(1.0)`**, `ios17` target, FP16 weights (`weight.bin` = 65 MB), compiled via `coremltools 9.0` / `torch 2.9.0` / `coremlc 3600.25.2`, `1,881` MIL ops.
- **Input:** `[1, 3, 504, 504]` FP32 image scaled by `1/255`, cast to FP16, ImageNet mean/std normalized inside graph. Note `504 = 14 × 36`, giving `36 × 36 = 1,296` patch tokens.
- **Backbone:** **DINOv2 ViT-Small/14** — `patch_embed_proj` `[384, 3, 14, 14]`, `cls_token`, `_frozen_pos_embed`, **12 transformer blocks** (`blocks_0..11`) with fused `attn_qkv`, `attn_proj`, **LayerScale** (`ls1_gamma`, `ls2_gamma`), `norm1`/`norm2`, and `mlp_fc1`/`mlp_fc2`.
- **Head:** **DPT** (`projects_0..3`, `resize_layers_0,1,3`, `layer1..4_rn`, `refinenet1..4` with `resConfUnit1/2`, `output_conv1/2`).
- **Outputs (2 tensors, FP16 `[1, 504, 504]`):**
  - `depth = exp(ch0)` — strictly positive **depth** (far = large, near = small).
  - `confidence = exp(ch1) + 1.0` — per-pixel uncertainty/reliability score (**currently unused** by `DepthEngine.swift`!).
- **Disparity Conversion & Bounds Smoothing (`DepthEngine.swift`):**
  - Samples a `32×32` grid (`1,024` taps, stride `504/32 = 15`, offset `+4`), discards non-finite or outside `(1e-3, 1e4)`, converts depth `d` → **disparity / proximity** `1/d`.
  - Sorts valid samples to extract **5th and 98th percentiles** (`p05`, `p98`), ensuring `p98 ≥ p05 + 0.05`.
  - Smooths bounds with EMA (`α = 0.25`, snapped immediately on first valid frame or after toggle/camera switch via `resetBounds()`).
  - Note: runs with `config.computeUnits = .all` (`DepthEngine.swift:99`) and skips `depth_to_normals` completely on GPU when disabled.
- **Screen-Space Normal Recovery (`DepthPrep.metal`, `640×360 rgba16Float`):**
  - Evaluates normalized proximity `prox = clamp((1/d - dispMin) / (dispMax - dispMin), 0, 1)` on a `3×3` Sobel stencil spaced by `5 × camStepPerOutPixel`.
  - Compensates gradient gain for digital zoom: `normalGain = 7.5 × max(1.0, zoom)` so 3D facial relief does not flatten at `1.8×` zoom.
  - Writes `(normalize(-ddx · normalGain, -ddy · normalGain, 1.0), smoothedProx)`.

---

### 4.3 Informative Drawings (`all-styles` Branch Only)

- **Original Paper:** Caroline Chan, Frédo Durand, Phillip Isola (MIT CSAIL), *"Learning to Generate Line Drawings that Convey Geometry and Semantics"*, **CVPR 2022** (`arXiv:2203.12691`, MIT License).
- **Training Idea:** Unpaired image-to-image translation (CycleGAN-style) trained with geometric consistency loss (depth-prediction network) and semantic loss (CLIP features) so lines communicate 3D shape and meaning rather than raw intensity edges.
- **Upstream Weights:** `sk_model.pth` (16 MB, `lllyasviel/Annotators`, ControlNet 1.1 "Realistic Lineart" preprocessor).
- **Architecture (`scripts/export_lineart.py` & `Models/LineArt_512x288.mlmodelc/model.mil`, 169 MIL ops, 8.2 MB FP16):**
  - `model0`: `ReflectionPad2d(3) → Conv(3→64, 7×7) → InstanceNorm2d → ReLU`
  - `model1`: 2× stride-2 downsampling convs (`64→128→256`, spatial `512×288 → 128×72`)
  - `model2`: **3 Residual Blocks** (`256→256`, `ReflectionPad+Conv+IN+ReLU+ReflectionPad+Conv+IN` + skip; exporter auto-counts blocks in case a 9-block checkpoint is supplied)
  - `model3`: 2× `ConvTranspose2d` upsampling (`256→128→64`, `output_padding=1`)
  - `model4`: `ReflectionPad2d(3) → Conv(64→1, 7×7) → sigmoid`
- **Export Engineering Highlights:**
  - Native **16:9 (`512×288`)** resolution — divisible by 4, matching `1280×720` with zero aspect distortion.
  - **Automatic polarity self-test:** Runs a synthetic black square on white canvas; because `sk_model.pth` outputs `1.0 = white paper, 0.0 = black ink`, `NormalizedLineArtWrapper` wraps `1.0 - sigmoid(x)` so output polarity is guaranteed `1.0 = ink, 0.0 = paper` (confirmed in `model.mil` tail: `sub(1.0, sigmoid(x))`).
  - **Mixed-precision Core ML guard:** Keeps `instance_norm`, `reduce_mean`, and `reduce_sum` in **FP32** while converting convolutions to **FP16**, avoiding ANE FP16 NaN instability.

---

### 4.4 Apple Vision Framework

Two disjoint Vision request instances live in `VisionEngine.swift` so they run concurrently across `parseQueue` and `computeQueue` with zero lock contention:

1. **`VNDetectFaceLandmarksRequest` (`constellation = .constellation76Points`):**
   - Selects the largest detected face by bounding-box area.
   - Extracts `leftEye`/`leftPupil`, `rightEye`/`rightPupil`, `noseCrest ?? nose` tip anchor, `yaw`, and `roll`.
   - Feeds `FaceBoxTracker` (crop rect stability + low-latency pupil tracking + blink openness).
   - Runs every rendered frame even while BiSeNet loads (`~1.5 ms` on ANE), enabling eye catchlights and analytic 3D face sculpting immediately.
2. **`VNGeneratePersonSegmentationRequest` (`qualityLevel = .balanced`, `kCVPixelFormatType_OneComponent8`):**
   - Produces a single-channel `r8Unorm` foreground person matte on the ANE (`.balanced` trades off edge detail vs video throughput; alternatives are `.fast` and `.accurate`).
   - Skipped completely when `roomSplit == 0`.
   - Wrapped zero-copy via `CVMetalTextureCache` and passed into `temporal_smooth_r` (`512×288`).

---

### 4.5 Core ML Execution Formats & Apple Silicon ANE Quirks

- **`MLProgram` vs Legacy Espresso `NeuralNetwork`:** `MLProgram` (introduced iOS 15 / macOS 12, used by DA3 and LineArt) is typed MIL IR with explicit per-op precision (allowing mixed FP16/FP32) and weight-blob separation (`weight.bin`). Legacy Espresso (`FaceParsing.mlmodelc`) is untyped JSON + binary weights (`model.espresso.net`/`.shape`/`.weights`).
- **Compilation Cache (`CoreMLModelCache` in `SharedTypes.swift:120-161`):** Compiles `.mlpackage` → `.mlmodelc` on first run via `MLModel.compileModel(at:)` and caches in `Models/`. Compares `Manifest.json` modification time against `.mlmodelc` mtime to automatically invalidate stale compiled artifacts when packages update.
- **ANE FP16 Numerical Instability & Mitigation:** The Apple Neural Engine runs natively in FP16 (max finite value `65,504`, 5-bit exponent, strict subnormal flushing). Normalization layers (`instance_norm`, `layer_norm`) and reductions (`reduce_mean`, `reduce_sum`, variance → `rsqrt`) can underflow to `0` or overflow to `Inf`/`NaN`, silently poisoning entire outputs. VibeCam applies **two** defenses:
  1. **Compile-time:** Mixed-precision `FP16ComputePrecision(op_selector=...)` in `export_lineart.py` keeping norms/reductions in FP32.
  2. **Runtime:** `CoreMLModelCache.isOutputFinite(_:)` samples up to 1,024 strided output elements during warmup; `FaceParsingEngine` (and `LineArtEngine` on `all-styles`) tries `.all` first and automatically falls back to `.cpuAndGPU` on error or non-finite output.

---

## 5. GPU Binary ABI Contracts & Memory Budget

Every Swift struct mirrored in Metal is manually packed to match Metal alignment/stride rules:

### Uniform & GPU Buffer Layouts

| Struct | Swift / Metal Size | Fields & Semantics |
| :--- | ---: | :--- |
| **`ShaderParams`** | **88 B** (22 × 4B) | `paletteIndex`, `mirror`, `roomSplit`, `pixelSize`, `ditherStrength` (0.36), `bgDim` (0.56), `outlineStrength` (0.85), `time`, `srcWidth` (1280), `srcHeight` (720), `hasDepth`, `hasFaceParse`, `zoom`, `lightLift`, `depthStrength` (0.85), `dispMin`, `dispMax`, `portraitBeauty` (0.88), `camAspect`, `faceParseFade`, `hasTemporalPrev`, `resetStats` |
| **`FaceGeomUniforms`** | **80 B** (5 × `float4`) | `cropRect` `(u0, v0, uSize, vSize)`; `leftEyePupil` & `rightEyePupil` `(camU, camV, eyeRadiusU, openness)`; `faceAnchor` `(noseU, noseV, faceHalfW, faceHalfH)`; `headPose` `(yawRad, rollRad, lmWeight, 0)` |
| **`ParseUniforms`** | **32 B** (8 × 4B) | `width` (512), `height` (512), `channels` (19 or 1), `channelStride`, `rowStride`, `dataType` (`0=f16, 1=f32, 2=i32`), `isArgmaxed`, `maxElements` (hard bounds guard) |
| **`TemporalUniforms`** | **16 B** (4 × 4B) | `width`, `height`, `resetHistory`, `stillAlpha` (`0.52` on Twos / `0.30` at 30 FPS) |
| **`ScenePhotometry`** | **64 B** (4 × `float4`) | GPU-only (`storageModePrivate`, zero CPU readback): `wbGainAndSceneL` `(rG, gG, bG, sceneMeanOkL)`; `skinStats` `(L, a, b, conf)`; `hairStats` `(darkWeightedL, a, b, conf)`; `lightingMeta` `(limeGamma, noiseFloor, initialized, sceneP85Approx)` |
| **`paletteLabBuffer`** | **2,048 B** (4 × 32 × `float4`) | Precomputed once on shader load by 128-thread (`32×4`) kernel: `(okL, okA, okB, selOutDarkIndex)` |

*(On `all-styles`, `ShaderParams` was 112 B = 28 × 4B, adding `mode`, `rimStrength`, `halftoneScale`, `kuwaharaRadius`, `inkContrast`, `hasLineArt`, and `RenderTelemetry` included `lineArtMs`.)*

### Allocated Metal Texture Footprint (`MetalRenderer.swift:164-264`)

| Texture(s) | Count | Resolution | Pixel Format | Storage | Approx VRAM |
| :--- | ---: | :--- | :--- | :--- | ---: |
| `faceParseRawTexA/B`, `SmoothTexA/B` | 4 | `512×512` | `rgba8Unorm` | `.private` | 4.0 MB |
| `maskSmoothPair[0..1]` | 2 | `512×288` | `r8Unorm` | `.private` | 0.3 MB |
| `portraitHorizTex`, `prepCamTex` | 2 | `1280×720` | `rgba8Unorm` | `.private` | 7.0 MB |
| `workTexA` (PixelOE prep) | 1 | `1280×720` | `rgba16Float` | `.private` | 7.0 MB |
| `depthNormalTex` | 1 | `640×360` | `rgba16Float` | `.private` | 1.8 MB |
| `cozyCellRawTex`, `cozyCellPair[0..1]` | 3 | `640×360` | `rgba8Unorm` | `.private` | 2.6 MB |
| `outputTextures[0..2]` (triple-buffered) | 3 | `1280×720` | `bgra8Unorm` | `.private` | 10.5 MB |
| `depthRawTex` (`DepthEngine`) | 1 | `504×504` | `r16Float` | `.shared` | 0.5 MB |
| `logitsBuffer` (`FaceParsingEngine`) | 1 | 1 MB initial (grows if 19-ch) | raw bytes | `.shared` | 1.0 MB |
| **Total steady-state working set** | — | — | — | — | **~34.7 MB** |

*(Excluding Core ML runtime allocations and `CVPixelBuffer` pools; fits effortlessly inside 16 GB unified memory.)*

---

## 6. Algorithms, Color Science & Mathematical Foundations

### 6.1 OKLab Perceptual Color Space

- **Reference:** Björn Ottosson, *"A perceptual color space for image processing"*, Dec 2020 ([bottosson.github.io/posts/oklab](https://bottosson.github.io/posts/oklab/)). Adopted into CSS Color Level 4/5, Photoshop, Unity, and Godot.
- **Why OKLab over RGB or CIELAB:**
  - Euclidean distance in sRGB badly mismatches human perception (greens dominate, dark luminance differences vanish).
  - Classic **CIELAB** suffers from severe **blue-to-purple hue distortion** when changing lightness or chroma.
  - **OKLab** fits two linear matrices around a biological cone-like cube-root nonlinearity optimized against CAM16 (lightness/chroma) and IPT (hue linearity), yielding nearly straight lines of constant hue with drastically cheaper arithmetic than CIECAM02/CAM16.
- **VibeCam Transform (`Common.metal:156-184`):**
  Uses Ottosson's direct combined linear-sRGB → LMS matrix:
  $$\begin{bmatrix} l \\ m \\ s \end{bmatrix} = \begin{bmatrix} 0.4122214708 & 0.5363325363 & 0.0514459929 \\ 0.2119034982 & 0.6806995451 & 0.1073969566 \\ 0.0883024619 & 0.2817188376 & 0.6299787005 \end{bmatrix} \begin{bmatrix} r \\ g \\ b \end{bmatrix}$$
  Then `l' = pow(max(l, 1e-6), 1/3)` (and `m'`, `s'`), followed by `M₂`:
  $$\begin{bmatrix} L \\ a \\ b \end{bmatrix} = \begin{bmatrix} 0.2104542553 & 0.7936177850 & -0.0040720468 \\ 1.9779984951 & -2.4285922050 & 0.4505937099 \\ 0.0259040371 & 0.7827717662 & -0.8086757660 \end{bmatrix} \begin{bmatrix} l' \\ m' \\ s' \end{bmatrix}$$
  *(Uses fast `pow(c, 2.2)` / `pow(c, 1/2.2)` sRGB gamma approximation instead of IEC 61966-2-1's piecewise linear toe.)*
- **Where OKLab powers VibeCam:** Split chroma-luma denoising, skin/hair photometry means, inclusive skin grading, hair glare knee compression, lip chroma lift, palette quantization, temporal hysteresis deadband, and hue-shifted Sel-Out pairing.

---

### 6.2 Shades-of-Gray Automatic White Balance & Noise Estimation

- **Reference:** Graham D. Finlayson and Elisabetta Trezzi, *"Shades of Gray and Colour Constancy"*, **12th Color Imaging Conference (CIC)**, 2004.
- **Unifying Framework:** Classic **Gray-World** (Buchsbaum 1980, average reflectance is gray) is the $L_1$ Minkowski norm, and **Max-RGB / White-Patch** (Land 1977, brightest pixel is white) is $L_\infty$. Shades-of-Gray generalizes both via the Minkowski $p$-norm:
  $$e_c = \left( \frac{1}{N} \sum_{x} I_c(x)^p \right)^{1/p}, \quad c \in \{R, G, B\}$$
  Finlayson & Trezzi found $p = 6$ optimal on calibrated datasets; VibeCam uses **$p = 4$** (`c4Pow = cLin² · cLin²`, avoiding arbitrary `pow()` in the loop!) across a `16×16` grid (256 samples) in **linear RGB** (`SceneStatsPrep.metal:29-34, 84-90`).
- **Dampening & Roll-Off:**
  - `rawGain = clamp(illumAvg / max(illum, 0.06), 0.84, 1.20)`
  - `wbGain = mix(1.0, rawGain, 0.55)` — removes harsh green/blue/yellow webcam casts without stripping cozy warm room ambience.
  - `applySoftAWB` (`PortraitPrep.metal:6-11`) applies a soft highlight roll-off above `0.92` (`lin / (1 + max(0, lin - 0.92) × 0.65)`) so boosted channels do not hard-clip bright lamps.
- **Flat-Patch Sensor Noise Floor Estimator (`SceneStatsPrep.metal:37-42, 93-95`):** Measures finite-difference color jitter `0.5 × (‖c₁ − c₀‖ + ‖c₂ − c₀‖)` strictly on flat mid-tone pixels (`|ΔL₁|, |ΔL₂| < 0.075`, `0.10 < okL < 0.92`), clamped to `[0.005, 0.065]`, driving bilateral range sigma and chroma denoising automatically in low light.
- **Zero-Readback GPU Reduction:** Single `16×16 = 256`-thread threadgroup using `4 × 256 × 16 B = 16 KB` of `threadgroup` memory and a parallel binary tree reduction (`s = 128 → 64 → ... → 1`), writing temporally EMA-smoothed `ScenePhotometry` (`α = 0.12`, snapped on `resetStats`) into a 64-byte `.private` buffer (~`0.02 ms`).

---

### 6.3 LIME Low-Light & Backlight Recovery

- **Reference:** Xiaojie Guo, Yu Li, Haibin Ling, *"LIME: Low-Light Image Enhancement via Illumination Map Estimation"*, **IEEE Transactions on Image Processing (TIP)**, 2017 (DOI: `10.1109/TIP.2016.2639450`).
- **Retinex Foundation:** Models image formation as $I = R \circ T$ (reflectance $\circ$ illumination). LIME estimates an initial illumination map as the per-pixel RGB maximum:
  $$\hat{T}(x) = \max_{c \in \{R,G,B\}} I_c(x)$$
  refines it via a structure-aware weighted least-squares (WLS) solver, and recovers reflectance with gamma-adjusted illumination $I / T^{\gamma}$.
- **VibeCam's Real-Time Single-Pass Adaptation (`SceneStatsPrep.metal:115-124`, `PortraitPrep.metal:141-150`):**
  - Instead of an expensive WLS solve, VibeCam reuses the **edge-preserving separable bilateral `base`** texture as its smooth structure-aware illumination proxy: `illum = max(base.r, base.g, base.b)`, `tSafe = max(illum, 0.16)`, `limeGain = clamp(tSafe^(limeGamma - 1), 1.0, 1.95)`.
  - **Backlight & dim-room gating:** Computes `dimDeficit = max(0, 0.47 - sceneL)` and `backlightDeficit = max(0, (sceneL + brightFrac × 0.22) - skinLab.x - 0.16)` (only when `skinConf > 0.25`). In well-lit rooms, `limeGamma == 1.00` (**0% alteration** — protects naturally deep skin tones from over-bleaching!). In dim/backlit scenes, lifts smoothly down to `limeGamma = 0.64`.
  - **Hair dark protection:** `hairKeepDark = 1.0 - fm.hair × 0.78` prevents dark hair from washing out to dusty gray under heavy LIME lift.

---

### 6.4 Separable Bilateral Filtering, Frequency Separation & Glare Control

- **References:**
  - Carlo Tomasi and Roberto Manduchi, *"Bilateral Filtering for Gray and Color Images"*, **ICCV 1998** — nonlinear filter weighting neighbors by both spatial distance and photometric similarity to smooth flats while preserving edges.
  - Tuan Q. Pham and Lucas J. van Vliet, *"Separable Bilateral Filtering for Fast Video Preprocessing"*, **ICME 2005** — approximates the $O(W^2)$ 2D bilateral filter via sequential 1D horizontal + vertical passes ($O(W)$), giving dramatic real-time speedups with negligible quality loss for video preprocessing.
- **Implementation (`PortraitPrep.metal:4, 14-125`):**
  - 9-tap separable kernel per axis (`k = -4..4`) with spatial Gaussian weights `{1.000, 0.882, 0.606, 0.324, 0.135}` (`σ_s = 2.0` grid steps, `stepPx = mix(1.85, 2.25, noiseN)` px → effective `σ_s ≈ 3.7–4.5 px`).
  - Noise-adaptive range sigma: `σ_r = mix(0.145, 0.215, noiseN)` in soft-AWB sRGB space.
- **Split Chroma-Luma Denoising (`PortraitPrep.metal:129-137`):** Mimics hardware ISP chroma noise reduction (humans are far less sensitive to chroma sharpness than luminance sharpness). In OKLab, smooths `(a, b)` heavily (`32%–78%`, protected on eyes by `1 - 0.85·eyes`) while keeping `L` sharp (`0%–28%` smoothing, protected on eyes/brows/lips/glasses).
- **Frequency Separation & Inclusive Portrait Grade (`PortraitPrep.metal:152-252`):**
  - Splits `highDetail = cleanRaw - base`. On skin (`skin + 0.92·nose + 0.65·neck`), attenuates high-frequency pores/noise (`mix(1.0, 0.32, beauty)`) while retaining macro contour and natural melanin lightness.
  - Neutralizes green laptop-screen casts (`lab.y += smoothstep(0.042, -0.020, lab.y) × 0.032 × beauty`).
  - **Self-anchored cool monitor-glare recovery:** Measures the user's *own* mean skin chromaticity `stats.skinStats.yz` (rejecting clipped highlights `> 0.88` and crushed shadows `< 0.18`). Pixels pulled blue/desaturated by monitor glare are pulled back toward the user's measured skin chroma — adapting automatically across Fitzpatrick I–VI skin tones!
  - **Specular shoulder compression (skin):** Above `okL = 0.78`, hyperbolic knee `0.78 + excess / (1 + 2.4·beauty·excess)` softens oily forehead/cheek glare; subtle shadow lift `+0.05` below `0.55`; gentle chin AO (`-12%` on neck only when not already dark).
  - **Dark-weighted hair albedo & glare knee (`SceneStatsPrep.metal:62`, `PortraitPrep.metal:200-216`):** Hair sample weighting `wHair = pa.a × exp(-5.0 × okL)` suppresses bright white/blue temple glare while accurately tracking true blonde/silver hair when *all* hair pixels are bright. Hair above `glareKnee = min(0.84, hairBaseOkL + 0.11)` compresses via `knee + excess / (1 + 6.5·excess)` and pulls glare chroma back to `stats.hairStats.yz`.
  - **Eyes, brows, lips:** Sclera brightens softly (`×1.12` weighted) while irises deepen (`×0.78`); brows darken (`×0.88` + detail boost); lips get subtle rose warmth (`a = a·1.14 + 0.014`, excluding interior mouth/teeth!).

---

### 6.5 Motion Tracking, Blink Gating & Analytic 3D Head Normals

- **One-Euro (1€) Filter:** Géry Casiez, Nicolas Roussel, Daniel Vogel, *"1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems"*, **ACM CHI 2012**.
  - Adapts low-pass cutoff linearly with speed: $f_c = f_{c_{\min}} + \beta |\hat{\dot{x}}|$, smoothing parameter $\alpha = \frac{1}{1 + \frac{1}{2\pi f_c \Delta t}}$. Slow micro-jitter gets heavy filtering; fast head turns jump cutoff upward to eliminate lag.
  - **`FaceBoxTracker` (`VisionEngine.swift:26-157`):** Crop position uses `fc = 1.6 + 8.0·speed` (size fixed `1.2 Hz`), pupils track faster (`3.2 + 18.0·eyeSpeed`) so catchlights never lag behind head turns, eye openness uses fixed `9.0 Hz` for snappy blink response, and holdover keeps tracking for `20` missed frames before smoothly fading (`fadeWeight` at `3.5/s`). *(See Section 8 for note on omitting the smoothed derivative filter stage.)*
- **Eye Aspect Ratio (EAR):** Tereza Soukupová and Jan Čech, *"Real-Time Eye Blink Detection using Facial Landmarks"*, **CVWW 2016**. Canonical 6-point formula:
  $$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \|p_1 - p_4\|}$$
  VibeCam approximates this via the aspect-ratio-corrected eye landmark bounding box `(eyeH / camAspect) / eyeW`, smoothstepped across `[0.13, 0.24]` into `openness ∈ [0, 1]` (`VisionEngine.swift:215-218`). Gates optical catchlight glints (`evalEyeCatchlight` offset `(-0.24·rU·dxSign, -0.26·rV)` inside the pupil) so highlights cleanly vanish during blinks.
- **Analytic 3D Ellipsoid Head Normal (`Common.metal:115-131`):** Even when DA3-Small is OFF, maps normalized offset from `faceAnchor` (nose tip) scaled by `(0.86, 0.72)` onto a hemisphere `nz = sqrt(max(0.08, 1 - x² - y²))` to sculpt subtle directional key-light shading across the face (`keyDir = normalize(-0.55, -0.45, 0.70)`). When DA3-Small is ON, blends `40%` analytic normal on skin with `60%` DA3 normal (`CozyPixel.metal:240`).
- **Motion-Adaptive Person-Mask EMA (`TemporalSmooth.metal`):** `α = mix(stillAlpha, 0.92, smoothstep(0.03, 0.16, |curr - prev|))`, with `stillAlpha = 0.52` on Twos (12 FPS) or `0.30` at 30 FPS — suppressing neural matte boiling on static shoulders while snapping immediately on real hand/head motion with zero ghosting.

---

### 6.6 CozyPixel Pipeline (PixelOE, Bayer Dithering, OKLab Quantization, Sel-Out)

1. **PixelOE Contrast-Aware Outline Expansion (`pixeloe_preprocess`, `CozyPixel.metal:102-162`):**
   - **Lineage:** Clean-room Metal port inspired by Shin-Ying Yeh (`KohakuBlueleaf`), **PixelOE** (*Detail-Oriented Pixelization based on Contrast-Aware Outline Expansion*, **Apache-2.0**, `github.com/KohakuBlueleaf/PixelOE`). Official PixelOE uses a contrast-aware morphological erosion/dilation weight map followed by median/skew-aware downsampling (and also offers `k-centroid`, implemented with a Slang compute-shader backend).
   - **VibeCam adaptation:** Samples a `3×3` neighborhood at stride `max(1.0, pixelSize × 0.44)` px, computes `medL = median9(lumas)` (insertion sort in registers), `darkDist = medL - minL`, `brightDist = maxL - medL`. Erodes toward `minCol` on dark detail edges (boosted on eyes/brows/glasses/hair, calmed `80%` on cheek skin); dilates toward `maxCol` on bright highlights in dark regions — **crucially guarded by `brightGuard = (1 - 0.96·hair) × (1 - 0.65·skin)`** so bright walls never bleed white fringes into dark hair! Preserves bright eye specular catchlights (`eyes > 0.25 && maxL > 0.86`).
2. **Skew-Aware Coarse Downsampling (`cozy_pixel_cells`, `CozyPixel.metal:165-230`):**
   - Evaluates a 5-tap quincunx stencil (center weight `2`, four corners `±0.28·cell` weight `1`) on the coarse pixel grid `ceil(W/cell) × ceil(H/cell)` (stored inside `640×360`).
   - If local luma `spread > 0.14`, pulls toward `cMin` when low-skewed (`(mean - min)/spread > 0.56`) or inside hair (`hair > 0.35 && spread > 0.20`), or toward `cMax` when high-skewed outside hair — preserving crisp 1-pixel eyes, brows, and line work!
3. **3D Sculpting & Room Split (`CozyPixel.metal:232-265`):**
   - Applies key-light sculpting from analytic head normal (+ optional DA3 normal & depth layering).
   - Multiplies background room pixels by `bgDim = 0.56` and palette-specific atmospheric `roomTint`: Tokyo `(0.62, 0.74, 1.32)`, Golden Hour `(0.76, 0.74, 1.18)`, Stardew `(0.74, 1.08, 0.88)`, Espresso `(0.84, 0.78, 0.96)`.
4. **Warm/Cool Hue Shift & Bayer 4×4 Ordered Dithering (`CozyPixel.metal:51-56, 267-276`):**
   - **Reference:** Bryce E. Bayer, *"An optimum method for two-level rendition of continuous-tone pictures"*, **IEEE International Conference on Communications (ICC)**, 1973.
   - Adds subtle highlight warmth (`+0.014` OKLab `b`) and shadow coolness (`-0.014` OKLab `b`, suppressed `85%` on skin so cheeks never turn blue).
   - Applies `BAYER4` threshold modulation `(B[y&3][x&3]/16 - 0.5) × 0.085 × localDither` on OKLab lightness `L` *only*, suppressed `86%` on skin, `95%` on features, and `75%` on hair for smooth, clean portraits alongside textured backgrounds/clothing.
5. **Chroma-Safe & Semantic-Safe 32-Color OKLab Quantization (`CozyPixel.metal:278-314`):**
   - Minimizes over all 32 precomputed swatches `cand`:
     $$d(i) = w_L (\Delta L)^2 + w_C (\Delta a^2 + \Delta b^2) + \underbrace{\max(0, C_{\text{cand}} - C_{\text{pix}} - 0.015)^2 (1.5 + 6.0\,g_{\text{neut}})}_{\text{prevents neutral walls/shirts snapping to neon}} + \underbrace{0.055\,g_{\text{skin}}\,c_{\text{cool}}}_{\text{blocks blue/green cheeks}}$$
     where $w_L = \text{mix}(1.65, 1.85, \text{allSkin})$, $w_C = 1.25$, $g_{\text{neut}} = \text{clamp}((0.068 - C_{\text{pix}})/0.048, 0, 1)$, and $c_{\text{cool}} = \text{clamp}(-12\,a_{\text{cand}}, 0, 1) + \text{clamp}(-10\,b_{\text{cand}}, 0, 1)$.
   - Stores RGB in `.rgb` and normalized palette index `bestIdx / 31.0` in `.a` for exact integer lookups downstream.
6. **Orphan-Pixel Cleanup, Temporal Palette Hysteresis & Sel-Out (`cozy_pixel_stabilize`, `CozyPixel.metal:316-401`):**
   - **Orphan cleanup:** On smooth skin (`> 0.45`) or hair (`> 0.50`) outside features/glasses, if a cell's index differs from all 4 cardinal neighbors and at least 3 neighbors share an index (specifically `L==R && (L==U || L==D)` or `U==D && (U==L || U==R)`), adopts the majority index to erase stray speckles.
   - **Temporal palette hysteresis:** Compares `length(curLab - prevLab)` in OKLab against a semantic deadband `mix(0.055, 0.088, max(allSkin, hair)) × (1 - 0.70·feat)`. If below deadband, holds `prevIdx` — eliminating quantization "boiling" / pixel shimmer on webcam noise while keeping eyes/lips snappy!
   - **Selective Outlining ("Sel-Out"):** Classic pixel-art technique avoiding harsh flat black "sticker" outlines by using hue-shifted darker versions of the interior color. Precomputed once per shader compile (`cozy_precompute_palettes`, `CozyPixel.metal:58-86`): for each swatch, searches swatches at least `0.06` darker in `L` (or index `0`) closest to `(max(0.10, L - 0.25), a·0.82, b·0.78 - 0.025)` — notice the **blueward `-0.025` shift** in OKLab `b`! Drawn along the outer 1-cell border of the person silhouette (`mask < 0.46 && maxNeighbor > 0.64`) using `dxSign`-corrected neighbor selection.
7. **Presentation (`cozy_pixel_present`, `CozyPixel.metal:403-424`):** Nearest-neighbor cell upscale to `1280×720`, ultra-subtle CRT scanline (`-3.2%` along bottom `20%` of each cell), and soft radial vignette (`1 - 0.14 × dot(v·(0.75, 0.90))`).

#### Verified Hex Values of All 4 Curated 32-Color Palettes (`CozyPixel.metal:4-49`)

*(Golden Hour 32 is inspired by **ENDESGA 32 / `edg32`** by ENDESGA, originally created for NYKRA and popularized on Lospec, augmented with three true neutral grays `#474654`, `#706E7A`, `#9E9CA6` so neutral shirts/walls don't color-cast.)*

- **0 — Tokyo Lo-Fi 32** (Indigo twilight, warm peach skin ramp, amber, rose, teal, cool grays):
  `#0E0F1C #181B2E #252A45 #384166 #4D5C8A #6C82B5 #94B0E0 #CCE0FF`
  `#2B1821 #4A2729 #6E3D33 #945A42 #B87854 #D69A74 #EFC09A #FBE2C8`
  `#7D3E2B #BF6936 #EB9E49 #FFDB7D #5C2238 #96364D #CF5B68 #F5989D`
  `#152E38 #23525C #3B8280 #72BFA8 #444354 #787587 #BAB5C4 #FFF9F0`

- **1 — Golden Hour 32** (ENDESGA-32-inspired + true neutral grays):
  `#181425 #262B44 #3A4466 #5A6988 #8B9BB4 #C0CBDC #FFFAF0 #3B232D`
  `#542D2D #784434 #9C5E3F #BE7C53 #D99E70 #ECC196 #F7DFC0 #BE4A2F`
  `#D77643 #F77622 #FEAE34 #FEE761 #A22633 #E43B44 #68386C #B55088`
  `#F6757A #474654 #706E7A #9E9CA6 #193C3E #2D6A4F #124E89 #28A9D6`

- **2 — Stardew Oasis 32** (Cozy botanical greens, warm wood/skin, honey gold, terracotta, slate blue):
  `#0C1714 #152922 #224034 #345E4B #4C8064 #6EA37D #98C499 #CDE3BD`
  `#291A17 #482C22 #6B432E #915D3E #B57C56 #D49F76 #ECC49C #F9E3C6`
  `#6E4A22 #A67532 #D9A94E #F5DA82 #4D2229 #82383D #B85C58 #E09284`
  `#162630 #264452 #426D7A #78A6AD #38403B #647066 #A3AD9E #F7F8EB`

- **3 — Espresso Cafe 32** (Roasted espresso, cream, terracotta, plum, dusty blue, sage):
  `#171012 #261A1D #3B282B #543A3C #735250 #96726B #BDA095 #E3D2C5`
  `#2C1816 #4B2920 #6E402E #945A3E #B87954 #D69C74 #EEC19B #FBE3CA`
  `#6B2B27 #A64538 #D96C4C #F5A66E #422130 #73384D #AB596C #DE909B`
  `#181F2E #2B384F #495C78 #7C93AD #263326 #496144 #7C946B #FFF7EB`

---

### 6.7 Preserved `all-styles` Pipelines: Spider-Print & InkManga

Documented here from branch `all-styles` (`8c02108`) so the repository's full NPR knowledge stays preserved:

- **Shared Pass 1A — Structure Tensor (`spider_structure_tensor`):**
  - *Papers:* Henry Kang, Seungyong Lee, Charles K. Chui, *"Coherent Line Drawing"*, **NPAR 2007** (Edge Tangent Flow / ETF); Jan Eric Kyprianidis and Jürgen Döllner, *"Image Abstraction by Structure Adaptive Filtering"*, **TPCG 2008** (replacing expensive iterative ETF smoothing with linear smoothing of the structure tensor).
  - Computes color Sobel gradients `g_x, g_y`, outer product `(E, F, G) = (g_x·g_x, g_x·g_y, g_y·g_y)`, `3×3` Gaussian smoothing, minor eigenvector tangent `φ = ½ atan2(2F, E − G)`, `t = (−sin φ, cos φ)`, and anisotropy `A = sqrt((E−G)² + 4F²) / (E + G)`.
  - **Shared-memory optimization:** `16×16` threadgroups cooperatively load a `20×20` halo tile into `threadgroup half rgbR/G/B[20][20]` (1.56 texture fetches/thread), compute Sobel tensors into `threadgroup float jE/jF/jG[18][18]`, then apply the `3×3` Gaussian — drastically cutting DRAM/texture-cache bandwidth.
- **Shared Pass 1B — Hybrid Flow-XDoG + Neural LineArt (`hybrid_ink_xdog`):**
  - *Paper:* Holger Winnemöller, Jan Eric Kyprianidis, Sven C. Olsen, *"XDoG: An eXtended difference-of-Gaussians compendium including advanced image stylization"*, **Computers & Graphics** 36(6), 2012 (originated NPAR 2011).
  - Evaluates a 7-tap Gaussian difference orthogonal to the tangent flow (`σ = 1.22` general / `0.88` on eyes/brows/glasses, `σ_k = 1.65·σ`, `τ = 13.5`) with noise-floor gradient gating (`gradLo = mix(0.020, 0.044, noiseN)`), suppressed on cheek skin (`0.04×`) and hair glare (`0.35×`). Fuses via `max()` with ridge-thinned *Informative Drawings* (`c0 + gain·(c0 - 0.5·(cP + cN))`).
- **8-Sector Kyprianidis Anisotropic Kuwahara (`spider_kuwahara8` / `ink_manga_kuwahara8`):**
  - *Paper:* Jan Eric Kyprianidis, Henry Kang, Jürgen Döllner, *"Image and Video Abstraction by Anisotropic Kuwahara Filtering"*, **Computer Graphics Forum (Pacific Graphics)**, 2009.
  - Adapts an elliptical disk along the structure tensor (`ecc = sqrt(1 + 0.95·A)`, smaller radius on skin/eyes) divided into 8 overlapping smooth sectors weighted inversely by variance (`1 / (1 + (290·var)^4)`), yielding painterly gouache planes without flickering hard-min artifacts.
  - **Numerical Engineering Gem — Shifted-FP16 Zero-Cancellation:** Uses a 37-tap antipodal disk (center + 18 mirrored pairs `±d`, antipodal sector mapping `k ^ 4u`, packed sparse 2-sector weights). Every tap accumulates `δ = sample − centerCol` instead of raw `sample`, eliminating catastrophic cancellation in `Var = E[δ²] − E[δ]²` under FP16 (`0.00010 MAE` vs FP32 reference, 1,024 max threads/TG).
- **Spider-Print Composite (`SpiderPrint.metal`):**
  - *Production Reference:* Sony Pictures Imageworks, *"Swing into another dimension: the making of 'Spider-Man: Into the Spider-Verse'"*, **SIGGRAPH 2019** (Production Sessions; halftone Ben-Day dots, radial RGB/CMYK print misregistration, stepped **"On Twos"** 12 FPS animation timing).
  - Features 4 universes (*Earth-1610 Brooklyn*, *Earth-65 Gwen*, *Mumbattan 70s Pulp*, *Risograph Zine*), radial CMYK print split (`0.0 px` on hero face!), 3-step graphic cel value planes, warm crimson/peach skin SSS terminator, 30° cell-centered area-preserving Ben-Day highlight dots (`r = maxR · sqrt(coverage)`), 45° hand-inked wobble hatching, Mignola/Pichelli spotting blacks, 4-plate CMYK background halftone (`15°/75°/0°/45°`), hard-stepped interior silhouette kick-light, and **28% blended ACES Filmic tone mapping** — Krzysztof Narkowicz, *"ACES Filmic Tone Mapping Curve"*, Jan 2016: `(x(2.51x + 0.03)) / (x(2.43x + 0.59) + 0.14)`.
- **InkManga Composite (`InkManga.metal`):** 4 paper/ink palettes (*Shonen Midnight*, *Seinen Crimson*, *Cyber Emerald*, *Vintage Tankobon*), luminous face paper (protected from cross-hatching), 45° cell-centered Deleter screentones, deep shadow pen cross-hatching, **albedo-anchored Sumi hair** (dark hair stays solid Sumi black with crisp flow-aligned angel-ring gloss needles; light/blonde hair uses drawn ink strands), and G-Pen hybrid ink.

---

## 7. Apple Silicon, Metal, Core ML & Zero-Copy Syphon Stack

### Zero-Copy Unified Memory Pipeline

Apple Silicon's **Unified Memory Architecture (UMA)** places CPU, GPU, Neural Engine (ANE), and video engines on one coherent physical memory pool. VibeCam keeps pixels zero-copy end-to-end wherever APIs permit:

1. **AVFoundation → CoreVideo:** `AVCaptureVideoDataOutput` sets `kCVPixelBufferPixelFormatType_32BGRA` + `kCVPixelBufferMetalCompatibilityKey: true` + `alwaysDiscardsLateVideoFrames: true` (`CaptureEngine.swift:269-273`). Frames arrive in `IOSurface`-backed buffers. Supports `.builtInWideAngleCamera`, `.external`, `.continuityCamera`, and `.deskViewCamera`, gracefully falling back `.hd1280x720 → .high → .medium`.
2. **CoreVideo → Metal:** `CVMetalTextureCacheCreateTextureFromImage` wraps camera BGRA and Vision `r8Unorm` person masks directly as `MTLTexture` views with zero byte copy.
3. **Metal Compute & TBDR Efficiency:**
   - All intermediate textures are `.storageModePrivate` (GPU-only, enabling lossless Apple Silicon bandwidth compression and zero CPU coherency overhead).
   - Fixed `16×16 = 256` threadgroups for compute dispatches (aligned cleanly with Apple GPU SIMD width 32).
   - `SceneStatsPrep` performs reduction in fast on-chip `threadgroup` memory; `outputTextures` triple-buffer without stalls.
   - **Demand-driven `MTKView`:** `enableSetNeedsDisplay = true` + `isPaused = true` avoids wasting `CVDisplayLink` wakeups at 60/120 Hz when running 12 FPS On Twos (`AppMain.swift:257-258`).
   - **Fullscreen Triangle (`DisplayBlit.metal`):** Draws 3 vertices with zero vertex buffers (`(-1,-1), (3,-1), (-1,3)`), eliminating diagonal seam quad-overshading compared to a 2-triangle quad.
4. **Live Shader Hot-Reload (`MetalRenderer.swift:292-366`):** Compiles `.metal` source strings at runtime via `device.makeLibrary(source:options:)` (prepending `Common.metal` with `#line 1 "<filename>"` for accurate compiler diagnostics!). Builds all PSOs and precomputes the `4×32` OKLab palette buffer on `shaderCompileQueue`, then atomically swaps `psoLock` only if *every* shader succeeds — broken edits keep the previous frame running cleanly.
5. **Syphon Zero-Copy Inter-Process GPU Sharing (`SyphonBridge.m`, `SyphonSink.swift`):**
   - **Lineage:** Created by Tom Butterworth (`bangnoise`) and Anton Marini (`vade`), with `SyphonMetalServer` by Maxime Touroute & Philippe Chaurand (Millumin), **BSD 2-Clause License**.
   - **Mechanism:** Shares `IOSurface` texture handles across processes directly on the GPU via `SyphonMetalServer.publishFrameTexture(_:onCommandBuffer:imageRegion:flipped:)`.
   - **SwiftPM ABI Shim:** Rather than vendoring a binary `.xcframework` inside Git, `SyphonBridge.m` declares `@protocol VCSyphonMetalServerAPI` matching `SyphonMetalServer.h` and dynamically loads `Syphon.framework` at runtime via `NSBundle` + `NSClassFromString`, searching: (1) `VIBECAM_SYPHON_FRAMEWORK`, (2) `Bundle.main.privateFrameworksPath/Syphon.framework`, (3) `/Applications/OBS.app/Contents/Frameworks/Syphon.framework`.
   - **Syphon vs `CMIOExtension` Virtual Camera:** Syphon is zero-copy, requires no System Extension entitlements/code-signing notarization, and supports OBS natively with near-zero latency. A macOS **`CMIOExtension`** (CoreMediaIO System Extension, replacing deprecated DAL plugins) would additionally expose VibeCam directly to Zoom/Meet/Discord/browsers—at the cost of Apple Developer Program signing, provisioning profiles, and extension installation UX.

---

## 8. Observed Code Details, Discrepancies & Subtle Caveats

Accurate audit findings observed directly in the repository (documented as-is; none modified):

| Location | Observation / Discrepancy | Technical Impact |
| :--- | :--- | :--- |
| `README.md:39` vs `VisionEngine.swift:163` | README states `VNDetectFaceRectangles (~0.8 ms)`. Live code runs `VNDetectFaceLandmarksRequest` (`.constellation76Points`, `~1.5 ms`). | Minor doc drift from commit `264de79`. |
| `README.md:40` vs `FaceParsingEngine.swift:88` & `model.espresso.net` | README states `.cpuAndGPU` and `GPU Softmax (0.1 ms)`. Live code tries `.all` first (with `.cpuAndGPU` NaN fallback), and the cached `FaceParsing.mlmodelc` ends in `topk` (`argmax_out`), so runtime hits `isArgmaxed = 1` (hard classes), not 19-ch soft logits. | Soft-probability feathering comes solely from `face_parse_feather_dual` until a logits-output `.mlpackage` is used. |
| `README.md:17` vs `assets/` | README embeds `assets/cozypixel.png`, but `assets/` is currently empty. | Broken image link in README. |
| `DepthEngine.swift:131` | `VTPixelTransferSessionTransferImage` stretches `1280×720` (16:9) directly into `504×504` (1:1). | Non-uniform aspect ratio fed to DA3-Small (slightly vertically stretched geometry); UV remapping cancels spatial misalignment, though letterbox/crop preserves true lens intrinsics better. |
| `DepthEngine.swift:140` vs `model.mil` | DA3-Small MIL graph outputs both `depth` and `confidence` (`exp(ch1) + 1.0`). Only `depth` is read. | Unused reliability map that could gate noisy depth edges/normals. |
| `CozyPixel.metal:175` | `cozy_pixel_cells` binds `constant ScenePhotometry& stats [[buffer(3)]]` but does not reference `stats` inside the kernel body. | Benign dead binding; all photometry currently acts upstream in `PortraitPrep.metal`. |
| `CozyPixel.metal:394` | Sel-Out picks `interiorGid` color from `cellRawTex` (pre-hysteresis) instead of stabilized history, while `cellPrevTex.a` stores post-Sel-Out index. | Avoids read-write race in single pass; minor nuance where outline color can lead/lag hysteresis by 1 frame. |
| `VisionEngine.swift:56-102` | `FaceBoxTracker` computes 1€ cutoff from raw instantaneous speed `hypot(dx, dy)/dt` without the canonical secondary derivative low-pass filter (`dCutoff`). | Slightly noisier adaptive cutoff responsiveness than full Casiez et al. (2012); very simple & fast. |
| `VisionEngine.swift:215` | Eye openness approximates EAR via axis-aligned eye bbox height/width instead of the 6-point Euclidean diagonal formula of Soukupová & Čech (2016). | Slightly sensitive to heavy head roll. |
| `Common.metal:148-154` | `srgbToLinear` / `linearToSrgb` use `pow(c, 2.2)` / `pow(c, 1/2.2)` rather than piecewise IEC 61966-2-1 (`c/12.92` toe). | Standard real-time GPU shortcut; negligible perceptual difference except extreme deep shadows (`< 0.04`). |
| `FaceParsingEngine.swift:217-225` | Copies `MLMultiArray` into `logitsBuffer` via `memcpy` (even on UMA), and `DepthEngine.swift:180` uses `MTLTexture.replace` + FP32→FP16 CPU fallback loop if needed. | Tiny cost for 256 KB (`argmax`) or 504 KB (`depth`), though `IOSurface`/direct `MTLBuffer` wrapping could eliminate even this copy. |
| `SceneStatsPrep.metal:129` | Field `lightingMeta.w` is commented `sceneP85OkL` in `Common.metal:44` but stores `clamp(sceneL + brightFrac × 0.25, 0.25, 0.95)` (a heuristic proxy, not an actual sorted 85th percentile). | Works as intended for backlight awareness; naming caveat. |
| `Models/` leftover files | `LineArt_512x288.mlpackage`/`.mlmodelc` and `sk_model.pth` remain cached locally even though `main` no longer uses them. | Safe (gitignored); needed only when switching to `all-styles`. |

---

## 9. Related Research, Alternatives & Future Directions

- **Optimization-Based Pixel Art:** Timothy Gerstner, Doug DeCarlo, Marc Alexa, Adam Finkelstein, Yotam Gingold, Andrew Nealen, *"Pixelated Image Abstraction"*, **NPAR 2012** (and *Computers & Graphics*, 2013 with user constraints) — jointly optimizes superpixel mapping and reduced palette. Far too slow for real-time webcam video directly, yet its superpixel/palette principles inspire future GPU-friendly **SLIC/k-centroid** CozyPixel modes (similar to PixelOE's `k-centroid` downscaler).
- **Temporally Consistent Monocular Depth:** Sili Chen et al. (ByteDance), *"Video Depth Anything: Consistent Depth Estimation for Super-Long Videos"*, **CVPR 2025** (`arXiv:2501.12375`) — adds a lightweight spatial-temporal head & temporal gradient matching loss on top of Depth Anything V2. Could replace DA3-Small's per-frame flicker when 3D depth relighting is active.
- **Blind Video Temporal Consistency:** Wei-Sheng Lai, Jia-Bin Huang, Oliver Wang, Eli Shechtman, Ersin Yumer, Ming-Hsuan Yang, *"Learning Blind Video Temporal Consistency"*, **ECCV 2018** (`arXiv:1808.00449`) — recurrent flow-free temporal stabilizer for frame-by-frame stylization; conceptual benchmark against VibeCam's zero-cost OKLab hysteresis deadband + mask EMA.
- **Motion-Vector-Aware Temporal Stabilization:** Combining optical flow or sparse face-landmark displacement `(Δu, Δv)` to warp `cellPrevTex` before hysteresis checking would preserve stability even during gentle head swaying (currently hysteresis checks the same stationary screen cell `cellGid`).
- **Face Parsing Alternatives:** **BiSeNet V2** (Yu et al., IJCV 2021, `arXiv:2004.02147`) with Detail/Semantic branches & Guided Aggregation Layer, **SegFormer**, or **MediaPipe Face Landmarker / Selfie Multiclass** — plus exporting `zllrunning/face-parsing.PyTorch` *without* the trailing `topk` layer to actually unlock the 19-channel soft-logit GPU softmax already written in `FaceParsePrep.metal`!
- **Better Color Constancy:** **Grey-Edge** (van de Weijer, Gevers, Gijsenij, IEEE TIP 2007) generalizes Shades-of-Gray to image derivatives (edges) — less biased by large single-color walls or sweaters.
- **Confidence-Weighted DA3 Normals:** Consuming DA3-Small's already-computed `confidence` output tensor to soften or fade depth normals/cliffs on uncertain glass, hair wisps, or low-texture walls.
- **Aspect-Preserving DA3 Input:** Center-cropping or letterboxing `1280×720` into `504×504` (or exporting a native 16:9 `504×280` / `518×294` DA3-Small graph!) to preserve true facial aspect ratio and cut ViT token count roughly in half (`36×20 = 720` vs `1,296` tokens — huge attention speedup!).
- **Universal Virtual Camera Delivery:** Adding an optional macOS **`CMIOExtension`** target alongside Syphon so Zoom, Google Meet, Discord, and browsers can consume VibeCam directly without OBS.
- **Modern Pixel-Art Upscaling & Presentation:** Optional crisp-pixel shader scaling, adaptive sub-pixel grid anti-aliasing, CRT curvature/phosphor masks, or **MetalFX** upscaling for high-DPI Retina displays.
- **CIECAM16 / Oklch Palette Synthesis:** Dynamic palette extraction (e.g., GPU k-means / median cut over the user's real shirt/room in OKLab) to harmonize custom palettes automatically alongside the 4 curated palettes.

---

## 10. Licensing SBOM & Complete Bibliography

### Open-Source & Commercial-Stream License SBOM

| Component | License | Commercial / Monetized Use | Source |
| :--- | :--- | :--- | :--- |
| **VibeCam** | MIT | Yes | This repository |
| **BiSeNet 19-Class FaceParsing** | MIT | Yes | `zllrunning/face-parsing.PyTorch` / `mlboydaisuke/coreml-zoo` |
| **Depth Anything 3 Small** *(optional)* | Apache-2.0 | Yes *(Large/Giant are CC BY-NC 4.0)* | `ByteDance-Seed/Depth-Anything-3` / `mlboydaisuke/coreml-zoo` |
| **PixelOE Outline Expansion** | Apache-2.0 | Yes (clean-room Metal port) | `KohakuBlueleaf/PixelOE` |
| **Informative Drawings (`all-styles`)** | MIT | Yes | `carolineec/informative-drawings` / `lllyasviel/Annotators` |
| **Syphon Framework** | BSD 2-Clause | Yes | `Syphon/Syphon-Framework` / `obsproject/obs-deps` |

### Key Papers, Specifications & Primary Sources

1. **Yu, C., Wang, J., Peng, C., Gao, C., Yu, G., & Sang, N. (2018).** *BiSeNet: Bilateral Segmentation Network for Real-time Semantic Segmentation.* ECCV 2018. `arXiv:1808.00897`.
2. **Yu, C., Gao, C., Wang, J., Yu, G., Shen, C., & Sang, N. (2021).** *BiSeNet V2: Bilateral Network with Guided Aggregation for Real-Time Semantic Segmentation.* IJCV 2021. `arXiv:2004.02147`.
3. **Lee, C.-H., Liu, Z., Wu, L., & Luo, P. (2020).** *MaskGAN: Towards Diverse and Interactive Facial Image Manipulation* (introduces CelebAMask-HQ). CVPR 2020. `arXiv:1907.11922`.
4. **Lin, H., Chen, S., Liew, J. H., Chen, D. Y., Li, Z., Shi, G., Feng, J., & Kang, B. (2025).** *Depth Anything 3: Recovering the Visual Space from Any Views.* ByteDance Seed. `arXiv:2511.10647`.
5. **Yang, L., Kang, B., Huang, Z., Xu, X., Feng, J., & Zhao, H. (2024).** *Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data.* CVPR 2024.
6. **Yang, L., Kang, B., Huang, Z., Zhao, Z., Xu, X., Feng, J., & Zhao, H. (2024).** *Depth Anything V2.* NeurIPS 2024.
7. **Chen, S., Guo, H., Zhu, S., Zhang, F., Huang, Z., Feng, J., & Kang, B. (2025).** *Video Depth Anything: Consistent Depth Estimation for Super-Long Videos.* CVPR 2025. `arXiv:2501.12375`.
8. **Oquab, M. et al. (2023).** *DINOv2: Learning Robust Visual Features without Supervision.* Meta AI. `arXiv:2304.07193`.
9. **Ranftl, R., Bochkovskiy, A., & Koltun, V. (2021).** *Vision Transformers for Dense Prediction (DPT).* ICCV 2021.
10. **Chan, C., Durand, F., & Isola, P. (2022).** *Learning to Generate Line Drawings that Convey Geometry and Semantics (Informative Drawings).* CVPR 2022. `arXiv:2203.12691`.
11. **Yeh, S.-Y. (`KohakuBlueleaf`).** *PixelOE: Detail-Oriented Pixelization based on Contrast-Aware Outline Expansion.* Apache-2.0. https://github.com/KohakuBlueleaf/PixelOE
12. **Ottosson, B. (2020).** *A perceptual color space for image processing (Oklab).* https://bottosson.github.io/posts/oklab/
13. **Finlayson, G. D., & Trezzi, E. (2004).** *Shades of Gray and Colour Constancy.* 12th Color Imaging Conference (CIC), 2004.
14. **Guo, X., Li, Y., & Ling, H. (2017).** *LIME: Low-Light Image Enhancement via Illumination Map Estimation.* IEEE TIP. DOI: `10.1109/TIP.2016.2639450`.
15. **Tomasi, C., & Manduchi, R. (1998).** *Bilateral Filtering for Gray and Color Images.* ICCV 1998.
16. **Pham, T. Q., & van Vliet, L. J. (2005).** *Separable Bilateral Filtering for Fast Video Preprocessing.* IEEE ICME 2005.
17. **Casiez, G., Roussel, N., & Vogel, D. (2012).** *1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems.* ACM CHI 2012.
18. **Soukupová, T., & Čech, J. (2016).** *Real-Time Eye Blink Detection using Facial Landmarks.* CVWW 2016.
19. **Bayer, B. E. (1973).** *An optimum method for two-level rendition of continuous-tone pictures.* IEEE ICC 1973.
20. **Gerstner, T., DeCarlo, D., Alexa, M., Finkelstein, A., Gingold, Y., & Nealen, A. (2012).** *Pixelated Image Abstraction.* NPAR 2012 (*Computers & Graphics*, 2013).
21. **Kang, H., Lee, S., & Chui, C. K. (2007).** *Coherent Line Drawing.* NPAR 2007.
22. **Kyprianidis, J. E., & Döllner, J. (2008).** *Image Abstraction by Structure Adaptive Filtering.* TPCG 2008.
23. **Kyprianidis, J. E., Kang, H., & Döllner, J. (2009).** *Image and Video Abstraction by Anisotropic Kuwahara Filtering.* Computer Graphics Forum (Pacific Graphics) 2009.
24. **Winnemöller, H., Kyprianidis, J. E., & Olsen, S. C. (2012).** *XDoG: An eXtended difference-of-Gaussians compendium including advanced image stylization.* Computers & Graphics 36(6), pp. 740–753.
25. **Sony Pictures Imageworks (2019).** *Swing into another dimension: the making of 'Spider-Man: Into the Spider-Verse'.* SIGGRAPH 2019 Production Sessions.
26. **Narkowicz, K. (2016).** *ACES Filmic Tone Mapping Curve.* https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/
27. **Lai, W.-S., Huang, J.-B., Wang, O., Shechtman, E., Yumer, E., & Yang, M.-H. (2018).** *Learning Blind Video Temporal Consistency.* ECCV 2018. `arXiv:1808.00449`.
28. **ENDESGA.** *ENDESGA 32 Palette.* https://lospec.com/palette-list/endesga-32
29. **Majima, D. (`mlboydaisuke`).** *Core ML Model Zoo.* https://huggingface.co/mlboydaisuke/coreml-zoo
30. **Syphon Project.** *Syphon Framework (`SyphonMetalServer`).* https://syphon.info/
31. **Apple Developer Documentation.** *Metal Programming Guide*, *Core ML / MLProgram*, *Vision Framework (`VNDetectFaceLandmarksRequest`, `VNGeneratePersonSegmentationRequest`)*, *Core Video (`CVMetalTextureCache`)*, *CoreMediaIO (`CMIOExtension`)*.

---

## 11. Shipped Audit Resolutions & Verified Apple M5 Benchmarks

Following the Section 8 audit and an independent multi-agent code review, the following upgrades were implemented, numerically verified, and benchmarked on **Apple M5 (macOS 27.2.1, Swift 6.4.2, `coremltools 9.0`)**:

| Component | Before | After (Shipped) | Verified Result |
| :--- | :--- | :--- | :--- |
| **BiSeNet FaceParsing** | `51 MB` Espresso (`topk` `argmax_out`), `1 MB` hard classes; crashed on `.all`/`.cpuAndANE` (`error code: -1`); `16.27 ms` GPU fallback | `25 MB` `MLProgram` FP16 (`FaceParsing_logits64`), aux heads + `topk` + `8×` upsample stripped, **`[1, 19, 64, 64]` = `155.6 KB` soft logits**, exact `align_corners=True` bilinear upsample + softmax in `FaceParsePrep.metal` | **`1.82 ms` median ANE (`8.9×` faster)**; `100.00%` argmax parity vs PyTorch FP32 (`mean_abs=0.00357`), `99.99%` vs legacy Espresso; SHA-256 verified reproducible export |
| **DA3-Small (optional)** | `66 MB` `504×504` squashed (1,296 tokens), `43.53 ms` / `7,154 ms` load on `.all` (`19.06 ms` `.cpuAndGPU`), `confidence` ignored | `57 MB` native 16:9 `504×280` (720 tokens, `1.2%` off 16:9), unused `DualDPT` aux ray branches stripped, `.cpuAndGPU` default, **`confidence` wired into `depth_to_normals`** (`smoothstep(1.08, 1.65, conf)`) | **`9.90 ms` median / `175 ms` load (`4.4×` faster than old `.all`, `1.93×` faster than old `.cpuAndGPU`)**; `r=0.999998` depth & `r=0.999996` conf parity; macOS 14 matched macOS 15 fused SDPA (`9.96 ms`) |
| **sRGB → OKLab** | `pow(2.2)` / `pow(1/2.2)` (`-0.059` OKLab crush in dark hair/shadows) | Branchless IEC 61966-2-1 (`select()` piecewise linear toe) in `Common.metal` | Round-trip err `1.11e-16`; fixes Espresso Cafe 32 `[15]` `#FBE3CA` Sel-Out pairing (`#7C93AD` blue → `#BDA095` warm taupe) |
| **`VisionEngine.swift`** | Unsmoothed 1€ derivative, `leftEye`-only speed, frame-count holdover (`20` frames), axis-aligned bbox EAR | Canonical `OneEuroFilter` + coupled `OneEuro2D` (`dCutoff=1.0 Hz`, safe `dt` clamp), independent eyes, time-based `0.85 s` holdover, roll-invariant oriented EAR (6-pt & 8-pt), pinned `VNDetectFaceLandmarksRequestRevision3` | `3.2×` stationary jitter reduction (`0.004→0.00124`); `0.7993/0.8000` step response in 250 ms; `< 1e-4` EAR invariance across `0°–72°` roll |
| **Metal & Core ML Safety** | `sceneP85OkL` naming mismatch, unguarded logit `NaN`/`Inf`, linear `isOutputFinite` | Comment renamed `sceneBrightProxy`, `NaN`/`Inf` sanitization in `readElementSafe` + `invSum`, full per-dim stride/overflow guards in `DepthEngine`/`FaceParsingEngine`/`CoreMLModelCache`, atomic `.mlmodelc`/`.mlpackage` replacement | **All 12 Metal compute kernels** at `maxTG=1024`, `simd=32`; `1.67 ms` (`5 px`) → **`1.89 ms` (`4 px` default)** median total GPU at `1280×720` (`921,600/921,600` non-zero pixels) |
| **Docs & Reproducibility** | `README.md` drifted from live code; broken `assets/cozypixel.png` tag; unpinned DA3 export | `README.md` synced to live architecture & M5 benchmarks; `fetch_da3.sh` pinned to DA3 commit `3d835ec1a580` + SHA-256 + `uv`/`pip` fallback; `fetch_faceparsing.sh` SHA-256 verified | `swift build -c release`, `bash -n`, `py_compile`, Vision tests, and E2E GPU suite all green |

---

## 12. Real-Frame CozyPixel Visual Polish & Inclusive Hardening

Evaluated directly on clean 16:9 low-light camera frames (with macOS `Edge Light` + `Studio Light` ON, red curtain, cream wall, pale pink polo, and raised hand), plus synthetic Fitzpatrick I–VI, shirt, iris, glasses, and silver-hair test harnesses, followed by a second independent code audit:

- **Low-Chroma Shades-of-Gray AWB (`SceneStatsPrep.metal`):** Excludes strongly chromatic room props (`wWB = 1 - smoothstep(0.055, 0.140, okC)`), clamps `rawGain` to `[0.91, 1.09]`, and mixes at `25%` (`[0.9775, 1.0225]` effective), fixing a `-9% R / +11% B` red-curtain cast that cooled skin into Espresso Cafe 32's mauve wall ramp `[5] #96726B`.
- **Foreground Skin Continuity & Inclusive Protection (`Common.metal`, `PortraitPrep.metal`, `CozyPixel.metal`):** Added `evalFgSkinPrior` (gated strictly to `roomSplit != 0u`, aligned to post-LIME/post-gamma `expectedSkinOkL` so hands/wrists/lower neck stay warm across `lightLift`, evaluated *before* `roomTint` so thin finger edges resist blue tinting, and tightened against rose/pink/khaki cloth). Added relative `grayOnSkin`/`desatDef`/`mauveShift`/`magentaOnSkin` penalties inclusive down to dim Fitzpatrick VI (`#4B2920` on Espresso instead of mauve `#3B282B`).
- **Room Ramps, Shirts & Dithering (`CozyPixel.metal`):** Re-tuned Golden Hour `(0.68, 0.72, 1.28)` and Stardew `(0.66, 1.12, 0.86)` `roomTint` to eliminate tie-breaker wall blotches; gated DA3 relief sculpting to confident foreground subjects (eliminating flat-wall concentric rings); added `pastelSplitPen` so pale pink/neutral shirts stay cohesive across shoulders; scoped 3-of-4 orphan cleanup strictly to foreground cells (or parsed skin/hair when `roomSplit == 0u`) to preserve smooth 4×4 ordered Bayer gradients on walls.
- **Hair, Eyes, Glasses & MSL Spec Cleanliness (`SceneStatsPrep.metal`, `PortraitPrep.metal`, `FaceParsePrep.metal`, `CozyPixel.metal`):** Changed hair weighting from `exp(-5.0 * okL)` to `exp(-2.8 * okL)` with `hairConf = clamp(hairW / 0.50, 0, 1)` and gated glare compression on `hasHairStats` so sparse blonde/silver hair never crushes dark (`silver -> (223, 223, 228)`). Added chroma + glasses guards to eye sclera neutralization and `eyePen` so blue/green irises stay vivid. Tightened `backlightDeficit` so deep Fitzpatrick VI faces against bright walls are not over-bleached. Replaced all inverted `smoothstep(hi, lo, x)` calls with `1.0f - smoothstep(lo, hi, x)` (`0` remaining across all `.metal` files).
- **Default Pixel Size (`SharedTypes.swift`, `AppMain.swift`):** Updated default `pixelSize` from `5.0` → **`4.0`** (`320×180` cells at `720p`, bounded finite `3.0...10.0` from `UserDefaults`) — visibly sharper eyes/lips/brows while keeping authentic pixel art (`1.89 ms` median total GPU across all 10 passes).
- **Verification:** `swift build -c release` (`18.56 s`), `test_gpu_e2e` (5/5 pass, `1.91 ms` median, `1.92 ms` p95), `check_metal` (12/12 `maxTG=1024`, `simd=32`), `test_vision` (5/5 pass), and `test_audit_edges` (silver hair, blue iris, green iris, Espresso Fitz VI cool/dim all pass). Note: live interactive webcam/OBS Syphon testing should be re-checked manually in-app (recommended with `Studio Light OFF` + `Edge Light ON` and `Pixel Size = 4 px`).
- **Live Recording #2 Follow-up (`8.06.30 AM`):** Caught two bright-palm Edge-Light cutouts (`L_palm okL=0.713`, `R_palm okL=0.764` vs cheek `0.499` at identical OKLab hue `39.4°–40.0°` turning Stardew `#A3AD9E` gray-sage), a subtle cool seam on the lower lip (`fm.lips` lacked `coolSwatch` protection), and dark backlit ceiling silhouettes (`sceneL - skinLab.x = 0.320`, just under `0.340`). Fixed via a tight-chroma + OKLab hue-aligned palm extension in `evalFgSkinPrior` (`palmHueGate` `0.92..0.985`, `palmChromaTight` `0.022..0.036`, `lGatePalm` up to `min(0.90, refL + 0.38)` — verified `1.000` on `L_palm`/`R_palm` and `0.000` on pink/white/khaki/green shirts, cream walls, and blue phone), `lipPen` in `CozyPixel.metal`, and `backlightDeficit` onset `0.28` (`-0.22`) in `SceneStatsPrep.metal`. Verified across all 4 palettes and `raw42`/`raw60` live crops.
- **Model Evaluation & Shipped `VNDetectHumanHandPoseRequest` Hand-Capsule SDF:** Benchmarked MediaPipe `selfie_multiclass_256x256` (`15.6 MB`, `10.0 ms` CPU — failed on spread fingers and misclassified bright left palm as `clothes`), `SCI` CVPR 2022 (`258` params — washed out indoor webcams raw, designed for dark-night photography), and Apple's built-in `VNDetectHumanHandPoseRequest` (`0 MB` extra, locked `63/63` joints across `raw_hand` `5.06 ms` and `raw42` two-hands `7.73 ms`, `3.81 ms` with 0 hands). Shipped parallel `handQueue` detection (`HandPoseData` 208B, `HandMaskUniforms` 432B) + winding-independent 6-vertex `sdPolygon` palm SDF with occluded-knuckle fan fallback, snug tapered finger/nail capsules, `evalHandGeo`/`gateHandMask` factored reuse, pre-scaling validity flags, and `segGate` (`0.18..0.48`) + non-cool-object guard (`nonHeldObj`) in `Common.metal`, `PortraitPrep.metal`, and `CozyPixel.metal`. Eliminated nail caps, bright-palm gray patches, and wall bleed across all 4 palettes and both waving-hand test frames.
- **Live Recording #3 (`2.04.51 PM`) Side-Light, Lip Highlight & Back-Turned Fixes (`v14`):** Confirmed live `FaceParsing_logits64` (`3.6 ms` cold), `DA3-Small 504×280` (`22.0 ms` cold), and clean HandPose hand/finger/nail rendering on Stardew `4 px`. Fixed three issues on strong cool afternoon window side-light + macOS `Studio Light` ON (`raw_rec3_side.png`): (1) tapered positive `faceSculpt` highlight boost above `lumaPre 0.50..0.72`, tightened `coolGlare` ratio `0.52→0.72` in `PortraitPrep.metal`, and added `windowBleachGuard` + `warmRefSkin`-gated `skinWarmExpect`/`grayDiffGate` on `realSkinMask` in `CozyPixel.metal` (restoring warm cohesive cheeks across Espresso/Tokyo/Stardew); (2) relaxed `chromaPen` `neutralGuard` on glossy lip highlights (`lipMargin = smoothstep(0.08, 0.45, fm.lips)`) and raised `lipPen` `0.10→0.22` (removing the cool lavender/cyan mouth-corner dot caused by `chromaPen` crushing warm lip swatches when `fm.lips=0.60..0.81` had `pixC=0.022`); (3) gated `fgSkinPrior`/`fgSkinLike` off when `hasFaceParse == 0 || faceParseFade <= 0.25` (back-turned safety) and dialed back heuristic `fgSkinPrior`/`fgSkinLike` influence (`0.35×` in `PortraitPrep.metal` + gated `lab.yz` clamp to `realPrepSkin`; `skinHueGuard` `0.25×` and `pastelCloth` `0.35×` in `CozyPixel.metal`) so blush-pink shirts matching `skinStats` stop turning skin-orange while semantic `handMask` continues protecting hands/wrists. Solo verification: `swift build -c release` (`18.51 s`), `test_gpu_e2e` (5/5, `min=1.92 ms`, `med=1.93 ms`, `p95=2.18 ms`), `check_metal` (12/12 `maxTG=1024`, `simd=32`), `test_vision` (5/5), `test_audit_edges` (4/4), and `0` inverted numeric `smoothstep`.
- **Live Recording #4 (`2.27.34 PM`) Motion-Hysteresis Ghosting, Espresso Blue Doorway & Dark-Hair Sun Glare (`v15`):** Confirmed live `Studio Light OFF` + `Pixel 4px` close-up (`f_020`), thumbs-up (`f_024`), blush-cream shirt, and zero mouth-corner cyan dot (`DA3-Small` `21.3 ms` cold, `FaceParsing_logits64` `9.0 ms` cold). Found and fixed three live issues: (1) `cozy_pixel_stabilize`'s Euclidean `deadband = 0.088` froze 13 neutral→skin transitions across all 4 palettes (7 in Espresso alone, e.g. `[4]→[10]=0.060`, `[5]→[11]=0.073`), leaving stale mauve-gray streaks on moving cheeks/chin/neck (`f_015`, `f_024`) — replaced with chroma-weighted hysteresis `sqrt(dL² + (dC × 2.4)²)` and `deadband = 0.045..0.060` (`test_hysteresis` 10/10 pass); (2) Espresso's cool `roomTint = (0.84, 0.78, 0.96)` pushed bright cool doorways into steel-blue `[26] #485C78` (`f_012`, `f_018`) — retuned to `(0.90, 0.78, 0.84)` (swept so cool/white/cream walls and bright doorways stay on Espresso wall ramp `[3..5]`, 0 blues); (3) tightened direct-sun hair glare-knee compression strictly for dark hair (`hairBaseOkL < 0.36`, `glareKnee = min(0.40, hairBaseOkL + 0.11)`, `compK = 10.0`) in `PortraitPrep.metal`, keeping silver/blonde untouched (`SilverHair (223, 223, 228)`). Solo verification: `swift build -c release` (`18.79 s`), `test_gpu_e2e` (5/5, `min=1.92 ms`, `med=1.92 ms`, `p95=2.20 ms`), `check_metal` (12/12 `maxTG=1024`, `simd=32`), `test_vision` (5/5), `test_audit_edges` (4/4), `test_hysteresis` (10/10), `0` inverted numeric `smoothstep`.
