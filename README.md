# VibeCam

**The camera you never have to get ready for.**

VibeCam is a native **Swift + Metal + Core ML** macOS camera engine for Apple Silicon that turns you *and your real room* into cohesive, flattering, stylized art worlds in real time—enhancing how you look while preserving recognizable identity, with zero cloud GPU bills.

Built to run cool on a **fanless 16 GB MacBook Air** alongside OBS, VS Code, and browser tabs, streaming zero-copy GPU frames straight into OBS via **Syphon** even when the preview window is closed to the menu bar.

---

## Focus: CozyPixel

This `main` branch focuses exclusively on perfecting **CozyPixel** — an indie-game pixel-art world engine with 32-color OKLab palettes, PixelOE outline expansion, selective outlining ("Sel-Out"), adaptive scene photometry (AWB / LIME / glare control), and temporal palette hysteresis.

*(The previous 3-style version including **Spider-Print** and **InkManga** is preserved on the `all-styles` branch.)*

<!-- Add a real capture at assets/cozypixel.png and uncomment:
![CozyPixel](assets/cozypixel.png)
-->

---

## Why VibeCam

* **Flattering by design:** Built to make you look polished and slightly better than real life while keeping your recognizable identity and personality—open to any technique (image-space grading, portrait enhancement, face-aware stylization, and future mesh/hybrid approaches) that serves that goal.
* **Natural occlusion handling:** Cover your mouth, drink coffee, lean back, or look sideways—frame-locked global + semantic processing keeps face, hands, clothes, and room cohesive.
* **Frame-locked `0.0 ms` mask drift:** Vision and 19-class face parsing execute in parallel synchronously on the exact rendered camera buffer—no trailing outline halos when you move.
* **Headless Menu Bar mode:** Close the Preview window (`Cmd+W` / red `X`) to pause preview rendering completely while Syphon keeps feeding OBS silently in the background.

---

## Architecture

```text
[1280×720 BGRA Webcam] ──► AVFoundation (zero-copy IOSurface / CVMetalTextureCache)
                                 │
              ┌──────────────────┴──────────────────┐  Clock-gated (12fps "On Twos" or 30fps)
              ▼ (Parallel Frame-Locked Stage — 0.0 ms spatial drift)
   • VNDetectFaceLandmarksRequest (76-pt, Rev 3) ──► 1:1 Square CoreImage Portrait Crop (512×512)
   • 19-Class BiSeNet FaceParsing (MIT MLProgram FP16, ANE) ──► 64×64 Logits → GPU Bilinear + Softmax
   • VNGeneratePersonSegmentation (.balanced ANE) ──► Full-body silhouette mask
   • VNDetectHumanHandPoseRequest (21-pt × 2 hands, ANE) ──► Tapered hand-capsule SDF mask
   • Optional: Depth Anything 3 Small (Apache-2.0 504×280 MLProgram, .cpuAndGPU) ──► Confidence-Weighted 3D Normals
                                 │
                                 ▼ (Metal GPU Compute)
   Pass 0: SceneStatsPrep.metal + PortraitPrep.metal ──► AWB / LIME / Frequency Separation
   Pass 1+: CozyPixel.metal ──► PixelOE prep → 32-color OKLab cells → Temporal Sel-Out → Present
                                 │
                     ┌───────────┴───────────┐
                     ▼                       ▼
         [Zero-Copy SyphonServer]     [MTKView Preview]
          (OBS Syphon Client)       (Paused when closed)
```

### Verified Apple Silicon Performance (16 GB MacBook Air M5, macOS 27.2)
* **19-Class BiSeNet FaceParsing (`FaceParsing_logits64`, `512×512 → [1,19,64,64]` FP16, `.cpuAndNeuralEngine`):** `1.82 ms` median (`1.92 ms` p95) — `8.9×` faster than the legacy `512×512` Espresso `argmax_out` model (`16.27 ms` GPU fallback)
* **Optional Depth Anything 3 Small (`504×280` native 16:9 `MLProgram` FP16, `.cpuAndGPU`):** `9.90 ms` median (`10.45 ms` p95, `175 ms` load) — `4.4×` faster than the legacy `504×504` `.all` config (`43.53 ms`, `7.15 s` load)
* **All Metal Compute Kernels:** `1024` max threads/threadgroup, `simd=32`, exact IEC 61966-2-1 sRGB → OKLab (`1.89 ms` median total GPU across all 10 passes at `1280×720`, default `pixelSize = 4`)

---

## Quick Start (1 Command)

### Requirements
* Apple Silicon Mac (M1 – M5) running **macOS 14+**
* Xcode Command Line Tools (`xcode-select --install`)

### Build & Run
```bash
git clone https://github.com/TanishkBansode/VibeCam.git
cd VibeCam
./scripts/run.sh
```
On first run, `run.sh` automatically fetches:
1. Universal `arm64` `Syphon.framework` (BSD-2)
2. MIT 19-class `FaceParsing_logits64.mlpackage` (25 MB Core ML `MLProgram`, exported from `79999_iter.pth`)

All downloads and compiled `.mlmodelc` artifacts are cached locally under `Frameworks/` and `Models/`—subsequent launches start in under a second.

*(Optional 3D normal relighting: run `./scripts/fetch_da3.sh` once to cache Apache-2.0 native 16:9 `DepthAnythingV3_small_504x280.mlpackage` and toggle it anytime with **`D`**.)*

---

## 30-Second OBS Studio Setup (Zero-Copy Syphon)

1. Launch VibeCam (`./scripts/run.sh`).
2. Open **OBS Studio** → click **`+`** under Sources → choose **`Syphon Client`** → select **`[VibeCam] VibeCam`**.
3. Verify VibeCam's status indicator flips to green **`OBS Live`**.
4. Close the VibeCam Preview window (`Cmd+W` or red `X`)—it stays in your macOS **Menu Bar** and keeps feeding OBS at zero preview GPU cost.
5. **Pro Privacy Tip:** In **macOS System Settings → Privacy & Security → Camera**, you can **revoke Camera permission from OBS Studio**. Only VibeCam touches your camera, making accidental raw-camera leaks in OBS OS-level impossible.

---

## Keyboard Shortcuts

| Key | Action |
| :---: | :--- |
| `P` | Cycle 4 curated 32-color CozyPixel palettes (*Tokyo Lo-Fi 32*, *Golden Hour 32*, *Stardew Oasis 32*, *Espresso Cafe 32*) |
| `T` | Toggle **On Twos (12 FPS)** stepped animation vs. smooth 30 FPS |
| `B` | Toggle **Room Split** background balance |
| `D` | Toggle optional **3D Depth (`DA3-Small`)** normal relighting |
| `M` | Toggle camera mirror |
| `H` | Hide / show floating HUD |
| `R` | **Live hot-reload** all `.metal` shaders from `Sources/VibeCam/Shaders/` without restarting |
| `Cmd+W` | Hide Preview window to Menu Bar (keeps streaming to OBS) |
| `Cmd+Q` | Quit VibeCam cleanly |

---

## Open-Source & Monetized-Stream License SBOM

Every dependency and model weight in VibeCam is permissively licensed and safe for both open-source redistribution and monetized Twitch/YouTube streams:

| Component | License | Source |
| :--- | :--- | :--- |
| **VibeCam** | MIT | This repository |
| **BiSeNet 19-Class FaceParsing** | MIT | `zllrunning/face-parsing.PyTorch` / `mlboydaisuke/coreml-zoo` |
| **Depth Anything 3 Small** *(optional)* | Apache-2.0 | ByteDance Seed / `mlboydaisuke/coreml-zoo` |
| **PixelOE Outline Expansion** | Apache-2.0 | `KohakuBlueleaf/PixelOE` (clean-room Metal port) |
| **Syphon Framework** | BSD 2-Clause | `Syphon/Syphon-Framework` / `obsproject/obs-deps` |
