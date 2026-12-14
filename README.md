# VibeCam

**The camera you never have to get ready for.**

VibeCam is a native **Swift + Metal + Core ML** macOS camera engine for Apple Silicon that turns you *and your real room* into cohesive, flattering, pseudo-anonymous art worlds in real time—with zero VTuber clichés, zero AR face-mesh glitches, and zero cloud GPU bills.

Built to run cool on a **fanless 16 GB MacBook Air** alongside OBS, VS Code, and browser tabs, streaming zero-copy GPU frames straight into OBS via **Syphon** even when the preview window is closed to the menu bar.

---

## The 3 Flagship Art Worlds

| `[1] CozyPixel` | `[2] Spider-Print` | `[3] InkManga` |
| :---: | :---: | :---: |
| ![CozyPixel](assets/cozypixel.png) | ![Spider-Print](assets/spiderprint.png) | ![InkManga](assets/inkmanga.png) |
| **Indie-Game Pixel World** — Unified 16-color OKLab palettes, PixelOE outline expansion, 2×2 block downsampling & cozy room tinting | ***Spider-Verse* / Risograph Comic** — 4-quadrant Anisotropic Kuwahara cel planes, neural comic inking, 30° Ben-Day halftones & dual rim glow | **Neural Pen-and-Ink Manga** — Real CVPR neural mangaka line art (`Informative Drawings`), clean face paper, 8×8 *Obra Dinn* screentones & 45° cross-hatching |

*(Drop your 3 screenshots into `assets/cozypixel.png`, `assets/spiderprint.png`, and `assets/inkmanga.png`.)*

---

## Why VibeCam (Instead of VTubers, Masks, or Beauty Filters)

* **Zero face-mesh clipping:** Cover your mouth, drink coffee, lean back, or look sideways—everything is rendered globally across face, hands, clothes, and room.
* **Keeps your real face & room identity:** Elevates your actual space and expressions into cohesive art direction instead of erasing your room or pasting an uncanny beauty filter on your face.
* **Frame-locked `0.0 ms` mask drift:** Vision, 19-class face parsing, and neural line art execute in parallel synchronously on the exact rendered camera buffer—no trailing outline halos when you move.
* **Headless Menu Bar mode:** Close the Preview window (`Cmd+W` / red `X`) to pause preview rendering completely while Syphon keeps feeding OBS silently in the background.

---

## Architecture

```text
[1280×720 BGRA Webcam] ──► AVFoundation (zero-copy IOSurface / CVMetalTextureCache)
                                 │
              ┌──────────────────┴──────────────────┐  Clock-gated (12fps "On Twos" or 30fps)
              ▼ (Parallel Frame-Locked Stage — 0.0 ms spatial drift)
   • VNDetectFaceRectangles (~0.8 ms) ──► 1:1 Square CoreImage Portrait Crop (512×512)
   • 19-Class BiSeNet FaceParsing (MIT Core ML, .cpuAndGPU) ──► GPU Softmax (0.1 ms)
   • Informative Drawings LineArt (MIT Core ML, 512×288 ANE .all) ──► r16Float Ink Map
   • VNGeneratePersonSegmentation (.balanced ANE) ──► Full-body silhouette mask
   • Optional: Depth Anything 3 Small (Apache-2.0 Core ML, [D] toggle) ──► 3D Normals
                                 │
                                 ▼ (Metal GPU Compute — 1024 threads/TG)
   Pass 0: PortraitPrep.metal  ──► Pixel-exact Frequency Separation (skin/eyes/lips/hair)
   Pass 1+: CozyPixel.metal  |  SpiderPrint.metal  |  InkManga.metal
                                 │
                     ┌───────────┴───────────┐
                     ▼                       ▼
         [Zero-Copy SyphonServer]     [MTKView Preview]
          (OBS Syphon Client)       (Paused when closed)
```

### Verified Apple Silicon Performance (16 GB MacBook Air M5, macOS 27)
* **Informative Drawings (`512×288` FP16 Core ML, `.all`):** `~23 ms`
* **19-Class BiSeNet FaceParsing (`512×512` Core ML, `.cpuAndGPU`):** `~32 ms` (runs in parallel with Vision + LineArt)
* **All Metal Compute Kernels:** `1024` max threads/threadgroup, zero register spilling, `< 3 ms` GPU total

---

## Quick Start (1 Command)

### Requirements
* Apple Silicon Mac (M1 – M5) running **macOS 14+**
* Xcode Command Line Tools (`xcode-select --install`)
* [`uv`](https://docs.astral.sh/uv/) (`brew install uv`) or Python 3.11/3.12 (used once to export `sk_model.pth` → `LineArt_512x288.mlpackage` inside a local `.venv-export`)

### Build & Run
```bash
git clone https://github.com/TanishkBansode/VibeCam.git
cd VibeCam
./scripts/run.sh
```
On first run, `run.sh` automatically fetches:
1. Universal `arm64` `Syphon.framework` (BSD-2)
2. MIT 19-class `FaceParsing.mlpackage` (47 MB)
3. MIT `Informative Drawings` weights (`17 MB`) and exports `LineArt_512x288.mlpackage`

All downloads and compiled `.mlmodelc` artifacts are cached locally under `Frameworks/` and `Models/`—subsequent launches start in under a second.

*(Optional 3D normal relighting: run `./scripts/fetch_da3.sh` once to cache Apache-2.0 `DepthAnythingV3_small_504.mlpackage` and toggle it anytime with **`D`**.)*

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
| `1` / `2` / `3` | Switch between **CozyPixel**, **Spider-Print**, and **InkManga** |
| `P` | Cycle 4 curated palettes / film-print looks (*Tokyo Night*, *Warm Sunset*, *Game Boy Warm*, *Lo-Fi Cream*) |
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
| **Informative Drawings (`sk_model.pth`)** | MIT | Chan, Durand & Isola (CVPR 2022) |
| **Depth Anything 3 Small** *(optional)* | Apache-2.0 | ByteDance Seed / `mlboydaisuke/coreml-zoo` |
| **PixelOE Outline Expansion** | Apache-2.0 | `KohakuBlueleaf/PixelOE` (clean-room Metal port) |
| **Syphon Framework** | BSD 2-Clause | `Syphon/Syphon-Framework` / `obsproject/obs-deps` |
