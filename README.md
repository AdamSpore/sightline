# Sightline

Standalone on-device eye-tracking app for **macOS**, **Windows 10/11**, and **Linux** powered by your built-in or USB webcam, a 3-model 3D perspective-normalized neural gaze ensemble, and **screen-content-aware Bayesian fusion**.

## Platform Support

| Platform | Neural Runtime & Hardware | UI Accessibility & Saliency | Overlay & Skydive Mode | Install |
|---|---|---|---|---|
| **macOS 14+** | CoreML FP16 on **Apple Neural Engine** (~4.6 ms) | `AXUIElement` + `ScreenCaptureKit` | Click-through `NSPanel` (`sharingType` `.none` ↔ `.readOnly`) | `./scripts/build_app.sh` |
| **Windows 10/11** | ONNX Runtime on **DirectML GPU/NPU** (NVIDIA / AMD / Intel / Qualcomm) or CPU | Native Windows **UI Automation (`IUIAutomation`)** + `mss` | Click-through Qt6 HUD (`WDA_EXCLUDEFROMCAPTURE` ↔ `WDA_NONE`) | `.\desktop\setup_windows.ps1` |
| **Linux (X11 / Wayland)** | ONNX Runtime on **CUDA / ROCm / OpenVINO / CPU** | Native **AT-SPI2** (`gi.repository.Atspi`) + `mss` (X11) | Click-through Qt6 HUD (`XShape` empty input mask on X11) | `./desktop/setup_linux.sh` |

## What It Combines

1. **Fixed-Geometry High-Res Webcam Capture**:
   - **macOS (`AVFoundation`)**: Explicitly disables macOS Center Stage so the camera-to-screen rigid transform stays locked across every frame, using hardware `CMSampleBuffer` timestamps.
   - **Windows (`DirectShow` / `MediaFoundation`) & Linux (`V4L2`)**: Negotiates low-latency 720p@30fps MJPG with fixed zoom and multi-camera / multi-monitor selection.
2. **3D Perspective-Normalized 3-Model Neural Gaze Ensemble**: Applies Zhang/Sugano 3D perspective data normalization (`PerspectiveNormalizer`) + inverse 3D gaze de-rotation across the exact same three models on every platform (CoreML FP16 on macOS ANE; ONNX Runtime DirectML / CUDA / CPU on Windows & Linux):
   - **`SightlineGazeTR`** (`GazeTR-Hybrid` ResNet-18 + 6-layer Transformer with built-in batch=2 Horizontal-Flip TTA)
   - **`SightlineLaptopGaze`** (`MPIIFaceGaze` with built-in batch=2 Horizontal-Flip TTA)
   - **`SightlineEyeGaze`** (quality-weighted binocular `MPIIGaze` 36×60 eye-crop CNN)
3. **Sub-Pixel Binocular Iris + Corneal Glint**: Combines Apple Vision rev-3 76-point landmarks (macOS) or MediaPipe 478-point 3D facial & iris landmarks (Windows & Linux), 6DoF head pose, inter-ocular metric viewing distance, roll-aligned Timm–Barth sub-pixel gradient iris localization, Eye Aspect Ratio blink gating, and `HiFiGaze`-inspired corneal specular reflection cues coupled with screen luminance centroid.
4. **Physics-Based 3D Ray–Plane Calibration + MAC-Gaze Continual Self-Calibration**: 25-point Precision (5×5 serpentine + 4-direction head turn + lateral posture lean) or 13-point Quick calibration fitting a 57-D Wiener noise-covariance ridge regressor with physics-based 3D gaze-ray screen intersections (`arXiv:2502.04074`), neural vertical eyelid S-curve polynomials, LODO-CV-validated monotonic cubic vertical debiasing, balanced head-pose weighting, and exponentially time-decayed pre-click / typing-caret self-calibration (`MAC-Gaze`, `arXiv:2505.22769`).
5. **Screen-Content Bayesian Fusion**: Fuses the calibrated webcam uncertainty ellipse with native OS accessibility UI bounding boxes/text lines (`AXUIElement` on macOS, Windows UI Automation on Windows, AT-SPI2 on Linux) + downscaled visual saliency & motion transients + Carr-style reading-line vertical-drift alignment. Includes an explicit blank-space hypothesis and strict prior-pull cap so it never hallucinates snaps over empty space.
6. **Practical Modes & Unified Local API**:
   - Click-through floating HUD overlay (hidden from screen capture / Zoom / OBS by default)
   - **OpenAI Skydive Mode**: opt-in capture-visible HUD showing a clean hollow magenta `USER EYES` reticle directly over live screen capture (without UI highlight boxes or previous-look trails), optional `Option + G` (macOS) / `Alt + G` (Windows & Linux) `PINNED EYE TARGET` reticle, optional corner metadata card, synthetic-click filtering so automated agent clicks never corrupt personal calibration, and a one-click copyable Skydive legend
   - Held-out 5-point raw accuracy verifier (real degrees, cm, and points)
   - **MAGIC Pointing & Hands-Free Controls**: double-tap `Option` / `Alt` to warp cursor to gaze, `Option/Alt + Space` to click the highlighted element, `Option + Tab` (macOS) / `Alt + C` (Windows & Linux) to cycle nearby candidates, and `Option/Alt + R` to recenter drift at the cursor
   - Optional Dwell-to-Click and gentle edge gaze-scroll
   - Identical localhost WebSocket telemetry stream at `ws://127.0.0.1:18421` across macOS, Windows, and Linux

---

## Build & Install

### macOS (Apple Silicon / macOS 14+)

```bash
git clone https://github.com/AdamSpore/sightline.git
cd sightline
swift test
./scripts/build_app.sh
open /Applications/Sightline.app
```

### Windows 10 / 11 (PowerShell)

Requires Python 3.10–3.12. Uses **DirectML GPU/NPU acceleration** (NVIDIA, AMD, Intel, Qualcomm) with automatic CPU fallback and automatically downloads the verified ONNX gaze models + MediaPipe FaceLandmarker.

```powershell
git clone https://github.com/AdamSpore/sightline.git
cd sightline
.\desktop\setup_windows.ps1
.\desktop\run_windows.ps1
```

To build a standalone portable `Sightline.exe` bundle (no Python needed on target PC):

```powershell
.\desktop\build_windows_exe.ps1
```

### Linux (X11 & Wayland)

Requires Python 3.10+ and a V4L2 webcam. For native AT-SPI2 UI element snapping, install `python3-gi` + `gir1.2-atspi-2.0` (`apt`) / `python3-gobject at-spi2-core` (`dnf`/`pacman`).

```bash
git clone https://github.com/AdamSpore/sightline.git
cd sightline
./desktop/setup_linux.sh          # add --cuda for NVIDIA GPU acceleration
./desktop/run_linux.sh
```

To build a standalone portable Linux bundle:

```bash
./desktop/build_linux_bundle.sh
```

See [desktop/README.md](desktop/README.md) for Windows & Linux hotkeys, GPU acceleration options, X11 vs Wayland notes, and troubleshooting.

---

## Research

See [docs/webcam_eye_tracking_research.md](docs/webcam_eye_tracking_research.md) for the full 2020–2026 arXiv survey, webcam optical math, and screen-content Bayesian fusion architecture behind Sightline.

## Privacy

100% local on-device processing. No camera frames, screen frames, accessibility labels, or calibration data ever leave your machine. The WebSocket server binds strictly to `127.0.0.1`.
