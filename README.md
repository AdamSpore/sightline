# Sightline

Look at an icon in the Dock and say **“Open this app.”** Sightline shows Skydive which icon you mean. It estimates where you’re looking using your laptop’s built-in camera and runs the eye tracking on your device. You don’t need a separate eye tracker.

**[Download Sightline for Mac (DMG, 35 MB)](https://github.com/AdamSpore/sightline/releases/download/v0.1.0/Sightline-0.1.0-arm64.dmg)** · [Release notes and checksum](https://github.com/AdamSpore/sightline/releases/tag/v0.1.0) · [Windows and Linux](desktop/README.md)

## Run the Mac demo

You need an **Apple silicon Mac with macOS 14 or later** and a webcam. The DMG includes the app and its models. You don’t need Xcode. Windows and Linux use fixed calibration targets.

**First launch:** This build is ad hoc signed and hasn’t been notarized by Apple. Gatekeeper blocks it by default. Review [Apple’s guidance on opening downloaded apps](https://support.apple.com/en-us/102445) before deciding whether to open it.

1. [Download the DMG](https://github.com/AdamSpore/sightline/releases/download/v0.1.0/Sightline-0.1.0-arm64.dmg) and open it. Quit any running copy of Sightline.
2. Drag **Sightline** onto **Applications** in the disk image, then eject the disk image.
3. Open **Sightline** from Applications. If macOS can’t verify the developer, only proceed if you trust this download. After the first attempt, **System Settings → Privacy & Security → Open Anyway** may be available for Sightline.

Prefer to build it yourself? [Download the demo source (ZIP)](https://github.com/AdamSpore/sightline/archive/refs/tags/macos-moving-dot-demo.zip) or [install with Git](#build--install) using Xcode and its command line tools.

### Calibrate with the moving dot

1. Allow **Camera** access. Enable **Accessibility** to help Sightline identify Dock icons and buttons. **Screen Access** is optional. Relaunch if prompted.
2. Click **Start Smooth Calibration**. Keep your head still and follow the white dot with your eyes for about 30 seconds. It pauses briefly as it travels across the screen, including the menu bar and Dock.
3. When the dot returns to the center, keep looking at it and follow the prompts to turn your head and lean gently from side to side.
4. Choose **Open Controls** to try Skydive. To measure your accuracy first, choose **Run 5-Dot Accuracy Check**. Those five stationary dots are a separate test.

Already have a saved calibration? Click the Sightline menu bar icon and choose **Recalibrate** to run the moving dot again.

## Try “open this app” with Skydive on a Mac

Skydive can see the screen you share. Sightline adds a pink **USER EYES** ring over the spot you’re looking at. Clicks pass through the ring to the app underneath.

1. In Sightline’s controls, select **Share Eyes with AI**. If tracking is paused, click **Start**.
2. Click **Copy AI Instructions** and paste them once into **ChatGPT → Skydive Settings → Custom Instructions**. They tell Skydive to look for the ring when you say “this” or “that.”
3. Share your screen with Skydive. Look at a Dock icon, wait for the ring to settle on it, and say **“Open this app.”**

Press **Option + G** to pin the target while you look away. Press it again to unpin. The ring can appear in other recordings and screen shares, so pause tracking when you’re done.

## Credits

Thanks to **[Yihua Cheng](https://github.com/yihuacheng) and Feng Lu** for [GazeTR](https://github.com/yihuacheng/GazeTR) and their [paper](https://arxiv.org/abs/2105.14424), **[hysts](https://github.com/hysts)** for the two [ptgaze](https://github.com/hysts/pytorch_mpiigaze_demo) models, and **[Yakhyokhuja Valikhujaev](https://github.com/yakhyo)** for the earlier MobileOne-S0 gaze model in [MobileGaze](https://github.com/yakhyo/gaze-estimation).

See [credits and model sources](CREDITS.md) for the researchers, datasets, libraries, permissions and license notices behind Sightline.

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
4. **Personal calibration**. On macOS, the [moving-dot algorithm](Sources/SightlineCore/SmoothPursuitCalibration.swift) uses 11 brief pauses to estimate the delay between the dot moving and the camera picking up your response. It corrects for that delay and filters out sudden glances away. Head turns and leans help distinguish eye movement from a change in posture. Windows and Linux offer 13-point Quick and 25-point Precision calibration. See [the Mac calibrator](Sources/SightlineCore/PersonalCalibrator.swift) for how Sightline fits the screen mapping and refines it over time.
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

To build the exact [demo version](https://github.com/AdamSpore/sightline/tree/macos-moving-dot-demo) with Git, quit Sightline and run these commands in a folder that doesn’t already contain `sightline-demo`.

```bash
git clone --depth 1 --branch macos-moving-dot-demo https://github.com/AdamSpore/sightline.git sightline-demo
cd sightline-demo
./scripts/build_app.sh && open /Applications/Sightline.app
```

If you already have a clone on `main` and want the latest changes, quit Sightline and run the following from the repository folder.

```bash
git pull --ff-only origin main && ./scripts/build_app.sh && open /Applications/Sightline.app
```

Follow [the moving-dot steps](#calibrate-with-the-moving-dot) when the app opens. If you still see a choice between **Quick** and **Precision** on a Mac, quit the old copy and open the newly built app in Applications.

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

Sightline processes webcam images, screen content and calibration data on your device. Its WebSocket server binds to `127.0.0.1`. When you share your screen, the receiving app can see the screen contents, including the gaze marker in sharing mode and any labels you choose to display.
