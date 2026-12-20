# Sightline Desktop — Windows & Linux Edition

Sightline for **Windows 10/11** and **Linux** uses fixed targets for calibration. For the moving dot shown in the Skydive demo, follow the [Mac setup instructions](../README.md#run-the-mac-demo).

- **3D Perspective-Normalized ONNX Gaze Ensemble** (`GazeTR-Hybrid` ResNet-18 + 6-layer Transformer with Flip-TTA, `MPIIFaceGaze` with Flip-TTA, and binocular 36×60 `MPIIGaze` EyeCNN) accelerated on **DirectML GPU/NPU** (Windows: NVIDIA, AMD, Intel, Qualcomm) or **CUDA / ROCm / OpenVINO / CPU** (Linux).
- **MediaPipe 478-Point 3D Facial & Iris Landmarks + Sub-Pixel Timm–Barth Iris & Corneal Glint**: Skull-anchored roll-invariant binocular canthal frame, 6DoF head pose, metric IPD viewing distance, EAR blink gating, and HiFiGaze screen-coupled corneal reflection cues.
- **Physics-Based 3D Ray–Plane Calibration + MAC-Gaze Continual Self-Calibration**: 25-point Precision (5×5 serpentine + 4-direction head turn + lateral posture lean) and 13-point Quick calibration fitting Sightline's 57-D Wiener noise-covariance ridge regressor with exact Leave-One-Dot-Out CV, monotonic cubic vertical debiasing, and time-decayed pre-click / typing-caret self-calibration.
- **Screen-Content Bayesian Fusion**:
  - **Windows**: Native Windows UI Automation (`IUIAutomation` COM) + Z-order window occlusion + Taskbar + live typing caret (`GetGUIThreadInfo`) + `mss` visual saliency & motion transients.
  - **Linux**: Native AT-SPI2 Accessibility Tree (`gi.repository.Atspi`) + `mss` visual saliency & motion transients.
- **Floating Click-Through HUD & OpenAI Skydive Mode**:
  - **Windows**: `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE` with live `SetWindowDisplayAffinity` (`WDA_EXCLUDEFROMCAPTURE` by default so Zoom/Teams/OBS stay clean; toggled live to `WDA_NONE` when Skydive Mode is ON) + Win32 `LLMHF_INJECTED` synthetic click filtering.
  - **Linux**: Transparent click-through topmost Qt6 overlay + X11 empty input shape (`XShapeCombineRectangles`).
- **Identical Localhost WebSocket API**: `ws://127.0.0.1:18421` streaming the exact same JSON schema as macOS.

---

## Windows 10 / 11 Setup

### Prerequisites
- Windows 10 (build 2004+) or Windows 11 with any built-in or USB webcam
- Python 3.10 – 3.12 ([python.org](https://www.python.org/downloads/windows/) — check **"Add python.exe to PATH"**)

### One-Command Install & Launch (PowerShell)

```powershell
git clone https://github.com/AdamSpore/sightline.git
cd sightline
.\desktop\setup_windows.ps1
.\desktop\run_windows.ps1
```

`setup_windows.ps1` automatically:
1. Creates an isolated virtual environment at `desktop\.venv`
2. Installs Qt6 (`PySide6-Essentials`), `onnxruntime-directml` (for DX12 GPU/NPU acceleration on NVIDIA, AMD, and Intel GPUs, with automatic CPU fallback), MediaPipe, OpenCV, `mss`, `comtypes`, and `websockets`
3. Downloads and SHA-256 verifies the 3 ONNX gaze models (~58 MB) and MediaPipe `face_landmarker.task` (~3.8 MB) into `%LOCALAPPDATA%\Sightline\models\`
4. Creates a **Sightline** shortcut in your Windows Start Menu

> Pass `-CpuOnly` to `.\desktop\setup_windows.ps1 -CpuOnly` if you want CPU-only ONNX Runtime instead of DirectML.

### Build Standalone Portable `Sightline.exe`

```powershell
.\desktop\build_windows_exe.ps1
# Output: desktop\dist\Sightline\Sightline.exe (bundles all ONNX + MediaPipe models)
```

---

## Linux Setup

### Prerequisites
- Linux with Python 3.10+ and any V4L2 webcam (`/dev/video0`)
- Optional system package for native AT-SPI2 UI element snapping:
  - **Ubuntu / Debian**: `sudo apt install python3-venv python3-gi gir1.2-atspi-2.0`
  - **Fedora**: `sudo dnf install python3-gobject at-spi2-core`
  - **Arch Linux**: `sudo pacman -S python-gobject at-spi2-core`

### One-Command Install & Launch

```bash
git clone https://github.com/AdamSpore/sightline.git
cd sightline
./desktop/setup_linux.sh        # or ./desktop/setup_linux.sh --cuda for NVIDIA GPU
./desktop/run_linux.sh
```

`setup_linux.sh` automatically:
1. Creates an isolated virtual environment at `desktop/.venv` (inheriting system `gi` bindings when available for AT-SPI2!)
2. Installs Qt6 (`PySide6-Essentials`), ONNX Runtime (or `onnxruntime-gpu` with `--cuda`), MediaPipe, OpenCV, `mss`, `pynput`, and `websockets`
3. Downloads and SHA-256 verifies the 3 ONNX gaze models and MediaPipe `face_landmarker.task` into `~/.cache/Sightline/models/`
4. Installs an application menu entry at `~/.local/share/applications/sightline.desktop`

### Build Standalone Portable Linux Bundle

```bash
./desktop/build_linux_bundle.sh
# Output: desktop/dist/Sightline/Sightline
```

### Linux X11 vs Wayland Notes
- **X11 (Recommended for full feature set)**: Full support for webcam tracking, 25-pt/13-pt calibration, AT-SPI2 UI snapping, click-through HUD, Skydive Mode, `mss` screen saliency, global hotkeys (`Alt+Space`, `Alt+C`, `Alt+R`, `Alt+G`, double-tap `Alt`), MAGIC Pointing cursor warp via XTest, and `ws://127.0.0.1:18421`.
- **Wayland**: Webcam tracking, calibration, HUD overlay, Skydive Mode, AT-SPI2 UI snapping, Dwell-to-Click, and WebSocket telemetry work natively. Global hotkeys and cursor warping are restricted by Wayland compositors (optional `ydotool` daemon can enable pointer warp/clicks).
- If your webcam fails to open, make sure your user is in the `video` group (`sudo usermod -aG video "$USER"`, then re-login).

---

## Keyboard Shortcuts (Windows & Linux)

| Action | Shortcut | Notes |
|---|---|---|
| Instant 1-point drift recenter at cursor | `Alt + R` | Look directly at your cursor and press `Alt + R` |
| Click highlighted UI element | `Alt + Space` | Invokes native UIA / AT-SPI2 press or unmodified click |
| Cycle top-3 nearby UI candidates | `Alt + C` | Avoids conflicting with OS `Alt + Tab` window switcher |
| MAGIC Pointing cursor warp | Double-tap `Alt` | Opt-in in Dashboard |
| Pin / unpin eye target (Skydive Mode) | `Alt + G` | Locks a gold `PINNED EYE TARGET` reticle while speaking |
| Cancel calibration / verification | `Esc` | Immediately exits full-screen calibration overlay |

---

## Rebuilding ONNX Models from Source Checkpoints

Models are downloaded automatically from the GitHub release (`desktop-models-v1`) with strict SHA-256 verification. To re-export all 3 ONNX models locally from PyTorch checkpoints yourself:

```bash
python tools/model_convert/convert_onnx.py --out-dir desktop/models
```

## Running Tests

```bash
cd desktop
pytest -v
```
