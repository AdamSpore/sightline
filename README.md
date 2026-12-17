# Sightline

Standalone native macOS eye-tracking app powered by your MacBook's built-in webcam, Apple Neural Engine CoreML models, and **screen-content-aware Bayesian fusion**.

## What It Combines

1. **Fixed-Geometry High-Res Webcam Capture (`AVFoundation`)**: Explicitly disables macOS Center Stage so the camera-to-screen rigid transform stays locked across every frame, using hardware `CMSampleBuffer` capture timestamps.
2. **Pretrained Neural 3D Gaze (`CoreML` / Apple Neural Engine)**: Bundled FP16 CoreML backbones (`SightlineLaptopGaze.mlmodelc` MPIIFaceGaze full-face model, `SightlineEyeGaze.mlmodelc` binocular MPIIGaze eye-patch CNN, and `SightlineGaze.mlmodelc` `MobileOne-S0` fallback), running in ~1–2 ms on Apple Neural Engine.
3. **Sub-Pixel Binocular Iris + Corneal Glint (`Vision` + `EyePatchAnalyzer`)**: Combines Apple Vision rev-3 76-point landmarks, 6DoF head pose, inter-ocular metric viewing distance, Timm–Barth sub-pixel gradient iris localization, Eye Aspect Ratio blink gating, and a `HiFiGaze`-inspired corneal specular reflection cue coupled with screen luminance centroid.
4. **Pose-Robust Personal Calibration + Continual Pre-Click Self-Calibration**: 15-second bootstrap (9-point grid + gentle center head-tilt + smooth-pursuit figure-8) fitting a group-regularized weighted ridge regressor + Gaussian RBF residual with closed-form LOO uncertainty & Mahalanobis head-pose drift scaling. Continuously adapts in the background from your normal mouse clicks (`-240 ms` to `-80 ms` pre-click fixation window) with strict Huber/distance outlier rejection.
5. **Screen-Content Bayesian Fusion**: Fuses the calibrated webcam uncertainty ellipse with macOS Accessibility (`AXUIElement`) UI bounding boxes/text lines + `ScreenCaptureKit` downscaled visual saliency & motion transients + Carr-style reading-line vertical-drift alignment. Includes an explicit blank-space hypothesis and strict `1.35σ` prior-pull cap so it never hallucinates snaps over empty space.
6. **Practical Modes & Local API**:
   - Click-through floating HUD overlay (`sharingType = .none` by default so ScreenCaptureKit / Zoom ignore it)
   - **OpenAI Skydive Mode**: opt-in capture-visible HUD (`sharingType = .readOnly`) showing a clean hollow magenta `USER EYES` reticle directly over live screen capture (without UI highlight boxes or previous-look trails), optional `Option + G` `PINNED EYE TARGET` reticle, optional corner metadata card, synthetic-click filtering so automated agent clicks never corrupt personal calibration, and a one-click copyable Skydive legend
   - Held-out 5-point raw accuracy verifier (real degrees, cm, and points)
   - **MAGIC Pointing**: double-tap `Option` to warp the cursor directly to what you're looking at, `Option + Space` to click the highlighted element, `Option + Tab` to cycle nearby candidates, and `Option + R` to recenter drift at the cursor
   - Optional Dwell-to-Click and gentle edge gaze-scroll
   - Localhost WebSocket telemetry stream at `ws://127.0.0.1:18421`

## Build & Install

```bash
git clone https://github.com/AdamSpore/sightline.git
cd sightline
swift test
./scripts/build_app.sh
open /Applications/Sightline.app
```

## Research

See `docs/webcam_eye_tracking_research.md` for the full 2020–2026 arXiv survey, webcam optical math, and screen-content Bayesian fusion architecture behind Sightline.

## Privacy

100% local on-device processing. No camera frames, screen frames, accessibility labels, or calibration data ever leave your Mac. The WebSocket server binds strictly to `127.0.0.1`.
