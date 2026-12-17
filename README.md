# Sightline

Standalone native macOS eye-tracking app powered by your MacBook's built-in webcam, Apple Neural Engine CoreML models, and **screen-content-aware Bayesian fusion**.

## What It Combines

1. **Fixed-Geometry High-Res Webcam Capture (`AVFoundation`)**: Explicitly disables macOS Center Stage so the camera-to-screen rigid transform stays locked across every frame, using hardware `CMSampleBuffer` capture timestamps.
2. **3D Perspective-Normalized Neural Gaze Ensemble (`CoreML` / Apple Neural Engine)**: Applies Zhang/Sugano 3D perspective data normalization (`PerspectiveNormalizer`) + inverse 3D gaze de-rotation across three Apple Neural Engine FP16 backbones (~4.6 ms combined): `SightlineGazeTR.mlmodelc` (`GazeTR-Hybrid` ResNet-18 + 6-layer Transformer with built-in batch=2 Horizontal-Flip TTA), `SightlineLaptopGaze.mlmodelc` (`MPIIFaceGaze` with built-in batch=2 Horizontal-Flip TTA), and `SightlineEyeGaze.mlmodelc` (quality-weighted binocular `MPIIGaze` 36×60 eye-crop CNN).
3. **Sub-Pixel Binocular Iris + Corneal Glint (`Vision` + `EyePatchAnalyzer`)**: Combines Apple Vision rev-3 76-point landmarks, 6DoF head pose, inter-ocular metric viewing distance, roll-aligned Timm–Barth sub-pixel gradient iris localization, Eye Aspect Ratio blink gating, and `HiFiGaze`-inspired corneal specular reflection cues coupled with screen luminance centroid.
4. **Physics-Based 3D Ray–Plane Calibration + MAC-Gaze Continual Self-Calibration**: 15-second edge-to-edge calibration (`y = 0.05..0.94`, `x = 0.06..0.94`) + on-dot 4-direction head-turn decoupling fitting a 57-D Wiener noise-covariance ridge regressor with physics-based 3D gaze-ray screen intersections (`arXiv:2502.04074`), neural vertical eyelid S-curve polynomials, LODO-CV-validated monotonic cubic vertical debiasing, balanced `head_tilt` weighting, and exponentially time-decayed pre-click / typing-caret self-calibration (`MAC-Gaze`, `arXiv:2505.22769`).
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
