# Precision Eye Tracking with a Built-In Laptop Webcam + Screen Content

## Executive Verdict

**Yes — it is genuinely possible to build something *surprisingly* precise using only a built-in laptop webcam, especially once you fuse it with what is on the screen.**

The key distinction is between **raw geometric gaze accuracy** (predicting an arbitrary $(x, y)$ pixel on a blank monitor) and **content-aware target accuracy** (knowing *which* button, card, paragraph, or text line the user is actually looking at):

| Regime | Accuracy (Visual Angle) | On a 16" Laptop at 60 cm | Practical Precision |
| :--- | :--- | :--- | :--- |
| **Uncalibrated webcam** (legacy / out-of-the-box CNN) | $3.5^\circ - 5.0^\circ$ | $3.7 - 5.2\text{ cm}$ | Coarse quadrants / large panels |
| **Well-calibrated webcam (2025–2026 SOTA)** (9-pt + head-pose + continual adaptation) | **$1.3^\circ - 2.2^\circ$** | **$1.4 - 2.3\text{ cm}$** | Individual UI regions, buttons, paragraphs |
| **Webcam + Screen-Content Fusion** (Accessibility Tree + saliency + Bayesian target inference + reading-line HMM) | **Effective $< 0.5^\circ - 1.0^\circ$** on structured UIs | **Exact UI element / exact line of text** | Buttons, tabs, links, text lines, cards |
| **Dedicated IR hardware** (e.g., Tobii Eye Tracker 5 / EyeLink 1000) | $0.3^\circ - 0.8^\circ$ | $0.3 - 0.8\text{ cm}$ | Dense tiny targets, pitch-dark rooms, clinical lab |

> [!IMPORTANT]
> **Why your screen-content idea is the real unlock:** Raw RGB webcam tracking hits an optical wall around $1.2^\circ - 1.8^\circ$ because $1^\circ$ of eye rotation moves the iris by less than half a pixel on a 1080p webcam. Fusing that noisy $\sim 1.5\text{ cm}$ uncertainty circle with **known screen content** — UI bounding boxes, text lines, motion transients, corneal screen reflections, and user interaction history — turns an under-constrained regression problem into a high-confidence **Bayesian target-selection problem**.

---

## 1. The Physics & Math of a Built-In Laptop Webcam

Before choosing models, the geometry sets the hard ceiling.

### Pixel-to-Degree Math at Normal Viewing Distance ($d = 60\text{ cm}$)

At $60\text{ cm}$ from a 16-inch laptop display ($\approx 34.5 \times 21.5\text{ cm}$, $\approx 50\text{ logical pt/cm}$ on macOS Retina):

$$\Delta x_{\text{screen}} = d \cdot \tan(\theta)$$

* **$0.5^\circ$** $\approx 0.52\text{ cm}$ ($\approx 26\text{ pt}$ / $52\text{ Retina px}$)
* **$1.0^\circ$** $\approx 1.05\text{ cm}$ ($\approx 52\text{ pt}$ / $105\text{ Retina px}$ — about one toolbar button or 2–3 lines of body text)
* **$1.5^\circ$** $\approx 1.57\text{ cm}$ ($\approx 78\text{ pt}$)
* **$2.0^\circ$** $\approx 2.10\text{ cm}$ ($\approx 105\text{ pt}$)

Now look at the eyeball itself:
* Adult eyeball radius $R \approx 12\text{ mm}$; adult iris diameter is remarkably constant at $\approx 11.7 \pm 0.5\text{ mm}$ (which allows monocular metric distance estimation to $<10\%$ error without a depth sensor).
* A **$1^\circ$ eye rotation** shifts the pupil/iris center laterally by only:
  $$\Delta s_{\text{eye}} = R \cdot \sin(1^\circ) \approx 0.21\text{ mm}$$
* On a 1080p laptop webcam ($\sim 70^\circ$ horizontal FOV) at $600\text{ mm}$, the horizontal frame spans $\sim 840\text{ mm}$ ($\approx 2.29\text{ px/mm}$). The entire iris is **$\sim 27\text{ px}$ wide**, and **$1^\circ$ of gaze moves the pupil by only $\sim 0.48\text{ px}$** (and only $\sim 0.32\text{ px}$ at 720p).

### Why Modern Systems Beat the Integer-Pixel Limit Anyway

1. **Holistic sub-pixel neural estimation:** Deep models don't threshold single pupil pixels; they integrate intensity gradients across the sclera-iris boundary (limbus), eyelid folds, and shadows across $\sim 1{,}000+$ eye-patch pixels, resolving $0.1 - 0.2\text{ px}$ shifts.
2. **Binocular conjugate constraint:** Both eyes move together and their 3D gaze rays intersect the known screen plane, cutting noise variance by $\sim \sqrt{2}$ and rejecting partial occlusions.
3. **Temporal integration across fixations:** A fixation lasts $200 - 400\text{ ms}$ ($6 - 12$ frames at 30 fps, $12 - 24$ at 60 fps). Causal trajectory filters average down sensor jitter during fixations without lagging saccades.
4. **The built-in laptop webcam's hidden superpower:** Unlike a clip-on desktop webcam that shifts whenever bumped, a built-in laptop camera is **rigidly bolted to the display bezel**. The 3D rigid transform $(R, t)$ between camera and screen pixels is **100% invariant to lid hinge tilt**.
5. **The Kappa angle ($\kappa$):** Every human eye has a unique $3^\circ - 5^\circ$ anatomical offset between its optical axis (what the camera sees) and its visual axis (fovea). **This makes per-person calibration mathematically mandatory** for $< 2^\circ$ precision, no matter how good the base neural network gets.

> [!WARNING]
> **Two Laptop-Specific Traps:**
> 1. **Disable Center Stage / auto-framing:** On modern MacBooks (12MP Center Stage camera), macOS digitally pans and zooms a virtual crop to keep your face centered, silently breaking the rigid camera-to-screen geometry. Disable Center Stage in `AVFoundation` (and tap the higher-res native format — up to $\sim 3.4\text{K}$ on 12MP MacBook sensors — to get sharper eye crops).
> 2. **Top-bezel downward-gaze occlusion:** When looking at the bottom 15% of a laptop screen (Dock / taskbar), upper eyelids and eyelashes occlude 60–80% of the iris from a top-bezel camera. CMU's *HiFiGaze* (`arXiv:2603.19588`) measured a **10–20% accuracy penalty** from top placement compared to bottom placement specifically for lower-screen targets.

---

## 2. Deep Survey of arXiv Research (2020–2026)

Webcam gaze research on arXiv has accelerated rapidly in 2025–2026 across five interlocking tracks.

### A. Screen-Content-Aware Gaze Estimation & Refinement (Your Core Idea)

This is the highest-leverage literature directly validating your instinct to read the screen:

| Paper | Venue / arXiv | Core Mechanism | Key Result |
| :--- | :--- | :--- | :--- |
| **HiFiGaze**: *Improving Eye Tracking Accuracy Using Screen Content Knowledge* (Kim, Mollyn, Arakawa, **Chris Harrison** — CMU) | [arXiv:2603.19588](https://arxiv.org/abs/2603.19588) (Mar 2026) | Captures the **2D corneal reflection of the device's own screen** in high-res RGB cameras and correlates it with the *known* rendered screen pixels to produce a reflection vector alongside eye crops. | Cuts uncalibrated mean error from **$2.00\text{ cm} \to 1.64\text{ cm}$** (**18% reduction**) on an iPhone 14 Pro Max without IR LEDs. |
| **EVE / GazeRefineNet**: *Towards End-to-End Video-Based Eye-Tracking* (Park, Aksan, Zhang, Hilliges — ETH Zurich) | [arXiv:2007.13120](https://arxiv.org/abs/2007.13120) (ECCV 2020) | Foundational video dataset with time-synchronized webcam + **full-frame screen recordings**. *GazeRefineNet* feeds raw screen content + initial PoG heatmap into a refinement CNN. | Up to **28% PoG error reduction** with zero extra calibration just by knowing what is on screen. |
| **ScreenGlint** | ACM CHI | Uses corneal glint from the glowing display itself on commodity front RGB cameras as a geometric anchor. | $2.44^\circ$ fixed pose / $2.94^\circ$ with head pose variations on smartphones. |
| **SalGaze** & **vGaze** | [arXiv:1910.10603](https://arxiv.org/abs/1910.10603) + follow-ups | **Visual-saliency self-calibration:** aligns noisy gaze clusters against bottom-up screen saliency peaks to continuously calibrate CNN gaze models with zero user dot-staring. | Eliminates or dramatically reduces explicit calibration drift during natural viewing. |
| **UEyes** + **Scanpath Benchmarking** (Jiang, Wang, Bulling et al.) | CHI + ETRA 2026 | Large-scale GUI visual saliency & scanpath datasets across desktop, web, and mobile UIs (UMSI++ models). | Models *where* humans look on structured software UIs (far tighter priors than natural photos). |
| **V2P**: *Visual Attention Calibration for GUI Grounding* (Chen et al.) | [arXiv:2508.13634](https://arxiv.org/abs/2508.13634) (2025/2026) | Background suppression + **Fitts' Law center-peaking** (2D Gaussian priors centered on actionable UI elements). | Sharply reduces off-target attention drift on desktop/web GUIs. |
| **BayesGaze** | HCI / arXiv | Bayesian target inference fusing noisy gaze observations with spatial UI target priors. | Converts jittery gaze into reliable discrete element selection. |
| **IntentGaze** (Hu, Yan et al.) | SIGGRAPH Asia / TOG | Motion-FiLM residual gaze correction conditioned on task/interaction intent across fixations, pursuits, and saccades. | Stabilizes fixation jitter without adding saccade lag. |
| **Carr et al. (Reading Vertical Drift)** | Behavior Research Methods (2022) / `Eyekit` | Automated line-snapping algorithms (Dynamic Time Warping, HMM/chain alignment) matching horizontal reading sweeps + return sweeps to known text lines. | Recovers exact reading line even under $>1.5^\circ$ vertical drift. |
| **User See, User Point** (Huang, White, Buscher) | ACM CHI (2012) | Quantified gaze–cursor alignment during real browsing/search. | Shows when cursor/click is a reliable ground-truth gaze proxy (right *before* click/hover hesitation) vs. when it's parked idle. |

---

### B. Few-Shot, Head-Pose-Robust & Continual Personal Calibration (2025–2026)

Historically, webcam trackers broke the moment you slouched or turned your head 10 cm. The 2025–2026 arXiv wave largely cracked fast, pose-robust personalization:

| Paper | Venue / arXiv | Core Mechanism | Key Result |
| :--- | :--- | :--- | :--- |
| **WebEyeTrack** (Vanderbilt / Trinity) | [arXiv:2508.19544](https://arxiv.org/abs/2508.19544) (Aug 2025) | Browser-native lightweight CNN + 3D model-based head pose + on-device few-shot personalization ($k \le 9$ samples). | **$2.32\text{ cm}$** on GazeCapture; $<3\text{ ms}$ browser inference. |
| **3D Prior is All You Need** | [arXiv:2502.04074](https://arxiv.org/abs/2502.04074) (CVPR 2025) | Adapts pretrained 3D gaze networks to 2D screen PoG via a **physics-based differentiable 3D-to-2D projection module** for unknown screen poses + flipped-frame pseudo-labeling. | Solves the 3D-vector-to-2D-screen domain gap with only a handful of calibration shots. |
| **MAC-Gaze** | [arXiv:2505.22769](https://arxiv.org/abs/2505.22769) (May 2025) | **Motion-Aware Continual Calibration** that continuously updates calibration across posture changes (sitting, leaning, moving). | Cuts error from $1.73 \to \mathbf{1.41\text{ cm}}$ (RGBDGaze) and $2.81 \to \mathbf{1.92\text{ cm}}$ (MotionGaze). |
| **DiTGaze** (Panchalingam et al.) | [arXiv:2511.11231](https://arxiv.org/abs/2511.11231) (Nov 2025 / 2026) | Uses 3D Gaussian Splatting + geometry-conditioned Diffusion Transformer to **synthesize dense yaw/pitch eye views** from $\le 9$ real calibration photos, then fine-tunes the user's personal model. | Solves sparse angular coverage during brief calibration. |
| **ETH-XGaze + RTMPose Conditional Correction** (Jung et al.) | [arXiv:2611.21233](https://arxiv.org/abs/2611.21233) (Nov 2026) | Real-time webcam pipeline combining ETH-XGaze, 9-point calibration, polynomial ridge regression, and **conditional head-pose residual correction** via RTMPose. | Reduces screen-coordinate error by **35%–57%** over legacy baselines under head yaw. |
| **Session-wise Meta-Calibration** | [arXiv:2603.12388](https://arxiv.org/abs/2603.12388) (Mar 2026) | Deployment-oriented meta-calibration for lightweight landmark-graph webcam trackers. | Fast session adaptation with minimal CPU overhead. |
| **Pose-Robust Mobile Calibration** (Zhao et al.) | [arXiv:2508.10268](https://arxiv.org/abs/2508.10268) (BMVC 2025) | Asks the user to make small natural head movements *during* calibration so the fitted model decouples head pose from eyeball rotation. | Dramatically lowers post-calibration head-motion drift. |
| **Uncertainty Probability Calibration** (Zheng et al.) | [arXiv:2501.12801](https://arxiv.org/abs/2501.12801) (Jan 2025) | Lightweight post-hoc calibration of a gaze model's predicted uncertainty ($\sigma_x, \sigma_y$). | **Critical for Bayesian screen fusion:** tells the fusion engine how wide to draw the webcam uncertainty circle on every frame. |
| **MAGE** (Huang et al.) | [arXiv:2505.16384](https://arxiv.org/abs/2505.16384) (May 2025) | Multi-task 6-DoF gaze architecture with an "Easy-Calibration" subject-adaptation module. | Robust 6-DoF head+eye disentanglement. |

---

### C. Foundation Backbones & Temporal / Video Models (2025–2026)

| Paper | Venue / arXiv | Core Mechanism | Why It Matters |
| :--- | :--- | :--- | :--- |
| **UniGaze** (Qin, Zhang, Sugano) | WACV 2025 | Masked Autoencoder (MAE) ViT self-supervised pretraining on huge in-the-wild + synthetic face data. | Best-in-class open-source cross-domain appearance backbone (`ut-vision/UniGaze`). |
| **GazeGene** (BUAA / Phi-AI) | CVPR 2025 | 1M+ photorealistic synthetic dataset with exact 3D pupil, iris, eyeball center, optical & visual axis ground truth. | Enables training geometric 3D eyeball predictors without lab labeling noise. |
| **FlexGaze** | [arXiv:2611.30012](https://arxiv.org/abs/2611.30012) (Nov 2026) | Weakly supervised 3D gaze estimator pretrained on millions of pseudo-labeled in-the-wild videos from a simple head crop. | Strong robustness to glasses, lighting, and extreme head angles. |
| **EyeTAG** | [arXiv:2610.00922](https://arxiv.org/abs/2610.00922) (Oct 2026) | Causal multi-frame Transformer with **translation-invariant kinematic tokens** (first-order gaze velocity prior). | Cuts Gaze360 error by $\sim 1.0^\circ$; hits **$2.56^\circ$** on EVE while suppressing temporal jitter without personal bias leakage. |
| **MambaGaze** | [arXiv:2605.22775](https://arxiv.org/abs/2605.22775) (May 2026) | Bidirectional Mamba-2 state-space model with **explicit missing-data (XMD) encoding** for blinks/dropouts. | Clean linear-time temporal handling of blinks and occlusions. |
| **Gaze-LLE** & **GazeMoE** | CVPR 2025 / [arXiv:2603.06256](https://arxiv.org/abs/2603.06256) (Mar 2026) | Frozen **DINOv2** foundation encoder + lightweight decoder (or Mixture-of-Experts decoder). | Shows frozen vision foundation features generalize far better than hand-crafted multi-branch CNNs. |
| **GazeVLM** | [arXiv:2511.06348](https://arxiv.org/abs/2511.06348) & [arXiv:2509.16476](https://arxiv.org/abs/2509.16476) (2025–2026) | Unifies gaze target + object understanding in VLMs; uses gaze to prune 90% of visual tokens for foveated VLM inference. | Connects eye tracking directly to multimodal AI assistants that "know what you're looking at." |

---

### D. Honest "In-the-Wild" Webcam Benchmarks (Reality Check)

* **Chiasm vs. WebGazer ($N = 505$, [arXiv:2611.04946](https://arxiv.org/abs/2611.04946), Nov 2026):** Largest uncontrolled online validation to date. Modern neural tracker **Chiasm** achieved **$2.39\text{ cm}$** mean accuracy ($\mathbf{2.15\text{ cm}}$ / **$2.05^\circ$** for well-calibrated users; precision SD **$1.05\text{ cm}$ / $1.00^\circ$**), versus **WebGazer's $4.51\text{ cm}$** on the exact same protocol.
* **Labvanced vs. EyeLink 1000 (*Kaduk et al.*, peer-reviewed):** With thorough multi-point calibration and controlled posture, modern webcam tracking hit **$1.4^\circ$ overall** (**$1.3^\circ$ center**, SD $1.1^\circ$) — only $\sim 0.5^\circ$ wider than a \$30,000 lab EyeLink 1000 ($0.9^\circ$).
* **Eyeware Beam (commercial webcam mode):** $\sim 1.5^\circ$ under ideal lighting/posture, degrading toward screen edges.
* **EyeTheia (ICPR 2026):** Lightweight MediaPipe + iTracker CNN pipeline; drops from hundreds of pixels uncalibrated to $\sim 44 - 46\text{ px}$ average error after user fine-tuning.
* **Honest timing ([arXiv:2608.11566](https://arxiv.org/abs/2608.11566), Aug 2026):** Warns that naive browser pipelines have huge hidden timestamp/latency drift unless tied to true hardware capture clocks (`requestVideoFrameCallback` in browsers, or `CMSampleBuffer` presentation timestamps in `AVFoundation`).

---

## 3. Why Combining Screen Content + Webcam Gaze Is a Force Multiplier

Your idea — *"also look at the content on the screen and guess what the user is looking at"* — doesn't just add a minor polish. It unlocks **five distinct, stackable mechanisms** that bypass the webcam's optical resolution floor:

### 1. Structured OS Accessibility Priors (100× Cheaper & Sharper Than Pixel Saliency)
Running a deep visual saliency network on a 4K screen every frame is wasteful. On desktop OSes (macOS `AXUIElement`, Windows UIA, or browser DOM), the OS already hands you the **exact pixel bounding boxes and semantic types** of every button, tab, link, input box, menu item, image, and text block in **$< 1\text{ ms}$**.
* Put a Fitts'-Law center-peaked Gaussian (`V2P`, `arXiv:2508.13634`) on every interactive/readable element.
* Fall back to a tiny downscaled ($320 \times 200$) GPU pixel-saliency + frame-diff motion map only for opaque surfaces (games, videos, full-screen canvases).

### 2. Bayesian Target Fusion (Likelihood $\times$ Prior)
Instead of guessing a raw coordinate in empty space, compute the posterior over every candidate screen region/element $T_i$:

$$P(T_i \mid z_{\text{cam}}, S, H) \propto \underbrace{\mathcal{N}\!\left(z_{\text{cam}} \;\middle|\; \mu(T_i),\, \Sigma_{\text{cam}}\right)}_{\text{Webcam gaze likelihood}} \cdot \underbrace{P_{\text{static}}(T_i \mid S)}_{\text{UI / text / saliency}} \cdot \underbrace{P_{\text{dynamic}}(T_i \mid \Delta S)}_{\text{What just moved / popped up}} \cdot \underbrace{P_{\text{context}}(T_i \mid H)}_{\text{Cursor / typing / scroll / task}}$$

Inside a $1.5\text{ cm}$ webcam uncertainty circle, there are usually only **1 to 3 plausible UI targets** (the rest is margins, padding, and whitespace). Adding what *just changed* on screen (new message, hovered menu, scrolling region, active typing caret) makes disambiguation dramatically sharper.

### 3. Reading-Pattern Line Locking (Killing Vertical Drift)
Vertical drift is the #1 failure mode of laptop webcams. When a user reads prose or code, their eye motion has an unmistakable signature: left-to-right progressive fixations ($\sim 200 - 300\text{ ms}$) punctuated by a sharp horizontal return sweep to the left margin one line down.
* Matching that relative trajectory against known text-line rectangles (via Carr's DTW/HMM line-snapping) locks onto the **exact line of text** *and* lets you immediately measure and cancel the user's vertical calibration offset.

### 4. Zero-Friction Continuous Self-Calibration (The Feedback Loop)
This turns a system that normally drifts after 2 minutes into one that gets *better* the longer you use your laptop:
* **Bootstrap (5 seconds):** Either a quick 9-point dot sweep (with small natural head tilts per `arXiv:2508.10268`) OR a 3-second **smooth pursuit** dot gliding across the screen (yields $\sim 90 - 180$ continuous labeled frames effortlessly).
* **Pre-click implicit ground truth:** HCI studies show users fixate on a target **$\sim 150 - 300\text{ ms}$ *before* clicking it** (~90% of the time). Every mouse click or text-field focus automatically yields a free `(eye_features, head_pose) -> (x, y)` sample! Feed these (with outlier rejection via Huber/RANSAC loss) into a sliding-window online ridge regressor / lightweight residual adapter (`MAC-Gaze`-style).
* **Saliency & scroll anchors:** Unambiguous single-focus moments (e.g., clicking a notification, typing at the caret, watching a face in a video) silently eliminate slow slouch/lighting drift.

### 5. Corneal Screen Reflection Bonus (`HiFiGaze`, `arXiv:2603.19588`)
In dimly lit rooms — precisely where standard RGB eye tracking usually degrades — the laptop display becomes the dominant light source reflecting off the cornea. On high-resolution laptop cameras (like MacBook's 12MP sensor in native high-res mode), correlating bright screen regions / edges with the specular reflection inside the eye crop adds a free geometric anchor.

> [!CAUTION]
> **The #1 Design Trap: "Gaze Hallucination"**
> If you weight the screen prior too heavily, the tracker will lie — snapping onto a bright button or video even when the user is staring at blank space thinking, or reading a quiet sidebar.
>
> **How to prevent it:**
> 1. Always keep a **calibrated uncertainty estimate** $\Sigma_{\text{cam}}$ (`arXiv:2501.12801`), and include an explicit **"background / off-target / thinking"** hypothesis $T_{\emptyset}$ with non-zero prior mass.
> 2. **Cap the prior pull** (e.g., never pull the estimate farther than $1.5\sigma_{\text{cam}}$ from the raw webcam observation).
> 3. **Never feed snapped predictions back into calibration!** Only train the online self-calibrator on *independent* ground-truth events (explicit calibration, pre-click timestamps, typing caret, smooth pursuit). Feeding snapped gaze back into calibration creates a runaway feedback loop.

---

## 4. Buildable Architecture (Targeting Real-Time On-Device Performance)

Because reading webcam video + full screen content simultaneously is deeply privacy-sensitive, the whole pipeline should run **100% locally on-device**. On Apple Silicon (M-series) or any modern GPU laptop, the entire stack fits comfortably inside **$< 10\text{ ms}$ compute** per frame (well under a 30 fps / $33\text{ ms}$ or 60 fps / $16.7\text{ ms}$ camera budget).

```mermaid
flowchart LR
    subgraph Cam["1. Camera & Eye Pipeline (~5-8 ms)"]
        A["Built-in Webcam (Center Stage OFF, native high-res)"] --> B["Face + 478 Landmarks + 6DoF Head Pose + Iris Depth"]
        B --> C["Normalized Binocular Eye + Face Crops"]
        C --> D["3D Gaze + Uncertainty Backbone (UniGaze / L2CS / WebEyeTrack CoreML)"]
        D --> E["3D-to-2D Screen Projection + Online Personal Residual Adapter"]
        E --> F["Causal Trajectory Filter (EyeTAG / Saccade-Gated 1-Euro)"]
    end

    subgraph Screen["2. Screen Content Pipeline (~1-2 ms)"]
        G["OS Accessibility Tree (AXUIElement / DOM bounding boxes + text lines)"] --> I["Unified Candidate Target & Saliency Map"]
        H["GPU Screen Frame (ScreenCaptureKit 320x200 + Motion Diff)"] --> I
        J["User Events (Mouse clicks, Caret, Scroll)"] --> I
    end

    subgraph Fusion["3. Bayesian Fusion & Self-Calibration (~1 ms)"]
        F --> K["Bayesian Target Inference + Reading-Line HMM"]
        I --> K
        K --> L["Output: Raw Gaze (x,y,sigma) + Snapped UI Element / Text Line"]
        J -. "Pre-click (-200ms) & Caret Ground Truth" .-> M["Robust Online Recalibrator (Huber / Sliding Window)"]
        M -. "Update Personal Offset & Pose Residual" .-> E
    end
```

### Concrete Implementation Stack

* **Native macOS / Apple Silicon (Best Precision & Lowest Latency):**
  * **Camera:** `AVFoundation` (`AVCaptureSession`) with Center Stage disabled, fixed exposure/white-balance lock option, hardware `CMSampleBuffer` capture timestamps.
  * **Face/Pose/Iris:** `MediaPipe Face Landmarker` (CoreML/Metal) or `Vision.framework` + 6DoF PnP head pose + metric depth from iris diameter.
  * **Gaze Backbone:** `UniGaze` (ViT-Small) or `L2CS-Net` / `ETH-XGaze` (ResNet-18/MobileNetV3) exported to CoreML FP16 on Apple Neural Engine (~2–4 ms) with an uncertainty head ($\mu_x, \mu_y, \sigma_x, \sigma_y$).
  * **Screen Knowledge:** `AXUIElement` Accessibility API (exact buttons, tabs, text lines, caret) + `ScreenCaptureKit` downscaled GPU texture (for games, video, optical flow motion transients).
  * **Implicit Calibration:** `CGEvent` tap capturing mouse clicks, hover pauses, and typing events (storing the eye-feature buffer from $t - 250\text{ ms}$ to $t - 100\text{ ms}$ before each click).
* **Cross-Platform / Browser Prototype (Fastest to Test):**
  * Start from **WebEyeTrack** (`RedForestAI/WebEyeTrack`, TF.js / WebGPU, $<3\text{ ms}$, $k \le 9$ few-shot) + `requestVideoFrameCallback` capture clock (`arXiv:2608.11566`) + direct DOM `getBoundingClientRect()` for every button, link, and text node on the page! (In a browser or Electron app, DOM geometry gives you free pixel-perfect UI targets immediately.)

### Recommended 4-Phase Build Plan

1. **Phase 1 — Honest Baseline & Harness (Weekend):** Capture webcam + 6DoF head pose + pretrained 3D gaze backbone (`UniGaze` or `WebEyeTrack`) + 9-point dot calibration with natural head tilts. Build a live **validation grid** (separate held-out dots!) so you measure true error in degrees and cm, never guessing.
2. **Phase 2 — Continual Implicit Calibration + Saccade-Aware Smoothing:** Add pre-click ($-200\text{ ms}$) ground-truth harvesting with outlier rejection (Huber/RANSAC ridge regression conditioned on head yaw/pitch/distance) + velocity-gated Kalman / 1-Euro smoothing. Watch drift drop during real laptop use.
3. **Phase 3 — Screen-Content Bayesian Fusion:** Pull `AXUIElement` / DOM bounding boxes + screen motion-diff map; run Bayesian target scoring over candidates inside $2\sigma_{\text{cam}}$ + Carr's reading-line HMM when scanning text blocks.
4. **Phase 4 — Optional High-End Boosters:** Add `HiFiGaze`-style corneal screen-reflection features (if running on a 12MP MacBook camera in moderate/dim lighting) and/or a lightweight local VLM semantic prior for ambiguous contexts.

---

## 5. Honest Reality Check: What It Will Nail vs. Where It Will Struggle

| Capability | Feasibility (Webcam + Screen Fusion) | Notes |
| :--- | :--- | :--- |
| Knowing which **window, card, tab, sidebar item, or large button** you're looking at | **Very High (90–98%)** | Well within $1.5^\circ$ + Accessibility Tree fusion. |
| Knowing which **paragraph or line of text** you're reading | **High (85–95%)** | Reading-sweep HMM corrects vertical drift automatically. |
| **Gaze-assisted cursor warping** (look near target -> cursor teleports -> fine-tune with trackpad/click, aka *MAGIC Pointing*) | **Very High** | Feels almost magical; eliminates 80% of cursor travel without needing pixel-perfect gaze. |
| **AI assistant context** ("explain *this* thing I'm looking at" / foveated VLM) | **Very High** | $1.5\text{ cm}$ crop + UI element box gives an LLM/VLM exact context. |
| **Hands-free clicking tiny 12–16 px icons** in dense toolbars (e.g., Figma/Photoshop) without zoom/confirm | **Low** | Below optical floor; requires a "look to zoom / disambiguate" magnifier or key/trackpad confirm. |
| **Exact word/character** on a single isolated glance (no reading sweep) | **Low–Moderate** | Horizontal gaze is better than vertical, but single-word precision is unreliable without reading context. |
| **Harsh backlighting, pitch darkness, or heavy reflective glasses** | **Low–Moderate** | Fundamental RGB limitation (no active IR). Screen brightness helps in dark rooms, but strong window backlighting behind you will degrade tracking. |
| **Very bottom edge of screen (macOS Dock)** | **Moderate** | Upper eyelids occlude the iris from a top-bezel camera; UI snapping helps a lot here. |
