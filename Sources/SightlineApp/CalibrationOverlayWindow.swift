import SwiftUI
import AppKit
import AVFoundation
import SightlineCore

enum CalibrationSessionMode: Equatable {
    case smoothPursuitCalibration
    case accuracyVerification

    var isCalibration: Bool {
        self == .smoothPursuitCalibration
    }
}

enum CalibrationDismissOutcome: Equatable {
    case completedHideToMenuBar
    case completedOpenControls
    case skippedUsePrevious
    case cancelled
}

/// Full-screen interactive calibration & held-out accuracy verification window.
/// Main calibration flow uses Sightline's research-backed Hybrid Smooth-Pursuit Calibration:
/// 1. Cold-start webcam warmup & live-face gate
/// 2. 120Hz silky cosine-eased full-screen smooth glide (~27s) with predictive look-ahead path preview
///    and 9 brief stationary anchor micro-pauses (auto-solving exact camera+pipeline+human lag Δt*)
/// 3. Seamless center continuation into pose-novelty-sampled 4-direction head turn + gentle lateral lean
@MainActor
final class CalibrationOverlayController {
    private var window: KeyableBorderlessWindow?
    private var dismissHandler: ((CalibrationDismissOutcome) -> Void)?

    func present(
        engine: SightlineEngine,
        mode: CalibrationSessionMode,
        isAutoLaunch: Bool = false,
        onDismiss: @escaping (CalibrationDismissOutcome) -> Void
    ) {
        close()
        guard let screen = GeometryUtils.screen(for: engine.telemetry.activeDisplay.displayID) else {
            onDismiss(.cancelled)
            return
        }

        let win = KeyableBorderlessWindow(
            contentRect: screen.frame,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false,
            screen: screen
        )
        win.backgroundColor = NSColor(calibratedRed: 0.03, green: 0.04, blue: 0.07, alpha: 0.88)
        win.isOpaque = false
        win.level = .screenSaver
        win.sharingType = .none
        win.isReleasedWhenClosed = false
        win.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]

        let cleanupAndDismiss: (CalibrationDismissOutcome) -> Void = { [weak self] outcome in
            let handler = self?.dismissHandler
            self?.dismissHandler = nil
            self?.close()
            handler?(outcome)
        }
        self.dismissHandler = onDismiss

        win.onEscapeKey = { [weak engine] in
            engine?.cancelCalibrationOrVerification()
            cleanupAndDismiss(.cancelled)
        }

        let dispH = max(200.0, Double(screen.frame.height))
        let notchH = Double(screen.safeAreaInsets.top)
        let hasNotch = notchH > 1.0
        let menuBarCenterY = CGFloat(
            hasNotch
                ? max(0.014, min(0.024, (notchH * 0.5) / dispH))
                : max(0.014, min(0.022, 16.0 / dispH))
        )
        let notchDipY = CGFloat(
            hasNotch
                ? max(0.048, min(0.068, (notchH + 18.0) / dispH))
                : Double(menuBarCenterY)
        )
        let displayTrajectory = SmoothPursuitTrajectory(
            hasCameraNotch: hasNotch,
            menuBarCenterNormY: menuBarCenterY,
            notchDipNormY: notchDipY
        )

        let view = CalibrationSessionView(
            engine: engine,
            initialMode: mode,
            isAutoLaunch: isAutoLaunch,
            trajectory: displayTrajectory,
            onClose: cleanupAndDismiss
        )
        let hosting = NSHostingView(rootView: view)
        hosting.sizingOptions = []
        hosting.frame = CGRect(origin: .zero, size: screen.frame.size)
        hosting.autoresizingMask = [.width, .height]
        win.contentView = hosting
        win.setFrame(screen.frame, display: true)
        win.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        self.window = win
    }

    func updateFrameForDisplayChange(engine: SightlineEngine) {
        guard let win = window else { return }
        guard let screen = GeometryUtils.screen(for: engine.telemetry.activeDisplay.displayID) else {
            engine.cancelCalibrationOrVerification()
            let handler = dismissHandler
            dismissHandler = nil
            close()
            handler?(.cancelled)
            return
        }
        win.setFrame(screen.frame, display: true)
        win.contentView?.frame = CGRect(origin: .zero, size: screen.frame.size)
    }

    func close() {
        window?.onEscapeKey = nil
        window?.orderOut(nil)
        window = nil
    }
}

private final class KeyableBorderlessWindow: NSWindow {
    var onEscapeKey: (() -> Void)?
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }

    override func cancelOperation(_ sender: Any?) {
        onEscapeKey?()
    }

    override func keyDown(with event: NSEvent) {
        if event.keyCode == 53 { // Escape
            onEscapeKey?()
            return
        }
        super.keyDown(with: event)
    }
}

private struct CalibrationSessionView: View {
    @ObservedObject var engine: SightlineEngine
    let initialMode: CalibrationSessionMode
    let isAutoLaunch: Bool
    let trajectory: SmoothPursuitTrajectory
    let onClose: (CalibrationDismissOutcome) -> Void

    enum Phase {
        case intro
        case warmup
        case smoothPursuit
        case headTiltCenter
        case postureShiftCenter
        case verifyGrid
        case complete
    }

    // 5 genuinely held-out unseen targets strictly disjoint from the smooth-pursuit path & anchors.
    private let verifyPoints: [CGPoint] = [
        CGPoint(x: 0.17, y: 0.17),
        CGPoint(x: 0.83, y: 0.17),
        CGPoint(x: 0.83, y: 0.82),
        CGPoint(x: 0.17, y: 0.82),
        CGPoint(x: 0.62, y: 0.39)
    ]

    @State private var phase: Phase = .intro
    @State private var pursuitStartHostTime: TimeInterval = 0
    @State private var hudBarAtBottom: Bool = false
    @State private var targetNorm: CGPoint = CGPoint(x: 0.5, y: 0.5)
    @State private var progress: Double = 0
    @State private var overallProgress: Double = 0
    @State private var isFixationLocked: Bool = false
    @State private var headLeftDone: Bool = false
    @State private var headRightDone: Bool = false
    @State private var headUpDone: Bool = false
    @State private var headDownDone: Bool = false
    @State private var headDeltaYaw: Double = 0
    @State private var headDeltaPitch: Double = 0
    @State private var leanLeftDone: Bool = false
    @State private var leanRightDone: Bool = false
    @State private var headDeltaFX: Double = 0
    @State private var capturedCount: Int = 0
    @State private var pursuitSummary: SmoothPursuitBuildResult? = nil
    @State private var instruction: String = ""
    @State private var warmupHint: String? = nil
    @State private var verificationReport: VerificationReport?
    @State private var taskHandle: Task<Void, Never>?
    @State private var didEndSessionCleanly: Bool = false
    @State private var activeRunMode: CalibrationSessionMode?

    var body: some View {
        GeometryReader { geo in
            ZStack {
                if phase == .intro || phase == .complete {
                    RadialGradient(
                        colors: [
                            SightlineTheme.handsFreeAccent.opacity(0.14),
                            Color.clear
                        ],
                        center: .center,
                        startRadius: 30,
                        endRadius: min(geo.size.width, geo.size.height) * 0.55
                    )
                    .allowsHitTesting(false)
                }

                if phase == .intro {
                    introCard
                        .transition(.opacity.combined(with: .scale(scale: 0.97)))
                } else if phase == .complete {
                    completionCard
                        .transition(.opacity.combined(with: .scale(scale: 0.97)))
                } else if phase == .smoothPursuit {
                    smoothPursuitStageView(in: geo.size)
                } else {
                    activeStaticTargetView(in: geo.size)
                    activeHudBar(placeAtBottom: targetNorm.y < 0.45, liveInstruction: instruction, liveProgress: overallProgress, isLocked: isFixationLocked)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .ignoresSafeArea()
            .animation(.easeOut(duration: 0.22), value: phase)
            .onExitCommand { cancel() }
            .onDisappear {
                taskHandle?.cancel()
                if !didEndSessionCleanly {
                    engine.cancelCalibrationOrVerification()
                }
            }
        }
        .ignoresSafeArea()
    }

    // MARK: - 120 Hz Silky Smooth-Pursuit Stage (Zero SwiftUI Animation Lag!)

    private func smoothPursuitStageView(in size: CGSize) -> some View {
        TimelineView(.animation) { _ in
            let elapsed = max(0.0, ProcessInfo.processInfo.systemUptime - pursuitStartHostTime)
            let st = trajectory.state(at: elapsed)
            let px = st.point.x * size.width
            let py = st.point.y * size.height
            let activeColor: Color = st.isPaused ? SightlineTheme.successMint : SightlineTheme.handsFreeAccent
            let barProgress = 0.03 + 0.77 * st.overallProgress
            let liveLabel: String = {
                if st.isPaused {
                    return "Hold steady on the white center dot"
                }
                if st.point.y <= trajectory.notchDipNormY + 0.012 {
                    return "Sweeping the top Menu Bar — follow the white pinpoint"
                }
                if st.overallProgress > 0.72 {
                    return "Almost there — follow the gliding dot across center"
                }
                return "Follow the gliding dot with your eyes — keep your head relaxed"
            }()

            // Hysteretic HUD dodging so the bar stays calm instead of bouncing near the midline
            let placeAtBottom: Bool = {
                if st.point.y < 0.34 { return true }
                if st.point.y > 0.64 { return false }
                return hudBarAtBottom
            }()

            ZStack {
                // Predictive look-ahead path ribbon + subtle trailing comet wake (drawn at 120 Hz)
                Canvas { ctx, canvasSize in
                    // Subtle fading trailing wake behind the dot (~0.28s)
                    if elapsed > 0.04 {
                        let wakeSteps = 10
                        let wakeDur = min(0.28, elapsed)
                        var prevPt: CGPoint? = nil
                        for i in 0..<wakeSteps {
                            let frac = Double(i) / Double(wakeSteps - 1) // 0 = oldest, 1 = dot
                            let t = elapsed - wakeDur * (1.0 - frac)
                            let pNorm = trajectory.state(at: t).point
                            let p = CGPoint(x: pNorm.x * canvasSize.width, y: pNorm.y * canvasSize.height)
                            if let prev = prevPt {
                                var seg = Path()
                                seg.move(to: prev)
                                seg.addLine(to: p)
                                ctx.stroke(
                                    seg,
                                    with: .color(SightlineTheme.handsFreeAccent.opacity(0.22 * frac * frac)),
                                    style: StrokeStyle(lineWidth: 2.0 + 3.0 * frac, lineCap: .round)
                                )
                            }
                            prevPt = p
                        }
                    }

                    // Faint predictive look-ahead curve (~0.68s ahead) so human smooth pursuit
                    // shifts from reactive to predictive mode (slashing turn lag!)
                    let aheadPts = trajectory.previewPath(from: elapsed, lookAheadSeconds: 0.68, steps: 16)
                    if aheadPts.count >= 2 {
                        for i in 1..<aheadPts.count {
                            let frac = Double(i) / Double(aheadPts.count - 1)
                            let fade = (1.0 - frac) * (1.0 - frac)
                            let p0 = CGPoint(x: aheadPts[i - 1].x * canvasSize.width, y: aheadPts[i - 1].y * canvasSize.height)
                            let p1 = CGPoint(x: aheadPts[i].x * canvasSize.width, y: aheadPts[i].y * canvasSize.height)
                            var seg = Path()
                            seg.move(to: p0)
                            seg.addLine(to: p1)
                            ctx.stroke(
                                seg,
                                with: .color(Color.white.opacity(0.24 * fade)),
                                style: StrokeStyle(lineWidth: 1.8, lineCap: .round, dash: [4, 5])
                            )
                        }
                    }
                }
                .allowsHitTesting(false)

                // Exact zero-lag visual target orb (no `.animation` modifier on position!)
                ZStack {
                    let ringDiameter: CGFloat = st.isPaused
                        ? CGFloat(44.0 - 16.0 * st.pauseProgress)
                        : 38.0

                    Circle()
                        .fill(activeColor.opacity(st.isPaused ? 0.26 : 0.16))
                        .frame(width: ringDiameter + 10, height: ringDiameter + 10)
                        .blur(radius: 4)

                    Circle()
                        .stroke(activeColor.opacity(0.32), lineWidth: 2.0)
                        .frame(width: ringDiameter, height: ringDiameter)

                    if st.isPaused && st.pauseProgress > 0.02 {
                        Circle()
                            .trim(from: 0, to: CGFloat(min(1.0, st.pauseProgress)))
                            .stroke(SightlineTheme.successMint, style: StrokeStyle(lineWidth: 2.8, lineCap: .round))
                            .rotationEffect(.degrees(-90))
                            .frame(width: ringDiameter, height: ringDiameter)
                    }

                    Circle()
                        .fill(activeColor)
                        .frame(width: 15, height: 15)
                        .shadow(color: activeColor.opacity(0.85), radius: 10)

                    // Crisp 4.5 pt foveal white pinpoint lock target
                    Circle()
                        .fill(Color.white)
                        .frame(width: 4.5, height: 4.5)
                }
                .position(x: px, y: py)

                activeHudBar(
                    placeAtBottom: placeAtBottom,
                    liveInstruction: liveLabel,
                    liveProgress: barProgress,
                    isLocked: st.isPaused
                )
            }
            .onChange(of: placeAtBottom) { _, newVal in
                hudBarAtBottom = newVal
            }
        }
    }

    // MARK: - Static Target (Warmup, Head-Turn, Posture-Lean & Accuracy Verification)

    private func activeStaticTargetView(in size: CGSize) -> some View {
        let px = targetNorm.x * size.width
        let py = targetNorm.y * size.height
        let isPoseStage = (phase == .headTiltCenter || phase == .postureShiftCenter)
        let activeColor: Color = (isPoseStage || isFixationLocked)
            ? SightlineTheme.successMint
            : SightlineTheme.handsFreeAccent

        return ZStack {
            if phase == .headTiltCenter {
                // Compact on-dot 4-quadrant progress halo (zero peripheral pull!)
                Circle()
                    .trim(from: 0.39, to: 0.61)
                    .stroke(
                        headLeftDone ? SightlineTheme.successMint : Color.white.opacity(0.24),
                        style: StrokeStyle(lineWidth: 4.0, lineCap: .round)
                    )
                    .frame(width: 60, height: 60)
                Circle()
                    .trim(from: 0.89, to: 1.0)
                    .stroke(
                        headRightDone ? SightlineTheme.successMint : Color.white.opacity(0.24),
                        style: StrokeStyle(lineWidth: 4.0, lineCap: .round)
                    )
                    .frame(width: 60, height: 60)
                Circle()
                    .trim(from: 0.0, to: 0.11)
                    .stroke(
                        headRightDone ? SightlineTheme.successMint : Color.white.opacity(0.24),
                        style: StrokeStyle(lineWidth: 4.0, lineCap: .round)
                    )
                    .frame(width: 60, height: 60)
                Circle()
                    .trim(from: 0.64, to: 0.86)
                    .stroke(
                        headUpDone ? SightlineTheme.successMint : Color.white.opacity(0.24),
                        style: StrokeStyle(lineWidth: 4.0, lineCap: .round)
                    )
                    .frame(width: 60, height: 60)
                Circle()
                    .trim(from: 0.14, to: 0.36)
                    .stroke(
                        headDownDone ? SightlineTheme.successMint : Color.white.opacity(0.24),
                        style: StrokeStyle(lineWidth: 4.0, lineCap: .round)
                    )
                    .frame(width: 60, height: 60)
                Circle()
                    .fill(SightlineTheme.handsFreeAccent.opacity(0.90))
                    .frame(width: 7, height: 7)
                    .offset(
                        x: CGFloat(max(-22.0, min(22.0, headDeltaYaw * 155.0))),
                        y: CGFloat(max(-22.0, min(22.0, -headDeltaPitch * 260.0)))
                    )
            } else if phase == .postureShiftCenter {
                Circle()
                    .trim(from: 0.36, to: 0.64)
                    .stroke(
                        leanLeftDone ? SightlineTheme.successMint : Color.white.opacity(0.24),
                        style: StrokeStyle(lineWidth: 4.2, lineCap: .round)
                    )
                    .frame(width: 60, height: 60)
                Circle()
                    .trim(from: 0.86, to: 1.0)
                    .stroke(
                        leanRightDone ? SightlineTheme.successMint : Color.white.opacity(0.24),
                        style: StrokeStyle(lineWidth: 4.2, lineCap: .round)
                    )
                    .frame(width: 60, height: 60)
                Circle()
                    .trim(from: 0.0, to: 0.14)
                    .stroke(
                        leanRightDone ? SightlineTheme.successMint : Color.white.opacity(0.24),
                        style: StrokeStyle(lineWidth: 4.2, lineCap: .round)
                    )
                    .frame(width: 60, height: 60)
                Circle()
                    .fill(SightlineTheme.handsFreeAccent.opacity(0.92))
                    .frame(width: 7, height: 7)
                    .offset(x: CGFloat(max(-22.0, min(22.0, headDeltaFX * 520.0))), y: 0)
            }

            Circle()
                .fill(activeColor.opacity(isFixationLocked ? 0.22 : 0.12))
                .frame(width: 50 - 10 * progress, height: 50 - 10 * progress)
                .blur(radius: 4)

            Circle()
                .stroke(activeColor.opacity(0.26), lineWidth: 2.0)
                .frame(width: 42 - 14 * progress, height: 42 - 14 * progress)

            if !isPoseStage && progress > 0 {
                Circle()
                    .trim(from: 0, to: CGFloat(min(1.0, progress)))
                    .stroke(activeColor, style: StrokeStyle(lineWidth: 2.8, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                    .frame(width: 42 - 14 * progress, height: 42 - 14 * progress)
            }

            Circle()
                .fill(activeColor)
                .frame(width: 15, height: 15)
                .shadow(color: activeColor.opacity(0.85), radius: 10)

            Circle()
                .fill(Color.white)
                .frame(width: 4.5, height: 4.5)
        }
        .position(x: px, y: py)
        .animation(.easeOut(duration: 0.20), value: targetNorm)
        .animation(.linear(duration: 0.06), value: progress)
    }

    private func activeHudBar(
        placeAtBottom: Bool,
        liveInstruction: String,
        liveProgress: Double,
        isLocked: Bool
    ) -> some View {
        VStack {
            if placeAtBottom { Spacer() }

            HStack(alignment: .center, spacing: 12) {
                VStack(alignment: .leading, spacing: 7) {
                    HStack(spacing: 10) {
                        Circle()
                            .fill(isLocked ? SightlineTheme.successMint : SightlineTheme.handsFreeAccent)
                            .frame(width: 8, height: 8)
                        Text(liveInstruction)
                            .font(.system(size: 14.5, weight: .medium, design: .rounded))
                            .foregroundStyle(.white)

                        if phase == .headTiltCenter {
                            HStack(spacing: 5) {
                                directionChip("←", done: headLeftDone)
                                directionChip("→", done: headRightDone)
                                directionChip("↑", done: headUpDone)
                                directionChip("↓", done: headDownDone)
                            }
                        } else if phase == .postureShiftCenter {
                            HStack(spacing: 5) {
                                directionChip("← Left", done: leanLeftDone)
                                directionChip("Right →", done: leanRightDone)
                            }
                        }
                    }

                    if let hint = warmupHint, phase == .warmup {
                        Text(hint)
                            .font(.system(size: 12))
                            .foregroundStyle(.white.opacity(0.70))
                    } else if liveProgress > 0 {
                        GeometryReader { barGeo in
                            ZStack(alignment: .leading) {
                                Capsule()
                                    .fill(Color.white.opacity(0.14))
                                Capsule()
                                    .fill(
                                        LinearGradient(
                                            colors: [SightlineTheme.handsFreeAccent, SightlineTheme.successMint],
                                            startPoint: .leading,
                                            endPoint: .trailing
                                        )
                                    )
                                    .frame(width: max(6, barGeo.size.width * CGFloat(min(1.0, liveProgress))))
                            }
                        }
                        .frame(height: 3.5)
                    }
                }
                .padding(.horizontal, 18)
                .padding(.vertical, 11)
                .background(Color.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .stroke(Color.white.opacity(0.14), lineWidth: 1)
                )

                Spacer()

                Button {
                    cancel()
                } label: {
                    HStack(spacing: 6) {
                        Text("Cancel")
                            .font(.system(size: 12.5, weight: .medium, design: .rounded))
                        Text("Esc")
                            .font(.system(size: 10.5, weight: .semibold, design: .rounded))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1.5)
                            .background(Color.white.opacity(0.14), in: RoundedRectangle(cornerRadius: 4))
                    }
                    .foregroundStyle(.white.opacity(0.86))
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(Color.black.opacity(0.45), in: Capsule())
                    .overlay(Capsule().stroke(Color.white.opacity(0.16), lineWidth: 1))
                }
                .buttonStyle(.plain)
                .keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 28)
            .padding(.vertical, 24)

            if !placeAtBottom { Spacer() }
        }
    }

    private func directionChip(_ label: String, done: Bool) -> some View {
        HStack(spacing: 3) {
            if done {
                Image(systemName: "checkmark")
                    .font(.system(size: 9, weight: .bold))
            }
            Text(label)
                .font(.system(size: 11.5, weight: .bold, design: .rounded))
        }
        .foregroundStyle(done ? Color.black : Color.white.opacity(0.82))
        .padding(.horizontal, 7)
        .padding(.vertical, 2.5)
        .background(
            done ? SightlineTheme.successMint : Color.white.opacity(0.12),
            in: Capsule()
        )
        .animation(.spring(response: 0.28, dampingFraction: 0.72), value: done)
    }

    // MARK: - Intro Welcome Card

    private var introCard: some View {
        let isCal = initialMode.isCalibration
        let hasPreviousCalibration = engine.calibrator.isFitted

        return VStack(spacing: 20) {
            VStack(spacing: 10) {
                ZStack {
                    Circle()
                        .fill(SightlineTheme.handsFreeAccent.opacity(0.20))
                        .frame(width: 68, height: 68)
                        .blur(radius: 8)
                    SightlineBrandEmblem(
                        accent: SightlineTheme.handsFreeAccent,
                        isActive: true,
                        size: 54
                    )
                }

                Text(
                    isCal
                        ? (isAutoLaunch ? "Let's calibrate your eyes" : "Recalibrate Sightline")
                        : "Check Tracking Accuracy"
                )
                .font(.system(size: 25, weight: .bold, design: .rounded))
                .foregroundStyle(.white)

                Text(
                    isCal
                        ? "Follow one smooth gliding dot around your screen (~30s). It pauses briefly at the edges and finishes with a quick head turn."
                        : "Look steadily at 5 unseen test dots to measure how accurate your calibration is."
                )
                .font(.system(size: 13.5))
                .foregroundStyle(.white.opacity(0.76))
                .multilineTextAlignment(.center)
                .frame(maxWidth: 410)
            }

            if isCal {
                // Clean 3-step Smooth-Glide Journey Preview
                HStack(spacing: 10) {
                    journeyStepPill(step: "1", title: "Smooth Glide", detail: "Menu bar + full screen")
                    journeyStepPill(step: "2", title: "Head Turn", detail: "← → ↑ ↓ · ~3s")
                    journeyStepPill(step: "3", title: "Gentle Lean", detail: "← Left / Right →")
                }
            }

            HStack(spacing: 18) {
                tipItem(icon: "sun.max.fill", text: "Even lighting")
                tipItem(icon: "person.crop.rectangle", text: "Keep head still on glide")
                tipItem(icon: "eye.fill", text: "Track white pinpoint")
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 9)
            .background(Color.white.opacity(0.06), in: Capsule())

            if let err = engine.lastError {
                Text(err)
                    .font(.caption)
                    .foregroundStyle(.orange)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 410)
            }

            VStack(spacing: 10) {
                Button {
                    startFlow()
                } label: {
                    HStack(spacing: 8) {
                        Text(isCal ? "Start Smooth Calibration" : "Start Accuracy Check")
                            .font(.system(size: 15, weight: .semibold, design: .rounded))
                        Image(systemName: "arrow.right")
                            .font(.system(size: 13, weight: .bold))
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 9)
                }
                .buttonStyle(.borderedProminent)
                .tint(SightlineTheme.handsFreeAccent)
                .controlSize(.large)
                .keyboardShortcut(.defaultAction)

                HStack(spacing: 16) {
                    if isAutoLaunch && isCal && hasPreviousCalibration {
                        Button("Skip & use previous calibration") {
                            skipAndUsePrevious()
                        }
                        .buttonStyle(.plain)
                        .font(.system(size: 12.5, weight: .medium))
                        .foregroundStyle(.white.opacity(0.74))
                    }

                    Button(isAutoLaunch ? "Open Controls" : "Cancel") {
                        cancel()
                    }
                    .buttonStyle(.plain)
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(.white.opacity(0.54))
                    .keyboardShortcut(.cancelAction)
                }
                .padding(.top, 2)
            }
        }
        .padding(32)
        .frame(width: 484)
        .background(Color(red: 0.08, green: 0.10, blue: 0.15).opacity(0.92), in: RoundedRectangle(cornerRadius: 24, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 24, style: .continuous)
                .stroke(Color.white.opacity(0.16), lineWidth: 1)
        )
        .shadow(color: .black.opacity(0.55), radius: 34, y: 12)
    }

    private func journeyStepPill(step: String, title: String, detail: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Text(step)
                    .font(.system(size: 10, weight: .heavy, design: .rounded))
                    .foregroundStyle(.black)
                    .frame(width: 17, height: 17)
                    .background(SightlineTheme.handsFreeAccent, in: Circle())
                Text(title)
                    .font(.system(size: 12, weight: .bold, design: .rounded))
                    .foregroundStyle(.white)
            }
            Text(detail)
                .font(.system(size: 10.5))
                .foregroundStyle(.white.opacity(0.64))
                .lineLimit(1)
        }
        .padding(.horizontal, 11)
        .padding(.vertical, 10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(Color.white.opacity(0.11), lineWidth: 1)
        )
    }

    private func tipItem(icon: String, text: String) -> some View {
        HStack(spacing: 5) {
            Image(systemName: icon)
                .font(.system(size: 10.5))
                .foregroundStyle(SightlineTheme.handsFreeAccent.opacity(0.9))
            Text(text)
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(.white.opacity(0.75))
        }
    }

    // MARK: - Celebratory Completion Card

    private var completionCard: some View {
        let effectiveMode = activeRunMode ?? initialMode
        let runSucceeded: Bool = effectiveMode.isCalibration
            ? (capturedCount >= 12 && engine.calibrator.isFitted)
            : (verificationReport != nil)

        let looDeg = engine.telemetry.looErrorDegrees
            ?? engine.calibrator.currentLOOErrorDegrees(display: engine.telemetry.activeDisplay)
        let quality = CalibrationQuality.evaluate(snapshot: engine.telemetry, fallbackLOODegrees: looDeg)

        return VStack(spacing: 18) {
            ZStack {
                Circle()
                    .fill((runSucceeded ? SightlineTheme.successMint : Color.orange).opacity(0.20))
                    .frame(width: 66, height: 66)
                    .blur(radius: 8)
                Image(systemName: runSucceeded ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                    .font(.system(size: 46))
                    .foregroundStyle(runSucceeded ? SightlineTheme.successMint : .orange)
            }

            VStack(spacing: 6) {
                Text(
                    effectiveMode.isCalibration
                        ? (runSucceeded ? "You're calibrated!" : "Couldn't get a clear read")
                        : (verificationReport != nil ? "Accuracy Checked" : "No Samples Captured")
                )
                .font(.system(size: 24, weight: .bold, design: .rounded))
                .foregroundStyle(.white)

                if let rep = verificationReport {
                    HStack(spacing: 12) {
                        metricPill(title: "Accuracy", value: String(format: "%.1f°", rep.meanErrorDegrees))
                        metricPill(title: "Avg Offset", value: String(format: "%.1f cm", rep.meanErrorCM))
                        metricPill(title: "Steadiness", value: String(format: "%.1f°", rep.precisionSDDegrees))
                    }
                    .padding(.top, 6)
                } else if effectiveMode.isCalibration && runSucceeded {
                    HStack(spacing: 7) {
                        Circle()
                            .fill(quality.color)
                            .frame(width: 8, height: 8)
                        Text("\(quality.badgeTitle) accuracy")
                            .font(.system(size: 13.5, weight: .semibold, design: .rounded))
                            .foregroundStyle(quality.color)
                        if let deg = looDeg, deg.isFinite {
                            Text(String(format: "· ~%.1f°", deg))
                                .font(.system(size: 12.5, weight: .medium, design: .rounded))
                                .foregroundStyle(.white.opacity(0.65))
                        }
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 5)
                    .background(quality.color.opacity(0.14), in: Capsule())

                    if let summary = pursuitSummary {
                        Text(
                            String(
                                format: "Smooth glide · %d clean samples across %d screen zones · %.0f ms lag auto-aligned",
                                summary.samples.count,
                                summary.occupiedSpatialBins,
                                summary.estimatedLagMs
                            )
                        )
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(.white.opacity(0.55))
                        .padding(.top, 2)
                    }
                } else {
                    Text(
                        effectiveMode.isCalibration
                            ? "Make sure your face is centered and evenly lit, then give it another quick try."
                            : "Make sure your face is visible to your webcam and run the accuracy check again."
                    )
                    .font(.system(size: 13.5))
                    .foregroundStyle(.white.opacity(0.78))
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 380)
                }
            }

            if runSucceeded {
                VStack(alignment: .leading, spacing: 8) {
                    Text("ACTIVE MODE")
                        .font(.system(size: 10, weight: .bold, design: .rounded))
                        .tracking(0.6)
                        .foregroundStyle(.white.opacity(0.55))

                    HStack(spacing: 10) {
                        completionModeButton(
                            title: "Hands-Free Mac",
                            subtitle: "Highlight & click UI",
                            assetName: "ModeHandsFreeIcon",
                            fallbackSymbol: "hand.point.up.left.fill",
                            accent: SightlineTheme.handsFreeAccent,
                            selected: !engine.isSkydiveModeEnabled,
                            action: { engine.isSkydiveModeEnabled = false }
                        )
                        completionModeButton(
                            title: "Share Eyes with AI",
                            subtitle: "Live marker for Skydive",
                            assetName: "ModeAIShareIcon",
                            fallbackSymbol: "sparkles",
                            accent: SightlineTheme.aiShareAccent,
                            selected: engine.isSkydiveModeEnabled,
                            action: { engine.isSkydiveModeEnabled = true }
                        )
                    }
                }
                .padding(.top, 2)
            }

            if let err = engine.lastError {
                Text(err)
                    .font(.caption)
                    .foregroundStyle(.orange)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 390)
            }

            VStack(spacing: 10) {
                if runSucceeded {
                    Button {
                        onClose(.completedHideToMenuBar)
                    } label: {
                        HStack(spacing: 8) {
                            Text("Start Tracking")
                                .font(.system(size: 15, weight: .semibold, design: .rounded))
                            Image(systemName: "arrow.right")
                                .font(.system(size: 13, weight: .bold))
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 9)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(SightlineTheme.modeAccent(isAIShare: engine.isSkydiveModeEnabled))
                    .controlSize(.large)
                    .keyboardShortcut(.defaultAction)

                    HStack(spacing: 16) {
                        Button("Open Controls") {
                            onClose(.completedOpenControls)
                        }
                        .buttonStyle(.plain)
                        .font(.system(size: 12.5, weight: .medium))
                        .foregroundStyle(.white.opacity(0.78))

                        if effectiveMode.isCalibration && verificationReport == nil {
                            Button("Run 5-Dot Accuracy Check") {
                                runVerificationSequence()
                            }
                            .buttonStyle(.plain)
                            .font(.system(size: 12.5, weight: .medium))
                            .foregroundStyle(SightlineTheme.handsFreeAccent)
                        }
                    }
                    .padding(.top, 2)

                    Text("Sightline will tuck into your menu bar while tracking · Press ⌥R anytime to recenter")
                        .font(.system(size: 11))
                        .foregroundStyle(.white.opacity(0.48))
                        .multilineTextAlignment(.center)
                } else {
                    Button {
                        if effectiveMode.isCalibration {
                            startFlow()
                        } else {
                            runVerificationSequence()
                        }
                    } label: {
                        Text("Try Again")
                            .font(.system(size: 15, weight: .semibold, design: .rounded))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 9)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(SightlineTheme.handsFreeAccent)
                    .controlSize(.large)
                    .keyboardShortcut(.defaultAction)

                    Button("Close") {
                        onClose(.cancelled)
                    }
                    .buttonStyle(.plain)
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(.white.opacity(0.65))
                }
            }
        }
        .padding(32)
        .frame(width: 472)
        .background(Color(red: 0.08, green: 0.10, blue: 0.15).opacity(0.92), in: RoundedRectangle(cornerRadius: 24, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 24, style: .continuous)
                .stroke(Color.white.opacity(0.16), lineWidth: 1)
        )
        .shadow(color: .black.opacity(0.55), radius: 34, y: 12)
    }

    private func completionModeButton(
        title: String,
        subtitle: String,
        assetName: String,
        fallbackSymbol: String,
        accent: Color,
        selected: Bool,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 10) {
                SightlineFeatureIconBadge(
                    assetName: assetName,
                    fallbackSymbol: fallbackSymbol,
                    accent: accent,
                    isSelected: selected,
                    size: 32
                )
                VStack(alignment: .leading, spacing: 1.5) {
                    Text(title)
                        .font(.system(size: 12.5, weight: .semibold, design: .rounded))
                        .foregroundStyle(.white)
                    Text(subtitle)
                        .font(.system(size: 11))
                        .foregroundStyle(.white.opacity(0.62))
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                selected ? accent.opacity(0.16) : Color.white.opacity(0.05),
                in: RoundedRectangle(cornerRadius: 12, style: .continuous)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .stroke(selected ? accent.opacity(0.85) : Color.white.opacity(0.12), lineWidth: selected ? 1.5 : 1)
            )
        }
        .buttonStyle(.plain)
    }

    private func metricPill(title: String, value: String) -> some View {
        VStack(spacing: 3) {
            Text(value)
                .font(.system(size: 20, weight: .bold, design: .rounded))
                .foregroundStyle(SightlineTheme.handsFreeAccent)
            Text(title)
                .font(.caption2)
                .foregroundStyle(.white.opacity(0.68))
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 10)
        .background(Color.white.opacity(0.07), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    }

    // MARK: - Calibration & Verification Execution

    private func startFlow() {
        if !engine.isTracking {
            let status = AVCaptureDevice.authorizationStatus(for: .video)
            if status == .notDetermined {
                taskHandle?.cancel()
                taskHandle = Task { @MainActor in
                    let granted = await AVCaptureDevice.requestAccess(for: .video)
                    guard !Task.isCancelled else { return }
                    guard granted else {
                        engine.startTracking()
                        return
                    }
                    beginFlowAfterCameraReady()
                }
                return
            }
        }
        beginFlowAfterCameraReady()
    }

    private func beginFlowAfterCameraReady() {
        if !engine.isTracking {
            engine.startTracking()
        }
        guard engine.isTracking else {
            phase = .intro
            return
        }
        switch initialMode {
        case .smoothPursuitCalibration:
            runSmoothPursuitCalibrationSequence()
        case .accuracyVerification:
            runVerificationSequence()
        }
    }

    private func waitForCameraAndFaceReady(timeoutMs: Int = 6000) async {
        phase = .warmup
        targetNorm = CGPoint(x: 0.5, y: 0.5)
        progress = 0
        overallProgress = 0.02
        isFixationLocked = false
        warmupHint = nil
        instruction = "Finding your eyes — look at the center dot…"

        var consecutiveFresh = 0
        var elapsed = 0
        while elapsed < timeoutMs {
            if Task.isCancelled { return }
            if elapsed >= 1800 && warmupHint == nil {
                warmupHint = "Make sure your face is visible to the webcam in even lighting."
            }
            if engine.hasFreshFaceObservation(maxAgeSeconds: 0.35) {
                consecutiveFresh += 1
                if consecutiveFresh >= 3 {
                    isFixationLocked = true
                    warmupHint = nil
                    // Wait for eyes to genuinely settle from the Start button onto the center pinpoint
                    // so anchor_0 (center) is razor-sharp instead of catching mid-saccade arrival!
                    await waitForFixationSettle(minMs: 420, maxMs: 1200)
                    return
                }
            } else {
                consecutiveFresh = 0
            }
            try? await Task.sleep(nanoseconds: 50_000_000)
            elapsed += 50
        }
    }

    private func waitForFixationSettle(minMs: Int, maxMs: Int) async {
        isFixationLocked = false
        try? await Task.sleep(nanoseconds: UInt64(minMs) * 1_000_000)
        if Task.isCancelled { return }
        var elapsed = minMs
        while elapsed < maxMs {
            if Task.isCancelled { return }
            if engine.hasFreshFaceObservation(maxAgeSeconds: 0.35) && engine.isCurrentlyFixating() {
                isFixationLocked = true
                try? await Task.sleep(nanoseconds: 85_000_000)
                return
            }
            try? await Task.sleep(nanoseconds: 35_000_000)
            elapsed += 35
        }
        isFixationLocked = engine.hasFreshFaceObservation(maxAgeSeconds: 0.35)
    }

    private func runSmoothPursuitCalibrationSequence() {
        taskHandle?.cancel()
        didEndSessionCleanly = false
        activeRunMode = .smoothPursuitCalibration
        engine.beginExplicitCalibration()
        capturedCount = 0
        pursuitSummary = nil
        verificationReport = nil

        taskHandle = Task { @MainActor in
            // Stage 0: Cold-start webcam warmup & live face lock at center
            await waitForCameraAndFaceReady(timeoutMs: 6000)
            if Task.isCancelled { return }

            // Stage 1: 120 Hz Smooth Glide with 9 Anchor Micro-Pauses + Lockstep 30 Hz Camera Capture
            let startHost = ProcessInfo.processInfo.systemUptime
            pursuitStartHostTime = startHost
            hudBarAtBottom = false
            phase = .smoothPursuit
            engine.startSmoothPursuitCapture(startHostTime: startHost)

            // Wait accurately on monotonic uptime until trajectory finishes (+180ms tail for lag alignment)
            let endHost = startHost + trajectory.totalDuration + 0.18
            while ProcessInfo.processInfo.systemUptime < endHost {
                if Task.isCancelled {
                    _ = engine.stopSmoothPursuitCapture()
                    return
                }
                let remaining = endHost - ProcessInfo.processInfo.systemUptime
                let sleepNs = UInt64(max(0.015, min(0.050, remaining)) * 1_000_000_000.0)
                try? await Task.sleep(nanoseconds: sleepNs)
            }
            _ = engine.stopSmoothPursuitCapture()
            if Task.isCancelled { return }

            // Stage 2: Seamless center continuation into 4-direction head turn (← → ↑ ↓)
            await runHeadTurnStage(progressStart: 0.80, progressEnd: 0.92)
            if Task.isCancelled { return }

            // Stage 3: Gentle lateral posture lean (← Left / Right →) for 3D head-translation decoupling
            await runPostureShiftStage(progressStart: 0.92, progressEnd: 1.0)
            if Task.isCancelled { return }

            overallProgress = 1.0
            let result = engine.finishSmoothPursuitCalibration(trajectory: trajectory, keepImplicit: false)
            pursuitSummary = result
            capturedCount = result.samples.count
            didEndSessionCleanly = true
            phase = .complete
        }
    }

    private func runHeadTurnStage(progressStart: Double, progressEnd: Double) async {
        phase = .headTiltCenter
        targetNorm = CGPoint(x: 0.5, y: 0.5)
        progress = 0
        overallProgress = progressStart
        isFixationLocked = false
        headLeftDone = false
        headRightDone = false
        headUpDone = false
        headDownDone = false
        headDeltaYaw = 0
        headDeltaPitch = 0
        instruction = "Eyes on the center dot — gently turn your head"
        await waitForFixationSettle(minMs: 420, maxMs: 1100)
        if Task.isCancelled { return }

        var waitedMs = 0
        while engine.latestLiveHeadPose() == nil && waitedMs < 1000 {
            if Task.isCancelled { return }
            try? await Task.sleep(nanoseconds: 45_000_000)
            waitedMs += 45
        }
        if Task.isCancelled { return }

        var baseYaw: Double? = engine.latestLiveHeadPose()?.yaw
        var basePitch: Double? = engine.latestLiveHeadPose()?.pitch
        let yawThresh = 0.130
        let pitchThresh = 0.065
        let maxSteps = 135
        var tiltCaptured = 0
        var lastCapYaw = 0.0
        var lastCapPitch = 0.0
        var lastCapStep = -10

        for step in 0..<maxSteps {
            if Task.isCancelled { return }
            var currentDY = 0.0
            var currentDP = 0.0
            var hasPose = false
            if let hp = engine.latestLiveHeadPose() {
                if baseYaw == nil {
                    baseYaw = hp.yaw
                    basePitch = hp.pitch
                }
                if let by = baseYaw, let bp = basePitch {
                    currentDY = hp.yaw - by
                    currentDP = hp.pitch - bp
                    headDeltaYaw = currentDY
                    headDeltaPitch = currentDP
                    if currentDY <= -yawThresh { headLeftDone = true }
                    if currentDY >= yawThresh { headRightDone = true }
                    if currentDP >= pitchThresh { headUpDone = true }
                    if currentDP <= -pitchThresh { headDownDone = true }
                    hasPose = true
                }
            }

            let checks = (headLeftDone ? 1 : 0) + (headRightDone ? 1 : 0) + (headUpDone ? 1 : 0) + (headDownDone ? 1 : 0)
            instruction = checks == 4
                ? "Nice! Head movement captured"
                : "Eyes on the center dot — gently turn your head"

            let stageFrac = max(Double(checks) / 4.0, Double(step + 1) / Double(maxSteps))
            progress = stageFrac
            overallProgress = progressStart + (progressEnd - progressStart) * stageFrac

            let poseDelta = hypot(currentDY - lastCapYaw, (currentDP - lastCapPitch) * 1.65)
            let isNovelPose = hasPose && (poseDelta >= 0.024 || (step - lastCapStep) >= 6)
            if isNovelPose && tiltCaptured < 44 {
                if engine.captureCalibrationSample(
                    targetNorm: targetNorm,
                    source: .explicitDot,
                    weight: 0.45,
                    groupID: "head_tilt"
                ) {
                    capturedCount += 1
                    tiltCaptured += 1
                    lastCapYaw = currentDY
                    lastCapPitch = currentDP
                    lastCapStep = step
                }
            }
            if checks == 4 && tiltCaptured >= 16 {
                try? await Task.sleep(nanoseconds: 250_000_000)
                break
            }
            try? await Task.sleep(nanoseconds: 75_000_000)
        }
    }

    private func runPostureShiftStage(progressStart: Double, progressEnd: Double) async {
        phase = .postureShiftCenter
        targetNorm = CGPoint(x: 0.5, y: 0.5)
        progress = 0
        overallProgress = progressStart
        isFixationLocked = true
        leanLeftDone = false
        leanRightDone = false
        headDeltaFX = 0
        instruction = "Almost done — eyes on center dot, gently lean"
        try? await Task.sleep(nanoseconds: 400_000_000)
        if Task.isCancelled { return }

        var baseFX: Double? = engine.latestLiveHeadPose()?.faceCenterX
        let shiftThresh = 0.036
        let maxSteps = 95
        var shiftCaptured = 0
        var lastCapFX = 0.0
        var lastCapStep = -10

        for step in 0..<maxSteps {
            if Task.isCancelled { return }
            var currentDFX = 0.0
            var hasPose = false
            if let hp = engine.latestLiveHeadPose() {
                if baseFX == nil { baseFX = hp.faceCenterX }
                if let bfx = baseFX {
                    currentDFX = hp.faceCenterX - bfx
                    headDeltaFX = currentDFX
                    if currentDFX <= -shiftThresh { leanLeftDone = true }
                    if currentDFX >= shiftThresh { leanRightDone = true }
                    hasPose = true
                }
            }

            let checks = (leanLeftDone ? 1 : 0) + (leanRightDone ? 1 : 0)
            instruction = checks == 2
                ? "Great! Fitting your personal gaze model…"
                : "Almost done — eyes on center dot, gently lean"

            let stageFrac = max(Double(checks) / 2.0, Double(step + 1) / Double(maxSteps))
            progress = stageFrac
            overallProgress = progressStart + (progressEnd - progressStart) * stageFrac

            let isNovelShift = hasPose && (abs(currentDFX - lastCapFX) >= 0.009 || (step - lastCapStep) >= 6)
            if isNovelShift && shiftCaptured < 28 {
                if engine.captureCalibrationSample(
                    targetNorm: targetNorm,
                    source: .explicitDot,
                    weight: 0.45,
                    groupID: "head_pose_shift"
                ) {
                    capturedCount += 1
                    shiftCaptured += 1
                    lastCapFX = currentDFX
                    lastCapStep = step
                }
            }
            if checks == 2 && shiftCaptured >= 10 {
                try? await Task.sleep(nanoseconds: 220_000_000)
                break
            }
            try? await Task.sleep(nanoseconds: 75_000_000)
        }
    }

    private func runVerificationSequence() {
        taskHandle?.cancel()
        didEndSessionCleanly = false
        activeRunMode = .accuracyVerification
        verificationReport = nil
        engine.beginVerification()

        taskHandle = Task { @MainActor in
            await waitForCameraAndFaceReady(timeoutMs: 5000)
            if Task.isCancelled { return }

            phase = .verifyGrid
            for (idx, pt) in verifyPoints.enumerated() {
                if Task.isCancelled { return }
                targetNorm = pt
                progress = 0
                overallProgress = Double(idx) / Double(verifyPoints.count)
                isFixationLocked = false
                instruction = "Accuracy Check · Look at dot \(idx + 1) of \(verifyPoints.count)"
                await waitForFixationSettle(minMs: 480, maxMs: 1300)
                if Task.isCancelled { return }
                for step in 0..<8 {
                    if Task.isCancelled { return }
                    progress = Double(step + 1) / 8.0
                    overallProgress = (Double(idx) + progress) / Double(verifyPoints.count)
                    engine.recordVerificationSample(targetNorm: pt)
                    try? await Task.sleep(nanoseconds: 70_000_000)
                }
            }
            if Task.isCancelled { return }
            overallProgress = 1.0
            verificationReport = engine.finishVerification()
            didEndSessionCleanly = true
            phase = .complete
        }
    }

    private func skipAndUsePrevious() {
        didEndSessionCleanly = true
        taskHandle?.cancel()
        engine.cancelCalibrationOrVerification()
        onClose(.skippedUsePrevious)
    }

    private func cancel() {
        didEndSessionCleanly = true
        taskHandle?.cancel()
        engine.cancelCalibrationOrVerification()
        onClose(.cancelled)
    }
}
