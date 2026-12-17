import SwiftUI
import AppKit
import AVFoundation
import SightlineCore

enum CalibrationSessionMode {
    case fullCalibration
    case accuracyVerification
}

/// Full-screen interactive calibration & held-out accuracy verification window:
/// - Full Calibration (~16s):
///   1. 9-point outer & center fixation-gated grid (9 unique frames per dot)
///   2. 4-point inner diamond (zero smooth-pursuit phase lag, dense interior coverage)
///   3. Interactive 4-direction head-turn compass (← → ↑ ↓) for true 3D VOR head-pose decoupling
/// - Accuracy Verification:
///   5 unseen held-out targets disjoint from all 13 calibration dots, measuring honest raw error.
@MainActor
final class CalibrationOverlayController {
    private var window: KeyableBorderlessWindow?
    private var dismissHandler: (() -> Void)?

    func present(engine: SightlineEngine, mode: CalibrationSessionMode, onDismiss: @escaping () -> Void) {
        close()
        guard let screen = GeometryUtils.screen(for: engine.telemetry.activeDisplay.displayID) else {
            onDismiss()
            return
        }

        let win = KeyableBorderlessWindow(
            contentRect: screen.frame,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false,
            screen: screen
        )
        win.backgroundColor = NSColor.black.withAlphaComponent(0.84)
        win.isOpaque = false
        win.level = .screenSaver
        win.sharingType = .none
        win.isReleasedWhenClosed = false
        win.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]

        let cleanupAndDismiss: () -> Void = { [weak self] in
            let handler = self?.dismissHandler
            self?.dismissHandler = nil
            self?.close()
            handler?()
        }
        self.dismissHandler = onDismiss

        win.onEscapeKey = { [weak engine] in
            engine?.cancelCalibrationOrVerification()
            cleanupAndDismiss()
        }

        let view = CalibrationSessionView(
            engine: engine,
            mode: mode,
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
            // Tracked display vanished; cancel cleanly rather than stranding an offscreen modal overlay.
            engine.cancelCalibrationOrVerification()
            let handler = dismissHandler
            dismissHandler = nil
            close()
            handler?()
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
    let mode: CalibrationSessionMode
    let onClose: () -> Void

    enum Phase {
        case intro
        case dotGrid
        case innerDiamond
        case headTiltCenter
        case verifyGrid
        case complete
    }

    @State private var phase: Phase = .intro
    @State private var dotIndex: Int = 0
    @State private var targetNorm: CGPoint = CGPoint(x: 0.5, y: 0.5)
    @State private var progress: Double = 0
    @State private var isFixationLocked: Bool = false
    @State private var headLeftDone: Bool = false
    @State private var headRightDone: Bool = false
    @State private var headUpDone: Bool = false
    @State private var headDownDone: Bool = false
    @State private var headDeltaYaw: Double = 0
    @State private var headDeltaPitch: Double = 0
    @State private var capturedCount: Int = 0
    @State private var instruction: String = ""
    @State private var verificationReport: VerificationReport?
    @State private var taskHandle: Task<Void, Never>?
    @State private var didEndSessionCleanly: Bool = false
    @State private var activeRunMode: CalibrationSessionMode?

    // 9-point outer & center grid reaching close to real Menu Bar (y=0.05), Dock (y=0.94),
    // and sidebar edges (x=0.06/0.94) so edge targets are interpolated rather than extrapolated.
    private let gridPoints: [CGPoint] = [
        CGPoint(x: 0.50, y: 0.50),
        CGPoint(x: 0.06, y: 0.05),
        CGPoint(x: 0.50, y: 0.05),
        CGPoint(x: 0.94, y: 0.05),
        CGPoint(x: 0.94, y: 0.50),
        CGPoint(x: 0.94, y: 0.94),
        CGPoint(x: 0.50, y: 0.94),
        CGPoint(x: 0.06, y: 0.94),
        CGPoint(x: 0.06, y: 0.50)
    ]

    // 4 interior diamond targets (zero pursuit phase lag, completely disjoint from verification corners)
    private let innerDiamondPoints: [CGPoint] = [
        CGPoint(x: 0.50, y: 0.28),
        CGPoint(x: 0.76, y: 0.50),
        CGPoint(x: 0.50, y: 0.72),
        CGPoint(x: 0.24, y: 0.50)
    ]

    // 5 held-out unseen targets (mid-quadrants + offset center) never in the 13 calibration points
    private let verifyPoints: [CGPoint] = [
        CGPoint(x: 0.26, y: 0.26),
        CGPoint(x: 0.74, y: 0.26),
        CGPoint(x: 0.74, y: 0.74),
        CGPoint(x: 0.26, y: 0.74),
        CGPoint(x: 0.62, y: 0.38)
    ]

    var body: some View {
        GeometryReader { geo in
            ZStack {
                Color.clear

                if phase == .intro {
                    introCard
                } else if phase == .complete {
                    completionCard
                } else {
                    // Active glowing fixation-gated calibration / verification target
                    let px = targetNorm.x * geo.size.width
                    let py = targetNorm.y * geo.size.height
                    let activeColor: Color = (phase == .headTiltCenter || isFixationLocked) ? .mint : .cyan
                    ZStack {
                        if phase == .headTiltCenter {
                            // Compact on-dot 4-quadrant progress halo (26 pt radius — zero peripheral badges!)
                            // so your eyes stay 100% locked on the center white pinpoint while turning head!
                            Circle()
                                .trim(from: 0.39, to: 0.61)
                                .stroke(headLeftDone ? Color.mint : Color.white.opacity(0.24), style: StrokeStyle(lineWidth: 3.5, lineCap: .round))
                                .frame(width: 52, height: 52)
                            Circle()
                                .trim(from: 0.89, to: 1.0)
                                .stroke(headRightDone ? Color.mint : Color.white.opacity(0.24), style: StrokeStyle(lineWidth: 3.5, lineCap: .round))
                                .frame(width: 52, height: 52)
                            Circle()
                                .trim(from: 0.0, to: 0.11)
                                .stroke(headRightDone ? Color.mint : Color.white.opacity(0.24), style: StrokeStyle(lineWidth: 3.5, lineCap: .round))
                                .frame(width: 52, height: 52)
                            Circle()
                                .trim(from: 0.64, to: 0.86)
                                .stroke(headUpDone ? Color.mint : Color.white.opacity(0.24), style: StrokeStyle(lineWidth: 3.5, lineCap: .round))
                                .frame(width: 52, height: 52)
                            Circle()
                                .trim(from: 0.14, to: 0.36)
                                .stroke(headDownDone ? Color.mint : Color.white.opacity(0.24), style: StrokeStyle(lineWidth: 3.5, lineCap: .round))
                                .frame(width: 52, height: 52)
                            // Tight inner head-pose bead stays inside the 20 pt center zone (no off-center eye pull!)
                            Circle()
                                .fill(Color.cyan.opacity(0.85))
                                .frame(width: 7, height: 7)
                                .offset(
                                    x: CGFloat(max(-20.0, min(20.0, headDeltaYaw * 165.0))),
                                    y: CGFloat(max(-20.0, min(20.0, -headDeltaPitch * 240.0)))
                                )
                        }
                        Circle()
                            .stroke(activeColor.opacity(isFixationLocked ? 0.65 : 0.35), lineWidth: isFixationLocked ? 2.5 : 2.0)
                            .frame(width: 44 - 16 * progress, height: 44 - 16 * progress)
                        Circle()
                            .fill(activeColor)
                            .frame(width: 14, height: 14)
                            .shadow(color: activeColor.opacity(0.85), radius: 10)
                        Circle()
                            .fill(Color.white)
                            .frame(width: 4, height: 4)
                    }
                    .position(x: px, y: py)

                    // Dynamically keep instruction pill away from top-row (y=0.05) and bottom-row (y=0.94) dots
                    let placeBarAtBottom = targetNorm.y < 0.45
                    VStack {
                        if placeBarAtBottom { Spacer() }
                        HStack {
                            HStack(spacing: 8) {
                                Circle()
                                    .fill(isFixationLocked ? Color.mint : Color.cyan)
                                    .frame(width: 8, height: 8)
                                Text(instruction)
                                    .font(.system(size: 15, weight: .medium, design: .rounded))
                                    .foregroundStyle(.white)
                            }
                            .padding(.horizontal, 16)
                            .padding(.vertical, 8)
                            .background(.ultraThinMaterial, in: Capsule())
                            Spacer()
                            Button("Cancel (Esc)") { cancel() }
                                .buttonStyle(.bordered)
                                .tint(.white)
                                .keyboardShortcut(.cancelAction)
                        }
                        .padding(24)
                        if !placeBarAtBottom { Spacer() }
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .ignoresSafeArea()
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

    private var introCard: some View {
        VStack(spacing: 18) {
            Image(systemName: mode == .fullCalibration ? "scope" : "checkmark.bullseye")
                .font(.system(size: 42))
                .foregroundStyle(.cyan)
            Text(mode == .fullCalibration ? "15-Second Precision Calibration" : "Held-Out Accuracy Verification")
                .font(.system(size: 24, weight: .bold, design: .rounded))
                .foregroundStyle(.white)
            Text(
                mode == .fullCalibration
                    ? "Keep your eyes locked steadily on each dot as it contracts (13 crisp points), then gently tilt your head while staying locked on the final center dot."
                    : "Look steadily at 5 unseen test points. Sightline will measure true un-snapped raw accuracy in degrees and centimeters."
            )
            .font(.system(size: 14))
            .foregroundStyle(.white.opacity(0.82))
            .multilineTextAlignment(.center)
            .frame(maxWidth: 460)

            if let err = engine.lastError {
                Text(err)
                    .font(.caption)
                    .foregroundStyle(.orange)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 440)
            }

            HStack(spacing: 12) {
                Button("Cancel") { cancel() }
                    .buttonStyle(.bordered)
                    .keyboardShortcut(.cancelAction)
                Button(mode == .fullCalibration ? "Start Calibration" : "Start Test") {
                    startFlow()
                }
                .buttonStyle(.borderedProminent)
                .tint(.cyan)
                .keyboardShortcut(.defaultAction)
            }
            .padding(.top, 6)
        }
        .padding(32)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 20))
        .overlay(RoundedRectangle(cornerRadius: 20).stroke(Color.white.opacity(0.18), lineWidth: 1))
    }

    private var completionCard: some View {
        let effectiveMode = activeRunMode ?? mode
        let runSucceeded: Bool = (effectiveMode == .fullCalibration)
            ? (capturedCount >= 12 && engine.calibrator.isFitted)
            : (verificationReport != nil)
        return VStack(spacing: 16) {
            Image(systemName: runSucceeded ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                .font(.system(size: 44))
                .foregroundStyle(runSucceeded ? .mint : .orange)
            Text(
                effectiveMode == .fullCalibration
                    ? (runSucceeded ? "Calibration Fitted" : "Not Enough Samples")
                    : (verificationReport != nil ? "Accuracy Verified" : "No Samples Captured")
            )
                .font(.system(size: 22, weight: .bold, design: .rounded))
                .foregroundStyle(.white)

            if let rep = verificationReport {
                HStack(spacing: 20) {
                    metricPill(title: "Mean Error", value: String(format: "%.2f°", rep.meanErrorDegrees))
                    metricPill(title: "Screen Offset", value: String(format: "%.2f cm", rep.meanErrorCM))
                    metricPill(title: "Precision (SD)", value: String(format: "%.2f°", rep.precisionSDDegrees))
                }
                Text("Measured across \(rep.sampleCount) unseen raw webcam samples (before UI snapping).")
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.75))
            } else if effectiveMode == .fullCalibration {
                Text(
                    runSucceeded
                        ? "Collected \(capturedCount) high-confidence personal samples."
                        : "Only collected \(capturedCount) samples — ensure your face is visible to the webcam in even lighting and try again."
                )
                    .font(.system(size: 14))
                    .foregroundStyle(.white.opacity(0.82))
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 420)
                if runSucceeded,
                   let loo = engine.telemetry.looErrorDegrees ?? engine.calibrator.currentLOOErrorDegrees(display: engine.telemetry.activeDisplay) {
                    Text(String(format: "Leave-one-out estimate: %.2f°", loo))
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(.cyan)
                }
            } else {
                Text("Ensure your face is visible to the webcam and run the verification test again.")
                    .font(.system(size: 14))
                    .foregroundStyle(.white.opacity(0.82))
            }

            if let err = engine.lastError {
                Text(err)
                    .font(.caption)
                    .foregroundStyle(.orange)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 420)
            }

            HStack(spacing: 12) {
                if effectiveMode == .fullCalibration && verificationReport == nil && runSucceeded {
                    Button("Run 5-Point Accuracy Check") {
                        runVerificationSequence()
                    }
                    .buttonStyle(.bordered)
                    .tint(.mint)
                }
                if !runSucceeded {
                    Button("Try Again") {
                        if effectiveMode == .fullCalibration {
                            startFlow()
                        } else {
                            runVerificationSequence()
                        }
                    }
                    .buttonStyle(.bordered)
                    .tint(.cyan)
                }
                Button("Done") { onClose() }
                    .buttonStyle(.borderedProminent)
                    .tint(.cyan)
                    .keyboardShortcut(.defaultAction)
            }
            .padding(.top, 6)
        }
        .padding(32)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 20))
        .overlay(RoundedRectangle(cornerRadius: 20).stroke(Color.white.opacity(0.18), lineWidth: 1))
    }

    private func metricPill(title: String, value: String) -> some View {
        VStack(spacing: 4) {
            Text(value)
                .font(.system(size: 22, weight: .bold, design: .rounded))
                .foregroundStyle(.cyan)
            Text(title)
                .font(.caption)
                .foregroundStyle(.white.opacity(0.75))
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(Color.white.opacity(0.08), in: RoundedRectangle(cornerRadius: 12))
    }

    private func startFlow() {
        if !engine.isTracking {
            let status = AVCaptureDevice.authorizationStatus(for: .video)
            if status == .notDetermined {
                taskHandle?.cancel()
                taskHandle = Task { @MainActor in
                    let granted = await AVCaptureDevice.requestAccess(for: .video)
                    guard !Task.isCancelled else { return }
                    guard granted else {
                        engine.startTracking() // surfaces permission error cleanly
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
        // If camera permission was denied or capture failed to start, show error on introCard.
        guard engine.isTracking else {
            phase = .intro
            return
        }
        if mode == .fullCalibration {
            runFullCalibrationSequence()
        } else {
            runVerificationSequence()
        }
    }

    /// Waits for saccade arrival + pupil velocity stabilization so calibration dots
    /// NEVER capture mid-saccade frames (which previously corrupted early corner dots).
    private func waitForFixationSettle(minMs: Int, maxMs: Int) async {
        isFixationLocked = false
        try? await Task.sleep(nanoseconds: UInt64(minMs) * 1_000_000)
        if Task.isCancelled { return }
        var elapsed = minMs
        while elapsed < maxMs {
            if Task.isCancelled { return }
            if engine.isCurrentlyFixating() {
                isFixationLocked = true
                // Brief 90 ms confirmation settle after eyes lock in
                try? await Task.sleep(nanoseconds: 90_000_000)
                return
            }
            try? await Task.sleep(nanoseconds: 35_000_000)
            elapsed += 35
        }
        isFixationLocked = true
    }

    private func runFullCalibrationSequence() {
        taskHandle?.cancel()
        didEndSessionCleanly = false
        activeRunMode = .fullCalibration
        engine.beginExplicitCalibration()
        capturedCount = 0
        verificationReport = nil

        taskHandle = Task { @MainActor in
            // Stage 1: 9-point outer & center fixation grid (fixation-gated)
            phase = .dotGrid
            for (idx, pt) in gridPoints.enumerated() {
                if Task.isCancelled { return }
                dotIndex = idx
                targetNorm = pt
                progress = 0
                isFixationLocked = false
                instruction = "Step 1/3 · Look steadily at dot \(idx + 1) of \(gridPoints.count)"
                await waitForFixationSettle(minMs: idx == 0 ? 750 : 460, maxMs: 1450)
                if Task.isCancelled { return }
                var gotForDot = 0
                for attempt in 0..<15 {
                    if Task.isCancelled { return }
                    progress = Double(min(gotForDot + 1, 9)) / 9.0
                    if engine.captureCalibrationSample(
                        targetNorm: pt,
                        source: .explicitDot,
                        weight: 1.4,
                        groupID: "grid_\(idx)"
                    ) {
                        capturedCount += 1
                        gotForDot += 1
                    }
                    if gotForDot >= 9 { break }
                    if attempt < 14 {
                        try? await Task.sleep(nanoseconds: 55_000_000)
                    }
                }
            }

            // Stage 2: 4-point inner diamond (fixation-gated interior anchor points)
            phase = .innerDiamond
            for (idx, pt) in innerDiamondPoints.enumerated() {
                if Task.isCancelled { return }
                dotIndex = idx
                targetNorm = pt
                progress = 0
                isFixationLocked = false
                instruction = "Step 2/3 · Look steadily at inner dot \(idx + 1) of \(innerDiamondPoints.count)"
                await waitForFixationSettle(minMs: 450, maxMs: 1350)
                if Task.isCancelled { return }
                var gotForDot = 0
                for attempt in 0..<13 {
                    if Task.isCancelled { return }
                    progress = Double(min(gotForDot + 1, 8)) / 8.0
                    if engine.captureCalibrationSample(
                        targetNorm: pt,
                        source: .explicitDot,
                        weight: 1.3,
                        groupID: "inner_\(idx)"
                    ) {
                        capturedCount += 1
                        gotForDot += 1
                    }
                    if gotForDot >= 8 { break }
                    if attempt < 12 {
                        try? await Task.sleep(nanoseconds: 55_000_000)
                    }
                }
            }

            // Stage 3: Interactive 4-direction head-turn decoupling (arXiv:2508.10268)
            // Keep eyes locked on the center dot while turning head slightly left, right, up & down
            // until all 4 compass badges turn mint green (or 7.5s max fallback).
            phase = .headTiltCenter
            targetNorm = CGPoint(x: 0.5, y: 0.5)
            progress = 0
            isFixationLocked = false
            headLeftDone = false
            headRightDone = false
            headUpDone = false
            headDownDone = false
            headDeltaYaw = 0
            headDeltaPitch = 0
            instruction = "Step 3/3 · Keep eyes locked on the white center dot — slowly turn head ← → ↑ ↓ to light the ring"
            await waitForFixationSettle(minMs: 650, maxMs: 1300)
            if Task.isCancelled { return }

            // Wait briefly for a live face frame before locking the neutral head-pose baseline
            // so a blink right at stage transition never captures (0, 0) as the resting pose.
            var waitedForFaceMs = 0
            while (!engine.telemetry.isFaceDetected || engine.telemetry.eyeFeatures.isBlinking) && waitedForFaceMs < 900 {
                if Task.isCancelled { return }
                try? await Task.sleep(nanoseconds: 45_000_000)
                waitedForFaceMs += 45
            }
            if Task.isCancelled { return }

            var baseYaw: Double? = engine.telemetry.isFaceDetected ? engine.telemetry.headPose.yaw : nil
            var basePitch: Double? = engine.telemetry.isFaceDetected ? engine.telemetry.headPose.pitch : nil
            let yawThresh = 0.115   // ~6.6 deg real head turn for solid 3D VOR decoupling
            let pitchThresh = 0.068 // ~3.9 deg real head nod/tilt
            let maxSteps = 90       // ~6.8 s generous ceiling
            var tiltCaptured = 0

            for step in 0..<maxSteps {
                if Task.isCancelled { return }
                if engine.telemetry.isFaceDetected && !engine.telemetry.eyeFeatures.isBlinking {
                    let hp = engine.telemetry.headPose
                    if baseYaw == nil {
                        baseYaw = hp.yaw
                        basePitch = hp.pitch
                    }
                    if let by = baseYaw, let bp = basePitch {
                        let dy = hp.yaw - by
                        let dp = hp.pitch - bp
                        headDeltaYaw = dy
                        headDeltaPitch = dp
                        if dy <= -yawThresh { headLeftDone = true }
                        if dy >= yawThresh { headRightDone = true }
                        if dp >= pitchThresh { headUpDone = true }
                        if dp <= -pitchThresh { headDownDone = true }
                    }
                }

                let checks = (headLeftDone ? 1 : 0) + (headRightDone ? 1 : 0) + (headUpDone ? 1 : 0) + (headDownDone ? 1 : 0)
                progress = max(Double(checks) / 4.0, Double(step + 1) / Double(maxSteps))

                // Sample every other tick (~7 Hz, capped at 36 samples, weight 0.45) so head_tilt
                // cleanly excites 3D head-pose decoupling without dominating center-dot weight.
                if step % 2 == 0 && tiltCaptured < 36 {
                    if engine.captureCalibrationSample(
                        targetNorm: targetNorm,
                        source: .explicitDot,
                        weight: 0.45,
                        groupID: "head_tilt"
                    ) {
                        capturedCount += 1
                        tiltCaptured += 1
                    }
                }
                if checks == 4 && tiltCaptured >= 16 {
                    try? await Task.sleep(nanoseconds: 250_000_000)
                    break
                }
                try? await Task.sleep(nanoseconds: 75_000_000)
            }

            if Task.isCancelled { return }
            capturedCount = engine.finishExplicitCalibration(keepImplicit: false)
            didEndSessionCleanly = true
            phase = .complete
        }
    }

    private func runVerificationSequence() {
        taskHandle?.cancel()
        didEndSessionCleanly = false
        activeRunMode = .accuracyVerification
        verificationReport = nil
        engine.beginVerification()

        taskHandle = Task { @MainActor in
            phase = .verifyGrid
            for (idx, pt) in verifyPoints.enumerated() {
                if Task.isCancelled { return }
                targetNorm = pt
                progress = 0
                isFixationLocked = false
                instruction = "Accuracy Check · Look steadily at point \(idx + 1) of \(verifyPoints.count)"
                await waitForFixationSettle(minMs: 520, maxMs: 1350)
                if Task.isCancelled { return }
                for step in 0..<7 {
                    if Task.isCancelled { return }
                    progress = Double(step + 1) / 7.0
                    engine.recordVerificationSample(targetNorm: pt)
                    try? await Task.sleep(nanoseconds: 75_000_000)
                }
            }
            if Task.isCancelled { return }
            verificationReport = engine.finishVerification()
            didEndSessionCleanly = true
            phase = .complete
        }
    }

    private func cancel() {
        didEndSessionCleanly = true
        taskHandle?.cancel()
        engine.cancelCalibrationOrVerification()
        onClose()
    }
}
