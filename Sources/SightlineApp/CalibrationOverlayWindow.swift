import SwiftUI
import AppKit
import AVFoundation
import SightlineCore

enum CalibrationSessionMode: Equatable {
    case quickCalibration
    case precisionCalibration
    case accuracyVerification

    var isCalibration: Bool {
        self == .quickCalibration || self == .precisionCalibration
    }
}

enum CalibrationDismissOutcome: Equatable {
    case completedHideToMenuBar
    case completedOpenControls
    case skippedUsePrevious
    case cancelled
}

/// Full-screen interactive calibration & held-out accuracy verification window.
/// Preserves Sightline's full fixation-gated, pose-novelty-sampled calibration pipeline
/// while presenting a calm, consumer-friendly onboarding and completion flow.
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

        let view = CalibrationSessionView(
            engine: engine,
            initialMode: mode,
            isAutoLaunch: isAutoLaunch,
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
    let onClose: (CalibrationDismissOutcome) -> Void

    enum Phase {
        case intro
        case warmup
        case dotGrid
        case innerDiamond
        case headTiltCenter
        case postureShiftCenter
        case verifyGrid
        case complete
    }

    @State private var selectedMode: CalibrationSessionMode
    @State private var phase: Phase = .intro
    @State private var dotIndex: Int = 0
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
    @State private var instruction: String = ""
    @State private var warmupHint: String? = nil
    @State private var verificationReport: VerificationReport?
    @State private var taskHandle: Task<Void, Never>?
    @State private var didEndSessionCleanly: Bool = false
    @State private var activeRunMode: CalibrationSessionMode?

    init(
        engine: SightlineEngine,
        initialMode: CalibrationSessionMode,
        isAutoLaunch: Bool,
        onClose: @escaping (CalibrationDismissOutcome) -> Void
    ) {
        self.engine = engine
        self.initialMode = initialMode
        self.isAutoLaunch = isAutoLaunch
        self.onClose = onClose
        _selectedMode = State(initialValue: initialMode)
    }

    // Quick 9-point outer & center grid reaching close to Menu Bar (y=0.05), Dock (y=0.94), and side edges.
    private let quickGridPoints: [CGPoint] = [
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

    // Quick 4 interior diamond targets (zero pursuit phase lag)
    private let innerDiamondPoints: [CGPoint] = [
        CGPoint(x: 0.50, y: 0.28),
        CGPoint(x: 0.76, y: 0.50),
        CGPoint(x: 0.50, y: 0.72),
        CGPoint(x: 0.24, y: 0.50)
    ]

    // Precision 25-point (5x5) serpentine grid starting at center:
    // 5 full vertical rows (0.05, 0.275, 0.50, 0.725, 0.94) x 5 horizontal columns (0.05, 0.275, 0.50, 0.725, 0.95)
    private let precisionGridPoints: [CGPoint] = [
        CGPoint(x: 0.500, y: 0.500),
        CGPoint(x: 0.050, y: 0.050),
        CGPoint(x: 0.275, y: 0.050),
        CGPoint(x: 0.500, y: 0.050),
        CGPoint(x: 0.725, y: 0.050),
        CGPoint(x: 0.950, y: 0.050),
        CGPoint(x: 0.950, y: 0.275),
        CGPoint(x: 0.725, y: 0.275),
        CGPoint(x: 0.500, y: 0.275),
        CGPoint(x: 0.275, y: 0.275),
        CGPoint(x: 0.050, y: 0.275),
        CGPoint(x: 0.050, y: 0.500),
        CGPoint(x: 0.275, y: 0.500),
        CGPoint(x: 0.725, y: 0.500),
        CGPoint(x: 0.950, y: 0.500),
        CGPoint(x: 0.950, y: 0.725),
        CGPoint(x: 0.725, y: 0.725),
        CGPoint(x: 0.500, y: 0.725),
        CGPoint(x: 0.275, y: 0.725),
        CGPoint(x: 0.050, y: 0.725),
        CGPoint(x: 0.050, y: 0.940),
        CGPoint(x: 0.275, y: 0.940),
        CGPoint(x: 0.500, y: 0.940),
        CGPoint(x: 0.725, y: 0.940),
        CGPoint(x: 0.950, y: 0.940)
    ]

    // 5 genuinely held-out unseen targets strictly disjoint from BOTH 13-pt and 25-pt grids.
    private let verifyPoints: [CGPoint] = [
        CGPoint(x: 0.17, y: 0.17),
        CGPoint(x: 0.83, y: 0.17),
        CGPoint(x: 0.83, y: 0.82),
        CGPoint(x: 0.17, y: 0.82),
        CGPoint(x: 0.62, y: 0.39)
    ]

    var body: some View {
        GeometryReader { geo in
            ZStack {
                // Soft ambient radial glow on intro & completion cards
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
                } else {
                    activeTargetView(in: geo.size)
                    activeHudBar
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

    // MARK: - Active Fixation Target & Minimalist Guidance Bar

    private func activeTargetView(in size: CGSize) -> some View {
        let px = targetNorm.x * size.width
        let py = targetNorm.y * size.height
        let isPoseStage = (phase == .headTiltCenter || phase == .postureShiftCenter)
        let activeColor: Color = (isPoseStage || isFixationLocked)
            ? SightlineTheme.successMint
            : SightlineTheme.handsFreeAccent

        return ZStack {
            if phase == .headTiltCenter {
                // Compact on-dot 4-quadrant progress halo (28 pt radius — zero peripheral pull!)
                // keeps eyes 100% locked on the center white pinpoint while turning head.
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
                // Tight inner head-pose bead stays inside the 22 pt center zone
                Circle()
                    .fill(SightlineTheme.handsFreeAccent.opacity(0.90))
                    .frame(width: 7, height: 7)
                    .offset(
                        x: CGFloat(max(-22.0, min(22.0, headDeltaYaw * 155.0))),
                        y: CGFloat(max(-22.0, min(22.0, -headDeltaPitch * 260.0)))
                    )
            } else if phase == .postureShiftCenter {
                // Compact on-dot left/right lateral posture-lean halo (zero off-center eye pull!)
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
                // Horizontal posture bead inside center ring
                Circle()
                    .fill(SightlineTheme.handsFreeAccent.opacity(0.92))
                    .frame(width: 7, height: 7)
                    .offset(x: CGFloat(max(-22.0, min(22.0, headDeltaFX * 520.0))), y: 0)
            }

            // Soft outer glow halo
            Circle()
                .fill(activeColor.opacity(isFixationLocked ? 0.22 : 0.12))
                .frame(width: 50 - 10 * progress, height: 50 - 10 * progress)
                .blur(radius: 4)

            // Shrinking capture ring + circular progress fill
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

            // Core target dot
            Circle()
                .fill(activeColor)
                .frame(width: 15, height: 15)
                .shadow(color: activeColor.opacity(0.85), radius: 10)

            // High-contrast foveal white pinpoint
            Circle()
                .fill(Color.white)
                .frame(width: 4.5, height: 4.5)
        }
        .position(x: px, y: py)
        .animation(.easeOut(duration: 0.20), value: targetNorm)
        .animation(.linear(duration: 0.06), value: progress)
    }

    private var activeHudBar: some View {
        // Dynamically dodge top-row (y=0.05) and bottom-row (y=0.94) calibration dots
        let placeBarAtBottom = targetNorm.y < 0.45
        return VStack {
            if placeBarAtBottom { Spacer() }

            HStack(alignment: .center, spacing: 12) {
                VStack(alignment: .leading, spacing: 7) {
                    HStack(spacing: 10) {
                        Circle()
                            .fill(isFixationLocked ? SightlineTheme.successMint : SightlineTheme.handsFreeAccent)
                            .frame(width: 8, height: 8)
                        Text(instruction)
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
                    } else if overallProgress > 0 {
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
                                    .frame(width: max(6, barGeo.size.width * CGFloat(min(1.0, overallProgress))))
                            }
                        }
                        .frame(height: 3.5)
                        .animation(.easeOut(duration: 0.20), value: overallProgress)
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

            if !placeBarAtBottom { Spacer() }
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
        let isCal = selectedMode.isCalibration
        let isPrecision = (selectedMode == .precisionCalibration)
        let hasPreviousCalibration = engine.calibrator.isFitted

        return VStack(spacing: 20) {
            // Emblem & Title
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
                        ? "Sit comfortably facing your screen and follow each glowing dot with your eyes."
                        : "Look steadily at 5 quick test dots to measure how accurate your calibration is."
                )
                .font(.system(size: 13.5))
                .foregroundStyle(.white.opacity(0.76))
                .multilineTextAlignment(.center)
                .frame(maxWidth: 400)
            }

            // Two friendly calibration mode tiles
            if isCal {
                HStack(spacing: 12) {
                    calibrationPresetTile(
                        title: "Quick",
                        duration: "~15 sec",
                        subtitle: "13 dots · Fast everyday tune-up",
                        assetName: "CalQuickIcon",
                        fallbackSymbol: "bolt.fill",
                        selected: !isPrecision,
                        action: {
                            selectedMode = .quickCalibration
                            engine.preferPrecisionCalibration = false
                        }
                    )
                    calibrationPresetTile(
                        title: "Precision",
                        duration: "~30 sec",
                        subtitle: "25 dots · Best corners & head turns",
                        assetName: "CalPrecisionIcon",
                        fallbackSymbol: "scope",
                        selected: isPrecision,
                        action: {
                            selectedMode = .precisionCalibration
                            engine.preferPrecisionCalibration = true
                        }
                    )
                }
            }

            // Friendly 3-item posture tip strip
            HStack(spacing: 18) {
                tipItem(icon: "sun.max.fill", text: "Even lighting")
                tipItem(icon: "person.crop.rectangle", text: "Sit naturally")
                tipItem(icon: "eye.fill", text: "Follow the white center")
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

            // Primary CTA + subtle secondary escape hatches
            VStack(spacing: 10) {
                Button {
                    startFlow()
                } label: {
                    HStack(spacing: 8) {
                        Text(isCal ? "Start Calibration" : "Start Accuracy Check")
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
        .frame(width: 472)
        .background(Color(red: 0.08, green: 0.10, blue: 0.15).opacity(0.92), in: RoundedRectangle(cornerRadius: 24, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 24, style: .continuous)
                .stroke(Color.white.opacity(0.16), lineWidth: 1)
        )
        .shadow(color: .black.opacity(0.55), radius: 34, y: 12)
    }

    private func calibrationPresetTile(
        title: String,
        duration: String,
        subtitle: String,
        assetName: String,
        fallbackSymbol: String,
        selected: Bool,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(alignment: .center, spacing: 8) {
                    SightlineFeatureIconBadge(
                        assetName: assetName,
                        fallbackSymbol: fallbackSymbol,
                        accent: SightlineTheme.handsFreeAccent,
                        isSelected: selected,
                        size: 30
                    )
                    Text(title)
                        .font(.system(size: 14, weight: .bold, design: .rounded))
                        .foregroundStyle(.white)
                    Spacer()
                    Text(duration)
                        .font(.system(size: 11, weight: .semibold, design: .rounded))
                        .foregroundStyle(selected ? SightlineTheme.handsFreeAccent : .white.opacity(0.65))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(
                            (selected ? SightlineTheme.handsFreeAccent : Color.white).opacity(selected ? 0.18 : 0.09),
                            in: Capsule()
                        )
                }
                Text(subtitle)
                    .font(.system(size: 11.5))
                    .foregroundStyle(.white.opacity(0.68))
                    .lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(13)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                selected ? SightlineTheme.handsFreeAccent.opacity(0.14) : Color.white.opacity(0.05),
                in: RoundedRectangle(cornerRadius: 14, style: .continuous)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .stroke(
                        selected ? SightlineTheme.handsFreeAccent.opacity(0.85) : Color.white.opacity(0.12),
                        lineWidth: selected ? 1.5 : 1
                    )
            )
        }
        .buttonStyle(.plain)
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
        let effectiveMode = activeRunMode ?? selectedMode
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

            // Inline Mode Selector right on calibration completion so the user can dive right in!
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

            // Primary & secondary actions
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
        .frame(width: 468)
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

    // MARK: - Calibration & Verification Sequence Execution (Preserved Core Timing & Logic)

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
        guard engine.isTracking else {
            phase = .intro
            return
        }
        switch selectedMode {
        case .precisionCalibration:
            runCalibrationSequence(isPrecision: true)
        case .quickCalibration:
            runCalibrationSequence(isPrecision: false)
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

    private func captureStationaryDot(
        at pt: CGPoint,
        groupID: String,
        targetFrames: Int,
        weight: Double,
        minSettleMs: Int,
        maxSettleMs: Int
    ) async {
        targetNorm = pt
        progress = 0
        isFixationLocked = false
        await waitForFixationSettle(minMs: minSettleMs, maxMs: maxSettleMs)
        if Task.isCancelled { return }

        var gotForDot = 0
        let maxAttempts = targetFrames + 12
        for attempt in 0..<maxAttempts {
            if Task.isCancelled { return }
            progress = Double(min(gotForDot + 1, targetFrames)) / Double(targetFrames)
            if engine.captureCalibrationSample(
                targetNorm: pt,
                source: .explicitDot,
                weight: weight,
                groupID: groupID
            ) {
                capturedCount += 1
                gotForDot += 1
            }
            if gotForDot >= targetFrames { break }
            if attempt < maxAttempts - 1 {
                try? await Task.sleep(nanoseconds: 50_000_000)
            }
        }
    }

    private func runCalibrationSequence(isPrecision: Bool) {
        taskHandle?.cancel()
        didEndSessionCleanly = false
        activeRunMode = isPrecision ? .precisionCalibration : .quickCalibration
        engine.beginExplicitCalibration()
        capturedCount = 0
        verificationReport = nil

        taskHandle = Task { @MainActor in
            await waitForCameraAndFaceReady(timeoutMs: 6000)
            if Task.isCancelled { return }

            if isPrecision {
                // Stage 1: 25-point 5x5 serpentine grid (weights 0.0 -> 0.78 of overall bar)
                phase = .dotGrid
                for (idx, pt) in precisionGridPoints.enumerated() {
                    if Task.isCancelled { return }
                    dotIndex = idx
                    overallProgress = 0.04 + 0.74 * (Double(idx) / Double(precisionGridPoints.count))
                    instruction = "Follow the glowing dot · \(idx + 1) of \(precisionGridPoints.count)"
                    await captureStationaryDot(
                        at: pt,
                        groupID: String(format: "prec_%02d", idx),
                        targetFrames: 8,
                        weight: 1.35,
                        minSettleMs: idx == 0 ? 480 : 340,
                        maxSettleMs: idx == 0 ? 1200 : 1050
                    )
                }
            } else {
                // Stage 1: 13-point quick grid (9 outer + 4 inner, weights 0.0 -> 0.80 of overall bar)
                let totalQuickDots = quickGridPoints.count + innerDiamondPoints.count
                phase = .dotGrid
                for (idx, pt) in quickGridPoints.enumerated() {
                    if Task.isCancelled { return }
                    dotIndex = idx
                    overallProgress = 0.04 + 0.76 * (Double(idx) / Double(totalQuickDots))
                    instruction = "Follow the glowing dot · \(idx + 1) of \(totalQuickDots)"
                    await captureStationaryDot(
                        at: pt,
                        groupID: "grid_\(idx)",
                        targetFrames: 9,
                        weight: 1.4,
                        minSettleMs: idx == 0 ? 520 : 440,
                        maxSettleMs: idx == 0 ? 1350 : 1350
                    )
                }

                phase = .innerDiamond
                for (idx, pt) in innerDiamondPoints.enumerated() {
                    if Task.isCancelled { return }
                    let globalIdx = quickGridPoints.count + idx
                    dotIndex = globalIdx
                    overallProgress = 0.04 + 0.76 * (Double(globalIdx) / Double(totalQuickDots))
                    instruction = "Follow the glowing dot · \(globalIdx + 1) of \(totalQuickDots)"
                    await captureStationaryDot(
                        at: pt,
                        groupID: "inner_\(idx)",
                        targetFrames: 8,
                        weight: 1.3,
                        minSettleMs: 420,
                        maxSettleMs: 1250
                    )
                }
            }

            if Task.isCancelled { return }

            // Head-Turn Decoupling Stage
            await runHeadTurnStage(
                progressStart: isPrecision ? 0.78 : 0.80,
                progressEnd: isPrecision ? 0.91 : 1.0
            )
            if Task.isCancelled { return }

            // Gentle lateral posture lean (Precision only)
            if isPrecision {
                await runPostureShiftStage(progressStart: 0.91, progressEnd: 1.0)
                if Task.isCancelled { return }
            }

            overallProgress = 1.0
            capturedCount = engine.finishExplicitCalibration(keepImplicit: false)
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
        await waitForFixationSettle(minMs: 550, maxMs: 1200)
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
            if checks == 4 {
                instruction = "Nice! Head movement captured"
            } else {
                instruction = "Eyes on the center dot — gently turn your head"
            }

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
        try? await Task.sleep(nanoseconds: 450_000_000)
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
            if checks == 2 {
                instruction = "Great! Finishing up…"
            } else {
                instruction = "Almost done — eyes on center dot, gently lean"
            }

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
