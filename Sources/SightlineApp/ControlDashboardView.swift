import SwiftUI
import AppKit
import SightlineCore

/// Minimalist consumer control window for Sightline.
/// - Shows clean Permissions Setup if Camera access hasn't been granted yet.
/// - Otherwise shows a serene mode-based home screen:
///   1. Live status header + Pause/Start + Settings button
///   2. Two clear mode cards: "Hands-Free Mac" vs "Share Eyes with AI"
///   3. Only the 3–4 relevant controls for the active mode
///   4. Calibration health & one-click Recalibrate / Recenter
struct ControlDashboardView: View {
    @ObservedObject var engine: SightlineEngine
    @ObservedObject var permissions: PermissionsManager
    @ObservedObject var coordinator: AppCoordinator
    @Environment(\.openWindow) private var openWindow

    @State private var dismissedPermissionsTip = false
    @State private var copiedInstructions = false

    var body: some View {
        ZStack(alignment: .bottom) {
            Group {
                if !permissions.cameraGranted || coordinator.isOnboardingRequired {
                    OnboardingPermissionsView(
                        permissions: permissions,
                        onContinueToCalibration: {
                            coordinator.completeOnboardingAndCalibrate()
                        },
                        onRelaunchApp: {
                            coordinator.relaunchApp()
                        }
                    )
                } else {
                    mainHomeView
                }
            }
            .frame(minWidth: 416, minHeight: 530)
            .background(Color(nsColor: .windowBackgroundColor))

            // Transient toast banner for actions or errors
            if let toastMessage = engine.lastError ?? engine.lastActionNotice {
                let isError = (engine.lastError != nil)
                HStack(spacing: 8) {
                    Image(systemName: isError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(isError ? .orange : SightlineTheme.successMint)
                    Text(toastMessage)
                        .font(.system(size: 12, weight: .medium, design: .rounded))
                        .lineLimit(2)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 9)
                .background(.regularMaterial, in: Capsule())
                .overlay(
                    Capsule().stroke((isError ? Color.orange : SightlineTheme.successMint).opacity(0.35), lineWidth: 1)
                )
                .shadow(color: .black.opacity(0.18), radius: 10, y: 4)
                .padding(.horizontal, 16)
                .padding(.bottom, 14)
                .transition(.move(edge: .bottom).combined(with: .opacity))
            }
        }
        .animation(.spring(response: 0.30, dampingFraction: 0.82), value: engine.lastActionNotice)
        .animation(.spring(response: 0.30, dampingFraction: 0.82), value: engine.lastError)
        .background(
            WindowAccessor { win in
                coordinator.registerDashboardWindow(win)
            }
        )
        .onAppear {
            coordinator.registerOpenWindowAction { [openWindow] in
                openWindow(id: "dashboard")
            }
            permissions.refresh()
            coordinator.handleAppLaunchIfNeeded()
        }
        .sheet(isPresented: $coordinator.isSettingsPresented) {
            SettingsSheetView(
                engine: engine,
                permissions: permissions,
                selectedTab: $coordinator.settingsTab,
                onStartCalibration: { coordinator.startCalibration() },
                onStartVerification: { coordinator.startVerification() },
                onRelaunchApp: { coordinator.relaunchApp() },
                onDismiss: { coordinator.isSettingsPresented = false }
            )
        }
    }

    // MARK: - Minimalist Consumer Home

    private var mainHomeView: some View {
        let snap = engine.telemetry
        let isAIShare = engine.isSkydiveModeEnabled
        let accent = SightlineTheme.modeAccent(isAIShare: isAIShare)

        return ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                headerBar(snap: snap, accent: accent)

                if !dismissedPermissionsTip && (!permissions.accessibilityGranted || !permissions.screenRecordingGranted) {
                    optionalPermissionsBanner
                }

                modePickerSection

                if isAIShare {
                    aiShareControlsCard(snap: snap)
                } else {
                    handsFreeControlsCard
                }

                calibrationFooterCard(snap: snap)
            }
            .padding(18)
        }
    }

    // MARK: - Header

    private func headerBar(snap: TelemetrySnapshot, accent: Color) -> some View {
        let statusColor: Color = {
            if !engine.isTracking { return .secondary }
            if !snap.isFaceDetected { return .orange }
            return accent
        }()

        return HStack(spacing: 12) {
            SightlineBrandEmblem(
                accent: accent,
                isActive: engine.isTracking,
                isAIShare: engine.isSkydiveModeEnabled,
                size: 42
            )

            VStack(alignment: .leading, spacing: 2.5) {
                Text("Sightline")
                    .font(.system(size: 17, weight: .bold, design: .rounded))

                HStack(spacing: 6) {
                    LiveStatusDot(
                        color: statusColor,
                        isPulsing: engine.isTracking && snap.isFaceDetected,
                        size: 7
                    )
                    Text(SightlineCopy.liveStatusText(engine: engine))
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
            }

            Spacer(minLength: 8)

            Button {
                coordinator.toggleTracking()
            } label: {
                Label(
                    engine.isTracking ? "Pause" : "Start",
                    systemImage: engine.isTracking ? "pause.fill" : "play.fill"
                )
                .font(.system(size: 12.5, weight: .semibold, design: .rounded))
            }
            .buttonStyle(.borderedProminent)
            .tint(engine.isTracking ? Color.secondary.opacity(0.65) : accent)
            .controlSize(.regular)
            .disabled(coordinator.isCalibrationPresented)

            Button {
                coordinator.openSettings(tab: .general)
            } label: {
                Image(systemName: "gearshape.fill")
                    .font(.system(size: 13.5))
            }
            .buttonStyle(.bordered)
            .controlSize(.regular)
            .help("Settings & Diagnostics (⌘,)")
        }
    }

    // MARK: - Subtle Optional Permissions Tip

    private var optionalPermissionsBanner: some View {
        SightlineCard(borderColor: Color.orange.opacity(0.28), padding: 11) {
            HStack(alignment: .center, spacing: 10) {
                Image(systemName: "sparkles.rectangle.stack")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(.orange)

                VStack(alignment: .leading, spacing: 2) {
                    Text("Unlock smarter snapping & clicking")
                        .font(.system(size: 12, weight: .semibold))
                    Text(missingPermissionsHint)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }

                Spacer(minLength: 4)

                HStack(spacing: 6) {
                    if !permissions.accessibilityGranted {
                        Button("Accessibility") {
                            permissions.requestAccessibility()
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                    } else if !permissions.screenRecordingGranted {
                        Button("Screen") {
                            permissions.requestScreenRecording()
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                    }

                    Button {
                        dismissedPermissionsTip = true
                    } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .help("Dismiss for now")
                }
            }
        }
    }

    private var missingPermissionsHint: String {
        switch (permissions.accessibilityGranted, permissions.screenRecordingGranted) {
        case (false, false):
            return "Enable Accessibility and Screen Access in Settings."
        case (false, true):
            return "Enable Accessibility so Sightline can snap & click buttons."
        case (true, false):
            return "Enable Screen Access for even higher gaze precision."
        case (true, true):
            return ""
        }
    }

    // MARK: - Mode Picker

    private var modePickerSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("MODE")
                .font(.system(size: 10.5, weight: .bold, design: .rounded))
                .tracking(0.6)
                .foregroundStyle(.secondary)
                .padding(.leading, 2)

            HStack(spacing: 10) {
                modeTile(
                    title: "Hands-Free Mac",
                    subtitle: "Highlight & click UI with your eyes",
                    assetName: "ModeHandsFreeIcon",
                    fallbackSymbol: "hand.point.up.left.fill",
                    accent: SightlineTheme.handsFreeAccent,
                    selected: !engine.isSkydiveModeEnabled,
                    action: {
                        withAnimation(.spring(response: 0.28, dampingFraction: 0.85)) {
                            engine.isSkydiveModeEnabled = false
                        }
                    }
                )

                modeTile(
                    title: "Share Eyes with AI",
                    subtitle: "Show your gaze to ChatGPT Skydive",
                    assetName: "ModeAIShareIcon",
                    fallbackSymbol: "sparkles",
                    accent: SightlineTheme.aiShareAccent,
                    selected: engine.isSkydiveModeEnabled,
                    action: {
                        withAnimation(.spring(response: 0.28, dampingFraction: 0.85)) {
                            engine.isSkydiveModeEnabled = true
                        }
                    }
                )
            }
        }
    }

    private func modeTile(
        title: String,
        subtitle: String,
        assetName: String,
        fallbackSymbol: String,
        accent: Color,
        selected: Bool,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 9) {
                HStack(alignment: .top) {
                    SightlineFeatureIconBadge(
                        assetName: assetName,
                        fallbackSymbol: fallbackSymbol,
                        accent: accent,
                        isSelected: selected,
                        size: 36
                    )
                    Spacer()
                    Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                        .font(.system(size: 15))
                        .foregroundStyle(selected ? accent : Color.secondary.opacity(0.35))
                }

                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(.system(size: 13.5, weight: .semibold, design: .rounded))
                        .foregroundStyle(.primary)
                    Text(subtitle)
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(13)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                selected ? accent.opacity(0.09) : Color(nsColor: .controlBackgroundColor),
                in: RoundedRectangle(cornerRadius: 14, style: .continuous)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .stroke(selected ? accent.opacity(0.65) : Color.primary.opacity(0.08), lineWidth: selected ? 1.5 : 1)
            )
        }
        .buttonStyle(.plain)
    }

    // MARK: - Hands-Free Mac Mode Controls

    private var handsFreeControlsCard: some View {
        SightlineCard {
            VStack(alignment: .leading, spacing: 11) {
                HStack {
                    Text("HANDS-FREE CONTROLS")
                        .font(.system(size: 10.5, weight: .bold, design: .rounded))
                        .tracking(0.6)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("More…") {
                        coordinator.openSettings(tab: .general)
                    }
                    .buttonStyle(.link)
                    .font(.caption)
                }

                controlRow(
                    title: "On-screen focus highlight",
                    subtitle: "Subtle ring around what you're looking at",
                    isOn: $engine.isOverlayVisible
                )

                Divider()

                controlRow(
                    title: "Click with eyes",
                    subtitle: "Press shortcut to click the highlighted item",
                    shortcut: "⌥ Space",
                    isOn: $engine.isOptionSpaceClickEnabled
                )

                Divider()

                controlRow(
                    title: "Jump cursor to gaze",
                    subtitle: "Double-tap Option to move mouse to your eyes",
                    shortcut: "⌥ ⌥",
                    isOn: $engine.isGazeWarpEnabled
                )

                Divider()

                controlRow(
                    title: "Hold gaze to click",
                    subtitle: String(format: "Look steadily for %.1fs to click automatically", engine.dwellClickSeconds),
                    isOn: $engine.isDwellClickEnabled
                )

                Divider()

                // Compact shortcut cheat-sheet
                HStack(spacing: 12) {
                    HStack(spacing: 5) {
                        KeycapBadge("⌥ R")
                        Text("Recenter")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    HStack(spacing: 5) {
                        KeycapBadge("⌥ Tab")
                        Text("Next target")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                }
                .padding(.top, 2)
            }
        }
    }

    // MARK: - Share Eyes with AI (Skydive) Mode Controls

    private func aiShareControlsCard(snap: TelemetrySnapshot) -> some View {
        let isLive = engine.isTracking && engine.isOverlayVisible
        let pinned = snap.agentContext.pinnedFixation

        return SightlineCard(borderColor: SightlineTheme.aiShareAccent.opacity(0.36), borderWidth: 1.2) {
            VStack(alignment: .leading, spacing: 12) {
                // Live broadcast pill banner
                HStack(spacing: 10) {
                    LiveStatusDot(
                        color: isLive ? SightlineTheme.aiShareAccent : .secondary,
                        isPulsing: isLive,
                        size: 8
                    )
                    VStack(alignment: .leading, spacing: 1.5) {
                        Text(isLive ? "Live to AI Screen Share" : "AI Eye Marker Armed")
                            .font(.system(size: 12.5, weight: .semibold, design: .rounded))
                            .foregroundStyle(isLive ? SightlineTheme.aiShareAccent : .primary)
                        Text(
                            isLive
                                ? "Your magenta eye marker is visible to ChatGPT Skydive. Switch modes before Zoom calls."
                                : "Press Start to show your magenta eye marker to AI assistants."
                        )
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(
                    SightlineTheme.aiShareAccent.opacity(isLive ? 0.10 : 0.05),
                    in: RoundedRectangle(cornerRadius: 10, style: .continuous)
                )

                // Active pinned spot banner (only visible when user has pinned a gaze spot)
                if let pinned {
                    HStack(spacing: 8) {
                        Image(systemName: "pin.fill")
                            .font(.caption)
                            .foregroundStyle(SightlineTheme.pinGold)
                        Text("Pinned: \(pinned.compactLabel)")
                            .font(.system(size: 12, weight: .semibold, design: .rounded))
                            .lineLimit(1)
                        Spacer()
                        Button("Unpin") {
                            engine.clearPinnedGaze()
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 7)
                    .background(SightlineTheme.pinGold.opacity(0.14), in: RoundedRectangle(cornerRadius: 9, style: .continuous))
                }

                // One-click AI Instructions copy + Pin action
                HStack(spacing: 8) {
                    Button {
                        SightlineCopy.copySkydiveInstructions(engine: engine)
                        copiedInstructions = true
                        DispatchQueue.main.asyncAfter(deadline: .now() + 2.4) {
                            copiedInstructions = false
                        }
                    } label: {
                        Label(
                            copiedInstructions ? "Copied Instructions!" : "Copy AI Instructions",
                            systemImage: copiedInstructions ? "checkmark" : "doc.on.doc"
                        )
                        .font(.system(size: 12, weight: .semibold, design: .rounded))
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(copiedInstructions ? SightlineTheme.successMint : SightlineTheme.aiShareAccent)
                    .controlSize(.small)

                    Button(pinned != nil ? "Unpin (⌥G)" : "Pin Spot (⌥G)") {
                        _ = engine.togglePinnedGaze()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(!engine.isTracking)

                    Spacer()
                }

                Text("Paste the instructions once in ChatGPT → Skydive Settings → Custom Instructions.")
                    .font(.caption2)
                    .foregroundStyle(.secondary)

                Divider()

                controlRow(
                    title: "Pin gaze spot hotkey",
                    subtitle: "Press ⌥G to lock a target while speaking",
                    shortcut: "⌥ G",
                    isOn: $engine.isPinGazeHotkeyEnabled
                )

                Divider()

                controlRow(
                    title: "Show corner label",
                    subtitle: "Shows the app & item name in the top corner",
                    isOn: $engine.showAgentTelemetryStrip
                )
            }
        }
    }

    // MARK: - Calibration Footer Card

    private func calibrationFooterCard(snap: TelemetrySnapshot) -> some View {
        let quality = CalibrationQuality.evaluate(snapshot: snap)

        return SightlineCard(padding: 13) {
            HStack(spacing: 10) {
                Circle()
                    .fill(quality.color)
                    .frame(width: 9, height: 9)

                VStack(alignment: .leading, spacing: 2) {
                    Text(quality.headline)
                        .font(.system(size: 13, weight: .semibold, design: .rounded))
                    Text(quality.detailText)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }

                Spacer(minLength: 6)

                if engine.isTracking && snap.fused.isCalibrated {
                    Button {
                        _ = engine.recenterDriftAtCurrentCursor()
                    } label: {
                        Text("Recenter")
                            .font(.system(size: 12, weight: .medium))
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .help("Look at your cursor and press ⌥R to quickly nudge accuracy back into place")
                }

                Button {
                    coordinator.startCalibration()
                } label: {
                    Text(snap.fused.isCalibrated ? "Recalibrate" : "Calibrate")
                        .font(.system(size: 12, weight: .semibold, design: .rounded))
                }
                .buttonStyle(.borderedProminent)
                .tint(SightlineTheme.handsFreeAccent)
                .controlSize(.small)
                .disabled(coordinator.isCalibrationPresented)
            }
        }
    }

    private func controlRow(
        title: String,
        subtitle: String,
        shortcut: String? = nil,
        isOn: Binding<Bool>
    ) -> some View {
        Toggle(isOn: isOn) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(title)
                        .font(.system(size: 12.5, weight: .medium))
                    if let shortcut {
                        KeycapBadge(shortcut)
                    }
                }
                Text(subtitle)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
        .toggleStyle(.switch)
        .controlSize(.small)
    }
}
