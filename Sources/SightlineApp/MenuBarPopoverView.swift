import SwiftUI
import AppKit
import SightlineCore

/// Compact, consumer-friendly macOS Control-Center-style menu bar popover.
/// Lets users pause/resume, switch between Hands-Free and AI Share modes, pin targets,
/// recenter drift, recalibrate, or open the main window in one click.
struct MenuBarPopoverView: View {
    @ObservedObject var engine: SightlineEngine
    @ObservedObject var coordinator: AppCoordinator
    @Environment(\.openWindow) private var openWindow
    @Environment(\.dismiss) private var dismiss

    @State private var copiedInstructions = false

    var body: some View {
        let snap = engine.telemetry
        let isAIShare = engine.isSkydiveModeEnabled
        let accent = SightlineTheme.modeAccent(isAIShare: isAIShare)
        let statusColor: Color = {
            if !engine.isTracking { return .secondary }
            if !snap.isFaceDetected { return .orange }
            return accent
        }()

        VStack(alignment: .leading, spacing: 12) {
            // 1. Header with live status & Pause/Start button
            HStack(spacing: 10) {
                SightlineBrandEmblem(
                    accent: accent,
                    isActive: engine.isTracking,
                    isAIShare: isAIShare,
                    size: 32
                )

                VStack(alignment: .leading, spacing: 1.5) {
                    Text("Sightline")
                        .font(.system(size: 13.5, weight: .bold, design: .rounded))
                    HStack(spacing: 5) {
                        LiveStatusDot(
                            color: statusColor,
                            isPulsing: engine.isTracking && snap.isFaceDetected,
                            size: 6
                        )
                        Text(compactStatusLabel(snap: snap))
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                }

                Spacer(minLength: 6)

                Button {
                    coordinator.toggleTracking()
                } label: {
                    Image(systemName: engine.isTracking ? "pause.fill" : "play.fill")
                        .font(.system(size: 11, weight: .bold))
                        .frame(width: 28, height: 24)
                }
                .buttonStyle(.borderedProminent)
                .tint(engine.isTracking ? Color.secondary.opacity(0.6) : accent)
                .controlSize(.small)
                .disabled(coordinator.isCalibrationPresented)
                .help(engine.isTracking ? "Pause Eye Tracking" : "Start Eye Tracking")
            }

            // 2. Quick Mode Switcher
            HStack(spacing: 6) {
                modeChip(
                    title: "Hands-Free",
                    icon: "hand.point.up.left.fill",
                    accent: SightlineTheme.handsFreeAccent,
                    selected: !isAIShare,
                    action: { engine.isSkydiveModeEnabled = false }
                )
                modeChip(
                    title: "Share with AI",
                    icon: "sparkles",
                    accent: SightlineTheme.aiShareAccent,
                    selected: isAIShare,
                    action: { engine.isSkydiveModeEnabled = true }
                )
            }
            .padding(3)
            .background(Color.primary.opacity(0.05), in: RoundedRectangle(cornerRadius: 10, style: .continuous))

            Divider()

            // 3. Context-Aware Quick Controls
            if isAIShare {
                aiShareQuickSection(snap: snap)
            } else {
                handsFreeQuickSection
            }

            Divider()

            // 4. Calibration & Recenter Quick Bar
            HStack(spacing: 8) {
                Button {
                    _ = engine.recenterDriftAtCurrentCursor()
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "target")
                            .font(.system(size: 11))
                        Text("Recenter")
                            .font(.system(size: 11.5, weight: .medium))
                    }
                    .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(!engine.isTracking || !snap.fused.isCalibrated)
                .help("Look at your cursor and press ⌥R")

                Button {
                    dismiss()
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.08) {
                        coordinator.startCalibration()
                    }
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "scope")
                            .font(.system(size: 11))
                        Text("Recalibrate")
                            .font(.system(size: 11.5, weight: .semibold))
                    }
                    .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .tint(SightlineTheme.handsFreeAccent)
                .controlSize(.small)
                .disabled(coordinator.isCalibrationPresented)
            }

            Divider()

            // 5. Footer Navigation & Quit
            HStack(spacing: 6) {
                footerActionButton(title: "Controls", icon: "macwindow") {
                    dismiss()
                    coordinator.showDashboardWindow(openWindow: openWindow)
                }

                footerActionButton(title: "Settings", icon: "gearshape") {
                    dismiss()
                    coordinator.showDashboardWindow(openWindow: openWindow)
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.06) {
                        coordinator.openSettings(tab: .general)
                    }
                }

                Spacer()

                Button {
                    coordinator.quitApp()
                } label: {
                    Text("Quit")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                }
                .buttonStyle(.plain)
                .keyboardShortcut("q")
            }
        }
        .padding(14)
        .frame(width: 296)
        .onAppear {
            coordinator.registerOpenWindowAction { [openWindow] in
                openWindow(id: "dashboard")
            }
        }
    }

    // MARK: - Subviews

    private func compactStatusLabel(snap: TelemetrySnapshot) -> String {
        if !engine.isTracking {
            return "Paused"
        }
        if !snap.isFaceDetected {
            return "Looking for face…"
        }
        if engine.isSkydiveModeEnabled {
            return "Live to AI Screen Share"
        }
        return snap.fused.isCalibrated ? "Active" : "Uncalibrated preview"
    }

    private func modeChip(
        title: String,
        icon: String,
        accent: Color,
        selected: Bool,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 5) {
                Image(systemName: icon)
                    .font(.system(size: 11, weight: .semibold))
                Text(title)
                    .font(.system(size: 11.5, weight: .semibold, design: .rounded))
            }
            .foregroundStyle(selected ? .white : .secondary)
            .frame(maxWidth: .infinity)
            .padding(.vertical, 6)
            .background(
                selected ? accent : Color.clear,
                in: RoundedRectangle(cornerRadius: 7.5, style: .continuous)
            )
        }
        .buttonStyle(.plain)
    }

    private var handsFreeQuickSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            quickToggle("Focus highlight", isOn: $engine.isOverlayVisible)
            quickToggle("Click with eyes (⌥ Space)", isOn: $engine.isOptionSpaceClickEnabled)
            quickToggle("Jump cursor (⌥ ⌥)", isOn: $engine.isGazeWarpEnabled)
            quickToggle("Hold gaze to click", isOn: $engine.isDwellClickEnabled)
        }
    }

    private func aiShareQuickSection(snap: TelemetrySnapshot) -> some View {
        let pinned = snap.agentContext.pinnedFixation
        return VStack(alignment: .leading, spacing: 8) {
            if let pinned {
                HStack(spacing: 6) {
                    Image(systemName: "pin.fill")
                        .font(.caption2)
                        .foregroundStyle(SightlineTheme.pinGold)
                    Text(pinned.compactLabel)
                        .font(.system(size: 11.5, weight: .semibold, design: .rounded))
                        .lineLimit(1)
                    Spacer()
                    Button("Unpin") {
                        engine.clearPinnedGaze()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 6)
                .background(SightlineTheme.pinGold.opacity(0.14), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            }

            HStack(spacing: 8) {
                Button {
                    _ = engine.togglePinnedGaze()
                } label: {
                    Label(pinned != nil ? "Unpin (⌥G)" : "Pin Spot (⌥G)", systemImage: "pin")
                        .font(.system(size: 11.5, weight: .medium))
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(!engine.isTracking)

                Button {
                    SightlineCopy.copySkydiveInstructions(engine: engine)
                    copiedInstructions = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 2.0) {
                        copiedInstructions = false
                    }
                } label: {
                    Label(
                        copiedInstructions ? "Copied!" : "AI Prompt",
                        systemImage: copiedInstructions ? "checkmark" : "doc.on.doc"
                    )
                    .font(.system(size: 11.5, weight: .medium))
                    .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .tint(copiedInstructions ? SightlineTheme.successMint : SightlineTheme.aiShareAccent)
                .controlSize(.small)
            }

            quickToggle("Show corner label", isOn: $engine.showAgentTelemetryStrip)
        }
    }

    private func quickToggle(_ title: String, isOn: Binding<Bool>) -> some View {
        Toggle(title, isOn: isOn)
            .font(.system(size: 12))
            .toggleStyle(.switch)
            .controlSize(.mini)
    }

    private func footerActionButton(title: String, icon: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 4) {
                Image(systemName: icon)
                    .font(.system(size: 11))
                Text(title)
                    .font(.system(size: 11.5, weight: .medium))
            }
            .foregroundStyle(.primary)
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(Color.primary.opacity(0.05), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
        }
        .buttonStyle(.plain)
    }
}
