import SwiftUI
import AppKit
import SightlineCore

enum SightlineSettingsTab: String, CaseIterable, Identifiable {
    case general = "General"
    case accuracy = "Accuracy"
    case diagnostics = "Diagnostics"

    var id: String { rawValue }

    var icon: String {
        switch self {
        case .general: return "slider.horizontal.3"
        case .accuracy: return "scope"
        case .diagnostics: return "waveform.path.ecg"
        }
    }
}

/// Clean tabbed Settings & Diagnostics sheet so power-user tuning, permissions, radar,
/// and live telemetry stay one click away without cluttering the consumer home window.
struct SettingsSheetView: View {
    @ObservedObject var engine: SightlineEngine
    @ObservedObject var permissions: PermissionsManager
    @Binding var selectedTab: SightlineSettingsTab
    let onStartCalibration: () -> Void
    let onStartVerification: () -> Void
    let onRelaunchApp: () -> Void
    let onDismiss: () -> Void

    @State private var showResetConfirmation = false
    @State private var copiedInstructions = false
    @State private var copiedWSURL = false

    var body: some View {
        VStack(spacing: 0) {
            // Top bar with segmented tabs
            HStack(spacing: 12) {
                Text("Settings")
                    .font(.system(size: 16, weight: .bold, design: .rounded))

                Spacer()

                Picker("Section", selection: $selectedTab) {
                    ForEach(SightlineSettingsTab.allCases) { tab in
                        Label(tab.rawValue, systemImage: tab.icon).tag(tab)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(width: 280)

                Spacer()

                Button("Done") {
                    onDismiss()
                }
                .buttonStyle(.borderedProminent)
                .tint(SightlineTheme.modeAccent(isAIShare: engine.isSkydiveModeEnabled))
                .controlSize(.small)
                .keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 13)
            .background(Color(nsColor: .controlBackgroundColor).opacity(0.65))

            Divider()

            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    switch selectedTab {
                    case .general:
                        generalTab
                    case .accuracy:
                        accuracyTab
                    case .diagnostics:
                        diagnosticsTab
                    }
                }
                .padding(18)
            }
        }
        .frame(width: 520, height: 560)
        .background(Color(nsColor: .windowBackgroundColor))
        .onAppear { permissions.refresh() }
        .alert("Reset Saved Calibration?", isPresented: $showResetConfirmation) {
            Button("Reset Calibration", role: .destructive) {
                engine.resetCalibration()
                engine.notifyUser("Calibration cleared — run calibration to set up again")
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("This clears your personal calibration profile and click-learned adjustments. You can recalibrate anytime with a quick 30-second smooth glide.")
        }
    }

    // MARK: - General Tab

    private var generalTab: some View {
        VStack(alignment: .leading, spacing: 14) {
            // Smooth-Glide Calibration info card
            SightlineCard {
                HStack(alignment: .center, spacing: 12) {
                    VStack(alignment: .leading, spacing: 4) {
                        sectionHeader("SMOOTH-GLIDE CALIBRATION")
                        Text("Follow one gliding dot across the edges & center (~30s) with automatic lag alignment, head turns, and posture lean.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 6)
                    Button("Recalibrate") {
                        onDismiss()
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
                            onStartCalibration()
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(SightlineTheme.handsFreeAccent)
                    .controlSize(.small)
                }
            }

            // Hands-Free Interaction Settings
            SightlineCard {
                VStack(alignment: .leading, spacing: 11) {
                    sectionHeader("HANDS-FREE INTERACTIONS")

                    settingToggleRow(
                        title: "On-screen focus highlight",
                        subtitle: "Shows a gentle ring around the button or text you're looking at",
                        isOn: $engine.isOverlayVisible
                    )
                    Divider()
                    settingToggleRow(
                        title: "Click with eyes",
                        subtitle: "Press shortcut to click the highlighted element",
                        shortcut: "⌥ Space",
                        isOn: $engine.isOptionSpaceClickEnabled
                    )
                    Divider()
                    settingToggleRow(
                        title: "Switch nearby target",
                        subtitle: "Cycle between close buttons or links",
                        shortcut: "⌥ Tab",
                        isOn: $engine.isCandidateCycleEnabled
                    )
                    Divider()
                    settingToggleRow(
                        title: "Jump cursor to gaze",
                        subtitle: "Double-tap Option to move your mouse where you're looking",
                        shortcut: "⌥ ⌥",
                        isOn: $engine.isGazeWarpEnabled
                    )
                    Divider()
                    settingToggleRow(
                        title: "Hold gaze to click",
                        subtitle: "Look steadily at an interactive button or link to click automatically",
                        isOn: $engine.isDwellClickEnabled
                    )

                    if engine.isDwellClickEnabled {
                        HStack(spacing: 10) {
                            Text("Hold duration")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Slider(value: $engine.dwellClickSeconds, in: 0.5...2.0, step: 0.1)
                            Text(String(format: "%.1fs", engine.dwellClickSeconds))
                                .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                                .foregroundStyle(.secondary)
                                .frame(width: 34, alignment: .trailing)
                        }
                        .padding(.leading, 4)
                        .padding(.top, 2)
                    }

                    Divider()
                    settingToggleRow(
                        title: "Auto-scroll near screen edges",
                        subtitle: "Gently scrolls pages when looking near the top or bottom edge",
                        isOn: $engine.isGazeScrollEnabled
                    )
                }
            }

            // Share Eyes with AI Settings
            SightlineCard {
                VStack(alignment: .leading, spacing: 11) {
                    sectionHeader("SHARE EYES WITH AI (SKYDIVE)")

                    settingToggleRow(
                        title: "Pin gaze spot hotkey",
                        subtitle: "Lock a spot on screen while speaking to an AI assistant",
                        shortcut: "⌥ G",
                        isOn: $engine.isPinGazeHotkeyEnabled
                    )
                    Divider()
                    settingToggleRow(
                        title: "Show corner element label",
                        subtitle: "Displays the app and UI item name in a top corner while sharing",
                        isOn: $engine.showAgentTelemetryStrip
                    )
                    Divider()
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("ChatGPT Skydive Instructions")
                                .font(.system(size: 12.5, weight: .medium))
                            Text("Paste once in ChatGPT → Skydive Settings → Custom Instructions")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        Button {
                            SightlineCopy.copySkydiveInstructions(engine: engine)
                            copiedInstructions = true
                            DispatchQueue.main.asyncAfter(deadline: .now() + 2.2) {
                                copiedInstructions = false
                            }
                        } label: {
                            Label(
                                copiedInstructions ? "Copied" : "Copy",
                                systemImage: copiedInstructions ? "checkmark" : "doc.on.doc"
                            )
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                }
            }

            // Permissions
            SightlineCard {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        sectionHeader("MACOS PERMISSIONS")
                        Spacer()
                        Button("Refresh") {
                            permissions.refresh()
                            engine.syncPermissionsAndOptionalServices()
                        }
                        .buttonStyle(.link)
                        .font(.caption)

                        if !permissions.accessibilityGranted || !permissions.screenRecordingGranted {
                            Button("Relaunch") {
                                onRelaunchApp()
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                        }
                    }

                    compactPermissionRow(
                        title: "Camera",
                        subtitle: "Required for webcam eye tracking",
                        granted: permissions.cameraGranted,
                        action: { permissions.requestCamera() }
                    )
                    compactPermissionRow(
                        title: "Accessibility",
                        subtitle: "Snaps to buttons & enables eye clicking",
                        granted: permissions.accessibilityGranted,
                        action: permissions.requestAccessibility
                    )
                    compactPermissionRow(
                        title: "Screen Recording",
                        subtitle: "Improves precision with visual screen context",
                        granted: permissions.screenRecordingGranted,
                        action: permissions.requestScreenRecording
                    )
                }
            }
        }
    }

    // MARK: - Accuracy Tab

    private var accuracyTab: some View {
        let snap = engine.telemetry
        let quality = CalibrationQuality.evaluate(snapshot: snap)

        return VStack(alignment: .leading, spacing: 14) {
            SightlineCard {
                VStack(alignment: .leading, spacing: 12) {
                    HStack(spacing: 10) {
                        Circle()
                            .fill(quality.color)
                            .frame(width: 10, height: 10)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(quality.headline)
                                .font(.system(size: 14, weight: .semibold, design: .rounded))
                            Text(quality.detailText)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                    }

                    HStack(spacing: 8) {
                        Button("Recalibrate Now") {
                            onDismiss()
                            DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
                                onStartCalibration()
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(SightlineTheme.handsFreeAccent)
                        .controlSize(.small)

                        Button("5-Dot Accuracy Check") {
                            onDismiss()
                            DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
                                onStartVerification()
                            }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(!snap.fused.isCalibrated)

                        Button("Recenter (⌥R)") {
                            _ = engine.recenterDriftAtCurrentCursor()
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(!engine.isTracking || !snap.fused.isCalibrated)
                    }
                }
            }

            SightlineCard {
                VStack(alignment: .leading, spacing: 11) {
                    sectionHeader("SMART ACCURACY")

                    settingToggleRow(
                        title: "Smart UI snapping",
                        subtitle: "Uses macOS Accessibility, visual layout, and reading lines to align gaze onto real buttons and text",
                        isOn: $engine.isScreenFusionEnabled
                    )
                    Divider()
                    settingToggleRow(
                        title: "Learn quietly from my clicks",
                        subtitle: "Continuously fine-tunes calibration from your natural clicks and typing without interrupting you",
                        isOn: $engine.isImplicitCalibrationEnabled
                    )
                }
            }

            SightlineCard {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Reset Calibration Data")
                            .font(.system(size: 12.5, weight: .semibold))
                        Text("Clear saved calibration samples (\(snap.explicitCalibrationCount) dot + \(snap.implicitCalibrationCount) click-learned)")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("Reset…", role: .destructive) {
                        showResetConfirmation = true
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
            }
        }
    }

    // MARK: - Diagnostics Tab

    private var diagnosticsTab: some View {
        let snap = engine.telemetry
        let fused = snap.fused

        return VStack(alignment: .leading, spacing: 14) {
            // Live Screen Radar
            liveRadarCard(snap: snap, fused: fused)

            // Engine & Metrics Grid
            SightlineCard {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        sectionHeader("LIVE TELEMETRY")
                        Spacer()
                        Text(engine.isModelLoaded ? snap.neuralBackendName : "Geometric Mode")
                            .font(.system(size: 10.5, weight: .semibold, design: .rounded))
                            .padding(.horizontal, 8)
                            .padding(.vertical, 2.5)
                            .background(SightlineTheme.handsFreeAccent.opacity(0.14), in: Capsule())
                            .foregroundStyle(SightlineTheme.handsFreeAccent)
                    }

                    metricsGrid(snap: snap, fused: fused)
                }
            }

            // Debug Overlays
            SightlineCard {
                VStack(alignment: .leading, spacing: 11) {
                    sectionHeader("DEBUG OVERLAYS")

                    settingToggleRow(
                        title: "Show ±1σ webcam uncertainty ring",
                        subtitle: "Displays the raw calibration uncertainty ellipse in Hands-Free mode",
                        isOn: $engine.showUncertaintyEllipse
                    )
                    .disabled(!engine.isOverlayVisible)

                    Divider()

                    settingToggleRow(
                        title: "Show all detected UI boxes",
                        subtitle: "Outlines every Accessibility element currently visible around your gaze",
                        isOn: $engine.showAccessibilityElementMap
                    )
                    .disabled(!engine.isOverlayVisible)
                }
            }

            // Local WebSocket Developer Stream
            SightlineCard {
                VStack(alignment: .leading, spacing: 10) {
                    let clientCount = engine.streamServer.connectedClientCount
                    HStack {
                        sectionHeader("LOCAL DEVELOPER API")
                        Spacer()
                        Text("\(clientCount) \(clientCount == 1 ? "client" : "clients")")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(clientCount > 0 ? SightlineTheme.successMint : .secondary)
                    }

                    settingToggleRow(
                        title: "Local WebSocket telemetry stream",
                        subtitle: "Streams real-time JSON gaze state locally on ws://127.0.0.1:18421",
                        isOn: $engine.isWebSocketEnabled
                    )

                    HStack(spacing: 8) {
                        Text("ws://127.0.0.1:18421")
                            .font(.system(size: 11.5, design: .monospaced))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button {
                            let pb = NSPasteboard.general
                            pb.clearContents()
                            pb.setString("ws://127.0.0.1:18421", forType: .string)
                            copiedWSURL = true
                            DispatchQueue.main.asyncAfter(deadline: .now() + 2.0) {
                                copiedWSURL = false
                            }
                        } label: {
                            Label(copiedWSURL ? "Copied" : "Copy URL", systemImage: copiedWSURL ? "checkmark" : "doc.on.doc")
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                    }
                }
            }
        }
    }

    private func liveRadarCard(snap: TelemetrySnapshot, fused: FusedGazeState) -> some View {
        let dispW = max(1, snap.activeDisplay.frameTopLeft.width)
        let dispH = max(1, snap.activeDisplay.frameTopLeft.height)
        let aspect = dispW / dispH

        return SightlineCard {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    sectionHeader("LIVE SCREEN RADAR")
                    Spacer()
                    Text(engine.isTracking
                         ? String(format: "%.0f fps · %.1f ms", snap.fps, snap.neuralMs)
                         : "Paused")
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .foregroundStyle(.secondary)
                }

                GeometryReader { geo in
                    let sx = geo.size.width / dispW
                    let sy = geo.size.height / dispH

                    Canvas { ctx, size in
                        ctx.fill(
                            Path(roundedRect: CGRect(origin: .zero, size: size), cornerRadius: 8),
                            with: .color(Color.black.opacity(0.86))
                        )

                        for i in 1...2 {
                            let gx = size.width * CGFloat(i) / 3.0
                            let gy = size.height * CGFloat(i) / 3.0
                            var p = Path()
                            p.move(to: CGPoint(x: gx, y: 0)); p.addLine(to: CGPoint(x: gx, y: size.height))
                            p.move(to: CGPoint(x: 0, y: gy)); p.addLine(to: CGPoint(x: size.width, y: gy))
                            ctx.stroke(p, with: .color(Color.white.opacity(0.08)), lineWidth: 1)
                        }

                        if snap.isFaceDetected &&
                            fused.filteredRawPoint.x.isFinite &&
                            fused.filteredRawPoint.y.isFinite &&
                            fused.fusedPoint.x.isFinite &&
                            fused.fusedPoint.y.isFinite &&
                            fused.sigmaX.isFinite &&
                            fused.sigmaY.isFinite {
                            let rx = fused.filteredRawPoint.x * sx
                            let ry = fused.filteredRawPoint.y * sy
                            let fx = fused.fusedPoint.x * sx
                            let fy = fused.fusedPoint.y * sy

                            let unc = CGRect(
                                x: rx - fused.sigmaX * sx,
                                y: ry - fused.sigmaY * sy,
                                width: fused.sigmaX * 2 * sx,
                                height: fused.sigmaY * 2 * sy
                            )
                            ctx.stroke(Path(ellipseIn: unc), with: .color(SightlineTheme.handsFreeAccent.opacity(0.45)), lineWidth: 1)

                            if let t = fused.snappedTarget {
                                let r = CGRect(
                                    x: t.frame.minX * sx,
                                    y: t.frame.minY * sy,
                                    width: max(4, t.frame.width * sx),
                                    height: max(4, t.frame.height * sy)
                                )
                                ctx.fill(Path(roundedRect: r, cornerRadius: 3), with: .color(SightlineTheme.successMint.opacity(0.25)))
                                ctx.stroke(Path(roundedRect: r, cornerRadius: 3), with: .color(SightlineTheme.successMint), lineWidth: 1.5)
                            }

                            ctx.fill(
                                Path(ellipseIn: CGRect(x: fx - 4.5, y: fy - 4.5, width: 9, height: 9)),
                                with: .color(fused.snappedTarget != nil ? SightlineTheme.successMint : SightlineTheme.handsFreeAccent)
                            )
                        }
                    }
                }
                .aspectRatio(aspect, contentMode: .fit)
                .frame(maxHeight: 155)
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(Color.primary.opacity(0.12), lineWidth: 1))
            }
        }
    }

    private func metricsGrid(snap: TelemetrySnapshot, fused: FusedGazeState) -> some View {
        let accuracyLabel: String = {
            if let rep = snap.lastVerification {
                return String(format: "%.2f° (%.1f cm)", rep.meanErrorDegrees, rep.meanErrorCM)
            }
            if let loo = snap.looErrorDegrees {
                return String(format: "~%.2f° LOO", loo)
            }
            return "Uncalibrated"
        }()

        let sigmaDeg = snap.activeDisplay.cmToDegrees(
            snap.activeDisplay.pointsToCM(CGPoint(x: fused.sigmaX, y: fused.sigmaY)) * 0.707,
            viewingDistanceCM: snap.viewingDistanceCM
        )

        return LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
            statTile(title: "Raw Accuracy", value: accuracyLabel)
            statTile(title: "Uncertainty (1σ)", value: String(format: "±%.2f°", sigmaDeg))
            statTile(title: "Viewing Distance", value: String(format: "%.0f cm", snap.viewingDistanceCM))
            statTile(title: "Calibration Pts", value: "\(snap.explicitCalibrationCount) + \(snap.implicitCalibrationCount) click")
            statTile(title: "Screen Targets", value: "\(snap.candidateTargetCount) active")
            statTile(title: "Reading Drift Y", value: String(format: "%+.0f pt", fused.readingVerticalDriftPt))
        }
    }

    private func statTile(title: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.system(size: 12.5, weight: .semibold, design: .rounded))
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(9)
        .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 9, style: .continuous))
    }

    // MARK: - Reusable Setting Row Helpers

    private func sectionHeader(_ text: String) -> some View {
        Text(text)
            .font(.system(size: 10.5, weight: .bold, design: .rounded))
            .tracking(0.5)
            .foregroundStyle(.secondary)
    }

    private func settingToggleRow(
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
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .toggleStyle(.switch)
        .controlSize(.small)
    }

    private func compactPermissionRow(
        title: String,
        subtitle: String,
        granted: Bool,
        action: @escaping () -> Void
    ) -> some View {
        HStack(spacing: 10) {
            Image(systemName: granted ? "checkmark.circle.fill" : "exclamationmark.circle.fill")
                .foregroundStyle(granted ? SightlineTheme.successMint : .orange)
            VStack(alignment: .leading, spacing: 1) {
                Text(title)
                    .font(.system(size: 12.5, weight: .medium))
                Text(granted ? "Enabled" : subtitle)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            if !granted {
                Button("Enable", action: action)
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
            }
        }
    }
}
