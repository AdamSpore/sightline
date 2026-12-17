import SwiftUI
import AppKit
import SightlineCore

struct ControlDashboardView: View {
    @ObservedObject var engine: SightlineEngine
    @ObservedObject var permissions: PermissionsManager
    let isCalibrationPresented: Bool
    let onStartCalibration: () -> Void
    let onStartVerification: () -> Void

    var body: some View {
        let snap = engine.telemetry
        let fused = snap.fused

        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                headerBar(snap: snap)
                permissionsSection
                lookingAtCard(snap: snap, fused: fused)
                skydiveContextSection(snap: snap)
                miniScreenRadar(snap: snap, fused: fused)
                metricsGrid(snap: snap, fused: fused)
                controlsSection
            }
            .padding(16)
        }
        .frame(minWidth: 480, minHeight: 620)
        .background(Color(nsColor: .windowBackgroundColor))
        .onAppear { permissions.refresh() }
    }

    private func headerBar(snap: TelemetrySnapshot) -> some View {
        HStack(spacing: 12) {
            ZStack {
                Circle()
                    .fill(engine.isTracking ? Color.cyan.opacity(0.18) : Color.secondary.opacity(0.12))
                    .frame(width: 40, height: 40)
                Image(systemName: engine.isTracking ? "eye.fill" : "eye")
                    .font(.system(size: 18, weight: .semibold))
                    .foregroundStyle(engine.isTracking ? .cyan : .secondary)
            }

            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 8) {
                    Text("Sightline")
                        .font(.system(size: 18, weight: .bold, design: .rounded))
                    Text(engine.isModelLoaded ? snap.neuralBackendName : "Geometric Mode")
                        .font(.caption2.weight(.semibold))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Color.cyan.opacity(0.14), in: Capsule())
                        .foregroundStyle(.cyan)
                }
                Text(engine.isTracking
                     ? String(format: "%.0f fps · %.1f ms neural · %@", snap.fps, snap.neuralMs, snap.statusMessage)
                     : "Built-in webcam + screen-content Bayesian eye tracking")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            Spacer()

            Button(engine.isTracking ? "Stop" : "Start") {
                permissions.refresh()
                if engine.isTracking {
                    engine.stopTracking()
                } else if permissions.cameraGranted {
                    engine.startTracking()
                } else {
                    permissions.requestCamera {
                        engine.startTracking()
                    }
                }
            }
            .buttonStyle(.borderedProminent)
            .tint(engine.isTracking ? .red : .cyan)
            .disabled(isCalibrationPresented)
        }
    }

    @ViewBuilder
    private var permissionsSection: some View {
        if !permissions.cameraGranted || !permissions.accessibilityGranted || !permissions.screenRecordingGranted {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("macOS Permissions")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("Refresh") {
                        permissions.refresh()
                        engine.syncPermissionsAndOptionalServices()
                    }
                        .buttonStyle(.link)
                        .font(.caption)
                    if !permissions.screenRecordingGranted || !permissions.accessibilityGranted {
                        Button("Relaunch") {
                            engine.stopTracking()
                            engine.streamServer.stop()
                            engine.calibrator.flushPendingDiskIO()
                            permissions.relaunchApp()
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                    }
                }
                HStack(spacing: 8) {
                    permissionPill(
                        title: "Camera",
                        subtitle: "Required",
                        granted: permissions.cameraGranted,
                        action: { permissions.requestCamera() }
                    )
                    permissionPill(
                        title: "Accessibility",
                        subtitle: "UI Snapping & Clicks",
                        granted: permissions.accessibilityGranted,
                        action: permissions.requestAccessibility
                    )
                    permissionPill(
                        title: "Screen Recording",
                        subtitle: "Saliency & Glint",
                        granted: permissions.screenRecordingGranted,
                        action: permissions.requestScreenRecording
                    )
                }
                if !permissions.screenRecordingGranted || !permissions.accessibilityGranted {
                    Text("macOS requires quitting & relaunching Sightline after toggling Screen Recording (or toggling Accessibility off & back on after an app update).")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(12)
            .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 12))
            .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.primary.opacity(0.08), lineWidth: 1))
        }
    }

    private func permissionPill(title: String, subtitle: String, granted: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 4) {
                    Image(systemName: granted ? "checkmark.circle.fill" : "exclamationmark.circle.fill")
                        .foregroundStyle(granted ? .green : .orange)
                        .font(.caption)
                    Text(title)
                        .font(.caption.weight(.semibold))
                }
                Text(granted ? "Granted" : subtitle)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(8)
            .background(
                (granted ? Color.green : Color.orange).opacity(0.08),
                in: RoundedRectangle(cornerRadius: 8)
            )
        }
        .buttonStyle(.plain)
    }

    private func lookingAtCard(snap: TelemetrySnapshot, fused: FusedGazeState) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("CURRENTLY LOOKING AT")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(.secondary)
                Spacer()
                Text(fused.motionState.rawValue.uppercased())
                    .font(.caption2.weight(.semibold))
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2)
                    .background(Color.primary.opacity(0.07), in: Capsule())
            }

            if let target = fused.snappedTarget {
                HStack(alignment: .center, spacing: 10) {
                    Image(systemName: iconForKind(target.kind))
                        .font(.title3)
                        .foregroundStyle(.mint)
                        .frame(width: 28)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(target.title.isEmpty ? target.role : target.title)
                            .font(.system(size: 14, weight: .semibold))
                            .lineLimit(1)
                        let wPt = target.frame.width.isFinite ? Int(max(0, min(100_000, target.frame.width.rounded()))) : 0
                        let hPt = target.frame.height.isFinite ? Int(max(0, min(100_000, target.frame.height.rounded()))) : 0
                        Text("\(target.appName) · \(target.kind.rawValue) · \(wPt)×\(hPt) pt")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Text("\(Int(round(fused.snapConfidence * 100)))%")
                        .font(.system(size: 16, weight: .bold, design: .rounded))
                        .foregroundStyle(.mint)
                }
            } else {
                Text(snap.isFaceDetected ? "Open canvas / blank region (no hallucinated snap)" : "Start tracking to inspect gaze targets")
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)
            }

            if let notice = engine.lastActionNotice {
                Text(notice)
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.cyan)
            }

            if let err = engine.lastError {
                Text(err)
                    .font(.caption)
                    .foregroundStyle(.red)
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.primary.opacity(0.08), lineWidth: 1))
    }

    private func skydiveContextSection(snap: TelemetrySnapshot) -> some View {
        let skydiveAccent = Color(red: 1.0, green: 0.14, blue: 0.60)
        let isLiveToSkydive = engine.isSkydiveModeEnabled && engine.isTracking && engine.isOverlayVisible
        let pinned = snap.agentContext.pinnedFixation

        return VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: 8) {
                Image(systemName: "viewfinder")
                    .font(.caption.weight(.bold))
                    .foregroundStyle(engine.isSkydiveModeEnabled ? skydiveAccent : .secondary)
                Text("OPENAI SKYDIVE · LIVE EYE CONTEXT")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(.secondary)
                Spacer()
                Text(isLiveToSkydive ? "LIVE TO SKYDIVE" : (engine.isSkydiveModeEnabled ? "ARMED" : "OFF"))
                    .font(.caption2.weight(.heavy))
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2)
                    .background(
                        (isLiveToSkydive ? skydiveAccent : Color.primary).opacity(isLiveToSkydive ? 0.18 : 0.07),
                        in: Capsule()
                    )
                    .foregroundStyle(isLiveToSkydive ? skydiveAccent : .secondary)
            }

            Toggle(isOn: $engine.isSkydiveModeEnabled) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Share \"USER EYES\" Reticle with Skydive")
                        .font(.system(size: 12.5, weight: .semibold))
                    Text("Shows a clean magenta USER EYES reticle to Skydive's live screen stream (no UI boxes or previous-look trail) and ignores Skydive's synthetic mouse clicks. Turn off for Zoom/screen shares.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }

            if engine.isSkydiveModeEnabled {
                VStack(alignment: .leading, spacing: 6) {
                    Toggle("Corner \"USER EYES\" Metadata Card (Optional App & Element Label)", isOn: $engine.showAgentTelemetryStrip)
                    Toggle("Pin Eye Location Hotkey (Option + G Locks Spot While Talking)", isOn: $engine.isPinGazeHotkeyEnabled)
                }
                .font(.system(size: 12))
                .padding(.leading, 4)

                if let pinned {
                    HStack(spacing: 6) {
                        Image(systemName: "pin.fill")
                            .font(.caption)
                            .foregroundStyle(.orange)
                        Text("Pinned: \(pinned.compactLabel)")
                            .font(.caption.weight(.semibold))
                            .lineLimit(1)
                        Spacer()
                        Button("Unpin") { engine.clearPinnedGaze() }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                    }
                    .padding(.horizontal, 8)
                    .padding(.vertical, 5)
                    .background(Color.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))
                }
            }

            HStack(spacing: 8) {
                Button {
                    let pb = NSPasteboard.general
                    pb.clearContents()
                    pb.setString(AgentGazeContext.skydiveCustomInstructions, forType: .string)
                    engine.notifyUser("Copied! Paste once into ChatGPT → Skydive Settings → Custom Instructions")
                } label: {
                    Label("Copy One-Time Skydive Legend", systemImage: "doc.on.doc")
                }
                .buttonStyle(.borderedProminent)
                .tint(engine.isSkydiveModeEnabled ? skydiveAccent : .cyan)
                .controlSize(.small)

                Spacer()

                if engine.isSkydiveModeEnabled {
                    Button(pinned != nil ? "Unpin (⌥G)" : "Pin (⌥G)") {
                        _ = engine.togglePinnedGaze()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(!engine.isTracking)
                }
            }

            Text("Works automatically over live screen capture. Optionally paste the legend once into ChatGPT → Skydive Settings → Custom Instructions so it knows the magenta reticle is your eyes.")
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 12))
        .overlay(
            RoundedRectangle(cornerRadius: 12).stroke(
                engine.isSkydiveModeEnabled ? skydiveAccent.opacity(0.42) : Color.primary.opacity(0.08),
                lineWidth: engine.isSkydiveModeEnabled ? 1.2 : 1
            )
        )
    }

    private func miniScreenRadar(snap: TelemetrySnapshot, fused: FusedGazeState) -> some View {
        let dispW = max(1, snap.activeDisplay.frameTopLeft.width)
        let dispH = max(1, snap.activeDisplay.frameTopLeft.height)
        let aspect = dispW / dispH

        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("LIVE SCREEN RADAR")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(.secondary)
                Spacer()
                Button("Calibrate (15s)") { onStartCalibration() }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .tint(.cyan)
                Button("Verify Accuracy") { onStartVerification() }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(!fused.isCalibrated)
            }

            GeometryReader { geo in
                let sx = geo.size.width / dispW
                let sy = geo.size.height / dispH

                Canvas { ctx, size in
                    ctx.fill(Path(roundedRect: CGRect(origin: .zero, size: size), cornerRadius: 8),
                             with: .color(Color.black.opacity(0.86)))

                    // Subtle 3x3 calibration grid lines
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
                        ctx.stroke(Path(ellipseIn: unc), with: .color(.cyan.opacity(0.45)), lineWidth: 1)

                        if let t = fused.snappedTarget {
                            let r = CGRect(
                                x: t.frame.minX * sx,
                                y: t.frame.minY * sy,
                                width: max(4, t.frame.width * sx),
                                height: max(4, t.frame.height * sy)
                            )
                            ctx.fill(Path(roundedRect: r, cornerRadius: 3), with: .color(.mint.opacity(0.25)))
                            ctx.stroke(Path(roundedRect: r, cornerRadius: 3), with: .color(.mint), lineWidth: 1.5)
                        }

                        ctx.fill(Path(ellipseIn: CGRect(x: fx - 4.5, y: fy - 4.5, width: 9, height: 9)),
                                 with: .color(fused.snappedTarget != nil ? .mint : .cyan))
                    }
                }
            }
            .aspectRatio(aspect, contentMode: .fit)
            .frame(maxHeight: 170)
            .clipShape(RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.primary.opacity(0.12), lineWidth: 1))
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.primary.opacity(0.08), lineWidth: 1))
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
            statBox(title: "Raw Accuracy", value: accuracyLabel)
            statBox(title: "Uncertainty (1σ)", value: String(format: "±%.2f°", sigmaDeg))
            statBox(title: "Viewing Distance", value: String(format: "%.0f cm", snap.viewingDistanceCM))
            statBox(title: "Calibration Pts", value: "\(snap.explicitCalibrationCount) + \(snap.implicitCalibrationCount) click")
            statBox(title: "Screen Targets", value: "\(snap.candidateTargetCount) active")
            statBox(title: "Reading Drift Y", value: String(format: "%+.0f pt", fused.readingVerticalDriftPt))
        }
    }

    private func statBox(title: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.system(size: 13, weight: .semibold, design: .rounded))
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(9)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.primary.opacity(0.07), lineWidth: 1))
    }

    private var controlsSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("INTELLIGENCE & INTERACTION")
                .font(.caption2.weight(.bold))
                .foregroundStyle(.secondary)

            Toggle("Screen-Content Bayesian Fusion (Accessibility + Saliency + Reading Lines)", isOn: $engine.isScreenFusionEnabled)
            Toggle("Continual Pre-Click Self-Calibration (Learns silently from normal clicks)", isOn: $engine.isImplicitCalibrationEnabled)
            Toggle("Floating Accessibility Focus Ring & HUD", isOn: $engine.isOverlayVisible)
            Toggle("Show All Detected UI Elements (Accessibility Map)", isOn: $engine.showAccessibilityElementMap)
                .disabled(!engine.isOverlayVisible)
            Toggle("Show ±1σ Webcam Uncertainty Ring", isOn: $engine.showUncertaintyEllipse)
                .disabled(!engine.isOverlayVisible)
            Toggle("MAGIC Pointing (Double-tap Option to warp cursor to gaze)", isOn: $engine.isGazeWarpEnabled)
            Toggle("Hands-Free Click (Option + Space clicks highlighted UI element)", isOn: $engine.isOptionSpaceClickEnabled)
            Toggle("Candidate Disambiguation (Option + Tab cycles nearby elements)", isOn: $engine.isCandidateCycleEnabled)
            Toggle("Dwell-to-Click (0.9s fixation automatically clicks interactive controls)", isOn: $engine.isDwellClickEnabled)
            Toggle("Gentle Edge Gaze-Scroll", isOn: $engine.isGazeScrollEnabled)
            let clientCount = engine.streamServer.connectedClientCount
            Toggle(
                "Local WebSocket Stream (ws://127.0.0.1:18421 · \(clientCount) \(clientCount == 1 ? "client" : "clients"))",
                isOn: $engine.isWebSocketEnabled
            )

            Divider()

            HStack(spacing: 8) {
                Button("Recenter Drift (⌥R)") { _ = engine.recenterDriftAtCurrentCursor() }
                    .buttonStyle(.bordered)
                    .disabled(!engine.isTracking || !engine.telemetry.fused.isCalibrated)
                Button("Warp Cursor") { engine.warpCursorToCurrentGaze() }
                    .buttonStyle(.bordered)
                    .disabled(!engine.isTracking)
                Spacer()
                Button("Reset Calibration", role: .destructive) { engine.resetCalibration() }
                    .buttonStyle(.bordered)
            }
        }
        .font(.system(size: 12.5))
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.primary.opacity(0.08), lineWidth: 1))
    }

    private func iconForKind(_ kind: ScreenTargetKind) -> String {
        switch kind {
        case .button: return "capsule.fill"
        case .link: return "link"
        case .tab: return "rectangle.topthird.inset.filled"
        case .textField: return "character.cursor.ibeam"
        case .textLine: return "text.alignleft"
        case .menuItem: return "menubar.rectangle"
        case .listRow: return "list.bullet"
        case .imageOrVideo: return "photo"
        case .visualSaliencyPeak: return "sparkles"
        case .motionTransient: return "bolt.fill"
        case .genericControl: return "uiwindow.split.2x1"
        }
    }
}
