import SwiftUI
import AppKit
import SightlineCore

/// Transparent, click-through, non-activating system-wide floating HUD panel over the active display.
/// Uses NSPanel (.nonactivatingPanel) with `hidesOnDeactivate = false` and `sizingOptions = []`.
/// By default uses `sharingType = .none` so screen recordings / Zoom stay private; when OpenAI Skydive
/// Mode is enabled, switches live to `sharingType = .readOnly` so Skydive's ScreenCaptureKit video
/// stream sees the unmistakable "USER EYES" targeting overlay (while Sightline's own ScreenSaliencyAnalyzer
/// still excludes Sightline's PID via SCContentFilter).
@MainActor
final class GazeOverlayHUDController {
    private var window: NSPanel?
    private var currentSize: CGSize = .zero

    func updateVisibility(engine: SightlineEngine, visible: Bool) {
        if visible && engine.isTracking {
            guard let screen = GeometryUtils.screen(for: engine.telemetry.activeDisplay.displayID) else {
                window?.orderOut(nil)
                return
            }
            ensureWindow(engine: engine, screen: screen)
            if let win = window {
                let desiredSharing: NSWindow.SharingType = engine.isSkydiveModeEnabled ? .readOnly : .none
                if win.sharingType != desiredSharing {
                    win.sharingType = desiredSharing
                }
                if win.frame != screen.frame {
                    win.setFrame(screen.frame, display: true)
                }
                win.orderFrontRegardless()
            }
        } else {
            window?.orderOut(nil)
        }
    }

    func close() {
        window?.orderOut(nil)
        window = nil
        currentSize = .zero
    }

    private func ensureWindow(engine: SightlineEngine, screen: NSScreen) {
        let frame = screen.frame
        let desiredSharing: NSWindow.SharingType = engine.isSkydiveModeEnabled ? .readOnly : .none

        if let existing = window {
            if existing.sharingType != desiredSharing {
                existing.sharingType = desiredSharing
            }
            if existing.frame != frame || currentSize != frame.size {
                currentSize = frame.size
                if let hosting = existing.contentView as? NSHostingView<GazeOverlayCanvasView> {
                    hosting.rootView = GazeOverlayCanvasView(engine: engine, screenSize: frame.size)
                    hosting.frame = CGRect(origin: .zero, size: frame.size)
                }
                existing.setFrame(frame, display: true)
            }
            return
        }

        let panel = NSPanel(
            contentRect: frame,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false,
            screen: screen
        )
        panel.backgroundColor = .clear
        panel.isOpaque = false
        panel.hasShadow = false
        panel.ignoresMouseEvents = true
        panel.hidesOnDeactivate = false
        panel.isFloatingPanel = true
        panel.becomesKeyOnlyIfNeeded = true
        panel.isReleasedWhenClosed = false
        // Float above all normal apps, Dock, and Menu Bar so focus rings and Skydive "USER EYES"
        // targeting remain visible over every external app, web page, Menu Bar item, and Dock icon.
        panel.level = NSWindow.Level(rawValue: Int(CGWindowLevelForKey(.statusWindow)) + 1)
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        panel.sharingType = desiredSharing

        let hosting = NSHostingView(rootView: GazeOverlayCanvasView(engine: engine, screenSize: frame.size))
        // Critical on macOS 14+: prevent SwiftUI intrinsic sizing from shrinking the borderless HUD to 0x0!
        hosting.sizingOptions = []
        hosting.frame = CGRect(origin: .zero, size: frame.size)
        hosting.autoresizingMask = [.width, .height]
        panel.contentView = hosting
        panel.setFrame(frame, display: true)

        self.currentSize = frame.size
        self.window = panel
    }
}

private struct GazeOverlayCanvasView: View {
    @ObservedObject var engine: SightlineEngine
    let screenSize: CGSize

    // High-contrast Vision-LLM palette for Skydive Mode (unmistakable vs macOS UI elements)
    private let liveEyeColor = Color(red: 1.0, green: 0.14, blue: 0.60)      // Vivid Hot Magenta
    private let pinnedEyeColor = Color(red: 1.0, green: 0.80, blue: 0.12)    // Bright Gold

    var body: some View {
        let snap = engine.telemetry
        let fused = snap.fused
        let agentCtx = snap.agentContext
        let isSkydive = engine.isSkydiveModeEnabled
        let dispW = max(320, snap.activeDisplay.frameTopLeft.width)
        let dispH = max(200, snap.activeDisplay.frameTopLeft.height)

        let hasLiveGaze = snap.isFaceDetected &&
            fused.motionState != .blink &&
            fused.filteredRawPoint.x.isFinite &&
            fused.filteredRawPoint.y.isFinite &&
            fused.fusedPoint.x.isFinite &&
            fused.fusedPoint.y.isFinite

        let focusColor = isSkydive ? liveEyeColor : Color(nsColor: .controlAccentColor)

        ZStack(alignment: .topLeading) {
            Color.clear

            if hasLiveGaze || (isSkydive && agentCtx.pinnedFixation != nil) {
                Canvas { ctx, _ in
                    // 0. Optional Voice-Control-style map of all discovered macOS Accessibility elements
                    //    (hidden in Skydive Mode so only the user's eye reticle is shown)
                    if !isSkydive && hasLiveGaze && engine.showAccessibilityElementMap {
                        let snappedID = fused.snappedTarget?.id
                        for t in snap.visibleTargets where t.id != snappedID && isFinitePositiveRect(t.frame) {
                            let r = t.frame.insetBy(dx: -0.5, dy: -0.5)
                            let cr = min(6, max(3, min(r.width, r.height) * 0.2))
                            ctx.stroke(Path(roundedRect: r, cornerRadius: cr), with: .color(focusColor.opacity(0.28)), lineWidth: 1.0)
                        }
                    }

                    // 1. Calibrated 1-sigma uncertainty ellipse around raw webcam estimate
                    //    (hidden in Skydive Mode to keep the shared screen visually uncluttered)
                    if !isSkydive && hasLiveGaze && engine.showUncertaintyEllipse &&
                        fused.sigmaX.isFinite && fused.sigmaY.isFinite && fused.sigmaX > 0 && fused.sigmaY > 0 {
                        let rawPt = fused.filteredRawPoint
                        let ellipseRect = CGRect(
                            x: rawPt.x - fused.sigmaX,
                            y: rawPt.y - fused.sigmaY,
                            width: fused.sigmaX * 2,
                            height: fused.sigmaY * 2
                        )
                        ctx.stroke(
                            Path(ellipseIn: ellipseRect),
                            with: .color(focusColor.opacity(fused.snappedTarget != nil ? 0.14 : 0.26)),
                            style: StrokeStyle(lineWidth: 1.15, dash: [5, 4])
                        )
                    }

                    // 1b. Subtle secondary candidate outlines inside the uncertainty cone (Option+Tab targets)
                    if !isSkydive && hasLiveGaze && engine.isCandidateCycleEnabled && fused.topCandidates.count > 1,
                       let snappedID = fused.snappedTarget?.id {
                        for alt in fused.topCandidates where alt.id != snappedID && isFinitePositiveRect(alt.frame) {
                            let r = alt.frame.insetBy(dx: -1.0, dy: -1.0)
                            let cr = min(8, max(4, min(r.width, r.height) * 0.22))
                            ctx.stroke(
                                Path(roundedRect: r, cornerRadius: cr),
                                with: .color(focusColor.opacity(0.22)),
                                style: StrokeStyle(lineWidth: 1.25, dash: [4, 3])
                            )
                        }
                    }

                    // 1c. Skydive Mode: Optional Pinned Eye Spot (Option+G lock — clean gold eye reticle, no UI box)
                    if isSkydive,
                       let pinned = agentCtx.pinnedFixation,
                       pinned.gazePoint.x.isFinite && pinned.gazePoint.y.isFinite {
                        let pinR: CGFloat = 19.0
                        let pinCircle = CGRect(x: pinned.gazePoint.x - pinR, y: pinned.gazePoint.y - pinR, width: pinR * 2, height: pinR * 2)
                        ctx.stroke(Path(ellipseIn: pinCircle), with: .color(Color.black.opacity(0.75)), lineWidth: 5.0)
                        ctx.stroke(Path(ellipseIn: pinCircle), with: .color(pinnedEyeColor), lineWidth: 2.6)
                        drawCrosshairTicks(in: &ctx, center: pinned.gazePoint, innerR: pinR - 3, outerR: pinR + 9, color: pinnedEyeColor)
                        let pinDot = CGRect(x: pinned.gazePoint.x - 3.0, y: pinned.gazePoint.y - 3.0, width: 6.0, height: 6.0)
                        ctx.fill(Path(ellipseIn: pinDot), with: .color(pinnedEyeColor))
                        ctx.stroke(Path(ellipseIn: pinDot), with: .color(Color.black.opacity(0.75)), lineWidth: 1.0)
                    }

                    // 2. Live Gaze Indicator
                    //    - Skydive Mode: clean hollow magenta eye reticle only (no UI element highlight boxes!)
                    //    - Standard Mode: macOS Switch-Control-style Accessibility focus ring or canvas reticle
                    if hasLiveGaze {
                        let rawPt = fused.filteredRawPoint
                        let fusedPt = fused.fusedPoint

                        if isSkydive {
                            let outerR: CGFloat = 17.0
                            let outerCircle = CGRect(x: fusedPt.x - outerR, y: fusedPt.y - outerR, width: outerR * 2, height: outerR * 2)
                            ctx.stroke(Path(ellipseIn: outerCircle), with: .color(Color.black.opacity(0.75)), lineWidth: 4.8)
                            ctx.stroke(Path(ellipseIn: outerCircle), with: .color(liveEyeColor), lineWidth: 2.5)
                            drawCrosshairTicks(in: &ctx, center: fusedPt, innerR: outerR - 3, outerR: outerR + 9, color: liveEyeColor)

                            let centerDot = CGRect(x: fusedPt.x - 2.8, y: fusedPt.y - 2.8, width: 5.6, height: 5.6)
                            ctx.fill(Path(ellipseIn: centerDot), with: .color(.white))
                            ctx.stroke(Path(ellipseIn: centerDot), with: .color(Color.black.opacity(0.75)), lineWidth: 1.0)
                        } else if let target = fused.snappedTarget, isFinitePositiveRect(target.frame) {
                            let baseRect = target.frame
                            let radius = min(11, max(5, min(baseRect.width, baseRect.height) * 0.24))
                            let ringColor: Color = target.kind == .textLine ? .mint : focusColor

                            let outerHaloRect = baseRect.insetBy(dx: -5.0, dy: -5.0)
                            ctx.stroke(Path(roundedRect: outerHaloRect, cornerRadius: radius + 4.0), with: .color(ringColor.opacity(0.26)), lineWidth: 6.0)

                            let keylineRect = baseRect.insetBy(dx: -2.0, dy: -2.0)
                            let keylinePath = Path(roundedRect: keylineRect, cornerRadius: radius + 1.5)
                            ctx.fill(keylinePath, with: .color(ringColor.opacity(0.08)))
                            ctx.stroke(keylinePath, with: .color(Color.black.opacity(0.68)), lineWidth: 5.0)
                            ctx.stroke(keylinePath, with: .color(ringColor.opacity(0.98)), lineWidth: 3.0)

                            let innerRect = baseRect.insetBy(dx: -0.5, dy: -0.5)
                            ctx.stroke(Path(roundedRect: innerRect, cornerRadius: max(3, radius)), with: .color(Color.white.opacity(0.55)), lineWidth: 0.9)

                            let rawDot = CGRect(x: rawPt.x - 3.0, y: rawPt.y - 3.0, width: 6, height: 6)
                            ctx.fill(Path(ellipseIn: rawDot), with: .color(Color.white.opacity(0.45)))
                        } else {
                            let rawDot = CGRect(x: rawPt.x - 3.0, y: rawPt.y - 3.0, width: 6, height: 6)
                            ctx.fill(Path(ellipseIn: rawDot), with: .color(Color.white.opacity(0.50)))
                            let outer = CGRect(x: fusedPt.x - 10, y: fusedPt.y - 10, width: 20, height: 20)
                            let inner = CGRect(x: fusedPt.x - 2.5, y: fusedPt.y - 2.5, width: 5, height: 5)
                            ctx.stroke(Path(ellipseIn: outer), with: .color(focusColor.opacity(0.88)), lineWidth: 2.0)
                            ctx.fill(Path(ellipseIn: inner), with: .color(focusColor))
                        }
                    }
                }

                // MARK: - Inline Badges & Skydive "USER EYES" Anchors

                if isSkydive {
                    // A. Optional Pinned Eye Target badge ("PINNED EYE TARGET") anchored to pinned eye spot
                    if let pinned = agentCtx.pinnedFixation,
                       pinned.gazePoint.x.isFinite && pinned.gazePoint.y.isFinite {
                        let placeBelow = pinned.gazePoint.y < 60
                        let tagY = placeBelow
                            ? min(dispH - 22, pinned.gazePoint.y + 36)
                            : max(22, pinned.gazePoint.y - 36)
                        let tagX = min(max(pinned.gazePoint.x, 110), dispW - 110)
                        HStack(spacing: 5) {
                            Image(systemName: "pin.fill")
                                .font(.system(size: 9.5, weight: .bold))
                                .foregroundStyle(.black)
                            Text("PINNED EYE TARGET")
                                .font(.system(size: 10, weight: .heavy, design: .rounded))
                                .tracking(0.4)
                                .foregroundStyle(.black)
                        }
                        .padding(.horizontal, 9)
                        .padding(.vertical, 3.5)
                        .background(pinnedEyeColor, in: Capsule())
                        .overlay(Capsule().stroke(Color.black.opacity(0.75), lineWidth: 1.2))
                        .shadow(color: .black.opacity(0.45), radius: 4, y: 1)
                        .position(x: tagX, y: tagY)
                    }

                    // B. Live "USER EYES" pill anchored directly to the eye reticle (no UI box!)
                    if hasLiveGaze {
                        let dwellSec = agentCtx.currentFixation?.dwellSeconds ?? 0
                        let placeAbove = fused.fusedPoint.y > dispH - 54
                        let tagY = placeAbove
                            ? max(22, fused.fusedPoint.y - 34)
                            : min(dispH - 22, fused.fusedPoint.y + 34)
                        let tagX = min(max(fused.fusedPoint.x, 76), dispW - 76)
                        skydiveLiveEyeTag(
                            subtitle: dwellSec >= 0.4 ? String(format: "%.1fs", dwellSec) : nil,
                            pointerAtTop: !placeAbove,
                            dwellProgress: fused.dwellProgress
                        )
                        .position(x: tagX, y: tagY)
                    }

                    // C. Optional Gaze-dodging Corner "USER EYES" Metadata Card (opt-in)
                    if engine.showAgentTelemetryStrip {
                        let gazeInTopRight = hasLiveGaze &&
                            fused.filteredRawPoint.x > (dispW - 410) &&
                            fused.filteredRawPoint.y < 195
                        skydiveCornerMetadataCard(
                            snap: snap,
                            fused: fused,
                            agentCtx: agentCtx,
                            hasLiveGaze: hasLiveGaze
                        )
                        .frame(maxWidth: 356, alignment: .leading)
                        .padding(.top, 46)
                        .padding(.horizontal, 16)
                        .frame(
                            width: screenSize.width,
                            height: screenSize.height,
                            alignment: gazeInTopRight ? .topLeading : .topTrailing
                        )
                    }
                } else if hasLiveGaze, let target = fused.snappedTarget {
                    // Standard (Non-Skydive) Voice-Control-style floating Accessibility name badge
                    let friendlyRole = AgentGazeContext.friendlyRoleName(target.role)
                    let label = target.title.isEmpty ? friendlyRole : target.title
                    let placeBelow = target.frame.minY < 46
                    let badgeY = placeBelow
                        ? min(dispH - 22, target.frame.maxY + 18)
                        : max(18, target.frame.minY - 18)
                    let halfBadge = min(168.0, dispW * 0.5)
                    let anchorX = min(max(target.frame.midX, halfBadge), dispW - halfBadge)

                    let candCount = fused.topCandidates.count
                    let activeCandIdx = fused.topCandidates.firstIndex(where: { $0.id == target.id }).map { $0 + 1 } ?? 1

                    HStack(spacing: 6) {
                        if fused.dwellProgress > 0.04 {
                            dwellRingView(progress: fused.dwellProgress)
                        } else {
                            Circle()
                                .fill(target.kind == .textLine ? Color.mint : focusColor)
                                .frame(width: 7, height: 7)
                        }
                        Text(label)
                            .font(.system(size: 11.5, weight: .semibold, design: .rounded))
                            .lineLimit(1)
                            .truncationMode(.tail)
                        Text("· \(friendlyRole)")
                            .font(.system(size: 10.5, weight: .medium, design: .rounded))
                            .foregroundStyle(.white.opacity(0.70))
                            .lineLimit(1)
                        if engine.isCandidateCycleEnabled && candCount > 1 {
                            Text("⌥⇥ \(activeCandIdx)/\(candCount)")
                                .font(.system(size: 9.5, weight: .semibold, design: .rounded))
                                .foregroundStyle(.white.opacity(0.78))
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1.5)
                                .background(Color.white.opacity(0.14), in: Capsule())
                        }
                    }
                    .foregroundStyle(.white)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 4.5)
                    .background(Color.black.opacity(0.82), in: Capsule())
                    .overlay(
                        Capsule().stroke(
                            (target.kind == .textLine ? Color.mint : focusColor).opacity(0.85),
                            lineWidth: 1.2
                        )
                    )
                    .shadow(color: .black.opacity(0.45), radius: 5, y: 2)
                    .frame(maxWidth: 320)
                    .position(x: anchorX, y: badgeY)
                }
            }
        }
        .frame(width: screenSize.width, height: screenSize.height, alignment: .topLeading)
        .ignoresSafeArea()
        .allowsHitTesting(false)
    }

    // MARK: - Skydive Visual Helpers

    private func skydiveLiveEyeTag(
        subtitle: String?,
        pointerAtTop: Bool,
        dwellProgress: Double
    ) -> some View {
        VStack(spacing: 0) {
            if pointerAtTop {
                PointerTriangle(pointsUp: true)
                    .fill(liveEyeColor)
                    .frame(width: 10, height: 5)
            }
            HStack(spacing: 5) {
                if dwellProgress > 0.04 {
                    dwellRingView(progress: dwellProgress)
                } else {
                    Image(systemName: "eye.fill")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(liveEyeColor)
                }
                Text("USER EYES")
                    .font(.system(size: 10, weight: .heavy, design: .rounded))
                    .tracking(0.5)
                    .foregroundStyle(.white)
                if let subtitle, !subtitle.isEmpty {
                    Text("· \(subtitle)")
                        .font(.system(size: 9.5, weight: .semibold, design: .rounded))
                        .foregroundStyle(.white.opacity(0.80))
                        .lineLimit(1)
                }
            }
            .padding(.horizontal, 8.5)
            .padding(.vertical, 3.5)
            .background(Color.black.opacity(0.88), in: Capsule())
            .overlay(Capsule().stroke(liveEyeColor, lineWidth: 1.4))
            .shadow(color: .black.opacity(0.50), radius: 4, y: 1.5)
            if !pointerAtTop {
                PointerTriangle(pointsUp: false)
                    .fill(liveEyeColor)
                    .frame(width: 10, height: 5)
            }
        }
    }

    private func skydiveCornerMetadataCard(
        snap: TelemetrySnapshot,
        fused: FusedGazeState,
        agentCtx: AgentGazeContext,
        hasLiveGaze: Bool
    ) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Image(systemName: "eye.fill")
                    .font(.system(size: 10.5, weight: .bold))
                    .foregroundStyle(liveEyeColor)
                Text("USER EYES")
                    .font(.system(size: 10, weight: .heavy, design: .rounded))
                    .tracking(0.7)
                    .foregroundStyle(liveEyeColor)
                Text("· SIGHTLINE")
                    .font(.system(size: 9.5, weight: .semibold, design: .rounded))
                    .foregroundStyle(.white.opacity(0.55))
                Spacer(minLength: 6)
                if hasLiveGaze, let cur = agentCtx.currentFixation {
                    let confStr = cur.target != nil ? " · \(Int(round(fused.snapConfidence * 100)))%" : ""
                    Text(String(format: "%.1fs%@", cur.dwellSeconds, confStr))
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.78))
                } else {
                    Text(snap.isFaceDetected ? "BLINK" : "PAUSED")
                        .font(.system(size: 9.5, weight: .bold, design: .rounded))
                        .foregroundStyle(.white.opacity(0.55))
                }
            }

            if hasLiveGaze, let cur = agentCtx.currentFixation {
                Text(cur.displayLabel)
                    .font(.system(size: 12.5, weight: .bold, design: .rounded))
                    .foregroundStyle(.white)
                    .lineLimit(1)
                    .truncationMode(.tail)
            } else {
                Text(agentCtx.pinnedFixation != nil ? "Live gaze paused — using pinned eye target" : "Looking away from camera")
                    .font(.system(size: 11.5, weight: .medium, design: .rounded))
                    .foregroundStyle(.white.opacity(0.68))
                    .lineLimit(1)
            }

            if let pinned = agentCtx.pinnedFixation {
                HStack(spacing: 4) {
                    Image(systemName: "pin.fill")
                        .font(.system(size: 9, weight: .bold))
                    Text("PINNED: \(pinned.compactLabel)")
                        .font(.system(size: 10.5, weight: .bold, design: .rounded))
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
                .foregroundStyle(pinnedEyeColor)
            }
        }
        .padding(.horizontal, 11)
        .padding(.vertical, 8)
        .background(Color.black.opacity(0.86), in: RoundedRectangle(cornerRadius: 11, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .stroke(liveEyeColor.opacity(0.92), lineWidth: 1.5)
        )
        .shadow(color: .black.opacity(0.45), radius: 8, y: 3)
    }

    private func dwellRingView(progress: Double) -> some View {
        ZStack {
            Circle()
                .stroke(Color.white.opacity(0.25), lineWidth: 2.0)
                .frame(width: 12, height: 12)
            Circle()
                .trim(from: 0, to: CGFloat(min(1.0, progress)))
                .stroke(Color.mint, style: StrokeStyle(lineWidth: 2.2, lineCap: .round))
                .rotationEffect(.degrees(-90))
                .frame(width: 12, height: 12)
        }
    }

    private func drawCrosshairTicks(
        in ctx: inout GraphicsContext,
        center: CGPoint,
        innerR: CGFloat,
        outerR: CGFloat,
        color: Color
    ) {
        var ticks = Path()
        ticks.move(to: CGPoint(x: center.x - outerR, y: center.y))
        ticks.addLine(to: CGPoint(x: center.x - innerR, y: center.y))
        ticks.move(to: CGPoint(x: center.x + innerR, y: center.y))
        ticks.addLine(to: CGPoint(x: center.x + outerR, y: center.y))
        ticks.move(to: CGPoint(x: center.x, y: center.y - outerR))
        ticks.addLine(to: CGPoint(x: center.x, y: center.y - innerR))
        ticks.move(to: CGPoint(x: center.x, y: center.y + innerR))
        ticks.addLine(to: CGPoint(x: center.x, y: center.y + outerR))

        ctx.stroke(ticks, with: .color(Color.black.opacity(0.75)), style: StrokeStyle(lineWidth: 4.2, lineCap: .round))
        ctx.stroke(ticks, with: .color(color), style: StrokeStyle(lineWidth: 2.2, lineCap: .round))
    }

    private func isFinitePositiveRect(_ r: CGRect) -> Bool {
        r.origin.x.isFinite && r.origin.y.isFinite &&
        r.width.isFinite && r.height.isFinite &&
        r.width > 0 && r.height > 0
    }
}

private struct PointerTriangle: Shape {
    let pointsUp: Bool

    func path(in rect: CGRect) -> Path {
        var p = Path()
        if pointsUp {
            p.move(to: CGPoint(x: rect.midX, y: rect.minY))
            p.addLine(to: CGPoint(x: rect.maxX, y: rect.maxY))
            p.addLine(to: CGPoint(x: rect.minX, y: rect.maxY))
        } else {
            p.move(to: CGPoint(x: rect.minX, y: rect.minY))
            p.addLine(to: CGPoint(x: rect.maxX, y: rect.minY))
            p.addLine(to: CGPoint(x: rect.midX, y: rect.maxY))
        }
        p.closeSubpath()
        return p
    }
}
