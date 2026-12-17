import SwiftUI
import AppKit
import SightlineCore

/// Shared consumer design tokens, friendly copy formatters, and reusable visual components for Sightline.
enum SightlineTheme {
    /// Calm optical cyan used for Hands-Free Mac mode & calibration guidance.
    static let handsFreeAccent = Color(red: 0.12, green: 0.78, blue: 0.94)
    /// Vivid magenta matching the Skydive / AI Share live eye reticle (`GazeOverlayHUDWindow`).
    static let aiShareAccent = Color(red: 1.0, green: 0.14, blue: 0.60)
    /// Fresh mint used for fixation lock, calibration completion, and granted permissions.
    static let successMint = Color(red: 0.18, green: 0.88, blue: 0.66)
    /// Warm gold matching the pinned eye target reticle.
    static let pinGold = Color(red: 1.0, green: 0.78, blue: 0.14)

    static func modeAccent(isAIShare: Bool) -> Color {
        isAIShare ? aiShareAccent : handsFreeAccent
    }
}

/// Plain-English calibration health rating derived from verified or leave-one-dot-out angular error.
enum CalibrationQuality: Equatable {
    case uncalibrated
    case excellent(degrees: Double, verified: Bool)
    case great(degrees: Double, verified: Bool)
    case good(degrees: Double, verified: Bool)
    case fair(degrees: Double, verified: Bool)

    static func evaluate(snapshot: TelemetrySnapshot, fallbackLOODegrees: Double? = nil) -> CalibrationQuality {
        guard snapshot.fused.isCalibrated else { return .uncalibrated }
        let verified = snapshot.lastVerification != nil
        guard let deg = snapshot.lastVerification?.meanErrorDegrees ?? snapshot.looErrorDegrees ?? fallbackLOODegrees,
              deg.isFinite else {
            return .good(degrees: 2.2, verified: false)
        }
        if deg <= 1.6 {
            return .excellent(degrees: deg, verified: verified)
        } else if deg <= 2.5 {
            return .great(degrees: deg, verified: verified)
        } else if deg <= 3.8 {
            return .good(degrees: deg, verified: verified)
        } else {
            return .fair(degrees: deg, verified: verified)
        }
    }

    var badgeTitle: String {
        switch self {
        case .uncalibrated: return "Not Calibrated"
        case .excellent: return "Excellent"
        case .great: return "Great"
        case .good: return "Good"
        case .fair: return "Fair"
        }
    }

    var headline: String {
        switch self {
        case .uncalibrated: return "Needs Calibration"
        case .excellent: return "Calibrated · Excellent"
        case .great: return "Calibrated · Great"
        case .good: return "Calibrated · Good"
        case .fair: return "Calibrated · Fair"
        }
    }

    var color: Color {
        switch self {
        case .uncalibrated: return .orange
        case .excellent: return SightlineTheme.successMint
        case .great: return SightlineTheme.handsFreeAccent
        case .good: return .blue
        case .fair: return .orange
        }
    }

    var detailText: String {
        switch self {
        case .uncalibrated:
            return "Run a quick 15-second calibration for accurate eye tracking"
        case .excellent(let deg, let verified),
             .great(let deg, let verified),
             .good(let deg, let verified):
            return verified
                ? String(format: "Verified ~%.1f° accuracy · Press ⌥R anytime to recenter", deg)
                : String(format: "Estimated ~%.1f° accuracy · Press ⌥R anytime to recenter", deg)
        case .fair(let deg, _):
            return String(format: "~%.1f° accuracy — brighter front lighting can improve precision", deg)
        }
    }
}

/// Friendly one-line live gaze description without engineering jargon.
@MainActor
enum SightlineCopy {
    static func liveStatusText(engine: SightlineEngine) -> String {
        let snap = engine.telemetry
        if !engine.isTracking {
            return snap.fused.isCalibrated ? "Paused" : "Ready to calibrate"
        }
        if !snap.isFaceDetected {
            return "Looking for your face…"
        }
        if snap.fused.motionState == .blink {
            return "Tracking your eyes"
        }
        if !snap.fused.isCalibrated {
            return "Preview mode · Calibrate for accuracy"
        }
        if let target = snap.fused.snappedTarget {
            let role = AgentGazeContext.friendlyRoleName(target.role)
            let rawTitle = target.title
                .replacingOccurrences(of: "\n", with: " ")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let name = rawTitle.isEmpty ? role : rawTitle
            if target.appName.isEmpty {
                return "Looking at \(name)"
            }
            return "Looking at \(target.appName) · \(name)"
        }
        return engine.isSkydiveModeEnabled ? "Sharing live gaze with AI" : "Tracking your eyes"
    }

    static func copySkydiveInstructions(engine: SightlineEngine) {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(AgentGazeContext.skydiveCustomInstructions, forType: .string)
        engine.notifyUser("Copied! Paste once in ChatGPT → Skydive Settings → Custom Instructions")
    }
}

/// Centralized cached loader for Sightline's bundled high-res PNG icon artwork.
@MainActor
enum SightlineIconAssets {
    private static var cache: [String: NSImage] = [:]

    static func image(named name: String) -> NSImage? {
        if let cached = cache[name] {
            return cached
        }
        if let url = Bundle.main.url(forResource: name, withExtension: "png"),
           let img = NSImage(contentsOf: url) {
            cache[name] = img
            return img
        }
        // Development fallback when launched directly via `swift run` outside the .app bundle.
        let fm = FileManager.default
        let candidates = [
            URL(fileURLWithPath: fm.currentDirectoryPath).appendingPathComponent("Resources/\(name).png"),
            Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent("Resources/\(name).png"),
            Bundle.main.bundleURL.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("Resources/\(name).png"),
            Bundle.main.bundleURL.deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("Resources/\(name).png")
        ]
        for url in candidates where fm.fileExists(atPath: url.path) {
            if let img = NSImage(contentsOf: url) {
                cache[name] = img
                return img
            }
        }
        return nil
    }
}

/// Crisp native macOS menu bar template icon echoing Sightline's Playful Glance twin-pill silhouette.
@MainActor
enum SightlineMenuBarIcon {
    private static var cache: [String: NSImage] = [:]

    static func image(isTracking: Bool, isAIShare: Bool) -> NSImage {
        let key = "\(isTracking)-\(isAIShare)"
        if let cached = cache[key] {
            return cached
        }

        let ptSize = NSSize(width: 20, height: 18)
        let img = NSImage(size: ptSize, flipped: false) { rect in
            guard let cg = NSGraphicsContext.current?.cgContext else { return false }
            cg.setAllowsAntialiasing(true)
            cg.setShouldAntialias(true)

            let ink = NSColor.black
            let pillW: CGFloat = 5.8
            let pillH: CGFloat = 10.6
            let pillR: CGFloat = pillW * 0.5
            let pillY: CGFloat = 2.2
            let leftX: CGFloat = 1.6
            let rightX: CGFloat = 8.4

            let leftPill = CGPath(
                roundedRect: CGRect(x: leftX, y: pillY, width: pillW, height: pillH),
                cornerWidth: pillR,
                cornerHeight: pillR,
                transform: nil
            )
            let rightPill = CGPath(
                roundedRect: CGRect(x: rightX, y: pillY, width: pillW, height: pillH),
                cornerWidth: pillR,
                cornerHeight: pillR,
                transform: nil
            )

            if isTracking {
                // Solid twin pills with crisp transparent punched-out pupils glancing up-and-right
                cg.saveGState()
                let combined = CGMutablePath()
                combined.addPath(leftPill)
                combined.addPath(rightPill)

                let pupilR: CGFloat = 1.65
                let pupilY: CGFloat = pillY + pillH - 3.35
                let leftPupil = CGRect(x: leftX + pillW - 1.05 - pupilR * 2, y: pupilY - pupilR, width: pupilR * 2, height: pupilR * 2)
                let rightPupil = CGRect(x: rightX + pillW - 1.05 - pupilR * 2, y: pupilY - pupilR, width: pupilR * 2, height: pupilR * 2)
                combined.addEllipse(in: leftPupil)
                combined.addEllipse(in: rightPupil)

                cg.setFillColor(ink.cgColor)
                cg.addPath(combined)
                cg.fillPath(using: .evenOdd)
                cg.restoreGState()

                // Upper-right focus target aligned along the diagonal eyeline
                let tx: CGFloat = 16.5
                let ty: CGFloat = 14.3
                if isAIShare {
                    // Crisp 4-point AI starlight spark for Share Eyes with AI (Skydive) mode
                    let outerR: CGFloat = 2.7
                    let innerR: CGFloat = 0.85
                    let star = CGMutablePath()
                    star.move(to: CGPoint(x: tx, y: ty + outerR))
                    star.addQuadCurve(to: CGPoint(x: tx + outerR, y: ty), control: CGPoint(x: tx + innerR, y: ty + innerR))
                    star.addQuadCurve(to: CGPoint(x: tx, y: ty - outerR), control: CGPoint(x: tx + innerR, y: ty - innerR))
                    star.addQuadCurve(to: CGPoint(x: tx - outerR, y: ty), control: CGPoint(x: tx - innerR, y: ty - innerR))
                    star.addQuadCurve(to: CGPoint(x: tx, y: ty + outerR), control: CGPoint(x: tx - innerR, y: ty + innerR))
                    star.closeSubpath()
                    cg.setFillColor(ink.cgColor)
                    cg.addPath(star)
                    cg.fillPath()
                } else {
                    // Crisp dot + focus ripple ring for Hands-Free active tracking
                    let dotR: CGFloat = 1.15
                    let ringR: CGFloat = 2.45
                    cg.setFillColor(ink.cgColor)
                    cg.fillEllipse(in: CGRect(x: tx - dotR, y: ty - dotR, width: dotR * 2, height: dotR * 2))
                    cg.setStrokeColor(ink.withAlphaComponent(0.85).cgColor)
                    cg.setLineWidth(0.95)
                    cg.strokeEllipse(in: CGRect(x: tx - ringR, y: ty - ringR, width: ringR * 2, height: ringR * 2))
                }
            } else {
                // Paused: clean outlined resting twin pills with subtle centered dots
                cg.setStrokeColor(ink.withAlphaComponent(0.82).cgColor)
                cg.setLineWidth(1.35)
                cg.addPath(leftPill)
                cg.addPath(rightPill)
                cg.strokePath()

                let dotR: CGFloat = 1.15
                let cy: CGFloat = pillY + pillH * 0.5
                cg.setFillColor(ink.withAlphaComponent(0.75).cgColor)
                cg.fillEllipse(in: CGRect(x: leftX + pillW * 0.5 - dotR, y: cy - dotR, width: dotR * 2, height: dotR * 2))
                cg.fillEllipse(in: CGRect(x: rightX + pillW * 0.5 - dotR, y: cy - dotR, width: dotR * 2, height: dotR * 2))
            }
            return true
        }
        img.isTemplate = true
        cache[key] = img
        return img
    }
}

/// Sleek Sightline app icon emblem using the bundled high-res artwork (auto-adapting to Hands-Free vs AI Share mode).
struct SightlineBrandEmblem: View {
    var accent: Color = SightlineTheme.handsFreeAccent
    var isActive: Bool = true
    var isAIShare: Bool = false
    var size: CGFloat = 38

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: size * 0.23, style: .continuous)
        let artwork = SightlineIconAssets.image(named: isAIShare ? "AppIconAIShare" : "AppIconSource")
            ?? SightlineIconAssets.image(named: "AppIconSource")

        ZStack {
            if let img = artwork {
                Image(nsImage: img)
                    .resizable()
                    .interpolation(.high)
                    .aspectRatio(contentMode: .fill)
                    .frame(width: size, height: size)
                    .saturation(isActive ? 1.0 : 0.22)
                    .brightness(isActive ? 0.0 : -0.05)
                    .opacity(isActive ? 1.0 : 0.74)
                    .clipShape(shape)
                    .overlay(
                        shape.stroke(
                            LinearGradient(
                                colors: [
                                    Color.white.opacity(isActive ? 0.28 : 0.14),
                                    (isActive ? accent : Color.primary).opacity(isActive ? 0.50 : 0.12)
                                ],
                                startPoint: .top,
                                endPoint: .bottom
                            ),
                            lineWidth: isActive ? 1.15 : 0.85
                        )
                    )
                    .shadow(color: isActive ? accent.opacity(0.28) : .black.opacity(0.18), radius: size * 0.16, y: 2)
            } else {
                shape
                    .fill(
                        LinearGradient(
                            colors: isActive
                                ? [accent.opacity(0.24), accent.opacity(0.08)]
                                : [Color.secondary.opacity(0.14), Color.secondary.opacity(0.06)],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .overlay(
                        shape.stroke(
                            isActive ? accent.opacity(0.38) : Color.primary.opacity(0.08),
                            lineWidth: 1
                        )
                    )

                Image(systemName: isActive ? "eye.fill" : "eye")
                    .font(.system(size: size * 0.44, weight: .semibold))
                    .foregroundStyle(isActive ? accent : .secondary)
            }
        }
        .frame(width: size, height: size)
        .animation(.easeInOut(duration: 0.22), value: isAIShare)
        .animation(.easeInOut(duration: 0.22), value: isActive)
    }
}

/// Cohesive macOS-style squircle icon badge for Sightline mode and calibration cards, backed by bundled artwork.
struct SightlineFeatureIconBadge: View {
    let assetName: String
    let fallbackSymbol: String
    let accent: Color
    var isSelected: Bool = true
    var size: CGFloat = 34

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: size * 0.25, style: .continuous)
        ZStack {
            if let img = SightlineIconAssets.image(named: assetName) {
                Image(nsImage: img)
                    .resizable()
                    .interpolation(.high)
                    .aspectRatio(contentMode: .fill)
                    .frame(width: size, height: size)
                    .saturation(isSelected ? 1.05 : 0.72)
                    .opacity(isSelected ? 1.0 : 0.82)
                    .clipShape(shape)
                    .overlay(
                        shape.stroke(
                            LinearGradient(
                                colors: [
                                    Color.white.opacity(isSelected ? 0.30 : 0.14),
                                    (isSelected ? accent : Color.primary).opacity(isSelected ? 0.62 : 0.16)
                                ],
                                startPoint: .top,
                                endPoint: .bottom
                            ),
                            lineWidth: isSelected ? 1.15 : 0.8
                        )
                    )
                    .shadow(color: isSelected ? accent.opacity(0.28) : .black.opacity(0.14), radius: isSelected ? 5 : 2, y: 1.5)
            } else {
                shape
                    .fill((isSelected ? accent : Color.secondary).opacity(isSelected ? 0.18 : 0.10))
                Image(systemName: fallbackSymbol)
                    .font(.system(size: size * 0.44, weight: .semibold))
                    .foregroundStyle(isSelected ? accent : .secondary)
            }
        }
        .frame(width: size, height: size)
    }
}

/// Subtle animated status indicator dot.
struct LiveStatusDot: View {
    let color: Color
    let isPulsing: Bool
    var size: CGFloat = 8

    @State private var pulse = false

    var body: some View {
        ZStack {
            if isPulsing {
                Circle()
                    .fill(color.opacity(0.32))
                    .frame(width: size * 2.1, height: size * 2.1)
                    .scaleEffect(pulse ? 1.15 : 0.72)
                    .opacity(pulse ? 0.0 : 0.75)
                    .animation(.easeOut(duration: 1.5).repeatForever(autoreverses: false), value: pulse)
            }
            Circle()
                .fill(color)
                .frame(width: size, height: size)
        }
        .frame(width: size * 2.1, height: size * 2.1)
        .onAppear {
            if isPulsing { pulse = true }
        }
        .onChange(of: isPulsing) { _, active in
            pulse = active
        }
    }
}

/// Crisp macOS-style keyboard shortcut keycap pill.
struct KeycapBadge: View {
    let text: String

    init(_ text: String) {
        self.text = text
    }

    var body: some View {
        Text(text)
            .font(.system(size: 10.5, weight: .semibold, design: .rounded))
            .foregroundStyle(.secondary)
            .padding(.horizontal, 6.5)
            .padding(.vertical, 2.5)
            .background(Color.primary.opacity(0.06), in: RoundedRectangle(cornerRadius: 5, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .stroke(Color.primary.opacity(0.10), lineWidth: 0.75)
            )
    }
}

/// Clean native card surface used throughout the consumer dashboard and settings.
struct SightlineCard<Content: View>: View {
    var borderColor: Color = Color.primary.opacity(0.08)
    var borderWidth: CGFloat = 1
    var padding: CGFloat = 14
    @ViewBuilder let content: () -> Content

    var body: some View {
        content()
            .padding(padding)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .stroke(borderColor, lineWidth: borderWidth)
            )
    }
}

/// Helper to capture the underlying NSWindow of a SwiftUI Window scene so AppCoordinator can
/// cleanly hide/tuck to menu bar after calibration and restore it on Dock click or Menu Bar action.
struct WindowAccessor: NSViewRepresentable {
    let onResolve: (NSWindow?) -> Void

    func makeNSView(context: Context) -> NSView {
        let view = NSView()
        DispatchQueue.main.async {
            onResolve(view.window)
        }
        return view
    }

    func updateNSView(_ nsView: NSView, context: Context) {
        DispatchQueue.main.async {
            onResolve(nsView.window)
        }
    }
}
