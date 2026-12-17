import Foundation
import CoreGraphics

/// A timestamped fixation on either an Accessibility UI element or an untagged canvas coordinate,
/// tracked specifically to provide temporally stable gaze context to visual AI agents like OpenAI Skydive.
public struct AgentFixationRecord: Sendable, Codable, Equatable {
    public let target: ScreenTarget?
    public let gazePoint: CGPoint
    public let startedAt: TimeInterval
    public let lastSeenAt: TimeInterval
    public let snapConfidence: Double

    public var dwellSeconds: Double {
        max(0.0, lastSeenAt - startedAt)
    }

    public init(
        target: ScreenTarget?,
        gazePoint: CGPoint,
        startedAt: TimeInterval,
        lastSeenAt: TimeInterval,
        snapConfidence: Double
    ) {
        self.target = target
        self.gazePoint = gazePoint
        self.startedAt = startedAt
        self.lastSeenAt = lastSeenAt
        self.snapConfidence = snapConfidence
    }

    /// Clean human- & vision-LLM-readable one-line description of this fixation.
    public var displayLabel: String {
        if let target {
            let role = AgentGazeContext.friendlyRoleName(target.role)
            let cleanedTitle = target.title
                .replacingOccurrences(of: "\n", with: " ")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let truncatedTitle: String = {
                guard !cleanedTitle.isEmpty else { return role }
                if cleanedTitle.count <= 44 { return "\"\(cleanedTitle)\"" }
                return "\"\(cleanedTitle.prefix(41))…\""
            }()
            let app = target.appName.isEmpty ? "Screen" : target.appName
            if cleanedTitle.isEmpty {
                return "\(app) · \(role)"
            }
            return "\(app) · \(truncatedTitle) · \(role)"
        }
        let x = gazePoint.x.isFinite ? Int(gazePoint.x.rounded()) : 0
        let y = gazePoint.y.isFinite ? Int(gazePoint.y.rounded()) : 0
        return "Canvas · (\(x), \(y))"
    }

    /// Compact short label suitable for micro-badges or previous-target lines.
    public var compactLabel: String {
        if let target {
            let role = AgentGazeContext.friendlyRoleName(target.role)
            let cleanedTitle = target.title
                .replacingOccurrences(of: "\n", with: " ")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let titlePart: String = {
                guard !cleanedTitle.isEmpty else { return role }
                if cleanedTitle.count <= 28 { return "\"\(cleanedTitle)\"" }
                return "\"\(cleanedTitle.prefix(25))…\""
            }()
            if target.appName.isEmpty {
                return titlePart
            }
            return "\(target.appName): \(titlePart)"
        }
        let x = gazePoint.x.isFinite ? Int(gazePoint.x.rounded()) : 0
        let y = gazePoint.y.isFinite ? Int(gazePoint.y.rounded()) : 0
        return "Canvas (\(x), \(y))"
    }
}

/// Snapshot of live, recent, and optionally pinned eye-gaze context designed for multimodal
/// computer-use agents (such as OpenAI Skydive's live ScreenCaptureKit video + voice stream).
public struct AgentGazeContext: Sendable, Equatable {
    public let currentFixation: AgentFixationRecord?
    public let previousFixation: AgentFixationRecord?
    public let pinnedFixation: AgentFixationRecord?
    /// Monotonic uptime when this context snapshot was generated (for ghost-ring fade calculations).
    public let capturedAt: TimeInterval

    public init(
        currentFixation: AgentFixationRecord? = nil,
        previousFixation: AgentFixationRecord? = nil,
        pinnedFixation: AgentFixationRecord? = nil,
        capturedAt: TimeInterval = 0
    ) {
        self.currentFixation = currentFixation
        self.previousFixation = previousFixation
        self.pinnedFixation = pinnedFixation
        self.capturedAt = capturedAt
    }

    public static let empty = AgentGazeContext()

    /// Age in seconds since the user looked away from `previousFixation`.
    public var previousFixationAgeSeconds: Double? {
        guard let prev = previousFixation else { return nil }
        return max(0.0, capturedAt - prev.lastSeenAt)
    }

    /// Ready-to-paste Custom Instructions for ChatGPT macOS → Skydive Settings → Custom Instructions.
    public static let skydiveCustomInstructions: String = """
    I run Sightline, a real-time macOS eye-tracking overlay that shows exactly where my eyes are looking directly on screen so you have live gaze context while I speak or type.

    How to read the Sightline visual markers:
    - Live Eye Reticle (vivid magenta hollow crosshair ring + "USER EYES" pill): Marks the exact spot on screen my eyes are looking at right now.
    - Pinned Eye Target (optional gold hollow crosshair ring labeled "PINNED EYE TARGET"): Appears only when I explicitly lock a spot for you. Always prioritize a Pinned Eye Target if one is visible.
    - Optional Corner "USER EYES" Card: If shown in a top corner, displays the macOS Accessibility metadata (app name, element title, and control type) under my gaze.

    How to use this gaze context:
    - When I use deictic references like "this", "that", "here", "click it", "explain that", or "move this over there", resolve them to whatever sits under the magenta "USER EYES" reticle synchronized with when I spoke (or under "PINNED EYE TARGET" if pinned).
    - Never click or interact with Sightline's "USER EYES" tags or overlays—they are click-through annotations. Always click the underlying app element at the center of the reticle.
    """

    /// Maps raw macOS Accessibility roles (`AXButton`, `AXLink`, etc.) to crisp human/LLM labels.
    public static func friendlyRoleName(_ axRole: String) -> String {
        switch axRole {
        case "AXButton", "AXPopUpButton", "AXMenuButton": return "Button"
        case "AXLink": return "Link"
        case "AXTab", "AXRadioGroup", "AXSegmentedControl": return "Tab"
        case "AXDockItem": return "Dock"
        case "AXTextField", "AXSearchField", "AXComboBox": return "Input"
        case "AXTextCaret": return "Caret"
        case "AXTextArea": return "Text"
        case "AXMenuItem", "AXMenuBarItem": return "Menu"
        case "AXCheckBox": return "Checkbox"
        case "AXRadioButton": return "Radio"
        case "AXRow", "AXCell", "AXOutlineRow": return "Item"
        case "AXStaticText", "AXTextLine", "AXHeading": return "Text"
        case "AXImage": return "Image"
        case "AXSlider": return "Slider"
        default:
            return axRole.hasPrefix("AX") ? String(axRole.dropFirst(2)) : axRole
        }
    }

    /// Concise structured text snippet suitable for pasting into typed Skydive prompts or any LLM chat.
    public func formattedPromptSnippet() -> String {
        var parts: [String] = []
        if let pinned = pinnedFixation {
            parts.append("Pinned: \(pinned.displayLabel)")
        }
        if let current = currentFixation {
            let dwellStr = String(format: "%.1fs", current.dwellSeconds)
            parts.append("Looking at: \(current.displayLabel) (dwell \(dwellStr))")
        }
        if let prev = previousFixation, let age = previousFixationAgeSeconds {
            let ageStr = String(format: "%.1fs ago", age)
            parts.append("Previously: \(prev.compactLabel) (\(ageStr))")
        }
        guard !parts.isEmpty else {
            return "[Sightline Gaze Context: No active fixation]"
        }
        return "[Sightline Gaze Context | " + parts.joined(separator: " | ") + "]"
    }
}

/// Thread-safe fixation history & pin tracker powering Skydive Mode.
///
/// Key HCI properties:
/// 1. Preserves current fixation dwell cleanly across brief natural blinks (<= 0.45s).
/// 2. Ignores transient mid-saccade blur frames so recent history only contains genuine fixations (>= 0.22s).
/// 3. Keeps a fading "previous fixation" breadcrumb (3.5s normal, extended to 6.5s when the user glances
///    at ChatGPT/Skydive's own UI!) so deictic voice commands ("click this", "explain that") remain
///    grounded even if the user's eyes shift away mid-sentence.
/// 4. Supports explicit gaze pinning (Option + G) for locking a target while looking elsewhere.
public final class AgentGazeContextTracker: @unchecked Sendable {
    private let lock = NSLock()
    private var current: AgentFixationRecord?
    private var previous: AgentFixationRecord?
    private var pinned: AgentFixationRecord?
    private var blinkStartedAt: TimeInterval = 0
    private var lastHostTime: TimeInterval = 0

    /// Minimum dwell before a fixation qualifies to be remembered as `previousFixation`.
    public let minPreviousDwellSeconds: Double = 0.22
    /// Default retention duration for `previousFixation` after looking away.
    public let previousRetentionSeconds: Double = 3.5
    /// Extended retention when the user glances at the ChatGPT / Skydive UI while speaking.
    public let agentGlanceRetentionSeconds: Double = 6.5
    /// Spatial radius (pt) within which untagged canvas points count as the same visual fixation.
    public let canvasClusterRadiusPt: CGFloat = 72.0
    /// Maximum natural blink duration across which current fixation dwell is frozen rather than reset.
    public let maxBlinkBridgeSeconds: Double = 0.45

    public init() {}

    public func reset(clearPin: Bool = true) {
        lock.withLock {
            current = nil
            previous = nil
            if clearPin { pinned = nil }
            blinkStartedAt = 0
            lastHostTime = 0
        }
    }

    /// Toggles pinned gaze: if already pinned, unpins and returns `nil`; otherwise pins the
    /// live gaze target (or latest previous fixation if mid-saccade/blink) and returns the pinned record.
    @discardableResult
    public func togglePin(now: TimeInterval) -> AgentFixationRecord? {
        lock.withLock {
            if pinned != nil {
                pinned = nil
                return nil
            }
            guard let source = current ?? previous else { return nil }
            let locked = AgentFixationRecord(
                target: source.target,
                gazePoint: source.gazePoint,
                startedAt: source.startedAt,
                lastSeenAt: now,
                snapConfidence: source.snapConfidence
            )
            pinned = locked
            return locked
        }
    }

    public func clearPin() {
        lock.withLock {
            pinned = nil
        }
    }

    public func latestSnapshot(now: TimeInterval) -> AgentGazeContext {
        lock.withLock {
            let activePrev = validPreviousLocked(now: now, currentTarget: current?.target)
            return AgentGazeContext(
                currentFixation: current,
                previousFixation: activePrev,
                pinnedFixation: pinned,
                capturedAt: now
            )
        }
    }

    /// Advances the fixation history with the latest fused gaze state and returns the updated context.
    public func update(fused: FusedGazeState, now: TimeInterval) -> AgentGazeContext {
        lock.withLock {
            guard fused.fusedPoint.x.isFinite && fused.fusedPoint.y.isFinite else {
                let activePrev = validPreviousLocked(now: now, currentTarget: current?.target)
                return AgentGazeContext(
                    currentFixation: current,
                    previousFixation: activePrev,
                    pinnedFixation: pinned,
                    capturedAt: now
                )
            }

            // 1. Handle natural blinks without breaking fixation dwell or flushing history.
            if fused.motionState == .blink {
                if blinkStartedAt <= 0 {
                    blinkStartedAt = now
                }
                let blinkAge = now - blinkStartedAt
                if blinkAge <= maxBlinkBridgeSeconds, let cur = current, lastHostTime > 0 {
                    // Shift startedAt forward by the blink gap so dwell time pauses cleanly.
                    let gap = max(0.0, now - lastHostTime)
                    current = AgentFixationRecord(
                        target: cur.target,
                        gazePoint: cur.gazePoint,
                        startedAt: cur.startedAt + gap,
                        lastSeenAt: now,
                        snapConfidence: cur.snapConfidence
                    )
                } else if blinkAge > maxBlinkBridgeSeconds {
                    promoteCurrentToPreviousIfQualifiedLocked(replacingWith: nil)
                    current = nil
                }
                lastHostTime = now
                let activePrev = validPreviousLocked(now: now, currentTarget: current?.target)
                return AgentGazeContext(
                    currentFixation: current,
                    previousFixation: activePrev,
                    pinnedFixation: pinned,
                    capturedAt: now
                )
            }

            blinkStartedAt = 0

            // 2. Mid-saccade frames: hold previous fixation rock-steady and don't pollute history.
            if fused.motionState == .saccade {
                lastHostTime = now
                let activePrev = validPreviousLocked(now: now, currentTarget: current?.target)
                return AgentGazeContext(
                    currentFixation: current,
                    previousFixation: activePrev,
                    pinnedFixation: pinned,
                    capturedAt: now
                )
            }

            // 3. Fixation / readingSweep frame: update existing fixation or transition to new one.
            let incomingTarget = fused.snappedTarget
            if let cur = current, isSameFixation(cur, incomingTarget: incomingTarget, incomingPoint: fused.fusedPoint) {
                // Smoothly refresh live geometry/point while preserving fixation start time.
                let blendedPt = CGPoint(
                    x: cur.gazePoint.x * 0.7 + fused.fusedPoint.x * 0.3,
                    y: cur.gazePoint.y * 0.7 + fused.fusedPoint.y * 0.3
                )
                current = AgentFixationRecord(
                    target: incomingTarget ?? cur.target,
                    gazePoint: incomingTarget?.center ?? blendedPt,
                    startedAt: cur.startedAt,
                    lastSeenAt: now,
                    snapConfidence: max(cur.snapConfidence * 0.5 + fused.snapConfidence * 0.5, fused.snapConfidence)
                )
            } else {
                promoteCurrentToPreviousIfQualifiedLocked(replacingWith: incomingTarget)
                current = AgentFixationRecord(
                    target: incomingTarget,
                    gazePoint: incomingTarget?.center ?? fused.fusedPoint,
                    startedAt: now,
                    lastSeenAt: now,
                    snapConfidence: fused.snapConfidence
                )
            }

            lastHostTime = now
            let activePrev = validPreviousLocked(now: now, currentTarget: current?.target)
            return AgentGazeContext(
                currentFixation: current,
                previousFixation: activePrev,
                pinnedFixation: pinned,
                capturedAt: now
            )
        }
    }

    private func isSameFixation(
        _ existing: AgentFixationRecord,
        incomingTarget: ScreenTarget?,
        incomingPoint: CGPoint
    ) -> Bool {
        switch (existing.target, incomingTarget) {
        case (let a?, let b?):
            if a.id == b.id { return true }
            // Treat identical app + title + closely overlapping bounds as the same element even if AX IDs re-index.
            if a.appName == b.appName && a.role == b.role && !a.title.isEmpty && a.title == b.title {
                let d = hypot(a.center.x - b.center.x, a.center.y - b.center.y)
                if d < 24.0 { return true }
            }
            return false
        case (nil, nil):
            let d = hypot(existing.gazePoint.x - incomingPoint.x, existing.gazePoint.y - incomingPoint.y)
            return d <= canvasClusterRadiusPt
        default:
            return false
        }
    }

    private func promoteCurrentToPreviousIfQualifiedLocked(replacingWith incomingTarget: ScreenTarget?) {
        guard let cur = current else { return }
        // Don't overwrite a meaningful non-agent previous fixation with a glance at ChatGPT/Skydive itself!
        if let curTarget = cur.target, Self.isAgentCompanionApp(curTarget.appName) {
            return
        }
        guard cur.dwellSeconds >= minPreviousDwellSeconds else { return }
        if let inc = incomingTarget, let curTarget = cur.target, inc.id == curTarget.id {
            return
        }
        previous = cur
    }

    private func validPreviousLocked(now: TimeInterval, currentTarget: ScreenTarget?) -> AgentFixationRecord? {
        guard let prev = previous else { return nil }
        // Never duplicate the currently active target in `previous`.
        if let curT = currentTarget, let prevT = prev.target, curT.id == prevT.id {
            return nil
        }
        let age = max(0.0, now - prev.lastSeenAt)
        let glancingAtAgent = currentTarget.map { Self.isAgentCompanionApp($0.appName) } ?? false
        let limit = glancingAtAgent ? agentGlanceRetentionSeconds : previousRetentionSeconds
        guard age <= limit else {
            previous = nil
            return nil
        }
        return prev
    }

    public static func isAgentCompanionApp(_ appName: String) -> Bool {
        let lower = appName.lowercased()
        return lower.contains("chatgpt") || lower.contains("skydive") || lower.contains("openai")
    }
}
