import Foundation
import CoreGraphics

/// Implements hands-assisted interaction modes:
/// 1. MAGIC Pointing (Zhai et al.): instantly warps the mouse cursor to the user's fused gaze
///    target on demand (double-tap Option), leaving micro-adjustment to the trackpad/mouse.
/// 2. Gaze Scroll: smoothly scrolls when fixating comfortably near the top or bottom margin.
public final class CursorWarpController: @unchecked Sendable {
    private let lock = NSLock()
    private var edgeDwellStart: TimeInterval?
    private var edgeDirection: Int32 = 0 // +1 scroll up, -1 scroll down
    private var lastScrollTime: TimeInterval = 0

    public init() {}

    /// Resets edge-dwell gaze-scroll state (call on face loss or tracking stop so returning
    /// after seconds away never fires an immediate false scroll on frame 1).
    public func resetScrollState() {
        lock.withLock {
            edgeDwellStart = nil
            edgeDirection = 0
        }
    }

    /// Warps the macOS cursor immediately to the fused gaze point (in local display top-left coordinates).
    public func warpCursor(to localPoint: CGPoint, display: DisplayMetrics) {
        guard localPoint.x.isFinite && localPoint.y.isFinite else { return }
        guard AccessibilityScanner.isTrusted(prompt: false) else { return }
        let clamped = GeometryUtils.clampToDisplay(localPoint, display: display, margin: 4)
        let globalPt = GeometryUtils.localToGlobal(clamped, display: display)
        CGWarpMouseCursorPosition(globalPt)
        CGAssociateMouseAndMouseCursorPosition(1)
    }

    /// Warps the cursor to `localPoint` and synthesizes a clean unmodified macOS left-click
    /// (uses a private CGEventSource with cleared flags so holding physical `Option` during
    /// `Option+Space` NEVER turns the click into `Option+Click` / Download-File in browsers!).
    @discardableResult
    public func clickPoint(_ localPoint: CGPoint, display: DisplayMetrics) -> Bool {
        guard localPoint.x.isFinite && localPoint.y.isFinite else { return false }
        guard AccessibilityScanner.isTrusted(prompt: false) else { return false }
        let clamped = GeometryUtils.clampToDisplay(localPoint, display: display, margin: 4)
        let globalPt = GeometryUtils.localToGlobal(clamped, display: display)
        CGWarpMouseCursorPosition(globalPt)
        CGAssociateMouseAndMouseCursorPosition(1)
        let src = CGEventSource(stateID: .privateState)
        guard let down = CGEvent(
                mouseEventSource: src,
                mouseType: .leftMouseDown,
                mouseCursorPosition: globalPt,
                mouseButton: .left
              ),
              let up = CGEvent(
                mouseEventSource: src,
                mouseType: .leftMouseUp,
                mouseCursorPosition: globalPt,
                mouseButton: .left
              ) else {
            return false
        }
        down.flags = []
        up.flags = []
        down.post(tap: .cghidEventTap)
        usleep(18_000)
        up.post(tap: .cghidEventTap)
        return true
    }

    /// Evaluates optional gentle edge gaze-scrolling when fixated near top/bottom screen edge.
    public func processGazeScroll(
        fused: FusedGazeState,
        display: DisplayMetrics,
        enabled: Bool
    ) {
        guard enabled,
              fused.isCalibrated,
              fused.fusedPoint.x.isFinite && fused.fusedPoint.y.isFinite,
              fused.motionState == .fixation || fused.motionState == .readingSweep,
              AccessibilityScanner.isTrusted(prompt: false) else {
            lock.withLock {
                edgeDwellStart = nil
                edgeDirection = 0
            }
            return
        }

        let normY = Double(fused.fusedPoint.y / max(1, display.frameTopLeft.height))
        let desiredDir: Int32
        if normY > 0.87 {
            desiredDir = -1 // scroll down
        } else if normY < 0.11 {
            desiredDir = 1 // scroll up
        } else {
            desiredDir = 0
        }

        let now = ProcessInfo.processInfo.systemUptime
        let shouldScroll: Int32 = lock.withLock {
            guard desiredDir != 0 else {
                edgeDwellStart = nil
                edgeDirection = 0
                return 0
            }
            if desiredDir != edgeDirection {
                edgeDirection = desiredDir
                edgeDwellStart = now
                return 0
            }
            guard let start = edgeDwellStart, (now - start) > 0.65 else { return 0 }
            guard (now - lastScrollTime) > 0.05 else { return 0 }
            lastScrollTime = now
            return desiredDir
        }

        if shouldScroll != 0 {
            if let ev = CGEvent(
                scrollWheelEvent2Source: nil,
                units: .pixel,
                wheelCount: 1,
                wheel1: shouldScroll * 18,
                wheel2: 0,
                wheel3: 0
            ) {
                ev.post(tap: .cghidEventTap)
            }
        }
    }
}
