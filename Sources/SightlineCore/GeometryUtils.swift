import Foundation
import AppKit
import CoreGraphics

public enum GeometryUtils {
    /// Returns metrics for the built-in display if present, otherwise the primary display (never focus-dependent NSScreen.main).
    @MainActor
    public static func activeDisplayMetrics() -> DisplayMetrics {
        let screens = NSScreen.screens
        let chosen = screens.first(where: { screen in
            guard let id = screenDisplayID(screen) else { return false }
            return CGDisplayIsBuiltin(id) != 0
        }) ?? screens.first(where: { $0.frame.origin == .zero }) ?? screens.first

        guard let screen = chosen, let displayID = screenDisplayID(screen) else {
            return DisplayMetrics()
        }

        let cgBounds = CGDisplayBounds(displayID)
        var physMM = CGDisplayScreenSize(displayID)
        // Guard against bogus EDID values (some virtual displays report 0x0)
        if !physMM.width.isFinite || !physMM.height.isFinite || physMM.width < 100 || physMM.height < 60 {
            physMM = CGSize(width: 345, height: 215)
        }
        return DisplayMetrics(
            displayID: displayID,
            frameTopLeft: cgBounds,
            physicalSizeMM: physMM,
            backingScaleFactor: screen.backingScaleFactor
        )
    }

    /// Resolves the exact `NSScreen` matching a tracked `CGDirectDisplayID` (falling back to built-in,
    /// then primary display — never focus-dependent `NSScreen.main`).
    @MainActor
    public static func screen(for displayID: CGDirectDisplayID) -> NSScreen? {
        let screens = NSScreen.screens
        if displayID != 0, let exact = screens.first(where: { screenDisplayID($0) == displayID }) {
            return exact
        }
        return screens.first(where: { s in
            guard let id = screenDisplayID(s) else { return false }
            return CGDisplayIsBuiltin(id) != 0
        }) ?? screens.first(where: { $0.frame.origin == .zero }) ?? screens.first
    }

    @MainActor
    public static func screenDisplayID(_ screen: NSScreen) -> CGDirectDisplayID? {
        (screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value
    }

    /// Converts a point in AppKit global bottom-left coordinates into Quartz global top-left coordinates.
    public static func appKitToQuartz(_ point: CGPoint, primaryScreenHeight: CGFloat) -> CGPoint {
        CGPoint(x: point.x, y: primaryScreenHeight - point.y)
    }

    /// Converts a rect in Quartz global top-left coordinates into AppKit global bottom-left coordinates.
    public static func quartzToAppKit(_ rect: CGRect, primaryScreenHeight: CGFloat) -> CGRect {
        CGRect(
            x: rect.origin.x,
            y: primaryScreenHeight - rect.origin.y - rect.size.height,
            width: rect.size.width,
            height: rect.size.height
        )
    }

    /// Converts a point in Quartz global top-left coordinates into local display top-left coordinates.
    public static func globalToLocal(_ point: CGPoint, display: DisplayMetrics) -> CGPoint {
        CGPoint(x: point.x - display.frameTopLeft.origin.x, y: point.y - display.frameTopLeft.origin.y)
    }

    /// Converts a rect in Quartz global top-left coordinates into local display top-left coordinates.
    public static func globalToLocal(_ rect: CGRect, display: DisplayMetrics) -> CGRect {
        CGRect(
            x: rect.origin.x - display.frameTopLeft.origin.x,
            y: rect.origin.y - display.frameTopLeft.origin.y,
            width: rect.size.width,
            height: rect.size.height
        )
    }

    /// Converts local display top-left point into Quartz global top-left point.
    public static func localToGlobal(_ point: CGPoint, display: DisplayMetrics) -> CGPoint {
        CGPoint(x: point.x + display.frameTopLeft.origin.x, y: point.y + display.frameTopLeft.origin.y)
    }

    /// Clamps a point to display bounds with optional margin, safely handling NaN and tiny displays.
    public static func clampToDisplay(_ point: CGPoint, display: DisplayMetrics, margin: CGFloat = 0) -> CGPoint {
        let w = (display.frameTopLeft.width.isFinite && display.frameTopLeft.width > 0) ? display.frameTopLeft.width : 0
        let h = (display.frameTopLeft.height.isFinite && display.frameTopLeft.height > 0) ? display.frameTopLeft.height : 0
        let safeMargin = (margin.isFinite && margin > 0) ? margin : 0
        let mx = min(safeMargin, w * 0.5)
        let my = min(safeMargin, h * 0.5)
        let sx = point.x.isFinite ? point.x : w * 0.5
        let sy = point.y.isFinite ? point.y : h * 0.5
        return CGPoint(
            x: max(mx, min(w - mx, sx)),
            y: max(my, min(h - my, sy))
        )
    }
}
