import Foundation
import AppKit
import ApplicationServices
import CoreGraphics

/// Voice-Control / Switch-Control-grade macOS Accessibility Tree (AXUIElement) scanner.
///
/// Combines two complementary passes (strictly excluding Sightline's own PID so we NEVER
/// trigger an in-process SwiftUI MainActor hit-test crash):
/// 1. **Window-Wide Interactive Map (~3 Hz)**: Unlocks Chromium/Electron/WebKit AX trees via
///    `AXEnhancedUserInterface` + `AXManualAccessibility`, then runs a fast viewport-pruned BFS
///    over the frontmost window, top external window under gaze, menu bar, and Dock using
///    `kAXVisibleChildrenAttribute` + `AXUIElementCopyActionNames` (`AXPress`, `AXClick`, etc.).
/// 2. **Deep Local Gaze Hit-Test + Ancestor Climb (~11 Hz)**: Probes 5 points around the gaze
///    coordinate strictly on external `AXUIElementCreateApplication(pid)` handles and climbs up
///    to 5 ancestor levels to catch deeply nested web/DOM buttons and links (>24 levels deep).
private struct SendableAXObserverBox: @unchecked Sendable {
    let token: NSObjectProtocol
}

public final class AccessibilityScanner: @unchecked Sendable {
    private let ownPID = ProcessInfo.processInfo.processIdentifier
    private let queue = DispatchQueue(label: "com.sightline.accessibility", qos: .utility)
    private let lock = NSLock()
    private var frontmostPID: pid_t = 0
    private var appActivateObserver: SendableAXObserverBox?

    private var cachedTargets: [ScreenTarget] = []
    private var cachedElementsByID: [String: AXUIElement] = [:]
    private var cachedFullTreeTargets: [ScreenTarget] = []
    private var cachedFullTreeElements: [String: AXUIElement] = [:]
    private var cachedFullTreePIDs: [String: pid_t] = [:]
    private var cachedDockTargets: [ScreenTarget] = []
    private var cachedDockElements: [String: AXUIElement] = [:]

    private var unlockedPIDs = Set<pid_t>()
    private var lastLocalScanTime: TimeInterval = 0
    private var lastFullTreeScanTime: TimeInterval = 0
    private var lastDockScanTime: TimeInterval = 0
    private var lastFrontPID: pid_t = 0
    private var isScanning = false

    public var minScanInterval: TimeInterval = 0.09 // ~11 Hz local probe
    public var fullTreeScanInterval: TimeInterval = 0.35 // ~3 Hz full visible UI tree

    private static let interactiveActions: Set<String> = [
        kAXPressAction as String,
        "AXClick",
        kAXConfirmAction as String,
        kAXShowMenuAction as String,
        kAXPickAction as String,
        kAXIncrementAction as String,
        kAXDecrementAction as String,
        "AXOpen",
        "AXJumpTo",
        "AXSelect"
    ]

    public init() {
        // Set process-wide AX IPC messaging timeout (80 ms) so child AXUIElements of a hung/beachballing
        // app never block the scanner for macOS's default 6-second IPC timeout.
        AXUIElementSetMessagingTimeout(AXUIElementCreateSystemWide(), 0.08)

        let initialPID = NSWorkspace.shared.frontmostApplication?.processIdentifier ?? 0
        let obs = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didActivateApplicationNotification,
            object: nil,
            queue: nil
        ) { [weak self] note in
            guard let self,
                  let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication else { return }
            self.lock.withLock { self.frontmostPID = app.processIdentifier }
        }
        lock.withLock {
            self.frontmostPID = initialPID
            self.appActivateObserver = SendableAXObserverBox(token: obs)
        }
    }

    deinit {
        let obs = lock.withLock { () -> SendableAXObserverBox? in
            let o = appActivateObserver
            appActivateObserver = nil
            return o
        }
        if let obs {
            NSWorkspace.shared.notificationCenter.removeObserver(obs.token)
        }
    }

    public static func isTrusted(prompt: Bool = false) -> Bool {
        if !prompt {
            return AXIsProcessTrusted()
        }
        // Equivalent to kAXTrustedCheckOptionPrompt without touching non-Sendable C global var.
        let options = ["AXTrustedCheckOptionPrompt": true] as CFDictionary
        return AXIsProcessTrustedWithOptions(options)
    }

    public func latestTargets() -> [ScreenTarget] {
        lock.withLock { cachedTargets }
    }

    /// Invokes native macOS Accessibility activation (`AXPress`, `AXClick`, `AXConfirm`, `AXShowMenu`,
    /// or `AXFocused` for text inputs) on a currently discovered target.
    @discardableResult
    public func performPress(targetID: String) -> Bool {
        guard let elem = lock.withLock({ cachedElementsByID[targetID] }) else { return false }
        AXUIElementSetMessagingTimeout(elem, 0.15)
        if AXUIElementPerformAction(elem, kAXPressAction as CFString) == .success {
            return true
        }
        if AXUIElementPerformAction(elem, "AXClick" as CFString) == .success {
            return true
        }
        if AXUIElementPerformAction(elem, kAXConfirmAction as CFString) == .success {
            return true
        }
        if AXUIElementPerformAction(elem, kAXShowMenuAction as CFString) == .success {
            return true
        }
        let role = copyString(elem, attribute: kAXRoleAttribute as String) ?? ""
        if role == "AXTextField" || role == "AXTextArea" || role == "AXSearchField" || role == "AXComboBox" {
            if AXUIElementSetAttributeValue(elem, kAXFocusedAttribute as CFString, kCFBooleanTrue) == .success {
                return true
            }
        }
        return false
    }

    /// Triggers an asynchronous AX scan around `gazeLocalPoint` if throttle allows.
    public func triggerScanIfNeeded(
        around gazeLocalPoint: CGPoint,
        searchRadiusPt: CGFloat,
        display: DisplayMetrics
    ) {
        // Use monotonic uptime (never wall-clock CFAbsoluteTime) so NTP/DST clock jumps never freeze scanning.
        let now = ProcessInfo.processInfo.systemUptime
        let (shouldRun, needsFullTree, needsDock, frontPID): (Bool, Bool, Bool, pid_t) = lock.withLock {
            let fPID = frontmostPID
            if isScanning || (now - lastLocalScanTime) < minScanInterval {
                return (false, false, false, fPID)
            }
            isScanning = true
            lastLocalScanTime = now
            let appChanged = (fPID != 0 && fPID != ownPID && fPID != lastFrontPID)
            let doFull = appChanged || (now - lastFullTreeScanTime) >= fullTreeScanInterval
            let doDock = (now - lastDockScanTime) >= 2.0
            if doFull {
                lastFullTreeScanTime = now
                if fPID != 0 && fPID != ownPID { lastFrontPID = fPID }
            }
            if doDock {
                lastDockScanTime = now
            }
            return (true, doFull, doDock, fPID)
        }
        guard shouldRun else { return }

        queue.async { [weak self] in
            guard let self else { return }
            defer {
                self.lock.withLock {
                    self.isScanning = false
                }
            }
            self.runScanCycle(
                gazeLocal: gazeLocalPoint,
                radius: max(150, searchRadiusPt),
                display: display,
                frontPID: frontPID,
                runFullTree: needsFullTree,
                runDock: needsDock
            )
        }
    }

    // MARK: - Hybrid 2-Tier Scan Cycle

    internal struct VisibleWindow {
        let pid: pid_t
        let layer: Int
        let boundsGlobal: CGRect
        let ownerName: String

        internal init(pid: pid_t, layer: Int, boundsGlobal: CGRect, ownerName: String = "") {
            self.pid = pid
            self.layer = layer
            self.boundsGlobal = boundsGlobal
            self.ownerName = ownerName
        }
    }

    private static let ignoredWindowOwners: Set<String> = [
        "Window Server", "WindowManager", "Wallpaper", "Dock"
    ]

    private static let systemOverlayOwners: Set<String> = [
        "Window Server", "WindowManager", "Wallpaper", "Dock",
        "Notification Center", "Control Center", "SystemUIServer", "OSDUIHelper"
    ]

    /// Filters onscreen windows down to front-to-back opaque application windows (normal `layer == 0`
    /// windows plus panel-sized floating app panels such as Spotlight/Raycast/1Password at `0 < layer < 24`),
    /// excluding system overlay canvases (`Dock` layer 20, `Notification Center` layer 21, etc.) and
    /// full-screen transparent `layer > 0` overlays that would otherwise falsely occlude normal apps.
    internal static func filterAppWindows(_ windows: [VisibleWindow], display: DisplayMetrics) -> [VisibleWindow] {
        let dispW = max(1.0, display.frameTopLeft.width)
        let dispH = max(1.0, display.frameTopLeft.height)
        return windows.filter { win in
            guard win.layer >= 0 && win.layer < 24 else { return false }
            if ignoredWindowOwners.contains(win.ownerName) { return false }
            if win.layer == 0 {
                return true
            }
            if systemOverlayOwners.contains(win.ownerName) { return false }
            let isFullScreenOverlay = win.boundsGlobal.width >= dispW * 0.85 &&
                win.boundsGlobal.height >= dispH * 0.85
            return !isFullScreenOverlay
        }
    }

    internal static func isTargetOccluded(
        targetCenterGlobal: CGPoint,
        targetAppName: String,
        targetRole: String,
        ownerPID: pid_t?,
        occludingWindows: [VisibleWindow]
    ) -> Bool {
        guard let pid = ownerPID, pid != 0 else { return false }
        // Menu bar and Dock live on system window layers above normal/floating app windows.
        if targetAppName == "Dock" || targetRole == "AXMenuBarItem" || targetRole == "AXMenuItem" {
            return false
        }
        if let topWin = occludingWindows.first(where: { $0.boundsGlobal.contains(targetCenterGlobal) }) {
            return topWin.pid != pid
        }
        return false
    }

    private func runScanCycle(
        gazeLocal: CGPoint,
        radius: CGFloat,
        display: DisplayMetrics,
        frontPID: pid_t,
        runFullTree: Bool,
        runDock: Bool
    ) {
        guard Self.isTrusted(prompt: false) else {
            lock.withLock {
                cachedTargets = []
                cachedElementsByID = [:]
            }
            return
        }

        let visibleWindows = fetchVisibleWindows(display: display)
        let appWindows = Self.filterAppWindows(visibleWindows, display: display)
        let displayLocalRect = CGRect(origin: .zero, size: display.frameTopLeft.size)
        let gazeGlobal = GeometryUtils.localToGlobal(
            GeometryUtils.clampToDisplay(gazeLocal, display: display, margin: 2),
            display: display
        )

        // Tier A: Refresh window-wide interactive UI map (~3 Hz or on app switch).
        if runFullTree {
            var treeTargets: [ScreenTarget] = []
            var treeElements: [String: AXUIElement] = [:]
            var treePIDs: [String: pid_t] = [:]
            var seenKeys = Set<String>()
            let deadline = ProcessInfo.processInfo.systemUptime + 0.032 // hard 32 ms monotonic budget

            var scannedPIDs = Set<pid_t>()

            // 1. Scan top-most external app window under gaze first (including floating panels
            //    like Spotlight/Raycast/1Password, while ignoring Dock/Notification Center canvases!).
            if let topWin = appWindows.first(where: {
                $0.boundsGlobal.contains(gazeGlobal) && $0.pid != ownPID
            }) {
                scannedPIDs.insert(topWin.pid)
                let beforeCount = treeTargets.count
                scanApplicationWindows(
                    pid: topWin.pid,
                    gazeGlobal: gazeGlobal,
                    display: display,
                    viewportLocal: displayLocalRect,
                    deadline: deadline,
                    includeMenuBar: false,
                    seenKeys: &seenKeys,
                    outTargets: &treeTargets,
                    outElements: &treeElements
                )
                for idx in beforeCount..<treeTargets.count {
                    treePIDs[treeTargets[idx].id] = topWin.pid
                }
            }

            // 2. Scan frontmost external app's focused window + menu bar (or top visible external
            //    normal app window when Sightline's own dashboard happens to be frontmost!).
            let fallbackExternalPID = appWindows.first(where: { $0.pid != ownPID && $0.layer == 0 })?.pid ?? 0
            let primaryPID = (frontPID != 0 && frontPID != ownPID) ? frontPID : fallbackExternalPID

            if primaryPID != 0 && primaryPID != ownPID {
                let includeWindow = !scannedPIDs.contains(primaryPID)
                scannedPIDs.insert(primaryPID)
                let beforeCount = treeTargets.count
                if includeWindow {
                    scanApplicationWindows(
                        pid: primaryPID,
                        gazeGlobal: gazeGlobal,
                        display: display,
                        viewportLocal: displayLocalRect,
                        deadline: deadline,
                        includeMenuBar: true,
                        seenKeys: &seenKeys,
                        outTargets: &treeTargets,
                        outElements: &treeElements
                    )
                } else {
                    scanMenuBarOnly(
                        pid: primaryPID,
                        display: display,
                        viewportLocal: displayLocalRect,
                        seenKeys: &seenKeys,
                        outTargets: &treeTargets,
                        outElements: &treeElements
                    )
                }
                for idx in beforeCount..<treeTargets.count {
                    treePIDs[treeTargets[idx].id] = primaryPID
                }
            }

            lock.withLock {
                cachedFullTreeTargets = treeTargets
                cachedFullTreeElements = treeElements
                cachedFullTreePIDs = treePIDs
            }
        }

        // Refresh Dock icons periodically (~0.5 Hz).
        if runDock {
            var dockT: [ScreenTarget] = []
            var dockE: [String: AXUIElement] = [:]
            var dockSeen = Set<String>()
            scanDock(
                display: display,
                viewportLocal: displayLocalRect,
                seenKeys: &dockSeen,
                outTargets: &dockT,
                outElements: &dockE
            )
            lock.withLock {
                cachedDockTargets = dockT
                cachedDockElements = dockE
            }
        }

        // Tier B: Deep local spatial hit-test + ancestor climb around gaze (~11 Hz).
        var localTargets: [ScreenTarget] = []
        var localElements: [String: AXUIElement] = [:]
        var localSeen = Set<String>()

        // Capture live typing caret at full ~11 Hz in frontmost external app (strong typing-gaze cue).
        if frontPID != 0 && frontPID != ownPID {
            let appElem = makeAppElement(pid: frontPID)
            let appName = NSRunningApplication(processIdentifier: frontPID)?.localizedName ?? "App"
            if let focused = copyAXElement(appElem, attribute: kAXFocusedUIElementAttribute as String),
               let caretTarget = copyCaretTarget(
                   from: focused,
                   appName: appName,
                   display: display,
                   viewportLocal: displayLocalRect
               ) {
                addTarget(
                    caretTarget,
                    element: focused,
                    seenKeys: &localSeen,
                    outTargets: &localTargets,
                    outElements: &localElements
                )
            }
        }

        performLocalHitProbes(
            gazeLocal: gazeLocal,
            radius: radius,
            display: display,
            visibleWindows: visibleWindows,
            seenKeys: &localSeen,
            outTargets: &localTargets,
            outElements: &localElements
        )

        // Merge local deep hits (highest freshness) + Z-order-visible full window map + Dock.
        let (fullT, fullE, fullP, dockT, dockE) = lock.withLock {
            (cachedFullTreeTargets, cachedFullTreeElements, cachedFullTreePIDs, cachedDockTargets, cachedDockElements)
        }

        // Occlusion check in front-to-back Z-order across opaque app windows (normal layer 0 plus
        // floating panels like Spotlight/Raycast/1Password, strictly excluding Dock layer-20 and
        // Notification Center layer-21 full-screen transparent backing windows).
        let occludingWindows = appWindows
        func isOccludedByHigherWindow(_ target: ScreenTarget, ownerPID: pid_t?) -> Bool {
            let globalCenter = GeometryUtils.localToGlobal(target.center, display: display)
            return Self.isTargetOccluded(
                targetCenterGlobal: globalCenter,
                targetAppName: target.appName,
                targetRole: target.role,
                ownerPID: ownerPID,
                occludingWindows: occludingWindows
            )
        }

        var mergedTargets: [ScreenTarget] = []
        var mergedElements: [String: AXUIElement] = [:]
        var mergedKeys = Set<String>()
        mergedTargets.reserveCapacity(localTargets.count + fullT.count + dockT.count)

        func mergeIn(_ targets: [ScreenTarget], _ elems: [String: AXUIElement], pids: [String: pid_t]? = nil) {
            for t in targets {
                if let pids, isOccludedByHigherWindow(t, ownerPID: pids[t.id]) {
                    continue
                }
                let k = dedupKey(for: t.frame)
                if mergedKeys.insert(k).inserted {
                    mergedTargets.append(t)
                    if let el = elems[t.id] {
                        mergedElements[t.id] = el
                    }
                }
            }
        }

        mergeIn(localTargets, localElements)
        mergeIn(fullT, fullE, pids: fullP)
        mergeIn(dockT, dockE)

        lock.withLock {
            cachedTargets = mergedTargets
            cachedElementsByID = mergedElements
            // Prevent unbounded growth / stale recycled PIDs over multi-day uptime.
            if unlockedPIDs.count > 256 {
                let activePIDs = Set(visibleWindows.map(\.pid))
                unlockedPIDs = unlockedPIDs.intersection(activePIDs)
            }
        }
    }

    // MARK: - Chromium / Electron / WebKit Unlock

    private func makeAppElement(pid: pid_t) -> AXUIElement {
        let appElem = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(appElem, 0.08)

        let shouldUnlock: Bool = lock.withLock {
            unlockedPIDs.insert(pid).inserted
        }
        if shouldUnlock {
            // Wake up Chromium / Chrome / Safari WebKit & Electron accessibility DOM trees
            // exactly the same way Voice Control, Switch Control, and VoiceOver do.
            AXUIElementSetAttributeValue(appElem, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue)
            AXUIElementSetAttributeValue(appElem, "AXManualAccessibility" as CFString, kCFBooleanTrue)
        }
        return appElem
    }

    // MARK: - Tier A: Viewport-Pruned BFS Tree Discovery

    private func scanApplicationWindows(
        pid: pid_t,
        gazeGlobal: CGPoint,
        display: DisplayMetrics,
        viewportLocal: CGRect,
        deadline: TimeInterval,
        includeMenuBar: Bool,
        seenKeys: inout Set<String>,
        outTargets: inout [ScreenTarget],
        outElements: inout [String: AXUIElement]
    ) {
        guard pid != 0, pid != ownPID else { return }
        let appElem = makeAppElement(pid: pid)
        let appName = NSRunningApplication(processIdentifier: pid)?.localizedName ?? "App"

        var roots: [AXUIElement] = []
        // If an app has multiple side-by-side windows (e.g. 2 browser or editor windows),
        // prioritize the window physically under gaze in addition to the focused window!
        if let wins = copyAXArray(appElem, attribute: kAXWindowsAttribute as String) {
            for w in wins.prefix(6) {
                if let wf = copyFrame(w), wf.contains(gazeGlobal) {
                    roots.append(w)
                    break
                }
            }
        }
        if let focusedWin = copyAXElement(appElem, attribute: kAXFocusedWindowAttribute as String) {
            if !roots.contains(where: { CFEqual($0, focusedWin) }) {
                roots.append(focusedWin)
            }
        } else if roots.isEmpty, let mainWin = copyAXElement(appElem, attribute: kAXMainWindowAttribute as String) {
            roots.append(mainWin)
        } else if roots.isEmpty, let wins = copyAXArray(appElem, attribute: kAXWindowsAttribute as String), let first = wins.first {
            roots.append(first)
        }

        // Also record the currently focused input/element with a subtle context boost.
        if let focused = copyAXElement(appElem, attribute: kAXFocusedUIElementAttribute as String),
           let t = makeTarget(from: focused, appName: appName, display: display, extraDynamicBoost: 0.35, allowText: true),
           t.frame.intersects(viewportLocal) {
            addTarget(t, element: focused, seenKeys: &seenKeys, outTargets: &outTargets, outElements: &outElements)
        }

        for root in roots {
            bfsCollectTargets(
                root: root,
                appName: appName,
                display: display,
                viewportLocal: viewportLocal,
                deadline: deadline,
                maxNodes: 720,
                maxDepth: 24,
                maxTargets: 240,
                seenKeys: &seenKeys,
                outTargets: &outTargets,
                outElements: &outElements
            )
        }

        if includeMenuBar {
            scanMenuBarOnly(
                pid: pid,
                display: display,
                viewportLocal: viewportLocal,
                seenKeys: &seenKeys,
                outTargets: &outTargets,
                outElements: &outElements
            )
        }
    }

    private func scanMenuBarOnly(
        pid: pid_t,
        display: DisplayMetrics,
        viewportLocal: CGRect,
        seenKeys: inout Set<String>,
        outTargets: inout [ScreenTarget],
        outElements: inout [String: AXUIElement]
    ) {
        guard pid != 0, pid != ownPID else { return }
        let appElem = makeAppElement(pid: pid)
        let appName = NSRunningApplication(processIdentifier: pid)?.localizedName ?? "App"
        guard let menuBar = copyAXElement(appElem, attribute: kAXMenuBarAttribute as String),
              let items = copyAXChildren(menuBar) else { return }
        for item in items.prefix(24) {
            if let t = makeTarget(from: item, appName: appName, display: display, extraDynamicBoost: 0, allowText: false),
               t.frame.intersects(viewportLocal) {
                addTarget(t, element: item, seenKeys: &seenKeys, outTargets: &outTargets, outElements: &outElements)
            }
        }
    }

    private func scanDock(
        display: DisplayMetrics,
        viewportLocal: CGRect,
        seenKeys: inout Set<String>,
        outTargets: inout [ScreenTarget],
        outElements: inout [String: AXUIElement]
    ) {
        guard let dockApp = NSRunningApplication.runningApplications(withBundleIdentifier: "com.apple.dock").first else {
            return
        }
        let dockElem = makeAppElement(pid: dockApp.processIdentifier)
        guard let topChildren = copyAXChildren(dockElem) else { return }
        for child in topChildren {
            guard let listChildren = copyAXChildren(child) else { continue }
            for item in listChildren.prefix(64) {
                if let t = makeTarget(from: item, appName: "Dock", display: display, extraDynamicBoost: 0, allowText: false),
                   Self.visibleAreaFraction(t.frame, in: viewportLocal) >= 0.45 {
                    addTarget(t, element: item, seenKeys: &seenKeys, outTargets: &outTargets, outElements: &outElements)
                }
            }
        }
    }

    private func bfsCollectTargets(
        root: AXUIElement,
        appName: String,
        display: DisplayMetrics,
        viewportLocal: CGRect,
        deadline: TimeInterval,
        maxNodes: Int,
        maxDepth: Int,
        maxTargets: Int,
        seenKeys: inout Set<String>,
        outTargets: inout [ScreenTarget],
        outElements: inout [String: AXUIElement]
    ) {
        var queue: [(elem: AXUIElement, depth: Int)] = [(root, 0)]
        queue.reserveCapacity(256)
        var head = 0
        var visited = 0

        while head < queue.count && visited < maxNodes && outTargets.count < maxTargets {
            if (visited & 0x1F) == 0 && ProcessInfo.processInfo.systemUptime > deadline {
                break
            }
            let current = queue[head]
            head += 1
            visited += 1

            let elem = current.elem
            let depth = current.depth

            // Viewport cull containers before descending into their children.
            if depth > 0, let globalRect = copyFrame(elem) {
                let localRect = GeometryUtils.globalToLocal(globalRect, display: display)
                if localRect.width < 4 || localRect.height < 4 || !localRect.intersects(viewportLocal) {
                    continue
                }
            }

            var stopDescending = false
            if depth > 0,
               let target = makeTarget(from: elem, appName: appName, display: display, extraDynamicBoost: 0, allowText: true),
               Self.visibleAreaFraction(target.frame, in: viewportLocal) >= 0.25 {
                addTarget(target, element: elem, seenKeys: &seenKeys, outTargets: &outTargets, outElements: &outElements)
                // Don't descend inside leaf atomic controls (buttons/links/tabs/text fields/menu items)
                // so inner AXStaticText / AXImage sub-nodes don't duplicate or split the button box!
                switch target.kind {
                case .button, .link, .tab, .menuItem, .textField:
                    stopDescending = true
                default:
                    break
                }
            }

            guard !stopDescending, depth < maxDepth else { continue }

            // Prefer non-empty AXVisibleChildren (skips scrolled-off table rows & offscreen web DOM nodes
            // without silently pruning subtrees when AXVisibleChildren returns an empty array `[]`!).
            guard let kids = copyPreferredChildren(elem), !kids.isEmpty else { continue }
            for kid in kids.prefix(80) {
                queue.append((kid, depth + 1))
            }
        }
    }

    // MARK: - Tier B: Deep Local Gaze Hit-Test + Ancestor Climb

    private func performLocalHitProbes(
        gazeLocal: CGPoint,
        radius: CGFloat,
        display: DisplayMetrics,
        visibleWindows: [VisibleWindow],
        seenKeys: inout Set<String>,
        outTargets: inout [ScreenTarget],
        outElements: inout [String: AXUIElement]
    ) {
        let searchRectLocal = CGRect(
            x: gazeLocal.x - radius,
            y: gazeLocal.y - radius,
            width: radius * 2,
            height: radius * 2
        )

        let offsets: [CGPoint] = [
            .zero,
            CGPoint(x: -radius * 0.35, y: 0),
            CGPoint(x: radius * 0.35, y: 0),
            CGPoint(x: 0, y: -radius * 0.35),
            CGPoint(x: 0, y: radius * 0.35)
        ]

        var appElemCache: [pid_t: AXUIElement] = [:]
        var appNameCache: [pid_t: String] = [:]
        var synthesizedTextElems: [AXUIElement] = []
        var scannedSiblingParents: [AXUIElement] = []
        let probeDeadline = ProcessInfo.processInfo.systemUptime + 0.022 // 22 ms hard monotonic budget

        for off in offsets {
            if ProcessInfo.processInfo.systemUptime > probeDeadline { break }
            let localPt = GeometryUtils.clampToDisplay(
                CGPoint(x: gazeLocal.x + off.x, y: gazeLocal.y + off.y),
                display: display,
                margin: 2
            )
            let globalPt = GeometryUtils.localToGlobal(localPt, display: display)

            // Walk matching windows front-to-back (deduplicating repeated windows of the same PID):
            // stop if Sightline's opaque dashboard occludes the point, and fall through non-AX helpers.
            let matchingWindows = visibleWindows.filter { $0.boundsGlobal.contains(globalPt) }
            var resolvedLeaf: AXUIElement?
            var resolvedPID: pid_t = 0
            var triedPIDs = Set<pid_t>()
            for win in matchingWindows {
                if win.pid == ownPID {
                    break
                }
                guard triedPIDs.insert(win.pid).inserted else { continue }
                if triedPIDs.count > 4 { break }
                let appElem = appElemCache[win.pid] ?? {
                    let e = makeAppElement(pid: win.pid)
                    appElemCache[win.pid] = e
                    return e
                }()
                var hitElem: AXUIElement?
                let err = AXUIElementCopyElementAtPosition(appElem, Float(globalPt.x), Float(globalPt.y), &hitElem)
                if err == .success, let leaf = hitElem {
                    var hitPID: pid_t = 0
                    AXUIElementGetPid(leaf, &hitPID)
                    if hitPID != 0 && hitPID != ownPID {
                        resolvedLeaf = leaf
                        resolvedPID = hitPID
                        break
                    }
                }
            }
            guard let leaf = resolvedLeaf, resolvedPID != 0 else { continue }
            let hitPID = resolvedPID

            let appName = appNameCache[hitPID] ?? {
                let name = NSRunningApplication(processIdentifier: hitPID)?.localizedName ?? "App"
                appNameCache[hitPID] = name
                return name
            }()

            // Climb up to 5 ancestor levels so hitting an inner AXStaticText / AXImage inside
            // an AXButton, AXLink, AXTab, or clickable AXGroup resolves to the real interactive element!
            var bestActionableElem: AXUIElement = leaf
            var bestActionableTarget: ScreenTarget?
            var cursorElem: AXUIElement? = leaf
            for _ in 0..<5 {
                guard let cur = cursorElem else { break }
                if let t = makeTarget(from: cur, appName: appName, display: display, extraDynamicBoost: 0, allowText: false),
                   t.frame.intersects(searchRectLocal) {
                    bestActionableElem = cur
                    bestActionableTarget = t
                    if t.kind == .button || t.kind == .link || t.kind == .tab || t.kind == .menuItem || t.kind == .textField {
                        break
                    }
                }
                cursorElem = copyAXElement(cur, attribute: kAXParentAttribute as String)
            }

            if let t = bestActionableTarget {
                if t.kind == .textField && t.role == "AXTextArea" && t.frame.height > 60 {
                    if !synthesizedTextElems.contains(where: { CFEqual($0, bestActionableElem) }) {
                        synthesizedTextElems.append(bestActionableElem)
                        let lines = synthesizeTextLines(
                            from: bestActionableElem,
                            parentTarget: t,
                            gazeLocal: gazeLocal,
                            display: display,
                            deadline: probeDeadline
                        )
                        let matchingLines = lines.filter { $0.frame.intersects(searchRectLocal) }
                        if matchingLines.count >= 2 {
                            for lineTarget in matchingLines {
                                addTarget(lineTarget, element: bestActionableElem, seenKeys: &seenKeys, outTargets: &outTargets, outElements: &outElements)
                            }
                        } else {
                            addTarget(t, element: bestActionableElem, seenKeys: &seenKeys, outTargets: &outTargets, outElements: &outElements)
                        }
                    }
                } else {
                    addTarget(t, element: bestActionableElem, seenKeys: &seenKeys, outTargets: &outTargets, outElements: &outElements)
                }
            } else if let leafTarget = makeTarget(from: leaf, appName: appName, display: display, extraDynamicBoost: 0, allowText: true) {
                if leafTarget.kind == .textLine && leafTarget.frame.height > 36 {
                    if !synthesizedTextElems.contains(where: { CFEqual($0, leaf) }) {
                        synthesizedTextElems.append(leaf)
                        for lineTarget in synthesizeTextLines(
                            from: leaf,
                            parentTarget: leafTarget,
                            gazeLocal: gazeLocal,
                            display: display,
                            deadline: probeDeadline
                        ) where lineTarget.frame.intersects(searchRectLocal) {
                            addTarget(lineTarget, element: leaf, seenKeys: &seenKeys, outTargets: &outTargets, outElements: &outElements)
                        }
                    }
                } else if leafTarget.frame.intersects(searchRectLocal) {
                    addTarget(leafTarget, element: leaf, seenKeys: &seenKeys, outTargets: &outTargets, outElements: &outElements)
                }
            }

            // Also inspect immediate siblings once per unique parent (catches toolbars, tab bars, sidebars
            // without running redundant 48-child IPC loops across all 5 probe offsets).
            if ProcessInfo.processInfo.systemUptime <= probeDeadline,
               let parent = copyAXElement(bestActionableElem, attribute: kAXParentAttribute as String),
               !scannedSiblingParents.contains(where: { CFEqual($0, parent) }) {
                scannedSiblingParents.append(parent)
                if let children = copyPreferredChildren(parent), children.count <= 48 {
                    for child in children {
                        if outTargets.count >= 90 || ProcessInfo.processInfo.systemUptime > probeDeadline { break }
                        if let siblingTarget = makeTarget(from: child, appName: appName, display: display, extraDynamicBoost: 0, allowText: false),
                           siblingTarget.frame.intersects(searchRectLocal) {
                            addTarget(siblingTarget, element: child, seenKeys: &seenKeys, outTargets: &outTargets, outElements: &outElements)
                        }
                    }
                }
            }
        }
    }

    // MARK: - Window Z-Order & Target Classification

    private func fetchVisibleWindows(display: DisplayMetrics) -> [VisibleWindow] {
        var visibleWindows: [VisibleWindow] = []
        guard let rawList = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else {
            return visibleWindows
        }
        visibleWindows.reserveCapacity(rawList.count)
        let dispW = max(1.0, display.frameTopLeft.width)
        let dispH = max(1.0, display.frameTopLeft.height)
        for info in rawList {
            guard let pidNum = info[kCGWindowOwnerPID as String] as? NSNumber,
                  let boundsDict = info[kCGWindowBounds as String] as? NSDictionary,
                  let bounds = CGRect(dictionaryRepresentation: boundsDict) else { continue }
            let ownerName = info[kCGWindowOwnerName as String] as? String ?? ""
            if Self.ignoredWindowOwners.contains(ownerName) { continue }
            let alpha = (info[kCGWindowAlpha as String] as? NSNumber)?.doubleValue ?? 1.0
            let layer = (info[kCGWindowLayer as String] as? NSNumber)?.intValue ?? 0
            guard alpha > 0.01, Self.isSafeRect(bounds), bounds.width >= 10, bounds.height >= 10, layer >= 0 else { continue }
            let pid = pid_t(pidNum.int32Value)
            guard pid != 0 else { continue }
            // Skip ALL Sightline floating/HUD overlay windows (layer > 0) so probes see right through
            // our transparent Accessibility focus-ring panel, while keeping Sightline's normal dashboard (layer == 0).
            if pid == ownPID && layer > 0 {
                continue
            }
            // Skip full-screen transparent system overlay canvases (e.g., Notification Center layer 21)
            // so neither occlusion culling nor local AX hit probes waste IPC on invisible system backdrops.
            if layer >= 20 && Self.systemOverlayOwners.contains(ownerName) &&
                bounds.width >= dispW * 0.85 && bounds.height >= dispH * 0.85 {
                continue
            }
            visibleWindows.append(VisibleWindow(pid: pid, layer: layer, boundsGlobal: bounds, ownerName: ownerName))
        }
        return visibleWindows
    }

    /// Queries the live typing insertion caret inside the focused text element using macOS
    /// `kAXSelectedTextRangeAttribute` + `kAXBoundsForRangeParameterizedAttribute`.
    private func copyCaretTarget(
        from focused: AXUIElement,
        appName: String,
        display: DisplayMetrics,
        viewportLocal: CGRect
    ) -> ScreenTarget? {
        var rangeRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(focused, kAXSelectedTextRangeAttribute as CFString, &rangeRef) == .success,
              let rVal = rangeRef,
              CFGetTypeID(rVal) == AXValueGetTypeID() else {
            return nil
        }

        var cfRange = CFRange(location: 0, length: 0)
        guard AXValueGetValue(rVal as! AXValue, .cfRange, &cfRange), cfRange.location >= 0 else {
            return nil
        }

        var globalRect = copyBoundsForRange(focused, rangeValue: rVal)
        // Some editors return empty/invalid bounds for a zero-length caret; fall back to adjacent 1-char range.
        if (globalRect == nil || (globalRect?.height ?? 0) < 6), cfRange.location > 0 {
            var oneChar = CFRange(location: cfRange.location - 1, length: 1)
            if let oneVal = AXValueCreate(.cfRange, &oneChar) {
                globalRect = copyBoundsForRange(focused, rangeValue: oneVal)
            }
        }
        guard let gRect = globalRect else { return nil }

        let localRaw = GeometryUtils.globalToLocal(gRect, display: display)
        guard localRaw.height >= 6, localRaw.height <= 90, localRaw.width <= 420 else { return nil }

        let targetW = max(28.0, localRaw.width + 10.0)
        let targetH = max(22.0, localRaw.height + 4.0)
        let padded = CGRect(
            x: localRaw.midX - targetW * 0.5,
            y: localRaw.midY - targetH * 0.5,
            width: targetW,
            height: targetH
        )
        guard padded.intersects(viewportLocal) else { return nil }

        var snippet = ""
        if cfRange.length > 0 && cfRange.length <= 64 {
            snippet = copyStringForRange(focused, rangeValue: rVal) ?? ""
        } else {
            var lineNumRef: CFTypeRef?
            let idxNum = NSNumber(value: cfRange.location)
            if AXUIElementCopyParameterizedAttributeValue(
                focused,
                kAXLineForIndexParameterizedAttribute as CFString,
                idxNum,
                &lineNumRef
            ) == .success, let lineNum = lineNumRef as? NSNumber {
                var lineRangeRef: CFTypeRef?
                if AXUIElementCopyParameterizedAttributeValue(
                    focused,
                    kAXRangeForLineParameterizedAttribute as CFString,
                    lineNum,
                    &lineRangeRef
                ) == .success, let lr = lineRangeRef {
                    snippet = copyStringForRange(focused, rangeValue: lr) ?? ""
                }
            }
        }
        let cleanedSnippet = snippet.trimmingCharacters(in: .whitespacesAndNewlines)
        let title = cleanedSnippet.isEmpty ? "Active Text Cursor" : String(cleanedSnippet.prefix(64))

        return ScreenTarget(
            id: "ax-caret-\(appName)",
            kind: .textField,
            frame: padded,
            appName: appName,
            role: "AXTextCaret",
            title: title,
            basePrior: 2.35,
            dynamicBoost: 0.45
        )
    }

    /// Resolves exact wrapped text-line bounding boxes via macOS Accessibility parameterized text
    /// attributes (`kAXRangeForLineParameterizedAttribute` + `kAXBoundsForRangeParameterizedAttribute`),
    /// gracefully falling back to proportional height subdivision for non-native text views.
    private func synthesizeTextLines(
        from element: AXUIElement,
        parentTarget: ScreenTarget,
        gazeLocal: CGPoint,
        display: DisplayMetrics,
        deadline: TimeInterval
    ) -> [ScreenTarget] {
        // Pass 1: Exact Accessibility parameterized wrapped-line rectangles.
        if let exactLines = copyExactWrappedTextLines(
            from: element,
            parentTarget: parentTarget,
            gazeLocal: gazeLocal,
            display: display,
            deadline: deadline
        ), !exactLines.isEmpty {
            return exactLines
        }

        // Pass 2: Fallback height subdivision for containers without parameterized text attributes.
        if let text = copyString(element, attribute: kAXValueAttribute as String) ??
            copyString(element, attribute: kAXTitleAttribute as String),
           !text.isEmpty {
            let lines = text.components(separatedBy: .newlines).filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
            let estimatedLineCount = max(1, min(40, max(lines.count, Int(round(parentTarget.frame.height / 20.0)))))
            let lineH = parentTarget.frame.height / CGFloat(estimatedLineCount)
            if lineH >= 11 && lineH <= 42 && estimatedLineCount >= 2 {
                var out: [ScreenTarget] = []
                for idx in 0..<estimatedLineCount {
                    let rect = CGRect(
                        x: parentTarget.frame.minX,
                        y: parentTarget.frame.minY + CGFloat(idx) * lineH,
                        width: parentTarget.frame.width,
                        height: lineH
                    )
                    let snippet = idx < lines.count ? String(lines[idx].prefix(72)) : parentTarget.title
                    out.append(ScreenTarget(
                        id: "\(parentTarget.id)-L\(idx)",
                        kind: .textLine,
                        frame: rect,
                        appName: parentTarget.appName,
                        role: "AXTextLine",
                        title: snippet,
                        basePrior: 1.15,
                        dynamicBoost: 0
                    ))
                }
                return out
            }
        }
        return [parentTarget]
    }

    private func copyExactWrappedTextLines(
        from element: AXUIElement,
        parentTarget: ScreenTarget,
        gazeLocal: CGPoint,
        display: DisplayMetrics,
        deadline: TimeInterval
    ) -> [ScreenTarget]? {
        var visRangeRef: CFTypeRef?
        var charStart = 0
        var charEnd = 0

        if AXUIElementCopyAttributeValue(element, kAXVisibleCharacterRangeAttribute as CFString, &visRangeRef) == .success,
           let vrVal = visRangeRef,
           CFGetTypeID(vrVal) == AXValueGetTypeID() {
            var visRange = CFRange(location: 0, length: 0)
            if AXValueGetValue(vrVal as! AXValue, .cfRange, &visRange), visRange.length > 0 {
                charStart = max(0, visRange.location)
                charEnd = charStart + min(visRange.length, 6000) - 1
            }
        }
        if charEnd <= charStart {
            var countRef: CFTypeRef?
            guard AXUIElementCopyAttributeValue(element, kAXNumberOfCharactersAttribute as CFString, &countRef) == .success,
                  let countNum = countRef as? NSNumber,
                  countNum.intValue > 1 else {
                return nil
            }
            charStart = 0
            charEnd = min(countNum.intValue - 1, 4000)
        }

        var startLineRef: CFTypeRef?
        var endLineRef: CFTypeRef?
        guard AXUIElementCopyParameterizedAttributeValue(
                element,
                kAXLineForIndexParameterizedAttribute as CFString,
                NSNumber(value: charStart),
                &startLineRef
              ) == .success,
              AXUIElementCopyParameterizedAttributeValue(
                element,
                kAXLineForIndexParameterizedAttribute as CFString,
                NSNumber(value: charEnd),
                &endLineRef
              ) == .success,
              let sLine = (startLineRef as? NSNumber)?.intValue,
              let eLine = (endLineRef as? NSNumber)?.intValue,
              eLine >= sLine else {
            return nil
        }

        let totalLines = eLine - sLine + 1
        guard totalLines >= 2 else { return nil }

        // Cap IPC calls to <= 24 lines centered around gaze's vertical position inside the text block.
        let maxLinesToQuery = 24
        let queryStart: Int
        let queryEnd: Int
        if totalLines <= maxLinesToQuery {
            queryStart = sLine
            queryEnd = eLine
        } else {
            let relY = max(0.0, min(1.0, Double((gazeLocal.y - parentTarget.frame.minY) / max(1.0, parentTarget.frame.height))))
            let centerLine = sLine + Int(round(relY * Double(totalLines - 1)))
            let half = maxLinesToQuery / 2
            queryStart = max(sLine, min(eLine - maxLinesToQuery + 1, centerLine - half))
            queryEnd = min(eLine, queryStart + maxLinesToQuery - 1)
        }

        var exactTargets: [ScreenTarget] = []
        exactTargets.reserveCapacity(queryEnd - queryStart + 1)

        for lineIdx in queryStart...queryEnd {
            if ProcessInfo.processInfo.systemUptime > deadline { break }
            var lineRangeRef: CFTypeRef?
            guard AXUIElementCopyParameterizedAttributeValue(
                element,
                kAXRangeForLineParameterizedAttribute as CFString,
                NSNumber(value: lineIdx),
                &lineRangeRef
            ) == .success, let lrVal = lineRangeRef, CFGetTypeID(lrVal) == AXValueGetTypeID() else {
                continue
            }
            var lr = CFRange(location: 0, length: 0)
            guard AXValueGetValue(lrVal as! AXValue, .cfRange, &lr), lr.length > 0 else { continue }
            guard let gRect = copyBoundsForRange(element, rangeValue: lrVal) else { continue }

            let localRect = GeometryUtils.globalToLocal(gRect, display: display)
            guard localRect.width >= 12, localRect.height >= 10, localRect.height <= 48 else { continue }

            let snippet = (copyStringForRange(element, rangeValue: lrVal) ?? parentTarget.title)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !snippet.isEmpty else { continue }

            exactTargets.append(ScreenTarget(
                id: "\(parentTarget.id)-AXL\(lineIdx)",
                kind: .textLine,
                frame: localRect,
                appName: parentTarget.appName,
                role: "AXTextLine",
                title: String(snippet.prefix(72)),
                basePrior: 1.35,
                dynamicBoost: 0
            ))
        }

        return exactTargets.count >= 2 ? exactTargets : nil
    }

    private func copyBoundsForRange(_ element: AXUIElement, rangeValue: CFTypeRef) -> CGRect? {
        var boundsRef: CFTypeRef?
        guard AXUIElementCopyParameterizedAttributeValue(
            element,
            kAXBoundsForRangeParameterizedAttribute as CFString,
            rangeValue,
            &boundsRef
        ) == .success,
        let bVal = boundsRef,
        CFGetTypeID(bVal) == AXValueGetTypeID() else {
            return nil
        }
        var rect = CGRect.zero
        guard AXValueGetValue(bVal as! AXValue, .cgRect, &rect), Self.isSafeRect(rect) else { return nil }
        return rect
    }

    private func copyStringForRange(_ element: AXUIElement, rangeValue: CFTypeRef) -> String? {
        var strRef: CFTypeRef?
        guard AXUIElementCopyParameterizedAttributeValue(
            element,
            kAXStringForRangeParameterizedAttribute as CFString,
            rangeValue,
            &strRef
        ) == .success else { return nil }
        return strRef as? String
    }

    private func makeTarget(
        from element: AXUIElement,
        appName: String,
        display: DisplayMetrics,
        extraDynamicBoost: Double,
        allowText: Bool
    ) -> ScreenTarget? {
        guard let globalRect = copyFrame(element) else { return nil }
        let localRect = GeometryUtils.globalToLocal(globalRect, display: display)

        // Filter out microscopic invisible nodes and giant full-window containers.
        let dispW = display.frameTopLeft.width
        let dispH = display.frameTopLeft.height
        guard localRect.width >= 8, localRect.height >= 8 else { return nil }
        let areaFrac = (localRect.width * localRect.height) / max(1.0, dispW * dispH)
        if areaFrac > 0.24 || (localRect.width > dispW * 0.78 && localRect.height > dispH * 0.45) {
            return nil
        }

        let role = copyString(element, attribute: kAXRoleAttribute as String) ?? "AXUnknown"
        let subrole = copyString(element, attribute: kAXSubroleAttribute as String) ?? ""
        let actions = copyActionNames(element)
        let isActionable = !actions.isDisjoint(with: Self.interactiveActions)

        let (kind, prior) = classifyRole(
            role: role,
            subrole: subrole,
            isActionable: isActionable,
            size: localRect.size,
            allowText: allowText
        )
        guard prior > 0 else { return nil }

        // Resolve a crisp human-readable label (including child text for buttons/links with empty title).
        var title = firstNonEmpty(
            copyString(element, attribute: kAXTitleAttribute as String),
            copyString(element, attribute: kAXDescriptionAttribute as String),
            copyString(element, attribute: kAXHelpAttribute as String),
            copyString(element, attribute: kAXValueAttribute as String)
        )
        if title.isEmpty && (kind == .button || kind == .link || kind == .tab || kind == .menuItem) {
            if let kids = copyAXChildren(element) {
                for kid in kids.prefix(4) {
                    let kidText = firstNonEmpty(
                        copyString(kid, attribute: kAXTitleAttribute as String),
                        copyString(kid, attribute: kAXValueAttribute as String),
                        copyString(kid, attribute: kAXDescriptionAttribute as String)
                    )
                    if !kidText.isEmpty {
                        title = kidText
                        break
                    }
                }
            }
        }

        let id = "\(appName)|\(role)|\(Int(localRect.origin.x))|\(Int(localRect.origin.y))|\(Int(localRect.width))|\(Int(localRect.height))"
        return ScreenTarget(
            id: id,
            kind: kind,
            frame: localRect,
            appName: appName,
            role: role,
            title: String(title.prefix(80)),
            basePrior: prior,
            dynamicBoost: extraDynamicBoost
        )
    }

    private func classifyRole(
        role: String,
        subrole: String,
        isActionable: Bool,
        size: CGSize,
        allowText: Bool
    ) -> (ScreenTargetKind, Double) {
        switch role {
        case "AXButton", "AXPopUpButton", "AXMenuButton", "AXCheckBox", "AXRadioButton",
             "AXDisclosureTriangle", "AXIncrementor", "AXColorWell", "AXSlider":
            return (.button, 2.35)
        case "AXLink":
            return (.link, 2.25)
        case "AXTab", "AXRadioGroup", "AXSegmentedControl":
            return (.tab, 2.15)
        case "AXDockItem":
            return (.button, 2.30)
        case "AXTextField", "AXTextArea", "AXComboBox", "AXSearchField":
            return (.textField, 2.10)
        case "AXMenuItem", "AXMenuBarItem":
            return (.menuItem, 2.20)
        case "AXRow", "AXCell", "AXOutlineRow":
            if size.height <= 140 {
                return (.listRow, isActionable ? 1.85 : 1.45)
            }
            return (.genericControl, 0.0)
        case "AXHeading":
            return allowText ? (.textLine, isActionable ? 1.85 : 1.30) : (.genericControl, 0.0)
        case "AXStaticText":
            if isActionable && size.height <= 90 {
                return (.button, 2.05)
            }
            if allowText && size.height <= 46 && size.width >= 20 {
                return (.textLine, 1.05)
            }
            return (.genericControl, 0.0)
        case "AXImage":
            if isActionable && size.width <= 320 && size.height <= 240 {
                return (.button, 2.0)
            }
            return size.width <= 360 && size.height <= 280 ? (.imageOrVideo, 1.15) : (.genericControl, 0.0)
        case "AXGroup", "AXGenericElement", "AXWebArea", "AXScrollArea", "AXWindow", "AXSplitGroup", "AXToolbar", "AXList", "AXOutline", "AXTable":
            // Voice Control / Switch Control secret: catch clickable React/Electron/SwiftUI divs & cards
            // that expose AXPress/AXClick while strictly skipping giant passive layout containers!
            if role != "AXWindow" && role != "AXWebArea" && role != "AXScrollArea" && role != "AXSplitGroup" {
                let isCompactControl = size.width <= 480 && size.height <= 140
                if isActionable && isCompactControl {
                    return (.button, 2.05)
                }
                if (subrole.contains("Tab") || subrole.contains("Button") || subrole.contains("Link") || subrole.contains("Switch")) && isCompactControl {
                    return (.button, 1.95)
                }
            }
            return (.genericControl, 0.0)
        default:
            if isActionable && size.width <= 480 && size.height <= 140 {
                return (.genericControl, 1.80)
            }
            return (.genericControl, 0.0)
        }
    }

    private func dedupKey(for rect: CGRect) -> String {
        guard Self.isSafeRect(rect) else { return "invalid" }
        return "\(Int(rect.minX / 5))_\(Int(rect.minY / 5))_\(Int(rect.width / 5))_\(Int(rect.height / 5))"
    }

    private func addTarget(
        _ target: ScreenTarget,
        element: AXUIElement,
        seenKeys: inout Set<String>,
        outTargets: inout [ScreenTarget],
        outElements: inout [String: AXUIElement]
    ) {
        let key = dedupKey(for: target.frame)
        if seenKeys.insert(key).inserted {
            outTargets.append(target)
            outElements[target.id] = element
        }
    }

    private func firstNonEmpty(_ values: String?...) -> String {
        for v in values {
            if let s = v?.trimmingCharacters(in: .whitespacesAndNewlines), !s.isEmpty {
                return s
            }
        }
        return ""
    }

    // MARK: - AX Attribute Helpers

    private func copyActionNames(_ element: AXUIElement) -> Set<String> {
        var ref: CFArray?
        guard AXUIElementCopyActionNames(element, &ref) == .success,
              let arr = ref as? [String] else { return [] }
        return Set(arr)
    }

    private func copyString(_ element: AXUIElement, attribute: String) -> String? {
        var ref: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute as CFString, &ref) == .success,
              let str = ref as? String else { return nil }
        return str
    }

    private func copyAXElement(_ element: AXUIElement, attribute: String) -> AXUIElement? {
        var ref: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute as CFString, &ref) == .success,
              let cf = ref,
              CFGetTypeID(cf) == AXUIElementGetTypeID() else { return nil }
        return (cf as! AXUIElement)
    }

    private func copyAXArray(_ element: AXUIElement, attribute: String) -> [AXUIElement]? {
        var ref: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute as CFString, &ref) == .success,
              let raw = ref as? [AnyObject] else { return nil }
        let axTypeID = AXUIElementGetTypeID()
        return raw.compactMap { item in
            CFGetTypeID(item) == axTypeID ? (item as! AXUIElement) : nil
        }
    }

    private func copyAXChildren(_ element: AXUIElement) -> [AXUIElement]? {
        copyAXArray(element, attribute: kAXChildrenAttribute as String)
    }

    private func copyPreferredChildren(_ element: AXUIElement) -> [AXUIElement]? {
        if let visible = copyAXArray(element, attribute: kAXVisibleChildrenAttribute as String), !visible.isEmpty {
            return visible
        }
        return copyAXChildren(element)
    }

    private func copyFrame(_ element: AXUIElement) -> CGRect? {
        var posRef: CFTypeRef?
        var sizeRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXPositionAttribute as CFString, &posRef) == .success,
              AXUIElementCopyAttributeValue(element, kAXSizeAttribute as CFString, &sizeRef) == .success,
              let pVal = posRef, CFGetTypeID(pVal) == AXValueGetTypeID(),
              let sVal = sizeRef, CFGetTypeID(sVal) == AXValueGetTypeID() else {
            return nil
        }
        var pt = CGPoint.zero
        var sz = CGSize.zero
        guard AXValueGetValue(pVal as! AXValue, .cgPoint, &pt),
              AXValueGetValue(sVal as! AXValue, .cgSize, &sz) else {
            return nil
        }
        let rect = CGRect(origin: pt, size: sz)
        guard Self.isSafeRect(rect) else { return nil }
        return rect
    }

    /// Rejects NaN, Inf, null, or astronomical AX coordinates (reported by buggy Electron/Chromium/Java nodes)
    /// so downstream `Int(...)` conversions can never trigger a fatal Swift runtime overflow trap.
    internal static func isSafeRect(_ r: CGRect) -> Bool {
        !r.isNull && !r.isInfinite &&
            r.origin.x.isFinite && r.origin.y.isFinite &&
            r.size.width.isFinite && r.size.height.isFinite &&
            abs(r.origin.x) < 100_000 && abs(r.origin.y) < 100_000 &&
            r.size.width >= 0 && r.size.width < 100_000 &&
            r.size.height >= 0 && r.size.height < 100_000
    }

    /// Fraction of `rect`'s area physically visible inside `viewport` (filters auto-hidden Dock icons
    /// and controls scrolled/pushed mostly offscreen so they never hijack edge gaze).
    internal static func visibleAreaFraction(_ rect: CGRect, in viewport: CGRect) -> CGFloat {
        let total = rect.width * rect.height
        guard total > 0 else { return 0 }
        let inter = rect.intersection(viewport)
        guard !inter.isNull && inter.width > 0 && inter.height > 0 else { return 0 }
        return (inter.width * inter.height) / total
    }
}
