import Foundation
import AppKit
import ApplicationServices
import CoreGraphics

public struct CursorInputContext: Sendable {
    public let point: CGPoint?
    public let velocityPtPerSec: CGPoint
    public let recentlyMoved: Bool
    public let recentlyTyped: Bool

    public init(
        point: CGPoint? = nil,
        velocityPtPerSec: CGPoint = .zero,
        recentlyMoved: Bool = false,
        recentlyTyped: Bool = false
    ) {
        self.point = point
        self.velocityPtPerSec = velocityPtPerSec
        self.recentlyMoved = recentlyMoved
        self.recentlyTyped = recentlyTyped
    }
}

private struct SendableMonitorBox: @unchecked Sendable {
    let token: Any
}

private final class TapCallbackBox: @unchecked Sendable {
    private let lock = NSLock()
    private weak var _monitor: ImplicitCalibrationMonitor?

    init(_ monitor: ImplicitCalibrationMonitor) {
        self._monitor = monitor
    }

    var monitor: ImplicitCalibrationMonitor? {
        lock.withLock { _monitor }
    }

    func detach() {
        lock.withLock { _monitor = nil }
    }
}

/// Passive global input monitor + hands-free hotkey dispatcher:
/// 1. Ring-buffers recent clean non-blinking GazeObservations (trailing 3 seconds).
/// 2. On every real user click, harvests pre-click gaze (-260 ms to -80 ms before click)
///    for continual implicit self-calibration (MAC-Gaze style).
/// 3. Tracks smoothed cursor position, directional velocity ("User See, User Point" cone),
///    and recent typing activity for Bayesian screen-content fusion.
/// 4. Dispatches global hotkeys cleanly (swallowing Sightline hotkeys when active so Option+R /
///    Option+Space never type stray characters into documents):
///    - Double-tap Option: MAGIC Pointing cursor warp (opt-in)
///    - Option + Space: Click highlighted UI element (opt-in)
///    - Option + Tab: Cycle top-3 Bayesian candidates inside the uncertainty cone
///    - Option + R: Instant 1-point drift recenter at current cursor
///
/// Uses an Accessibility-authorized `.defaultTap` (avoids the macOS Input Monitoring block on
/// `.listenOnly` taps), with automatic `NSEvent.addGlobalMonitorForEvents` fallback for mouse
/// clicks and cursor trajectory if Accessibility tap creation is unavailable.
public final class ImplicitCalibrationMonitor: @unchecked Sendable {
    public typealias ImplicitClickCallback = @Sendable (GazeObservation, CGPoint) -> Void
    public typealias HotkeyCallback = @Sendable () -> Void

    private let ownPID: pid_t = ProcessInfo.processInfo.processIdentifier
    private let lock = NSLock()
    private let callbackQueue = DispatchQueue(label: "com.sightline.input-callbacks", qos: .userInteractive)
    private var ringBuffer: [(hostTime: TimeInterval, observation: GazeObservation)] = []
    private let maxBufferAge: TimeInterval = 3.0
    private var sourceBundleCache: [pid_t: String] = [:]

    private var eventTap: CFMachPort?
    private var runLoopSource: CFRunLoopSource?
    private var tapRunLoop: CFRunLoop?
    private var tapThread: Thread?
    private var activeTapBox: TapCallbackBox?
    private var tapGeneration: UInt64 = 0
    private var isStartingTap: Bool = false
    private var globalMouseMonitor: SendableMonitorBox?

    private var onImplicitClick: ImplicitClickCallback?
    private var onWarpHotkey: HotkeyCallback?
    private var onPressHotkey: HotkeyCallback?
    private var onCycleCandidateHotkey: HotkeyCallback?
    private var onRecenterDriftHotkey: HotkeyCallback?
    private var onPinGazeHotkey: HotkeyCallback?

    private var lastCursorGlobal: CGPoint = .zero
    private var lastCursorMoveTime: TimeInterval = 0
    private var smoothedVelocityPtPerSec: CGPoint = .zero
    private var lastKeyDownTime: TimeInterval = 0
    private var lastOptionPressTime: TimeInterval = 0
    private var optionWasDown: Bool = false
    private var syntheticIgnoreUntil: TimeInterval = 0

    // Thread-safe runtime toggles (all read/written under lock or via properties).
    private var _isImplicitCalibrationEnabled: Bool = true
    private var _isPausedForCalibration: Bool = false
    private var _isDoubleOptionWarpEnabled: Bool = false
    private var _isOptionSpaceClickEnabled: Bool = true
    private var _isCandidateCycleEnabled: Bool = true
    private var _isRecenterHotkeyEnabled: Bool = true
    private var _isPinGazeHotkeyEnabled: Bool = false
    private var _filterAllExternalSynthetic: Bool = false
    // Context eligibility updated every frame so Sightline NEVER swallows hotkeys in other apps
    // when it has no active target, no alternate candidates, or no calibration to recenter.
    private var _canPressTarget: Bool = false
    private var _canCycleCandidates: Bool = false
    private var _canRecenterDrift: Bool = false
    private var _canPinGaze: Bool = false

    public var isImplicitCalibrationEnabled: Bool {
        get { lock.withLock { _isImplicitCalibrationEnabled } }
        set { lock.withLock { _isImplicitCalibrationEnabled = newValue } }
    }
    public var isPausedForCalibration: Bool {
        get { lock.withLock { _isPausedForCalibration } }
        set { lock.withLock { _isPausedForCalibration = newValue } }
    }
    public var isDoubleOptionWarpEnabled: Bool {
        get { lock.withLock { _isDoubleOptionWarpEnabled } }
        set { lock.withLock { _isDoubleOptionWarpEnabled = newValue } }
    }
    public var isOptionSpaceClickEnabled: Bool {
        get { lock.withLock { _isOptionSpaceClickEnabled } }
        set { lock.withLock { _isOptionSpaceClickEnabled = newValue } }
    }
    public var isCandidateCycleEnabled: Bool {
        get { lock.withLock { _isCandidateCycleEnabled } }
        set { lock.withLock { _isCandidateCycleEnabled = newValue } }
    }
    public var isRecenterHotkeyEnabled: Bool {
        get { lock.withLock { _isRecenterHotkeyEnabled } }
        set { lock.withLock { _isRecenterHotkeyEnabled = newValue } }
    }
    public var isPinGazeHotkeyEnabled: Bool {
        get { lock.withLock { _isPinGazeHotkeyEnabled } }
        set { lock.withLock { _isPinGazeHotkeyEnabled = newValue } }
    }
    /// When enabled (e.g. during OpenAI Skydive Mode), ignores all programmatically injected
    /// mouse/keyboard events (`eventSourceUnixProcessID > 0`) so an AI agent clicking or typing
    /// across your Mac never corrupts personal calibration or hijacks cursor-trajectory fusion.
    public var filterAllExternalSynthetic: Bool {
        get { lock.withLock { _filterAllExternalSynthetic } }
        set { lock.withLock { _filterAllExternalSynthetic = newValue } }
    }

    public init() {}

    deinit {
        stop()
    }

    /// Updates live hotkey eligibility so Sightline only consumes Option+Space / Option+Tab / Option+R / Option+G
    /// when it actually has an eligible target or action, leaving other apps' shortcuts untouched otherwise.
    public func setHotkeyEligibility(
        canPress: Bool,
        canCycle: Bool,
        canRecenter: Bool,
        canPinGaze: Bool = false
    ) {
        lock.withLock {
            _canPressTarget = canPress
            _canCycleCandidates = canCycle
            _canRecenterDrift = canRecenter
            _canPinGaze = canPinGaze
        }
    }

    /// Pure classifier for ignoring synthetic pointer/keyboard events injected by Sightline itself,
    /// OpenAI Skydive / ChatGPT, or any automation process while Skydive Mode is active.
    public static func shouldIgnoreSyntheticEvent(
        sourcePID: Int64,
        ownPID: pid_t,
        filterAllExternalSynthetic: Bool,
        bundleIdentifierLookup: (pid_t) -> String?
    ) -> Bool {
        guard sourcePID > 0 else { return false }
        let pid = pid_t(clamping: sourcePID)
        if pid == ownPID { return true }
        if filterAllExternalSynthetic { return true }
        if let bundle = bundleIdentifierLookup(pid)?.lowercased(),
           bundle.contains("openai") || bundle.contains("chatgpt") || bundle.contains("skydive") {
            return true
        }
        return false
    }

    private func isExternalSyntheticEvent(_ event: CGEvent) -> Bool {
        let sourcePID = event.getIntegerValueField(.eventSourceUnixProcessID)
        guard sourcePID > 0 else { return false }
        let filterAll = lock.withLock { _filterAllExternalSynthetic }
        return Self.shouldIgnoreSyntheticEvent(
            sourcePID: sourcePID,
            ownPID: ownPID,
            filterAllExternalSynthetic: filterAll
        ) { pid in
            if let cached = self.lock.withLock({ self.sourceBundleCache[pid] }) {
                return cached
            }
            let app = NSRunningApplication(processIdentifier: pid)
            let identifier = app?.bundleIdentifier ?? app?.localizedName ?? ""
            self.lock.withLock {
                if self.sourceBundleCache.count >= 32 {
                    self.sourceBundleCache.removeAll()
                }
                self.sourceBundleCache[pid] = identifier
            }
            return identifier
        }
    }

    /// Call immediately before Sightline injects a synthetic cursor warp or click so we never
    /// train implicit calibration or cursor-trajectory priors on our own synthetic pointer motion.
    public func notifySyntheticPointerEvent(durationSeconds: TimeInterval = 0.30) {
        let until = ProcessInfo.processInfo.systemUptime + durationSeconds
        lock.withLock {
            syntheticIgnoreUntil = max(syntheticIgnoreUntil, until)
            smoothedVelocityPtPerSec = .zero
        }
    }

    public func recordObservation(_ observation: GazeObservation) {
        guard !observation.eyeFeatures.isBlinking else { return }
        let hostNow = ProcessInfo.processInfo.systemUptime
        lock.withLock {
            ringBuffer.append((hostNow, observation))
            let cutoff = hostNow - maxBufferAge
            if ringBuffer.count > 120 {
                ringBuffer.removeAll { $0.hostTime < cutoff }
            }
        }
    }

    public func latestCursorState(display: DisplayMetrics) -> (point: CGPoint?, recentlyMoved: Bool) {
        let ctx = latestInputContext(display: display)
        return (ctx.point, ctx.recentlyMoved)
    }

    public func latestInputContext(display: DisplayMetrics) -> CursorInputContext {
        lock.withLock {
            let now = ProcessInfo.processInfo.systemUptime
            let recentlyTyped = lastKeyDownTime > 0 && (now - lastKeyDownTime) < 2.2
            guard lastCursorMoveTime > 0 else {
                return CursorInputContext(
                    point: nil,
                    velocityPtPerSec: .zero,
                    recentlyMoved: false,
                    recentlyTyped: recentlyTyped
                )
            }
            let age = now - lastCursorMoveTime
            let local = GeometryUtils.globalToLocal(lastCursorGlobal, display: display)
            // Decay velocity smoothly to zero once cursor stops moving.
            let vel: CGPoint = age < 0.25 ? smoothedVelocityPtPerSec : .zero
            return CursorInputContext(
                point: local,
                velocityPtPerSec: vel,
                recentlyMoved: age < 1.2,
                recentlyTyped: recentlyTyped
            )
        }
    }

    /// Returns the live global Quartz cursor location (falling back to cached tap location or display center).
    public func currentCursorLocalPoint(display: DisplayMetrics) -> CGPoint {
        let liveGlobal = CGEvent(source: nil)?.location
        let cached: CGPoint? = lock.withLock {
            lastCursorMoveTime > 0 ? lastCursorGlobal : nil
        }
        let globalPt = liveGlobal ?? cached ?? CGPoint(
            x: display.frameTopLeft.midX,
            y: display.frameTopLeft.midY
        )
        return GeometryUtils.globalToLocal(globalPt, display: display)
    }

    /// Selects the cleanest, fixation-stable gaze observation from the pre-click window [-260ms, -80ms]
    /// using matched `systemUptime` clocks so event timestamps and camera frames never drift.
    public func lookupPreClickObservation(clickTimestamp: TimeInterval) -> GazeObservation? {
        lock.withLock {
            let winStart = clickTimestamp - 0.26
            let winEnd = clickTimestamp - 0.08
            let candidates = ringBuffer.filter { $0.hostTime >= winStart && $0.hostTime <= winEnd }
            guard !candidates.isEmpty else { return nil }

            // Reject pre-click windows where the eyes were mid-saccade (unstable pupil offsets).
            if candidates.count >= 2 {
                let xs = candidates.map {
                    0.5 * Double($0.observation.eyeFeatures.leftVisionPupilOffset.x + $0.observation.eyeFeatures.rightVisionPupilOffset.x)
                }
                let ys = candidates.map {
                    0.5 * Double($0.observation.eyeFeatures.leftVisionPupilOffset.y + $0.observation.eyeFeatures.rightVisionPupilOffset.y)
                }
                let spanX = (xs.max() ?? 0) - (xs.min() ?? 0)
                let spanY = (ys.max() ?? 0) - (ys.min() ?? 0)
                if hypot(spanX, spanY) > 0.14 {
                    return nil
                }
            }

            // Pick the highest-confidence clean frame inside the pre-click fixation window.
            return candidates.max(by: { $0.observation.eyeFeatures.irisConfidence < $1.observation.eyeFeatures.irisConfidence })?.observation
        }
    }

    public func start(
        onImplicitClick: @escaping ImplicitClickCallback,
        onWarpHotkey: @escaping HotkeyCallback,
        onPressHotkey: HotkeyCallback? = nil,
        onCycleCandidateHotkey: HotkeyCallback? = nil,
        onRecenterDriftHotkey: HotkeyCallback? = nil,
        onPinGazeHotkey: HotkeyCallback? = nil
    ) {
        lock.withLock {
            self.onImplicitClick = onImplicitClick
            self.onWarpHotkey = onWarpHotkey
            self.onPressHotkey = onPressHotkey
            self.onCycleCandidateHotkey = onCycleCandidateHotkey
            self.onRecenterDriftHotkey = onRecenterDriftHotkey
            self.onPinGazeHotkey = onPinGazeHotkey
        }

        let (hasTapOrStarting, existingFallback) = lock.withLock { (eventTap != nil || isStartingTap, globalMouseMonitor) }
        if hasTapOrStarting { return }

        if AccessibilityScanner.isTrusted(prompt: false) {
            // Start the Accessibility event tap asynchronously (zero MainActor blocking!).
            // If tap creation succeeds, it atomically retires any fallback mouse monitor;
            // if tap creation fails, it automatically falls back to AppKit's global mouse monitor.
            startAccessibilityDefaultTapAsync()
            return
        }

        // Automatic fallback: AppKit global mouse monitor works without Input Monitoring.
        if existingFallback == nil {
            startAppKitMouseMonitorFallback()
        }
    }

    private func startAccessibilityDefaultTapAsync() {
        let startGen: UInt64? = lock.withLock {
            guard eventTap == nil && !isStartingTap else { return nil }
            isStartingTap = true
            tapGeneration &+= 1
            return tapGeneration
        }
        guard let expectedGen = startGen else { return }

        let callbackBox = TapCallbackBox(self)
        lock.withLock { self.activeTapBox = callbackBox }

        let thread = Thread { [callbackBox] in
            let mask: CGEventMask =
                (1 << CGEventType.leftMouseDown.rawValue) |
                (1 << CGEventType.mouseMoved.rawValue) |
                (1 << CGEventType.leftMouseDragged.rawValue) |
                (1 << CGEventType.flagsChanged.rawValue) |
                (1 << CGEventType.keyDown.rawValue)

            // Pass a retained TapCallbackBox (NOT raw unretained self) so the C callback can never
            // hit a use-after-free during teardown and the runloop thread never creates a retain cycle.
            let userInfo = Unmanaged.passRetained(callbackBox).toOpaque()
            defer {
                Unmanaged<TapCallbackBox>.fromOpaque(userInfo).release()
            }

            // IMPORTANT: `.defaultTap` uses kTCCServiceAccessibility (already granted),
            // whereas `.listenOnly` is blocked by macOS kTCCServiceListenEvent (Input Monitoring).
            guard let tap = CGEvent.tapCreate(
                tap: .cgSessionEventTap,
                place: .headInsertEventTap,
                options: .defaultTap,
                eventsOfInterest: mask,
                callback: { _, type, event, refcon in
                    guard let refcon else { return Unmanaged.passUnretained(event) }
                    let box = Unmanaged<TapCallbackBox>.fromOpaque(refcon).takeUnretainedValue()
                    guard let monitor = box.monitor else { return Unmanaged.passUnretained(event) }
                    if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                        monitor.reEnableTapIfNeeded()
                        return Unmanaged.passUnretained(event)
                    }
                    let shouldSwallow = monitor.handleCGEvent(type: type, event: event)
                    return shouldSwallow ? nil : Unmanaged.passUnretained(event)
                },
                userInfo: userInfo
            ) else {
                if let mon = callbackBox.monitor {
                    let shouldFallback: Bool = mon.lock.withLock {
                        mon.isStartingTap = false
                        return mon.tapGeneration == expectedGen && mon.globalMouseMonitor == nil
                    }
                    if shouldFallback {
                        mon.startAppKitMouseMonitorFallback()
                    }
                }
                return
            }

            let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
            let rl = CFRunLoopGetCurrent()
            let (shouldProceed, fallbackToRetire): (Bool, SendableMonitorBox?) = {
                guard let mon = callbackBox.monitor else { return (false, nil) }
                return mon.lock.withLock {
                    guard mon.tapGeneration == expectedGen else {
                        mon.isStartingTap = false
                        return (false, nil)
                    }
                    mon.eventTap = tap
                    mon.runLoopSource = source
                    mon.tapRunLoop = rl
                    mon.isStartingTap = false
                    // Atomically retire any earlier fallback mouse monitor so events are NEVER double-handled.
                    let oldFallback = mon.globalMouseMonitor
                    mon.globalMouseMonitor = nil
                    return (true, oldFallback)
                }
            }()

            if let fallbackToRetire {
                DispatchQueue.main.async {
                    NSEvent.removeMonitor(fallbackToRetire.token)
                }
            }

            guard shouldProceed else {
                CGEvent.tapEnable(tap: tap, enable: false)
                CFMachPortInvalidate(tap)
                return
            }

            CFRunLoopAddSource(rl, source, .commonModes)
            CGEvent.tapEnable(tap: tap, enable: true)
            CFRunLoopRun()
            CFRunLoopRemoveSource(rl, source, .commonModes)
            CGEvent.tapEnable(tap: tap, enable: false)
            CFMachPortInvalidate(tap)
        }
        thread.name = "com.sightline.event-tap"
        lock.withLock {
            if self.tapGeneration == expectedGen {
                self.tapThread = thread
            }
        }
        thread.start()
    }

    private func startAppKitMouseMonitorFallback() {
        let expectedGen = lock.withLock { tapGeneration }
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            let stillValid = self.lock.withLock {
                self.tapGeneration == expectedGen && self.globalMouseMonitor == nil && self.eventTap == nil
            }
            guard stillValid else { return }

            let monitor = NSEvent.addGlobalMonitorForEvents(
                matching: [.leftMouseDown, .mouseMoved, .leftMouseDragged]
            ) { [weak self] event in
                guard let self else { return }
                if let cg = event.cgEvent, self.isExternalSyntheticEvent(cg) {
                    return
                }
                let primaryHeight = NSScreen.screens.first(where: { $0.frame.origin == .zero })?.frame.height
                    ?? NSScreen.main?.frame.height
                    ?? 1117.0
                let quartzLoc = GeometryUtils.appKitToQuartz(NSEvent.mouseLocation, primaryScreenHeight: primaryHeight)
                let now = ProcessInfo.processInfo.systemUptime
                switch event.type {
                case .mouseMoved, .leftMouseDragged:
                    self.recordCursorMotion(globalLoc: quartzLoc, now: now)
                case .leftMouseDown:
                    self.handleLeftMouseDown(globalLoc: quartzLoc, now: now)
                default:
                    break
                }
            }
            if let monitor {
                let stored: Bool = self.lock.withLock {
                    guard self.tapGeneration == expectedGen && self.globalMouseMonitor == nil && self.eventTap == nil else {
                        return false
                    }
                    self.globalMouseMonitor = SendableMonitorBox(token: monitor)
                    return true
                }
                if !stored {
                    NSEvent.removeMonitor(monitor)
                }
            }
        }
    }

    private func reEnableTapIfNeeded() {
        let tap = lock.withLock { eventTap }
        if let tap {
            CGEvent.tapEnable(tap: tap, enable: true)
        }
    }

    public func stop() {
        let (tap, rl, monitor, box) = lock.withLock { () -> (CFMachPort?, CFRunLoop?, SendableMonitorBox?, TapCallbackBox?) in
            tapGeneration &+= 1
            let t = eventTap
            let r = tapRunLoop
            let m = globalMouseMonitor
            let b = activeTapBox
            eventTap = nil
            runLoopSource = nil
            tapRunLoop = nil
            tapThread = nil
            activeTapBox = nil
            isStartingTap = false
            globalMouseMonitor = nil
            ringBuffer.removeAll()
            smoothedVelocityPtPerSec = .zero
            lastCursorMoveTime = 0
            lastKeyDownTime = 0
            lastOptionPressTime = 0
            optionWasDown = false
            return (t, r, m, b)
        }
        box?.detach()
        if let tap {
            CGEvent.tapEnable(tap: tap, enable: false)
            CFMachPortInvalidate(tap)
        }
        if let rl {
            CFRunLoopStop(rl)
        }
        if let monitor {
            DispatchQueue.main.async {
                NSEvent.removeMonitor(monitor.token)
            }
        }
    }

    /// Returns `true` ONLY when Sightline consumed one of its own enabled hotkeys.
    private func handleCGEvent(type: CGEventType, event: CGEvent) -> Bool {
        let now = ProcessInfo.processInfo.systemUptime
        switch type {
        case .mouseMoved, .leftMouseDragged:
            if isExternalSyntheticEvent(event) { return false }
            recordCursorMotion(globalLoc: event.location, now: now)
            return false

        case .leftMouseDown:
            if isExternalSyntheticEvent(event) { return false }
            lock.withLock { lastOptionPressTime = 0 }
            handleLeftMouseDown(globalLoc: event.location, now: now)
            return false

        case .flagsChanged:
            if isExternalSyntheticEvent(event) { return false }
            let optionDown = event.flags.contains(.maskAlternate)
            let otherMods = event.flags.intersection([.maskCommand, .maskControl, .maskShift])
            let warpToFire: HotkeyCallback? = lock.withLock {
                var fire: HotkeyCallback? = nil
                if _isDoubleOptionWarpEnabled && !_isPausedForCalibration && optionDown && !optionWasDown && otherMods.isEmpty {
                    let dt = now - lastOptionPressTime
                    if dt > 0.06 && dt < 0.36 {
                        lastOptionPressTime = 0
                        fire = onWarpHotkey
                    } else {
                        lastOptionPressTime = now
                    }
                }
                optionWasDown = optionDown
                return fire
            }
            if let warpToFire {
                callbackQueue.async { warpToFire() }
            }
            return false

        case .keyDown:
            if isExternalSyntheticEvent(event) { return false }
            let keyCode = event.getIntegerValueField(.keyboardEventKeycode)
            let isRepeat = event.getIntegerValueField(.keyboardEventAutorepeat) != 0
            let mods = event.flags.intersection([.maskAlternate, .maskCommand, .maskControl, .maskShift])

            let state = lock.withLock { () -> (
                paused: Bool,
                optSpace: Bool,
                optTab: Bool,
                optR: Bool,
                optG: Bool,
                pressCb: HotkeyCallback?,
                cycleCb: HotkeyCallback?,
                recenterCb: HotkeyCallback?,
                pinCb: HotkeyCallback?
            ) in
                // Any real key press cancels a pending solo Double-Option warp sequence
                // (so Option+Left word navigation or Option+Tab never falsely warps the cursor!).
                lastOptionPressTime = 0
                return (
                    paused: _isPausedForCalibration,
                    optSpace: _isOptionSpaceClickEnabled && _canPressTarget,
                    optTab: _isCandidateCycleEnabled && _canCycleCandidates,
                    optR: _isRecenterHotkeyEnabled && _canRecenterDrift,
                    optG: _isPinGazeHotkeyEnabled && _canPinGaze,
                    pressCb: onPressHotkey,
                    cycleCb: onCycleCandidateHotkey,
                    recenterCb: onRecenterDriftHotkey,
                    pinCb: onPinGazeHotkey
                )
            }

            // Pure Option + <key> Sightline shortcuts: swallow both initial and auto-repeat frames
            // so holding Option+R / Option+Space / Option+G never leaks stray characters (`®`, `©`),
            // while firing the callback only once on the initial press (`!isRepeat`).
            if !state.paused && mods == .maskAlternate {
                if keyCode == 49 && state.optSpace, let cb = state.pressCb { // Option + Space
                    if !isRepeat { callbackQueue.async { cb() } }
                    return true
                }
                if keyCode == 48 && state.optTab, let cb = state.cycleCb { // Option + Tab
                    if !isRepeat { callbackQueue.async { cb() } }
                    return true
                }
                if keyCode == 15 && state.optR, let cb = state.recenterCb { // Option + R
                    if !isRepeat { callbackQueue.async { cb() } }
                    return true
                }
                if keyCode == 5 && state.optG, let cb = state.pinCb { // Option + G (Pin gaze for Skydive)
                    if !isRepeat { callbackQueue.async { cb() } }
                    return true
                }
            }

            // Record normal typing activity so Bayesian fusion boosts the live typing caret.
            if mods.intersection([.maskCommand, .maskControl, .maskAlternate]).isEmpty {
                lock.withLock { lastKeyDownTime = now }
            }
            return false

        default:
            return false
        }
    }

    private func recordCursorMotion(globalLoc: CGPoint, now: TimeInterval) {
        lock.withLock {
            if now < syntheticIgnoreUntil {
                lastCursorGlobal = globalLoc
                return
            }
            let dt = now - lastCursorMoveTime
            if lastCursorMoveTime > 0 && dt > 0.002 && dt < 0.25 {
                let vx = (globalLoc.x - lastCursorGlobal.x) / dt
                let vy = (globalLoc.y - lastCursorGlobal.y) / dt
                let speed = hypot(vx, vy)
                if speed < 4500.0 {
                    let alpha: CGFloat = 0.38
                    smoothedVelocityPtPerSec = CGPoint(
                        x: alpha * vx + (1.0 - alpha) * smoothedVelocityPtPerSec.x,
                        y: alpha * vy + (1.0 - alpha) * smoothedVelocityPtPerSec.y
                    )
                }
            } else if dt >= 0.25 {
                smoothedVelocityPtPerSec = .zero
            }
            lastCursorGlobal = globalLoc
            lastCursorMoveTime = now
        }
    }

    private func handleLeftMouseDown(globalLoc: CGPoint, now: TimeInterval) {
        let (shouldHarvest, ignoreSynthetic, clickCb) = lock.withLock { () -> (Bool, Bool, ImplicitClickCallback?) in
            let ignore = now < syntheticIgnoreUntil
            lastCursorGlobal = globalLoc
            if !ignore {
                lastCursorMoveTime = now
            }
            return (_isImplicitCalibrationEnabled && !_isPausedForCalibration, ignore, onImplicitClick)
        }
        guard shouldHarvest && !ignoreSynthetic, let clickCb else { return }
        if let obs = lookupPreClickObservation(clickTimestamp: now) {
            callbackQueue.async {
                clickCb(obs, globalLoc)
            }
        }
    }
}
