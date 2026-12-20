import Foundation
import Combine
import CoreVideo
import CoreGraphics

private struct SendablePixelBuffer: @unchecked Sendable {
    let buffer: CVPixelBuffer
}

/// Thread-safe background pipeline state shared between @MainActor UI and high-priority video queue.
private final class PipelineSharedState: @unchecked Sendable {
    struct RuntimeFlags {
        var screenFusion: Bool = true
        var implicitCal: Bool = true
        var gazeScroll: Bool = false
        var wsEnabled: Bool = true
        var dwellClick: Bool = false
        var dwellClickSeconds: Double = 0.90
        var skydiveMode: Bool = false
    }

    let lock = NSLock()
    var activeDisplay = DisplayMetrics()
    var latestObservation: GazeObservation?
    var latestObservationHostTime: TimeInterval = 0
    var recentObservations: [(hostTime: TimeInterval, obs: GazeObservation)] = []
    var latestFused: FusedGazeState?
    var pendingExplicitSamples: [CalibrationSample] = []
    var lastCapturedSampleTimestamp: TimeInterval = -1
    var isPursuitCapturing: Bool = false
    var pursuitStartHostTime: TimeInterval = 0
    var lastPursuitFrameHostTime: TimeInterval = 0
    var pendingPursuitFrames: [RawPursuitFrame] = []
    var pendingVerificationErrors: [(deg: Double, cm: Double, pt: Double)] = []
    var lastVerificationSampleTimestamp: TimeInterval = -1
    var lastVerificationReport: VerificationReport?
    var frameTimestamps: [TimeInterval] = []
    var isProcessingFrame = false
    var isTrackingActive = false
    var trackingGeneration: UInt64 = 0
    var isCalibrationOverlayActive = false
    var candidateCycleOffset: Int = 0
    var dwellTargetID: String?
    var dwellStartTime: TimeInterval = 0
    var dwellLastTickTime: TimeInterval = 0
    var dwellBlinkStartTime: TimeInterval = 0
    var dwellCooldownUntil: TimeInterval = 0
    var lastDwellTriggeredTargetID: String?
    var steadyCaretStartTime: TimeInterval = 0
    var lastImplicitCaretTime: TimeInterval = 0
    var activeNeuralBackendName: String = "Geometric Mode"
    var runtimeFlags = RuntimeFlags()
    var visionPipeline: VisionPipeline?
}

/// Central real-time coordinator connecting:
/// Camera -> Vision + Timm-Barth + MPIIFaceGaze / EyeCNN CoreML -> Personal Calibrator ->
/// Saccade-Gated 1-Euro Filter -> Accessibility + ScreenCaptureKit -> Bayesian Fusion ->
/// HUD / Hands-Free Actions / MAGIC Pointing / Local WebSocket Stream.
@MainActor
public final class SightlineEngine: ObservableObject {
    @Published public private(set) var telemetry: TelemetrySnapshot = .idle
    @Published public private(set) var isTracking: Bool = false
    @Published public private(set) var isModelLoaded: Bool = false
    @Published public private(set) var lastError: String?
    @Published public private(set) var lastActionNotice: String?
    @Published public private(set) var lastPursuitCalibrationResult: SmoothPursuitBuildResult?

    // User-configurable feature toggles (persisted cleanly in UserDefaults; skipped during init)
    private let userDefaults: UserDefaults
    private var isInitializing: Bool = true
    private var actionNoticeTask: Task<Void, Never>?
    private var screenAnalyzerLifecycleTask: Task<Void, Never>?

    @Published public var isScreenFusionEnabled: Bool = true {
        didSet {
            guard !isInitializing else { return }
            saveBoolPref("screenFusion", isScreenFusionEnabled)
            if !isScreenFusionEnabled {
                shared.lock.withLock { shared.candidateCycleOffset = 0 }
            }
            syncFlags()
        }
    }
    @Published public var isImplicitCalibrationEnabled: Bool = true {
        didSet {
            guard !isInitializing else { return }
            saveBoolPref("implicitCal", isImplicitCalibrationEnabled)
            implicitMonitor.isImplicitCalibrationEnabled = isImplicitCalibrationEnabled
            syncFlags()
        }
    }
    @Published public var isOverlayVisible: Bool = true {
        didSet {
            guard !isInitializing else { return }
            saveBoolPref("overlayVisible", isOverlayVisible)
        }
    }
    @Published public var isGazeWarpEnabled: Bool = false {
        didSet {
            guard !isInitializing else { return }
            saveBoolPref("gazeWarp", isGazeWarpEnabled)
            implicitMonitor.isDoubleOptionWarpEnabled = isGazeWarpEnabled
        }
    }
    @Published public var isOptionSpaceClickEnabled: Bool = true {
        didSet {
            guard !isInitializing else { return }
            saveBoolPref("optionSpaceClick", isOptionSpaceClickEnabled)
            implicitMonitor.isOptionSpaceClickEnabled = isOptionSpaceClickEnabled
        }
    }
    @Published public var isCandidateCycleEnabled: Bool = true {
        didSet {
            guard !isInitializing else { return }
            saveBoolPref("candidateCycle", isCandidateCycleEnabled)
            implicitMonitor.isCandidateCycleEnabled = isCandidateCycleEnabled
            if !isCandidateCycleEnabled {
                shared.lock.withLock { shared.candidateCycleOffset = 0 }
            }
        }
    }
    @Published public var isDwellClickEnabled: Bool = false {
        didSet {
            guard !isInitializing else { return }
            saveBoolPref("dwellClick", isDwellClickEnabled)
            syncFlags()
        }
    }
    @Published public var dwellClickSeconds: Double = 0.90 {
        didSet {
            guard !isInitializing else { return }
            userDefaults.set(dwellClickSeconds, forKey: "sightline.pref.dwellClickSeconds")
            syncFlags()
        }
    }
    @Published public var isGazeScrollEnabled: Bool = false {
        didSet {
            guard !isInitializing else { return }
            saveBoolPref("gazeScroll", isGazeScrollEnabled)
            if !isGazeScrollEnabled {
                cursorController.resetScrollState()
            }
            syncFlags()
        }
    }
    @Published public var isWebSocketEnabled: Bool = true {
        didSet {
            guard !isInitializing else { return }
            saveBoolPref("webSocket", isWebSocketEnabled)
            syncFlags()
            if isWebSocketEnabled && isTracking {
                streamServer.start()
            } else {
                streamServer.stop()
            }
        }
    }
    @Published public var showUncertaintyEllipse: Bool = true {
        didSet {
            guard !isInitializing else { return }
            saveBoolPref("showUncertaintyEllipse", showUncertaintyEllipse)
        }
    }
    @Published public var showAccessibilityElementMap: Bool = false {
        didSet {
            guard !isInitializing else { return }
            saveBoolPref("showAccessibilityElementMap", showAccessibilityElementMap)
        }
    }
    /// OpenAI Skydive / AI Agent Context Mode: switches the floating overlay to capture-visible
    /// (`sharingType = .readOnly`) with unambiguous "USER EYES" visual targeting, recent-fixation
    /// ghost rings, and synthetic-click filtering so Skydive's live video stream sees your gaze.
    @Published public var isSkydiveModeEnabled: Bool = false {
        didSet {
            guard !isInitializing else { return }
            saveBoolPref("skydiveMode", isSkydiveModeEnabled)
            if isSkydiveModeEnabled && !isOverlayVisible {
                isOverlayVisible = true
            }
            if !isSkydiveModeEnabled {
                agentContextTracker.clearPin()
                refreshTelemetryAgentContext()
            }
            implicitMonitor.filterAllExternalSynthetic = isSkydiveModeEnabled
            implicitMonitor.isPinGazeHotkeyEnabled = isSkydiveModeEnabled && isPinGazeHotkeyEnabled
            syncFlags()
        }
    }
    @Published public var showAgentTelemetryStrip: Bool = false {
        didSet {
            guard !isInitializing else { return }
            saveBoolPref("showAgentTelemetryStrip", showAgentTelemetryStrip)
        }
    }
    @Published public var showRecentFixationGhost: Bool = false {
        didSet {
            guard !isInitializing else { return }
            saveBoolPref("showRecentFixationGhost", showRecentFixationGhost)
        }
    }
    @Published public var isPinGazeHotkeyEnabled: Bool = true {
        didSet {
            guard !isInitializing else { return }
            saveBoolPref("pinGazeHotkey", isPinGazeHotkeyEnabled)
            implicitMonitor.isPinGazeHotkeyEnabled = isSkydiveModeEnabled && isPinGazeHotkeyEnabled
        }
    }
    /// Preferred calibration density (true = 25-point 5x5 Precision + posture decoupling, false = Quick 13-point).
    @Published public var preferPrecisionCalibration: Bool = true {
        didSet {
            guard !isInitializing else { return }
            saveBoolPref("preferPrecisionCalibration", preferPrecisionCalibration)
        }
    }

    private func loadBoolPref(_ key: String, default defaultValue: Bool) -> Bool {
        let fullKey = "sightline.pref.\(key)"
        guard userDefaults.object(forKey: fullKey) != nil else { return defaultValue }
        return userDefaults.bool(forKey: fullKey)
    }

    private func saveBoolPref(_ key: String, _ value: Bool) {
        userDefaults.set(value, forKey: "sightline.pref.\(key)")
    }

    public let calibrator = PersonalCalibrator()
    public let streamServer = GazeStreamServer(port: 18421)

    private let camera = CameraCaptureService()
    private let accessibilityScanner = AccessibilityScanner()
    private let screenAnalyzer = ScreenSaliencyAnalyzer()
    private let temporalFilter = TemporalGazeFilter()
    private let bayesianFusion = BayesianGazeFusion()
    private let implicitMonitor = ImplicitCalibrationMonitor()
    private let cursorController = CursorWarpController()
    private let agentContextTracker = AgentGazeContextTracker()
    private let processQueue = DispatchQueue(label: "com.sightline.pipeline", qos: .userInteractive)
    private let shared = PipelineSharedState()

    public init(userDefaults: UserDefaults = .standard) {
        self.userDefaults = userDefaults
        // Restore persisted user preferences without triggering didSet side effects (safe first-launch defaults).
        self.isScreenFusionEnabled = loadBoolPref("screenFusion", default: true)
        self.isImplicitCalibrationEnabled = loadBoolPref("implicitCal", default: true)
        self.isOverlayVisible = loadBoolPref("overlayVisible", default: true)
        self.isGazeWarpEnabled = loadBoolPref("gazeWarp", default: false)
        self.isOptionSpaceClickEnabled = loadBoolPref("optionSpaceClick", default: true)
        self.isCandidateCycleEnabled = loadBoolPref("candidateCycle", default: true)
        self.isDwellClickEnabled = loadBoolPref("dwellClick", default: false)
        if userDefaults.object(forKey: "sightline.pref.dwellClickSeconds") != nil {
            let savedDwell = userDefaults.double(forKey: "sightline.pref.dwellClickSeconds")
            self.dwellClickSeconds = savedDwell.isFinite ? max(0.45, min(2.5, savedDwell)) : 0.90
        }
        self.isGazeScrollEnabled = loadBoolPref("gazeScroll", default: false)
        self.isWebSocketEnabled = loadBoolPref("webSocket", default: true)
        self.showUncertaintyEllipse = loadBoolPref("showUncertaintyEllipse", default: true)
        self.showAccessibilityElementMap = loadBoolPref("showAccessibilityElementMap", default: false)
        self.isSkydiveModeEnabled = loadBoolPref("skydiveMode", default: false)
        self.showAgentTelemetryStrip = loadBoolPref("showAgentTelemetryStrip", default: false)
        self.showRecentFixationGhost = loadBoolPref("showRecentFixationGhost", default: false)
        self.isPinGazeHotkeyEnabled = loadBoolPref("pinGazeHotkey", default: true)
        self.preferPrecisionCalibration = loadBoolPref("preferPrecisionCalibration", default: true)
        self.isInitializing = false

        _ = calibrator.loadProfileIfAvailable()
        shared.lock.withLock {
            shared.activeDisplay = GeometryUtils.activeDisplayMetrics()
        }

        do {
            let runner = try CoreMLGazeRunner()
            shared.lock.withLock {
                shared.visionPipeline = VisionPipeline(gazeRunner: runner)
                shared.activeNeuralBackendName = runner.activeBackendName
            }
            self.isModelLoaded = true
        } catch {
            // Still allow geometric Vision + Timm-Barth tracking if model file is missing,
            // while clearly surfacing the error.
            shared.lock.withLock {
                shared.visionPipeline = VisionPipeline(gazeRunner: nil)
                shared.activeNeuralBackendName = "Geometric Mode"
            }
            self.isModelLoaded = false
            self.lastError = error.localizedDescription
        }

        implicitMonitor.isImplicitCalibrationEnabled = isImplicitCalibrationEnabled
        implicitMonitor.isDoubleOptionWarpEnabled = isGazeWarpEnabled
        implicitMonitor.isOptionSpaceClickEnabled = isOptionSpaceClickEnabled
        implicitMonitor.isCandidateCycleEnabled = isCandidateCycleEnabled
        implicitMonitor.filterAllExternalSynthetic = isSkydiveModeEnabled
        implicitMonitor.isPinGazeHotkeyEnabled = isSkydiveModeEnabled && isPinGazeHotkeyEnabled
        syncFlags()
        refreshIdleTelemetry()
    }

    deinit {
        shared.lock.withLock {
            shared.isTrackingActive = false
            shared.trackingGeneration &+= 1
        }
        camera.stop()
        implicitMonitor.stop()
        streamServer.stop()
        let analyzer = self.screenAnalyzer
        Task {
            await analyzer.stop()
        }
    }

    public func refreshDisplayMetrics() {
        let metrics = GeometryUtils.activeDisplayMetrics()
        shared.lock.withLock { shared.activeDisplay = metrics }
        screenAnalyzer.updateDisplayMetrics(metrics)
        if !isTracking {
            refreshIdleTelemetry()
        }
    }

    /// Populates `telemetry` with honest persisted calibration status, neural backend name,
    /// and active display metrics whenever tracking is stopped (so the dashboard never shows stale zeros).
    public func refreshIdleTelemetry() {
        let (display, verReport, backendName) = shared.lock.withLock {
            (shared.activeDisplay, shared.lastVerificationReport, shared.activeNeuralBackendName)
        }
        let isCal = calibrator.isFitted
        let idleFused = FusedGazeState(
            timestamp: ProcessInfo.processInfo.systemUptime,
            filteredRawPoint: CGPoint(x: display.frameTopLeft.width * 0.5, y: display.frameTopLeft.height * 0.5),
            fusedPoint: CGPoint(x: display.frameTopLeft.width * 0.5, y: display.frameTopLeft.height * 0.5),
            sigmaX: isCal ? max(26.0, calibrator.looRMSEX * Double(display.frameTopLeft.width)) : 80.0,
            sigmaY: isCal ? max(30.0, calibrator.looRMSEY * Double(display.frameTopLeft.height)) : 80.0,
            motionState: .fixation,
            snappedTarget: nil,
            topCandidates: [],
            snapConfidence: 0,
            readingVerticalDriftPt: 0,
            isCalibrated: isCal
        )
        telemetry = TelemetrySnapshot(
            fps: 0,
            neuralMs: 0,
            neuralBackendName: backendName,
            totalPipelineMs: 0,
            viewingDistanceCM: 60,
            headPose: HeadPose(),
            eyeFeatures: EyePatchFeatures(),
            fused: idleFused,
            explicitCalibrationCount: calibrator.explicitCount,
            implicitCalibrationCount: calibrator.implicitCount,
            looErrorDegrees: calibrator.currentLOOErrorDegrees(display: display),
            lastVerification: verReport,
            candidateTargetCount: 0,
            visibleTargets: [],
            activeDisplay: display,
            isFaceDetected: false,
            statusMessage: isCal ? "Calibrated — ready to track" : "Idle"
        )
    }

    private func refreshTelemetryCalibrationMetadata() {
        guard isTracking else {
            refreshIdleTelemetry()
            return
        }
        let (display, verReport) = shared.lock.withLock {
            (shared.activeDisplay, shared.lastVerificationReport)
        }
        let prev = telemetry
        let isCal = calibrator.isFitted
        let updatedFused = FusedGazeState(
            timestamp: prev.fused.timestamp,
            filteredRawPoint: prev.fused.filteredRawPoint,
            fusedPoint: prev.fused.fusedPoint,
            sigmaX: prev.fused.sigmaX,
            sigmaY: prev.fused.sigmaY,
            motionState: prev.fused.motionState,
            snappedTarget: prev.fused.snappedTarget,
            topCandidates: prev.fused.topCandidates,
            snapConfidence: prev.fused.snapConfidence,
            dwellProgress: prev.fused.dwellProgress,
            readingVerticalDriftPt: prev.fused.readingVerticalDriftPt,
            isCalibrated: isCal
        )
        telemetry = TelemetrySnapshot(
            fps: prev.fps,
            neuralMs: prev.neuralMs,
            neuralBackendName: prev.neuralBackendName,
            totalPipelineMs: prev.totalPipelineMs,
            viewingDistanceCM: prev.viewingDistanceCM,
            headPose: prev.headPose,
            eyeFeatures: prev.eyeFeatures,
            fused: updatedFused,
            explicitCalibrationCount: calibrator.explicitCount,
            implicitCalibrationCount: calibrator.implicitCount,
            looErrorDegrees: calibrator.currentLOOErrorDegrees(display: display, viewingDistanceCM: prev.viewingDistanceCM),
            lastVerification: verReport,
            candidateTargetCount: prev.candidateTargetCount,
            visibleTargets: prev.visibleTargets,
            activeDisplay: display,
            isFaceDetected: prev.isFaceDetected,
            statusMessage: prev.statusMessage
        )
    }

    public func syncFlags() {
        let f = PipelineSharedState.RuntimeFlags(
            screenFusion: isScreenFusionEnabled,
            implicitCal: isImplicitCalibrationEnabled,
            gazeScroll: isGazeScrollEnabled,
            wsEnabled: isWebSocketEnabled,
            dwellClick: isDwellClickEnabled,
            dwellClickSeconds: max(0.45, min(2.5, dwellClickSeconds)),
            skydiveMode: isSkydiveModeEnabled
        )
        shared.lock.withLock { shared.runtimeFlags = f }
    }

    public func startTracking() {
        guard !isTracking else { return }
        lastError = nil
        refreshDisplayMetrics()
        syncFlags()
        temporalFilter.reset()
        bayesianFusion.reset()
        cursorController.resetScrollState()
        agentContextTracker.reset(clearPin: true)
        let sessionGen: UInt64 = shared.lock.withLock {
            shared.visionPipeline?.resetTemporalState()
            shared.isTrackingActive = true
            shared.trackingGeneration &+= 1
            return shared.trackingGeneration
        }

        let sharedRef = self.shared
        let calRef = self.calibrator
        let filterRef = self.temporalFilter
        let axRef = self.accessibilityScanner
        let sckRef = self.screenAnalyzer
        let fusionRef = self.bayesianFusion
        let monitorRef = self.implicitMonitor
        let cursorRef = self.cursorController
        let agentCtxRef = self.agentContextTracker
        let wsRef = self.streamServer
        let queueRef = self.processQueue

        let publishSnapshot: @Sendable (TelemetrySnapshot) -> Void = { [weak self] snapshot in
            Task { @MainActor [weak self] in
                guard let self, self.isTracking else { return }
                let stillActive = self.shared.lock.withLock {
                    self.shared.isTrackingActive && self.shared.trackingGeneration == sessionGen
                }
                guard stillActive else { return }
                self.telemetry = snapshot
            }
        }
        let notifyAction: @Sendable (String) -> Void = { [weak self] notice in
            Task { @MainActor [weak self] in
                self?.flashActionNotice(notice)
            }
        }

        do {
            try camera.start { pixelBuffer, timestamp in
                let frameArrivalHostTime = ProcessInfo.processInfo.systemUptime
                let shouldRun: Bool = sharedRef.lock.withLock {
                    if !sharedRef.isTrackingActive || sharedRef.trackingGeneration != sessionGen || sharedRef.isProcessingFrame {
                        return false
                    }
                    sharedRef.isProcessingFrame = true
                    return true
                }
                guard shouldRun else { return }

                let wrapped = SendablePixelBuffer(buffer: pixelBuffer)
                queueRef.async {
                    defer {
                        sharedRef.lock.withLock { sharedRef.isProcessingFrame = false }
                    }
                    Self.processFrameBackground(
                        pixelBuffer: wrapped.buffer,
                        timestamp: timestamp,
                        frameArrivalHostTime: frameArrivalHostTime,
                        expectedGeneration: sessionGen,
                        shared: sharedRef,
                        calibrator: calRef,
                        temporalFilter: filterRef,
                        accessibilityScanner: axRef,
                        screenAnalyzer: sckRef,
                        bayesianFusion: fusionRef,
                        implicitMonitor: monitorRef,
                        cursorController: cursorRef,
                        agentContextTracker: agentCtxRef,
                        streamServer: wsRef,
                        publish: publishSnapshot,
                        notifyAction: notifyAction
                    )
                }
            }
            sharedRef.lock.withLock {
                sharedRef.visionPipeline?.horizontalFOVDegrees = camera.activeFOVDegrees
            }
        } catch {
            shared.lock.withLock {
                shared.isTrackingActive = false
                shared.trackingGeneration &+= 1
            }
            lastError = error.localizedDescription
            return
        }

        let display = shared.lock.withLock { shared.activeDisplay }
        startOptionalPermissionServices(display: display)

        if isWebSocketEnabled {
            streamServer.start()
        }

        isTracking = true
    }

    /// Lazily activates ScreenCaptureKit saliency and global Accessibility click/hotkey monitoring
    /// whenever macOS permissions are granted while tracking is already active.
    public func syncPermissionsAndOptionalServices() {
        guard isTracking else { return }
        let display = shared.lock.withLock { shared.activeDisplay }
        startOptionalPermissionServices(display: display)
    }

    private func startOptionalPermissionServices(display: DisplayMetrics) {
        let sharedRef = self.shared
        let calRef = self.calibrator

        if ScreenSaliencyAnalyzer.hasPermission() {
            let prevTask = screenAnalyzerLifecycleTask
            let analyzer = self.screenAnalyzer
            screenAnalyzerLifecycleTask = Task { @MainActor [weak self] in
                await prevTask?.value
                guard let self, self.isTracking else { return }
                if !analyzer.isRunning {
                    await analyzer.start(display: display)
                }
            }
        }

        implicitMonitor.isImplicitCalibrationEnabled = isImplicitCalibrationEnabled
        implicitMonitor.isDoubleOptionWarpEnabled = isGazeWarpEnabled
        implicitMonitor.isOptionSpaceClickEnabled = isOptionSpaceClickEnabled
        implicitMonitor.isCandidateCycleEnabled = isCandidateCycleEnabled
        implicitMonitor.isRecenterHotkeyEnabled = true
        implicitMonitor.filterAllExternalSynthetic = isSkydiveModeEnabled
        implicitMonitor.isPinGazeHotkeyEnabled = isSkydiveModeEnabled && isPinGazeHotkeyEnabled
        implicitMonitor.start(
            onImplicitClick: { obs, globalClickPt in
                let disp = sharedRef.lock.withLock { sharedRef.activeDisplay }
                let localPt = GeometryUtils.globalToLocal(globalClickPt, display: disp)
                calRef.addImplicitSample(
                    observation: obs,
                    targetLocalPoint: localPt,
                    display: disp,
                    source: .implicitClick
                )
            },
            onWarpHotkey: { [weak self] in
                Task { @MainActor in
                    self?.warpCursorToCurrentGaze()
                }
            },
            onPressHotkey: { [weak self] in
                Task { @MainActor in
                    _ = self?.pressHighlightedTarget()
                }
            },
            onCycleCandidateHotkey: { [weak self] in
                Task { @MainActor in
                    self?.cycleHighlightedCandidate()
                }
            },
            onRecenterDriftHotkey: { [weak self] in
                Task { @MainActor in
                    _ = self?.recenterDriftAtCurrentCursor()
                }
            },
            onPinGazeHotkey: { [weak self] in
                Task { @MainActor in
                    _ = self?.togglePinnedGaze()
                }
            }
        )
    }

    public func stopTracking() {
        guard isTracking else { return }
        shared.lock.withLock {
            shared.isTrackingActive = false
            shared.trackingGeneration &+= 1
            shared.latestObservation = nil
            shared.latestObservationHostTime = 0
            shared.recentObservations.removeAll()
            shared.latestFused = nil
            shared.frameTimestamps.removeAll()
            shared.candidateCycleOffset = 0
            shared.dwellTargetID = nil
            shared.dwellLastTickTime = 0
            shared.dwellBlinkStartTime = 0
            shared.lastDwellTriggeredTargetID = nil
            shared.steadyCaretStartTime = 0
            shared.isPursuitCapturing = false
            shared.pendingPursuitFrames.removeAll()
        }
        camera.stop()
        streamServer.stop()
        cursorController.resetScrollState()
        temporalFilter.reset()
        bayesianFusion.reset()
        agentContextTracker.reset(clearPin: true)
        implicitMonitor.setHotkeyEligibility(canPress: false, canCycle: false, canRecenter: false, canPinGaze: false)
        implicitMonitor.stop()
        let prevTask = screenAnalyzerLifecycleTask
        let analyzer = self.screenAnalyzer
        screenAnalyzerLifecycleTask = Task {
            await prevTask?.value
            await analyzer.stop()
        }
        isTracking = false
        refreshIdleTelemetry()
    }

    public func warpCursorToCurrentGaze() {
        let (fused, disp) = shared.lock.withLock { (shared.latestFused, shared.activeDisplay) }
        guard let fused else { return }
        implicitMonitor.notifySyntheticPointerEvent(durationSeconds: 0.30)
        cursorController.warpCursor(to: fused.fusedPoint, display: disp)
    }

    /// Triggers macOS native Accessibility `AXPress` on the currently highlighted UI element
    /// off the MainActor (avoiding UI stalls if an external app is slow), falling back seamlessly
    /// to a synthetic click at the element's center for custom web/Electron widgets.
    @discardableResult
    public func pressHighlightedTarget() -> Bool {
        let (fused, obs, disp) = shared.lock.withLock { () -> (FusedGazeState?, GazeObservation?, DisplayMetrics) in
            shared.candidateCycleOffset = 0
            return (shared.latestFused, shared.latestObservation, shared.activeDisplay)
        }
        guard let fused, let target = fused.snappedTarget else { return false }
        let label = target.title.isEmpty ? target.role : target.title
        let ax = self.accessibilityScanner
        let cursor = self.cursorController
        let monitor = self.implicitMonitor
        let cal = self.calibrator
        let implicitEnabled = self.isImplicitCalibrationEnabled

        DispatchQueue.global(qos: .userInteractive).async { [weak self] in
            var didPress = ax.performPress(targetID: target.id)
            if !didPress {
                monitor.notifySyntheticPointerEvent(durationSeconds: 0.35)
                didPress = cursor.clickPoint(target.center, display: disp)
            }
            if didPress {
                Task { @MainActor [weak self] in
                    self?.flashActionNotice("Clicked: \(label)")
                }
                if implicitEnabled && fused.isCalibrated, let obs, !obs.eyeFeatures.isBlinking {
                    cal.addImplicitSample(
                        observation: obs,
                        targetLocalPoint: target.center,
                        display: disp,
                        source: .implicitClick,
                        baseWeight: 0.35,
                        maxMahalanobis: 2.2
                    )
                }
            }
        }
        return true
    }

    /// Cycles through the top-3 Bayesian candidates inside the uncertainty cone (Option+Tab).
    public func cycleHighlightedCandidate() {
        let (idx, count): (Int, Int) = shared.lock.withLock {
            guard let fused = shared.latestFused,
                  fused.snappedTarget != nil,
                  fused.topCandidates.count > 1 else {
                shared.candidateCycleOffset = 0
                return (0, 0)
            }
            let n = fused.topCandidates.count
            shared.candidateCycleOffset = (shared.candidateCycleOffset + 1) % n
            return (shared.candidateCycleOffset, n)
        }
        if count > 1 {
            flashActionNotice("Cycled candidate (\(idx + 1)/\(count))")
        }
    }

    /// Instant 1-point drift recenter (Option+R while looking directly at your mouse cursor):
    /// cancels posture/chair drift without re-running the 15-second calibration.
    @discardableResult
    public func recenterDriftAtCurrentCursor() -> Bool {
        let now = ProcessInfo.processInfo.systemUptime
        let (obs, obsTime, disp) = shared.lock.withLock {
            (shared.latestObservation, shared.latestObservationHostTime, shared.activeDisplay)
        }
        guard let obs, (now - obsTime) < 1.0 else {
            flashActionNotice("No live face detected — look at cursor & press ⌥R")
            return false
        }
        let anchor = implicitMonitor.currentCursorLocalPoint(display: disp)
        let dispBounds = CGRect(origin: .zero, size: disp.frameTopLeft.size)
        guard dispBounds.contains(anchor) else {
            flashActionNotice("Move cursor onto this display & press ⌥R")
            return false
        }
        let ok = calibrator.applyDriftRecenter(observation: obs, knownLocalPoint: anchor, display: disp)
        if ok {
            shared.lock.withLock { shared.candidateCycleOffset = 0 }
            temporalFilter.reset()
            bayesianFusion.reset()
            flashActionNotice("Drift recentered at cursor")
        } else {
            flashActionNotice("Look directly at cursor & press ⌥R to recenter")
        }
        return ok
    }

    /// Returns true once the camera + Vision + CoreML pipeline is actively delivering
    /// fresh non-blinking face observations (used to prevent cold-start camera warmup
    /// from silently skipping the first calibration dot).
    public func hasFreshFaceObservation(maxAgeSeconds: TimeInterval = 0.35) -> Bool {
        let now = ProcessInfo.processInfo.systemUptime
        return shared.lock.withLock {
            guard let obs = shared.latestObservation,
                  (now - shared.latestObservationHostTime) < maxAgeSeconds,
                  !obs.eyeFeatures.isBlinking else {
                return false
            }
            return true
        }
    }

    /// Returns the freshest non-blinking 6DoF head pose directly from the pipeline lock
    /// (used by pose-novelty sampling during calibration head-turn & posture-shift stages).
    public func latestLiveHeadPose(maxAgeSeconds: TimeInterval = 0.35) -> HeadPose? {
        let now = ProcessInfo.processInfo.systemUptime
        return shared.lock.withLock {
            guard let obs = shared.latestObservation,
                  (now - shared.latestObservationHostTime) < maxAgeSeconds,
                  !obs.eyeFeatures.isBlinking else {
                return nil
            }
            return obs.headPose
        }
    }

    /// Returns true when the last 3 non-blinking camera frames show steady binocular pupil fixation
    /// (used by fixation-gated calibration dots so we never capture mid-saccade frames).
    public func isCurrentlyFixating() -> Bool {
        let now = ProcessInfo.processInfo.systemUptime
        return shared.lock.withLock {
            let fresh = shared.recentObservations.filter { (now - $0.hostTime) < 0.45 && !$0.obs.eyeFeatures.isBlinking }
            guard fresh.count >= 3 else { return false }
            let tail = fresh.suffix(3)
            let xs = tail.map {
                0.5 * Double($0.obs.eyeFeatures.leftVisionPupilOffset.x + $0.obs.eyeFeatures.rightVisionPupilOffset.x)
            }
            let ys = tail.map {
                0.5 * Double($0.obs.eyeFeatures.leftVisionPupilOffset.y + $0.obs.eyeFeatures.rightVisionPupilOffset.y)
            }
            let spanX = (xs.max() ?? 0) - (xs.min() ?? 0)
            let spanY = (ys.max() ?? 0) - (ys.min() ?? 0)
            return hypot(spanX, spanY) < 0.024
        }
    }

    /// Pins or unpins the current gaze target for OpenAI Skydive (`Option + G`),
    /// allowing you to lock a specific element or chart point while looking elsewhere or speaking.
    @discardableResult
    public func togglePinnedGaze() -> Bool {
        let now = ProcessInfo.processInfo.systemUptime
        let hadPin = agentContextTracker.latestSnapshot(now: now).pinnedFixation != nil
        let pinned = agentContextTracker.togglePin(now: now)
        refreshTelemetryAgentContext()
        if let pinned {
            flashActionNotice("Pinned eye target for Skydive: \(pinned.compactLabel)")
            return true
        }
        if hadPin {
            flashActionNotice("Unpinned Skydive eye target")
            return true
        }
        flashActionNotice("No live gaze fixation to pin yet")
        return false
    }

    public func clearPinnedGaze() {
        agentContextTracker.clearPin()
        refreshTelemetryAgentContext()
        flashActionNotice("Unpinned Skydive eye target")
    }

    /// Surfaces a short transient status banner in the dashboard (e.g. clipboard confirmation).
    public func notifyUser(_ message: String) {
        flashActionNotice(message)
    }

    private func refreshTelemetryAgentContext() {
        let prev = telemetry
        let updatedCtx = agentContextTracker.latestSnapshot(now: ProcessInfo.processInfo.systemUptime)
        telemetry = TelemetrySnapshot(
            fps: prev.fps,
            neuralMs: prev.neuralMs,
            neuralBackendName: prev.neuralBackendName,
            totalPipelineMs: prev.totalPipelineMs,
            viewingDistanceCM: prev.viewingDistanceCM,
            headPose: prev.headPose,
            eyeFeatures: prev.eyeFeatures,
            fused: prev.fused,
            explicitCalibrationCount: prev.explicitCalibrationCount,
            implicitCalibrationCount: prev.implicitCalibrationCount,
            looErrorDegrees: prev.looErrorDegrees,
            lastVerification: prev.lastVerification,
            candidateTargetCount: prev.candidateTargetCount,
            visibleTargets: prev.visibleTargets,
            activeDisplay: prev.activeDisplay,
            isFaceDetected: prev.isFaceDetected,
            statusMessage: prev.statusMessage,
            agentContext: updatedCtx
        )
    }

    private func flashActionNotice(_ message: String) {
        actionNoticeTask?.cancel()
        lastActionNotice = message
        actionNoticeTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 2_200_000_000)
            guard !Task.isCancelled else { return }
            if self?.lastActionNotice == message {
                self?.lastActionNotice = nil
            }
        }
    }

    public func resetCalibration() {
        calibrator.clearAll()
        temporalFilter.reset()
        bayesianFusion.reset()
        agentContextTracker.reset(clearPin: true)
        implicitMonitor.setHotkeyEligibility(canPress: false, canCycle: false, canRecenter: false, canPinGaze: false)
        shared.lock.withLock {
            shared.lastVerificationReport = nil
            shared.candidateCycleOffset = 0
            shared.dwellTargetID = nil
            shared.dwellLastTickTime = 0
            shared.dwellBlinkStartTime = 0
            shared.lastDwellTriggeredTargetID = nil
            shared.steadyCaretStartTime = 0
            shared.isPursuitCapturing = false
            shared.pendingPursuitFrames.removeAll()
        }
        refreshTelemetryCalibrationMetadata()
    }

    // MARK: - Explicit Calibration & Held-Out Accuracy Verification

    public func beginExplicitCalibration() {
        implicitMonitor.isPausedForCalibration = true
        implicitMonitor.setHotkeyEligibility(canPress: false, canCycle: false, canRecenter: false, canPinGaze: false)
        cursorController.resetScrollState()
        shared.lock.withLock {
            shared.isCalibrationOverlayActive = true
            shared.candidateCycleOffset = 0
            shared.pendingExplicitSamples.removeAll()
            shared.lastCapturedSampleTimestamp = -1
            shared.isPursuitCapturing = false
            shared.pursuitStartHostTime = 0
            shared.lastPursuitFrameHostTime = 0
            shared.pendingPursuitFrames.removeAll()
        }
        lastPursuitCalibrationResult = nil
    }

    public func cancelCalibrationOrVerification() {
        implicitMonitor.isPausedForCalibration = false
        shared.lock.withLock {
            shared.isCalibrationOverlayActive = false
            shared.isPursuitCapturing = false
            shared.pendingExplicitSamples.removeAll()
            shared.pendingPursuitFrames.removeAll()
            shared.pendingVerificationErrors.removeAll()
            shared.lastCapturedSampleTimestamp = -1
            shared.lastVerificationSampleTimestamp = -1
        }
    }

    /// Starts lockstep native-framerate camera observation capture synchronized to `startHostTime`
    /// (`ProcessInfo.processInfo.systemUptime`) for smooth-pursuit calibration.
    public func startSmoothPursuitCapture(startHostTime: TimeInterval) {
        shared.lock.withLock {
            shared.pendingPursuitFrames.removeAll()
            shared.pursuitStartHostTime = startHostTime
            shared.lastPursuitFrameHostTime = 0
            shared.isPursuitCapturing = true
        }
    }

    /// Stops lockstep smooth-pursuit frame capture and returns how many raw frames were recorded.
    @discardableResult
    public func stopSmoothPursuitCapture() -> Int {
        shared.lock.withLock {
            shared.isPursuitCapturing = false
            return shared.pendingPursuitFrames.count
        }
    }

    /// Solves exact camera+pipeline+human pursuit lag `Δt*`, trims catch-up saccade outliers,
    /// balances 5x5 spatial bin weights alongside the 9 stationary anchors and head-pose decoupling
    /// frames, and fits `PersonalCalibrator`.
    @discardableResult
    public func finishSmoothPursuitCalibration(
        trajectory: SmoothPursuitTrajectory = SmoothPursuitTrajectory(),
        keepImplicit: Bool = false
    ) -> SmoothPursuitBuildResult {
        implicitMonitor.isPausedForCalibration = false
        let (pursuitFrames, extraPoseSamples): ([RawPursuitFrame], [CalibrationSample]) = shared.lock.withLock {
            shared.isCalibrationOverlayActive = false
            shared.isPursuitCapturing = false
            let pf = shared.pendingPursuitFrames
            let ex = shared.pendingExplicitSamples
            shared.pendingPursuitFrames.removeAll()
            shared.pendingExplicitSamples.removeAll()
            shared.lastCapturedSampleTimestamp = -1
            return (pf, ex)
        }

        let built = SmoothPursuitCalibration.buildCalibratedSamples(frames: pursuitFrames, trajectory: trajectory)
        let validPose = extraPoseSamples.filter {
            $0.targetNorm.x.isFinite && $0.targetNorm.y.isFinite &&
            $0.targetNorm.x >= -0.25 && $0.targetNorm.x <= 1.25 &&
            $0.targetNorm.y >= -0.25 && $0.targetNorm.y <= 1.25
        }
        let combined = built.samples + validPose
        let distinctTargets = Set(combined.map {
            "\(Int(round(Double($0.targetNorm.x) * 10.0)))_\(Int(round(Double($0.targetNorm.y) * 10.0)))"
        })
        guard combined.count >= 12 && distinctTargets.count >= 4 else {
            lastPursuitCalibrationResult = nil
            refreshTelemetryCalibrationMetadata()
            return SmoothPursuitBuildResult(
                samples: [],
                estimatedLagMs: built.estimatedLagMs,
                anchorSampleCount: built.anchorSampleCount,
                pursuitSampleCount: built.pursuitSampleCount,
                rejectedOutlierCount: built.rejectedOutlierCount,
                occupiedSpatialBins: built.occupiedSpatialBins
            )
        }

        calibrator.replaceExplicitSamples(combined, keepImplicit: keepImplicit)
        shared.lock.withLock {
            shared.lastVerificationReport = nil
            shared.lastDwellTriggeredTargetID = nil
            shared.candidateCycleOffset = 0
        }
        temporalFilter.reset()
        bayesianFusion.reset()
        let finalResult = SmoothPursuitBuildResult(
            samples: combined,
            estimatedLagMs: built.estimatedLagMs,
            anchorSampleCount: built.anchorSampleCount,
            pursuitSampleCount: built.pursuitSampleCount,
            rejectedOutlierCount: built.rejectedOutlierCount,
            occupiedSpatialBins: built.occupiedSpatialBins
        )
        lastPursuitCalibrationResult = finalResult
        refreshTelemetryCalibrationMetadata()
        return finalResult
    }

    /// Captures the latest clean, fresh, unique observation paired with a known screen target (normalized [0, 1] x [0, 1]).
    @discardableResult
    public func captureCalibrationSample(
        targetNorm: CGPoint,
        source: CalibrationSampleSource = .explicitDot,
        weight: Double = 1.0,
        groupID: String? = nil
    ) -> Bool {
        guard targetNorm.x.isFinite && targetNorm.y.isFinite &&
              targetNorm.x >= -0.25 && targetNorm.x <= 1.25 &&
              targetNorm.y >= -0.25 && targetNorm.y <= 1.25 &&
              weight.isFinite && weight > 0 && weight <= 1000.0 else {
            return false
        }
        let now = ProcessInfo.processInfo.systemUptime
        return shared.lock.withLock {
            guard let obs = shared.latestObservation,
                  (now - shared.latestObservationHostTime) < 0.35,
                  !obs.eyeFeatures.isBlinking else { return false }
            // Avoid double-capturing the exact same camera frame if capture loop polls faster than camera fps.
            guard obs.timestamp != shared.lastCapturedSampleTimestamp else { return false }
            shared.lastCapturedSampleTimestamp = obs.timestamp
            let sample = CalibrationSample(
                timestamp: obs.timestamp,
                features: obs.buildFeatureVector(),
                poseVector: obs.poseVector,
                targetNorm: targetNorm,
                weight: weight,
                source: source,
                groupID: groupID
            )
            shared.pendingExplicitSamples.append(sample)
            return true
        }
    }

    public func finishExplicitCalibration(keepImplicit: Bool = false) -> Int {
        implicitMonitor.isPausedForCalibration = false
        let samples = shared.lock.withLock { () -> [CalibrationSample] in
            shared.isCalibrationOverlayActive = false
            let s = shared.pendingExplicitSamples
            shared.pendingExplicitSamples.removeAll()
            shared.lastCapturedSampleTimestamp = -1
            return s
        }
        // Require at least 4 spatially distinct target locations & 12 samples before replacing
        // the user's saved calibration so a partial/blocked run never overwrites a working profile.
        let validSamples = samples.filter {
            $0.targetNorm.x.isFinite && $0.targetNorm.y.isFinite &&
            $0.targetNorm.x >= -0.25 && $0.targetNorm.x <= 1.25 &&
            $0.targetNorm.y >= -0.25 && $0.targetNorm.y <= 1.25
        }
        let distinctTargets = Set(validSamples.map {
            "\(Int(round(Double($0.targetNorm.x) * 10.0)))_\(Int(round(Double($0.targetNorm.y) * 10.0)))"
        })
        guard validSamples.count >= 12 && distinctTargets.count >= 4 else {
            refreshTelemetryCalibrationMetadata()
            return 0
        }
        calibrator.replaceExplicitSamples(validSamples, keepImplicit: keepImplicit)
        shared.lock.withLock {
            shared.lastVerificationReport = nil
            shared.lastDwellTriggeredTargetID = nil
            shared.candidateCycleOffset = 0
        }
        temporalFilter.reset()
        bayesianFusion.reset()
        refreshTelemetryCalibrationMetadata()
        return validSamples.count
    }

    public func beginVerification() {
        implicitMonitor.isPausedForCalibration = true
        implicitMonitor.setHotkeyEligibility(canPress: false, canCycle: false, canRecenter: false, canPinGaze: false)
        cursorController.resetScrollState()
        shared.lock.withLock {
            shared.isCalibrationOverlayActive = true
            shared.candidateCycleOffset = 0
            shared.pendingVerificationErrors.removeAll()
            shared.lastVerificationSampleTimestamp = -1
        }
    }

    /// Records true out-of-sample error against a held-out validation dot (raw calibrated webcam gaze,
    /// NOT snapped — so the reported number is completely honest!).
    public func recordVerificationSample(targetNorm: CGPoint) {
        guard targetNorm.x.isFinite && targetNorm.y.isFinite &&
              targetNorm.x >= -0.25 && targetNorm.x <= 1.25 &&
              targetNorm.y >= -0.25 && targetNorm.y <= 1.25 else {
            return
        }
        let now = ProcessInfo.processInfo.systemUptime
        shared.lock.withLock {
            guard let obs = shared.latestObservation,
                  (now - shared.latestObservationHostTime) < 0.35,
                  !obs.eyeFeatures.isBlinking else { return }
            guard obs.timestamp != shared.lastVerificationSampleTimestamp else { return }
            shared.lastVerificationSampleTimestamp = obs.timestamp
            let disp = shared.activeDisplay
            let pred = calibrator.predict(observation: obs, display: disp)
            let targetPt = CGPoint(
                x: targetNorm.x * disp.frameTopLeft.width,
                y: targetNorm.y * disp.frameTopLeft.height
            )
            let delta = CGPoint(x: pred.rawPoint.x - targetPt.x, y: pred.rawPoint.y - targetPt.y)
            let errPt = hypot(Double(delta.x), Double(delta.y))
            let errCM = disp.pointsToCM(delta)
            let errDeg = disp.cmToDegrees(errCM, viewingDistanceCM: obs.headPose.estimatedDistanceCM)
            guard errPt.isFinite && errCM.isFinite && errDeg.isFinite else { return }
            shared.pendingVerificationErrors.append((errDeg, errCM, errPt))
        }
    }

    public func finishVerification() -> VerificationReport? {
        implicitMonitor.isPausedForCalibration = false
        let report: VerificationReport? = shared.lock.withLock {
            shared.isCalibrationOverlayActive = false
            let errs = shared.pendingVerificationErrors
            shared.pendingVerificationErrors.removeAll()
            shared.lastVerificationSampleTimestamp = -1
            guard !errs.isEmpty else { return nil }
            let n = Double(errs.count)
            let meanDeg = errs.map(\.deg).reduce(0, +) / n
            let meanCM = errs.map(\.cm).reduce(0, +) / n
            let meanPt = errs.map(\.pt).reduce(0, +) / n
            let varDeg = errs.map { ($0.deg - meanDeg) * ($0.deg - meanDeg) }.reduce(0, +) / n
            let rep = VerificationReport(
                timestamp: Date().timeIntervalSince1970,
                meanErrorDegrees: meanDeg,
                meanErrorCM: meanCM,
                meanErrorPoints: meanPt,
                precisionSDDegrees: sqrt(varDeg),
                sampleCount: errs.count
            )
            shared.lastVerificationReport = rep
            return rep
        }
        refreshTelemetryCalibrationMetadata()
        return report
    }

    // MARK: - Background Frame Processor

    private nonisolated static func processFrameBackground(
        pixelBuffer: CVPixelBuffer,
        timestamp: TimeInterval,
        frameArrivalHostTime: TimeInterval,
        expectedGeneration: UInt64,
        shared: PipelineSharedState,
        calibrator: PersonalCalibrator,
        temporalFilter: TemporalGazeFilter,
        accessibilityScanner: AccessibilityScanner,
        screenAnalyzer: ScreenSaliencyAnalyzer,
        bayesianFusion: BayesianGazeFusion,
        implicitMonitor: ImplicitCalibrationMonitor,
        cursorController: CursorWarpController,
        agentContextTracker: AgentGazeContextTracker,
        streamServer: GazeStreamServer,
        publish: @escaping @Sendable (TelemetrySnapshot) -> Void,
        notifyAction: @escaping @Sendable (String) -> Void
    ) {
        let (isActive, display, flags, verReport, vp, calActive, backendFallback) = shared.lock.withLock {
            (
                shared.isTrackingActive && shared.trackingGeneration == expectedGeneration,
                shared.activeDisplay,
                shared.runtimeFlags,
                shared.lastVerificationReport,
                shared.visionPipeline,
                shared.isCalibrationOverlayActive,
                shared.activeNeuralBackendName
            )
        }
        guard isActive else { return }
        let brightnessCentroid = screenAnalyzer.latestBrightnessCentroid()

        guard let obs = vp?.process(
            pixelBuffer: pixelBuffer,
            timestamp: timestamp,
            screenBrightnessCentroid: brightnessCentroid
        ) else {
            let stillActive = shared.lock.withLock {
                shared.isTrackingActive && shared.trackingGeneration == expectedGeneration
            }
            guard stillActive else { return }
            temporalFilter.reset()
            bayesianFusion.reset()
            cursorController.resetScrollState()
            agentContextTracker.reset(clearPin: false)
            let noFaceAgentCtx = agentContextTracker.latestSnapshot(now: ProcessInfo.processInfo.systemUptime)
            implicitMonitor.setHotkeyEligibility(
                canPress: false,
                canCycle: false,
                canRecenter: false,
                canPinGaze: !calActive && flags.skydiveMode && noFaceAgentCtx.pinnedFixation != nil
            )
            let fallbackFused = shared.lock.withLock { () -> FusedGazeState in
                shared.latestObservation = nil
                shared.latestObservationHostTime = 0
                shared.recentObservations.removeAll()
                shared.latestFused = nil
                shared.candidateCycleOffset = 0
                shared.dwellTargetID = nil
                shared.dwellLastTickTime = 0
                shared.dwellBlinkStartTime = 0
                shared.lastDwellTriggeredTargetID = nil
                shared.steadyCaretStartTime = 0
                shared.frameTimestamps.removeAll()
                return FusedGazeState(
                    timestamp: timestamp,
                    filteredRawPoint: CGPoint(x: display.frameTopLeft.width * 0.5, y: display.frameTopLeft.height * 0.5),
                    fusedPoint: CGPoint(x: display.frameTopLeft.width * 0.5, y: display.frameTopLeft.height * 0.5),
                    sigmaX: 80,
                    sigmaY: 80,
                    motionState: .fixation,
                    snappedTarget: nil,
                    topCandidates: [],
                    snapConfidence: 0,
                    readingVerticalDriftPt: 0,
                    isCalibrated: calibrator.isFitted
                )
            }
            let snap = TelemetrySnapshot(
                fps: 0,
                neuralMs: 0,
                neuralBackendName: backendFallback,
                totalPipelineMs: 0,
                viewingDistanceCM: 60,
                headPose: HeadPose(),
                eyeFeatures: EyePatchFeatures(),
                fused: fallbackFused,
                explicitCalibrationCount: calibrator.explicitCount,
                implicitCalibrationCount: calibrator.implicitCount,
                looErrorDegrees: calibrator.currentLOOErrorDegrees(display: display),
                lastVerification: verReport,
                candidateTargetCount: 0,
                activeDisplay: display,
                isFaceDetected: false,
                statusMessage: "No face detected — face the laptop camera in even lighting",
                agentContext: noFaceAgentCtx
            )
            if flags.wsEnabled {
                streamServer.broadcast(snapshot: snap, skydiveModeEnabled: flags.skydiveMode)
            }
            publish(snap)
            return
        }

        // Re-check session generation after Vision/CoreML so a stopped session NEVER runs post-stop side effects!
        let stillActiveAfterVision = shared.lock.withLock {
            shared.isTrackingActive && shared.trackingGeneration == expectedGeneration
        }
        guard stillActiveAfterVision else { return }

        // Lockstep native-framerate capture during smooth-pursuit calibration (stamped with frameArrivalHostTime
        // BEFORE Vision/CoreML ran so variable neural latency never jitters trajectory timestamps!).
        if calActive && !obs.eyeFeatures.isBlinking {
            shared.lock.withLock {
                if shared.isPursuitCapturing,
                   shared.pendingPursuitFrames.count < 1200,
                   (frameArrivalHostTime - shared.lastPursuitFrameHostTime) >= 0.025 {
                    let elapsed = frameArrivalHostTime - shared.pursuitStartHostTime
                    if elapsed >= 0.0 {
                        shared.pendingPursuitFrames.append(
                            RawPursuitFrame(elapsedSec: elapsed, observation: obs)
                        )
                        shared.lastPursuitFrameHostTime = frameArrivalHostTime
                    }
                }
            }
        }

        implicitMonitor.recordObservation(obs)

        // 1. Personal calibrated prediction + uncertainty sigma
        let calibrated = calibrator.predict(observation: obs, display: display)

        // 2. Two-frame saccade-confirmed normalized 1-Euro temporal filter
        let dispDiag = hypot(Double(display.frameTopLeft.width), Double(display.frameTopLeft.height))
        let meanSigma = 0.5 * (calibrated.sigmaX + calibrated.sigmaY)
        let (filteredPt, motionState) = temporalFilter.update(
            rawPoint: calibrated.rawPoint,
            timestamp: timestamp,
            isBlinking: obs.eyeFeatures.isBlinking,
            uncertaintySigmaPt: meanSigma,
            displayDiagonalPt: dispDiag
        )

        // 3. Kick off asynchronous Accessibility scan around gaze + read ScreenCaptureKit saliency peaks
        let axTargets: [ScreenTarget]
        let sckTargets: [ScreenTarget]
        if calActive || !flags.screenFusion {
            axTargets = []
            sckTargets = []
        } else {
            let searchRadius = CGFloat(max(calibrated.sigmaX, calibrated.sigmaY) * 2.4)
            accessibilityScanner.triggerScanIfNeeded(
                around: filteredPt,
                searchRadiusPt: searchRadius,
                display: display
            )
            axTargets = accessibilityScanner.latestTargets()
            sckTargets = screenAnalyzer.latestSaliencyTargets()
        }
        let allCandidates = axTargets + sckTargets

        // Auto-clear any Option+Tab candidate cycle override when the user makes a fresh saccade,
        // enters calibration, or disables screen fusion.
        let cycleOffset: Int = shared.lock.withLock {
            if motionState == .saccade || calActive || !flags.screenFusion {
                shared.candidateCycleOffset = 0
            }
            return shared.candidateCycleOffset
        }

        // 4. Bayesian screen-content fusion + cursor trajectory cone + typing caret + reading drift
        let inputCtx = implicitMonitor.latestInputContext(display: display)
        let baseFused = bayesianFusion.fuse(
            filteredRawPoint: filteredPt,
            sigmaX: calibrated.sigmaX,
            sigmaY: calibrated.sigmaY,
            motionState: motionState,
            isCalibrated: calibrated.isCalibrated,
            candidates: allCandidates,
            cursorLocalPoint: inputCtx.point,
            cursorRecentlyMoved: inputCtx.recentlyMoved,
            cursorVelocityPtPerSec: inputCtx.velocityPtPerSec,
            recentlyTyped: inputCtx.recentlyTyped,
            candidateCycleOffset: cycleOffset,
            timestamp: timestamp,
            enableScreenFusion: flags.screenFusion
        )

        // Synchronize `candidateCycleOffset` back to 0 whenever BayesianGazeFusion invalidates cycling
        // (e.g., smooth drift to a different button cluster or onto blank space without a ballistic saccade),
        // using compare-and-swap so a concurrent Option+Tab press on MainActor is never clobbered.
        if cycleOffset > 0 && (bayesianFusion.isCycleInvalidated || baseFused.snappedTarget == nil) {
            shared.lock.withLock {
                if shared.candidateCycleOffset == cycleOffset {
                    shared.candidateCycleOffset = 0
                }
            }
        }

        // 4b. Optional hands-free Dwell-to-Click controller (default OFF; activates only on interactive controls,
        // never on the live typing caret). Pauses smoothly across short natural blinks (total blink <= 0.45s)
        // while cancelling cleanly on sustained eye closure (> 0.45s)!
        var dwellProgress = 0.0
        var dwellTargetToClick: ScreenTarget? = nil
        let hostNow = ProcessInfo.processInfo.systemUptime
        if flags.dwellClick && !calActive && baseFused.isCalibrated && motionState == .fixation,
           let target = baseFused.snappedTarget,
           !target.id.hasPrefix("ax-caret-"),
           Self.isInteractiveForDwell(target.kind) {
            shared.lock.withLock {
                if shared.dwellTargetID != target.id {
                    shared.dwellTargetID = target.id
                    shared.dwellStartTime = hostNow
                    if shared.lastDwellTriggeredTargetID != target.id {
                        shared.lastDwellTriggeredTargetID = nil
                    }
                }
                shared.dwellBlinkStartTime = 0
                shared.dwellLastTickTime = hostNow
                if shared.lastDwellTriggeredTargetID == target.id || hostNow < shared.dwellCooldownUntil {
                    // Never accumulate dwell time during post-click cooldown (prevents surprise 0%->100% jump).
                    shared.dwellStartTime = hostNow
                } else {
                    let elapsed = hostNow - shared.dwellStartTime
                    dwellProgress = max(0.0, min(1.0, elapsed / max(0.45, flags.dwellClickSeconds)))
                    if dwellProgress >= 1.0 {
                        shared.lastDwellTriggeredTargetID = target.id
                        shared.dwellCooldownUntil = hostNow + 1.25
                        dwellTargetToClick = target
                    }
                }
            }
        } else if motionState == .blink && flags.dwellClick && !calActive {
            shared.lock.withLock {
                if let dwellID = shared.dwellTargetID,
                   shared.lastDwellTriggeredTargetID != dwellID,
                   hostNow >= shared.dwellCooldownUntil,
                   shared.dwellLastTickTime > 0 {
                    if shared.dwellBlinkStartTime <= 0 {
                        shared.dwellBlinkStartTime = hostNow
                    }
                    let totalBlinkDuration = hostNow - shared.dwellBlinkStartTime
                    let stepGap = max(0.0, hostNow - shared.dwellLastTickTime)
                    if totalBlinkDuration <= 0.45 && stepGap <= 0.45 {
                        // Freeze dwell progress across a short natural blink by shifting start forward.
                        shared.dwellStartTime += stepGap
                        shared.dwellLastTickTime = hostNow
                        let elapsed = hostNow - shared.dwellStartTime
                        dwellProgress = max(0.0, min(0.99, elapsed / max(0.45, flags.dwellClickSeconds)))
                    } else {
                        shared.dwellTargetID = nil
                        shared.dwellBlinkStartTime = 0
                    }
                }
            }
        } else {
            shared.lock.withLock {
                shared.dwellTargetID = nil
                shared.dwellBlinkStartTime = 0
                if motionState == .saccade {
                    shared.lastDwellTriggeredTargetID = nil
                }
            }
        }

        if let targetToClick = dwellTargetToClick {
            let dwellLabel = targetToClick.title.isEmpty ? targetToClick.role : targetToClick.title
            DispatchQueue.global(qos: .userInteractive).async {
                var clicked = accessibilityScanner.performPress(targetID: targetToClick.id)
                if !clicked {
                    implicitMonitor.notifySyntheticPointerEvent(durationSeconds: 0.35)
                    clicked = cursorController.clickPoint(targetToClick.center, display: display)
                }
                if clicked {
                    notifyAction("Dwell clicked: \(dwellLabel)")
                }
            }
        }

        // 4c. Conservative active-typing-caret self-calibration: when the user types steadily while
        // fixating directly on the Accessibility text caret for > 1.1s, harvest a gentle implicit
        // anchor (throttled to <= 1 every 3s, gated strictly to <= 1.8 sigma).
        if flags.implicitCal && !calActive && baseFused.isCalibrated &&
            inputCtx.recentlyTyped && motionState == .fixation && !obs.eyeFeatures.isBlinking,
           let caret = baseFused.snappedTarget, caret.id.hasPrefix("ax-caret-") {
            let shouldHarvestCaret: Bool = shared.lock.withLock {
                if shared.steadyCaretStartTime <= 0 {
                    shared.steadyCaretStartTime = hostNow
                    return false
                }
                if (hostNow - shared.steadyCaretStartTime) >= 1.1 &&
                    (hostNow - shared.lastImplicitCaretTime) >= 3.0 {
                    shared.lastImplicitCaretTime = hostNow
                    return true
                }
                return false
            }
            if shouldHarvestCaret {
                calibrator.addImplicitSample(
                    observation: obs,
                    targetLocalPoint: caret.center,
                    display: display,
                    source: .implicitCaret,
                    baseWeight: 0.22,
                    maxMahalanobis: 1.8
                )
            }
        } else {
            shared.lock.withLock {
                shared.steadyCaretStartTime = 0
            }
        }

        let fused = FusedGazeState(
            timestamp: baseFused.timestamp,
            filteredRawPoint: baseFused.filteredRawPoint,
            fusedPoint: baseFused.fusedPoint,
            sigmaX: baseFused.sigmaX,
            sigmaY: baseFused.sigmaY,
            motionState: baseFused.motionState,
            snappedTarget: baseFused.snappedTarget,
            topCandidates: baseFused.topCandidates,
            snapConfidence: baseFused.snapConfidence,
            dwellProgress: dwellProgress,
            readingVerticalDriftPt: baseFused.readingVerticalDriftPt,
            isCalibrated: baseFused.isCalibrated
        )

        // Update live agent gaze fixation history (live dwell, recent ghost target, pinned target)
        let agentCtx: AgentGazeContext = calActive
            ? .empty
            : agentContextTracker.update(fused: fused, now: hostNow)

        // Update live hotkey eligibility so Sightline only swallows shortcuts when actionable.
        implicitMonitor.setHotkeyEligibility(
            canPress: !calActive && fused.snappedTarget != nil,
            canCycle: !calActive && fused.snappedTarget != nil && fused.topCandidates.count > 1,
            canRecenter: !calActive && calibrated.isCalibrated,
            canPinGaze: !calActive && flags.skydiveMode && (
                agentCtx.currentFixation != nil ||
                agentCtx.previousFixation != nil ||
                agentCtx.pinnedFixation != nil
            )
        )

        // 5. Optional gaze edge-scroll (strictly gated by `!calActive` so calibration dots at top/bottom never scroll background apps)
        cursorController.processGazeScroll(fused: fused, display: display, enabled: flags.gazeScroll && !calActive)

        // Update FPS (using monotonic hostNow so camera PTS epoch resets never corrupt FPS),
        // fixation ring buffer & shared latest state.
        let fps: Double = shared.lock.withLock {
            shared.latestObservation = obs
            shared.latestObservationHostTime = hostNow
            if !obs.eyeFeatures.isBlinking {
                shared.recentObservations.append((hostNow, obs))
                if shared.recentObservations.count > 6 {
                    shared.recentObservations.removeFirst(shared.recentObservations.count - 6)
                }
            }
            shared.latestFused = fused
            shared.frameTimestamps.append(hostNow)
            let cutoff = hostNow - 1.0
            shared.frameTimestamps.removeAll { $0 < cutoff }
            return Double(shared.frameTimestamps.count)
        }

        let statusMsg: String
        if obs.eyeFeatures.isBlinking {
            statusMsg = "Blink"
        } else if !calibrated.isCalibrated {
            statusMsg = "Uncalibrated preview — click Calibrate for high precision"
        } else if let target = fused.snappedTarget {
            let label = target.title.isEmpty ? target.role : target.title
            statusMsg = "Locked: \(target.appName) · \(label)"
        } else {
            statusMsg = "Tracking (\(motionState.rawValue))"
        }

        let snapshot = TelemetrySnapshot(
            fps: fps,
            neuralMs: obs.neural.inferenceMs,
            neuralBackendName: obs.neural.backendLabel,
            totalPipelineMs: obs.totalPipelineMs,
            viewingDistanceCM: obs.headPose.estimatedDistanceCM,
            headPose: obs.headPose,
            eyeFeatures: obs.eyeFeatures,
            fused: fused,
            explicitCalibrationCount: calibrator.explicitCount,
            implicitCalibrationCount: calibrator.implicitCount,
            looErrorDegrees: calibrator.currentLOOErrorDegrees(
                display: display,
                viewingDistanceCM: obs.headPose.estimatedDistanceCM
            ),
            lastVerification: verReport,
            candidateTargetCount: axTargets.count,
            visibleTargets: axTargets,
            activeDisplay: display,
            isFaceDetected: true,
            statusMessage: statusMsg,
            agentContext: agentCtx
        )

        if flags.wsEnabled {
            streamServer.broadcast(snapshot: snapshot, skydiveModeEnabled: flags.skydiveMode)
        }

        publish(snapshot)
    }

    private nonisolated static func isInteractiveForDwell(_ kind: ScreenTargetKind) -> Bool {
        switch kind {
        case .button, .link, .tab, .menuItem, .textField, .listRow, .genericControl:
            return true
        case .textLine, .imageOrVideo, .visualSaliencyPeak, .motionTransient:
            return false
        }
    }
}
