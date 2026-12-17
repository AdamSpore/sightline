import Foundation
import AppKit
import AVFoundation
import CoreVideo

private struct SendableObserverBox: @unchecked Sendable {
    let token: NSObjectProtocol
}

private struct SendableSessionBox: @unchecked Sendable {
    let session: AVCaptureSession
}

/// High-resolution built-in webcam capture with Center Stage explicitly disabled
/// so the camera-to-screen rigid geometry remains fixed across every frame.
public final class CameraCaptureService: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    public typealias FrameHandler = @Sendable (CVPixelBuffer, TimeInterval) -> Void

    private let session = AVCaptureSession()
    // Strictly separate session-control queue from sample-buffer delegate queue so
    // AVCaptureSession.stopRunning() can NEVER deadlock draining the sample callback queue!
    private let sessionQueue = DispatchQueue(label: "com.sightline.camera.session", qos: .userInteractive)
    private let sampleBufferQueue = DispatchQueue(label: "com.sightline.camera.frames", qos: .userInteractive)
    private let stateLock = NSLock()
    private var frameHandler: FrameHandler?
    private var isConfigured = false
    private var isDesiredRunning = false
    private var runtimeErrorRetries = 0
    private var defaultObservers: [SendableObserverBox] = []
    private var workspaceObservers: [SendableObserverBox] = []
    private var _activeResolution: CGSize = .zero
    private var _activeFOVDegrees: Double = 70.0
    private var _cameraName: String = "Built-in Camera"

    public override init() {
        super.init()
        installRecoveryObservers()
    }

    deinit {
        let (defObs, wsObs) = stateLock.withLock { () -> ([SendableObserverBox], [SendableObserverBox]) in
            isDesiredRunning = false
            frameHandler = nil
            let d = defaultObservers
            let w = workspaceObservers
            defaultObservers.removeAll()
            workspaceObservers.removeAll()
            return (d, w)
        }
        for box in defObs {
            NotificationCenter.default.removeObserver(box.token)
        }
        for box in wsObs {
            NSWorkspace.shared.notificationCenter.removeObserver(box.token)
        }
        let sessionBox = SendableSessionBox(session: session)
        sessionQueue.async {
            if sessionBox.session.isRunning {
                sessionBox.session.stopRunning()
            }
        }
    }

    public var activeResolution: CGSize { stateLock.withLock { _activeResolution } }
    public var activeFOVDegrees: Double { stateLock.withLock { _activeFOVDegrees } }
    public var cameraName: String { stateLock.withLock { _cameraName } }

    public enum CameraError: Error, LocalizedError {
        case permissionDenied
        case noCameraFound
        case cannotAddInput
        case cannotAddOutput

        public var errorDescription: String? {
            switch self {
            case .permissionDenied: return "Camera access denied. Grant access in System Settings > Privacy & Security > Camera."
            case .noCameraFound: return "No built-in webcam found."
            case .cannotAddInput: return "Could not attach webcam input to capture session."
            case .cannotAddOutput: return "Could not attach video output to capture session."
            }
        }
    }

    public func start(onFrame: @escaping FrameHandler) throws {
        let status = AVCaptureDevice.authorizationStatus(for: .video)
        guard status == .authorized else {
            throw CameraError.permissionDenied
        }
        stateLock.withLock {
            self.frameHandler = onFrame
            self.isDesiredRunning = true
            self.runtimeErrorRetries = 0
        }
        let needsConfigure = stateLock.withLock { !isConfigured }
        if needsConfigure {
            do {
                try sessionQueue.sync {
                    let stillNeeds = stateLock.withLock { !isConfigured }
                    if stillNeeds {
                        try configureSessionOnSessionQueue()
                        stateLock.withLock { isConfigured = true }
                    }
                }
            } catch {
                stateLock.withLock {
                    self.isDesiredRunning = false
                    self.frameHandler = nil
                }
                throw error
            }
        }
        sessionQueue.async { [weak self] in
            guard let self else { return }
            let shouldRun = self.stateLock.withLock { self.isDesiredRunning && self.isConfigured }
            guard shouldRun, !self.session.isRunning else { return }
            self.session.startRunning()
        }
    }

    public func stop() {
        stateLock.withLock {
            self.isDesiredRunning = false
            self.runtimeErrorRetries = 0
            self.frameHandler = nil
        }
        sessionQueue.async { [weak self] in
            guard let self else { return }
            let stillStopped = self.stateLock.withLock { !self.isDesiredRunning }
            guard stillStopped, self.session.isRunning else { return }
            self.session.stopRunning()
        }
    }

    private func installRecoveryObservers() {
        let scheduleRestart: @Sendable (Double, Bool) -> Void = { [weak self] delaySec, isRuntimeError in
            guard let self else { return }
            let delay: Double? = self.stateLock.withLock {
                guard self.isDesiredRunning else { return nil }
                if isRuntimeError {
                    // Cap consecutive runtime-error retries with exponential backoff so lid-close
                    // or revoked camera permissions can never cause an infinite retry storm.
                    guard self.runtimeErrorRetries < 3 else { return nil }
                    let backoff = delaySec * pow(2.2, Double(self.runtimeErrorRetries))
                    self.runtimeErrorRetries += 1
                    return backoff
                } else {
                    self.runtimeErrorRetries = 0
                    return delaySec
                }
            }
            guard let waitSec = delay else { return }
            self.sessionQueue.asyncAfter(deadline: .now() + waitSec) { [weak self] in
                guard let self else { return }
                guard AVCaptureDevice.authorizationStatus(for: .video) == .authorized else { return }
                let (desired, configured) = self.stateLock.withLock { (self.isDesiredRunning, self.isConfigured) }
                guard desired else { return }
                if !configured {
                    do {
                        try self.configureSessionOnSessionQueue()
                        self.stateLock.withLock { self.isConfigured = true }
                    } catch {
                        return
                    }
                }
                guard !self.session.isRunning else { return }
                self.session.startRunning()
            }
        }

        let errObs = NotificationCenter.default.addObserver(
            forName: .AVCaptureSessionRuntimeError,
            object: session,
            queue: nil
        ) { _ in scheduleRestart(0.45, true) }

        let intEndObs = NotificationCenter.default.addObserver(
            forName: .AVCaptureSessionInterruptionEnded,
            object: session,
            queue: nil
        ) { _ in scheduleRestart(0.35, false) }

        let discObs = NotificationCenter.default.addObserver(
            forName: AVCaptureDevice.wasDisconnectedNotification,
            object: nil,
            queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            // Reset configuration so an unplugged external/Continuity webcam cleanly re-discovers an available camera.
            self.sessionQueue.async { [weak self] in
                guard let self else { return }
                let disconnected = self.session.inputs.contains { input in
                    guard let devInput = input as? AVCaptureDeviceInput else { return false }
                    return !devInput.device.isConnected
                }
                if disconnected {
                    if self.session.isRunning { self.session.stopRunning() }
                    self.stateLock.withLock { self.isConfigured = false }
                    scheduleRestart(0.60, true)
                }
            }
        }

        let wakeObs = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didWakeNotification,
            object: nil,
            queue: nil
        ) { _ in scheduleRestart(0.45, false) }

        stateLock.withLock {
            defaultObservers = [
                SendableObserverBox(token: errObs),
                SendableObserverBox(token: intEndObs),
                SendableObserverBox(token: discObs)
            ]
            workspaceObservers = [SendableObserverBox(token: wakeObs)]
        }
    }

    private func configureSessionOnSessionQueue() throws {
        let device =
            AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front) ??
            AVCaptureDevice.default(for: .video)
        guard let device else {
            throw CameraError.noCameraFound
        }

        stateLock.withLock { _cameraName = device.localizedName }

        // Disable macOS Center Stage so the digital framing never silently shifts
        // the camera-to-screen extrinsics during tracking.
        if device.activeFormat.isCenterStageSupported {
            AVCaptureDevice.centerStageControlMode = .app
            AVCaptureDevice.isCenterStageEnabled = false
        }

        session.beginConfiguration()
        defer { session.commitConfiguration() }
        // Clean any partial inputs/outputs if a prior configureSession() attempt failed halfway.
        for existingInput in session.inputs { session.removeInput(existingInput) }
        for existingOutput in session.outputs { session.removeOutput(existingOutput) }

        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else { throw CameraError.cannotAddInput }
        session.addInput(input)

        // Pick a crisp 1080p-to-2160p format at >= 30 fps (higher eye pixel density without huge overhead).
        var bestFormat: AVCaptureDevice.Format?
        var bestScore: Double = -1
        for format in device.formats {
            let desc = format.formatDescription
            let dims = CMVideoFormatDescriptionGetDimensions(desc)
            let w = Int(dims.width)
            let h = Int(dims.height)
            guard w >= 1280, w <= 3840, h >= 720 else { continue }
            let maxFPS = format.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 0
            guard maxFPS >= 29.0 else { continue }
            // Prefer 1920x1080..2560x1440 @ 30-60fps (sweet spot for crisp iris crops & low latency).
            let resScore = Double(min(w, 2560)) / 1920.0
            let fpsScore = min(maxFPS, 60.0) / 30.0
            let score = resScore * 2.0 + fpsScore
            if score > bestScore {
                bestScore = score
                bestFormat = format
            }
        }

        if let chosen = bestFormat {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            device.activeFormat = chosen
            // Re-enforce Center Stage disabled AFTER switching activeFormat so macOS cannot re-enable framing.
            if chosen.isCenterStageSupported {
                AVCaptureDevice.centerStageControlMode = .app
                AVCaptureDevice.isCenterStageEnabled = false
            }
            let dims = CMVideoFormatDescriptionGetDimensions(chosen.formatDescription)
            stateLock.withLock {
                _activeResolution = CGSize(width: Int(dims.width), height: Int(dims.height))
                _activeFOVDegrees = 70.0
            }

            // Pick a frame-rate range cleanly containing 30 fps (or highest supported) and clamp strictly inside bounds.
            let bestRange = chosen.videoSupportedFrameRateRanges.first(where: {
                $0.minFrameRate <= 30.0 && $0.maxFrameRate >= 30.0
            }) ?? chosen.videoSupportedFrameRateRanges.max(by: { $0.maxFrameRate < $1.maxFrameRate })
            if let range = bestRange {
                let clampedFPS = max(range.minFrameRate, min(30.0, range.maxFrameRate))
                if clampedFPS >= 15.0 {
                    let frameDuration = CMTime(value: 1, timescale: CMTimeScale(round(clampedFPS)))
                    if frameDuration >= range.minFrameDuration && frameDuration <= range.maxFrameDuration {
                        device.activeVideoMinFrameDuration = frameDuration
                        device.activeVideoMaxFrameDuration = frameDuration
                    }
                }
            }
        } else if session.canSetSessionPreset(.hd1920x1080) {
            session.sessionPreset = .hd1920x1080
            stateLock.withLock { _activeResolution = CGSize(width: 1920, height: 1080) }
        }

        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        ]
        output.setSampleBufferDelegate(self, queue: sampleBufferQueue)
        guard session.canAddOutput(output) else { throw CameraError.cannotAddOutput }
        session.addOutput(output)
    }

    public func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        // Honest monotonic hardware capture clock (arXiv:2608.11566), strictly guarding indefinite/NaN PTS.
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        let rawTS = (pts.isValid && pts.isNumeric) ? CMTimeGetSeconds(pts) : ProcessInfo.processInfo.systemUptime
        let timestamp = rawTS.isFinite ? rawTS : ProcessInfo.processInfo.systemUptime
        let handler: FrameHandler? = stateLock.withLock {
            if runtimeErrorRetries != 0 { runtimeErrorRetries = 0 }
            return frameHandler
        }
        handler?(pixelBuffer, timestamp)
    }
}
