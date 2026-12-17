import Foundation
import ScreenCaptureKit
import CoreVideo
import CoreGraphics

/// Lightweight ScreenCaptureKit screen-content analyzer (320x200 @ ~10 Hz, excluding Sightline's own UI).
/// Extracts three real-time screen-content signals for opaque apps (videos, games, canvases):
/// 1. Bottom-up visual saliency peaks (local luminance contrast + edge density).
/// 2. Motion transients (frame-to-frame difference: popups, animations, scrolling, notifications).
/// 3. Screen luminance centroid (coupled into the HiFiGaze-inspired corneal reflection feature).
public final class ScreenSaliencyAnalyzer: NSObject, SCStreamOutput, SCStreamDelegate, @unchecked Sendable {
    private let queue = DispatchQueue(label: "com.sightline.sck", qos: .utility)
    private let lock = NSLock()
    private var stream: SCStream?
    private var displayMetrics = DisplayMetrics()

    private let gridW = 80
    private let gridH = 50
    private var prevLuma: [Float] = []
    private var cachedSaliencyTargets: [ScreenTarget] = []
    private var cachedBrightnessCentroid: CGPoint = CGPoint(x: 0.5, y: 0.5)
    private var _isRunning = false
    private var _isStarting = false
    private var _isDesiredRunning = false
    private var lifecycleGeneration: UInt64 = 0
    private var consecutiveErrorRetries: Int = 0

    public var isRunning: Bool {
        lock.withLock { _isRunning || _isStarting }
    }

    public override init() {
        super.init()
    }

    public static func hasPermission() -> Bool {
        CGPreflightScreenCaptureAccess()
    }

    public static func requestPermission() {
        _ = CGRequestScreenCaptureAccess()
    }

    public func latestSaliencyTargets() -> [ScreenTarget] {
        lock.withLock { cachedSaliencyTargets }
    }

    public func latestBrightnessCentroid() -> CGPoint {
        lock.withLock { cachedBrightnessCentroid }
    }

    public func updateDisplayMetrics(_ display: DisplayMetrics) {
        let restartGen: UInt64? = lock.withLock {
            let changedDisplay = (self.displayMetrics.displayID != display.displayID)
            self.displayMetrics = display
            guard changedDisplay && self._isDesiredRunning else { return nil }
            self.lifecycleGeneration &+= 1
            return self.lifecycleGeneration
        }
        if let expectedGen = restartGen {
            Task { [weak self] in
                guard let self else { return }
                let oldStream: SCStream? = self.lock.withLock {
                    guard self.lifecycleGeneration == expectedGen else { return nil }
                    let s = self.stream
                    self.stream = nil
                    self._isRunning = false
                    self._isStarting = false
                    self.prevLuma.removeAll()
                    self.cachedSaliencyTargets.removeAll()
                    return s
                }
                try? await oldStream?.stopCapture()
                let stillDesired = self.lock.withLock {
                    self._isDesiredRunning && self.lifecycleGeneration == expectedGen
                }
                if stillDesired {
                    await self.start(display: display)
                }
            }
        }
    }

    public func start(display: DisplayMetrics) async {
        guard Self.hasPermission() else { return }
        let startGen: UInt64? = lock.withLock {
            if self._isRunning || self._isStarting { return nil }
            self._isStarting = true
            self._isDesiredRunning = true
            self.lifecycleGeneration &+= 1
            self.displayMetrics = display
            self.prevLuma.removeAll()
            return self.lifecycleGeneration
        }
        guard let expectedGen = startGen else { return }

        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            let stillValidBeforeFilter = lock.withLock { self.lifecycleGeneration == expectedGen && self._isDesiredRunning }
            guard stillValidBeforeFilter else { return }

            let scDisplay = content.displays.first(where: { $0.displayID == display.displayID })
                ?? content.displays.first
            guard let targetDisplay = scDisplay else {
                lock.withLock {
                    if self.lifecycleGeneration == expectedGen { self._isStarting = false }
                }
                return
            }

            // Exclude Sightline's own overlay HUD so we NEVER create a self-chasing feedback loop,
            // even when Skydive Mode switches the HUD window to `sharingType = .readOnly`!
            let ownPID = ProcessInfo.processInfo.processIdentifier
            let ownApps = content.applications.filter { $0.processID == ownPID }
            let filter: SCContentFilter
            if !ownApps.isEmpty {
                filter = SCContentFilter(
                    display: targetDisplay,
                    excludingApplications: ownApps,
                    exceptingWindows: []
                )
            } else {
                let ownWindows = content.windows.filter { $0.owningApplication?.processID == ownPID }
                filter = SCContentFilter(
                    display: targetDisplay,
                    excludingWindows: ownWindows
                )
            }

            let cfg = SCStreamConfiguration()
            cfg.width = 320
            cfg.height = 200
            // Fill the 320x200 capture grid cleanly without letterboxing on 16:9 / ultrawide / notch displays!
            cfg.scalesToFit = true
            cfg.minimumFrameInterval = CMTime(value: 1, timescale: 10) // 10 Hz (< 0.3% GPU)
            cfg.pixelFormat = kCVPixelFormatType_32BGRA
            cfg.showsCursor = false
            cfg.queueDepth = 2

            let scStream = SCStream(filter: filter, configuration: cfg, delegate: self)
            try scStream.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
            try await scStream.startCapture()
            let wasCancelled: Bool = lock.withLock {
                if self.lifecycleGeneration != expectedGen || !self._isDesiredRunning {
                    // stop() or another start() superseded us while startCapture() was in-flight!
                    return true
                }
                self.stream = scStream
                self._isRunning = true
                self._isStarting = false
                return false
            }
            if wasCancelled {
                try? await scStream.stopCapture()
            }
        } catch {
            lock.withLock {
                if self.lifecycleGeneration == expectedGen {
                    self._isRunning = false
                    self._isStarting = false
                }
            }
        }
    }

    public func stop() async {
        let active: SCStream? = lock.withLock {
            self.lifecycleGeneration &+= 1
            self._isDesiredRunning = false
            self.consecutiveErrorRetries = 0
            let s = self.stream
            self.stream = nil
            self._isRunning = false
            self._isStarting = false
            self.prevLuma.removeAll()
            self.cachedSaliencyTargets.removeAll()
            return s
        }
        if let active {
            try? active.removeStreamOutput(self, type: .screen)
            try? await active.stopCapture()
        }
    }

    public func stream(_ stream: SCStream, didStopWithError error: Error) {
        // Respect explicit user stops ("Stop Sharing" in macOS purple indicator) & permission denials!
        let scCode = (error as? SCStreamError)?.code
        let userStoppedOrDenied = (scCode == .userStopped || scCode == .userDeclined)

        let restartInfo: (DisplayMetrics, UInt64, UInt64)? = lock.withLock {
            guard self.stream === stream else { return nil }
            let shouldRecover = self._isDesiredRunning && !userStoppedOrDenied && self.consecutiveErrorRetries < 3
            if userStoppedOrDenied {
                self._isDesiredRunning = false
            }
            self.stream = nil
            self._isRunning = false
            self._isStarting = false
            self.prevLuma.removeAll()
            self.cachedSaliencyTargets.removeAll()
            guard shouldRecover else { return nil }
            let retryIdx = self.consecutiveErrorRetries
            self.consecutiveErrorRetries += 1
            let delayNs = UInt64(800_000_000.0 * pow(2.5, Double(retryIdx)))
            return (self.displayMetrics, self.lifecycleGeneration, delayNs)
        }
        if let (disp, expectedGen, delayNs) = restartInfo {
            // Bounded exponential-backoff recovery for transient display reconfigure / wake errors,
            // strictly aborted if stop() or a newer start() ran during the backoff window!
            Task { [weak self] in
                try? await Task.sleep(nanoseconds: delayNs)
                guard let self else { return }
                let stillDesired = self.lock.withLock {
                    self._isDesiredRunning && !self._isRunning && !self._isStarting && self.lifecycleGeneration == expectedGen
                }
                guard stillDesired else { return }
                await self.start(display: disp)
            }
        }
    }

    public func stream(
        _ stream: SCStream,
        didOutputSampleBuffer sampleBuffer: CMSampleBuffer,
        of type: SCStreamOutputType
    ) {
        guard type == .screen else { return }
        let isActiveStream = lock.withLock { self.stream === stream && self._isRunning }
        guard isActiveStream else { return }

        // Ignore blank / idle / suspended frames (e.g. screen lock or DRM) so they never wipe prevLuma.
        if let attachments = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, createIfNecessary: false) as? [[SCStreamFrameInfo: Any]],
           let statusRaw = attachments.first?[.status] as? Int,
           let status = SCFrameStatus(rawValue: statusRaw),
           status != .complete {
            return
        }

        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        lock.withLock {
            if self.consecutiveErrorRetries != 0 { self.consecutiveErrorRetries = 0 }
        }
        analyze(pixelBuffer: pb)
    }

    /// Pure analysis kernel (also callable directly from unit tests).
    public func analyze(pixelBuffer: CVPixelBuffer) {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard CVPixelBufferGetPixelFormatType(pixelBuffer) == kCVPixelFormatType_32BGRA,
              let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return }
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let stride = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard w >= gridW, h >= gridH, stride >= w * 4 else { return }

        let ptr = base.assumingMemoryBound(to: UInt8.self)
        var luma = [Float](repeating: 0, count: gridW * gridH)
        var brightX: Double = 0
        var brightY: Double = 0
        var brightSum: Double = 0

        let stepX = Float(w) / Float(gridW)
        let stepY = Float(h) / Float(gridH)

        for gy in 0..<gridH {
            let sy = min(h - 1, Int((Float(gy) + 0.5) * stepY))
            let rowOff = sy * stride
            for gx in 0..<gridW {
                let sx = min(w - 1, Int((Float(gx) + 0.5) * stepX))
                let p = rowOff + sx * 4
                let b = Float(ptr[p])
                let g = Float(ptr[p + 1])
                let r = Float(ptr[p + 2])
                let yVal = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
                luma[gy * gridW + gx] = yVal
                let bw = Double(yVal * yVal)
                brightX += bw * (Double(gx) + 0.5) / Double(gridW)
                brightY += bw * (Double(gy) + 0.5) / Double(gridH)
                brightSum += bw
            }
        }

        let centroid = brightSum > 1e-4
            ? CGPoint(x: brightX / brightSum, y: brightY / brightSum)
            : CGPoint(x: 0.5, y: 0.5)

        let (prev, metrics): ([Float], DisplayMetrics) = lock.withLock {
            let p = self.prevLuma
            self.prevLuma = luma
            self.cachedBrightnessCentroid = centroid
            return (p, self.displayMetrics)
        }

        // Compute spatial contrast/edge saliency + temporal motion diff on 80x50 grid.
        var saliency = [Float](repeating: 0, count: gridW * gridH)
        var motion = [Float](repeating: 0, count: gridW * gridH)
        let hasPrev = prev.count == luma.count

        for gy in 1..<(gridH - 1) {
            for gx in 1..<(gridW - 1) {
                let idx = gy * gridW + gx
                let gxDiff = abs(luma[idx + 1] - luma[idx - 1])
                let gyDiff = abs(luma[idx + gridW] - luma[idx - gridW])
                let localMean = 0.25 * (luma[idx - 1] + luma[idx + 1] + luma[idx - gridW] + luma[idx + gridW])
                let contrast = abs(luma[idx] - localMean)
                saliency[idx] = 0.65 * hypot(gxDiff, gyDiff) + 0.35 * contrast
                if hasPrev {
                    motion[idx] = abs(luma[idx] - prev[idx])
                }
            }
        }

        // Aggregate into 8x5 macro-cells to pick top clean visual saliency & motion peaks.
        let cellW = 10
        let cellH = 10
        let cols = gridW / cellW
        let rows = gridH / cellH
        let dispW = metrics.frameTopLeft.width
        let dispH = metrics.frameTopLeft.height

        var peaks: [(score: Float, isMotion: Bool, row: Int, col: Int, rect: CGRect)] = []
        for r in 0..<rows {
            for c in 0..<cols {
                var salSum: Float = 0
                var motSum: Float = 0
                var count: Float = 0
                for dy in 0..<cellH {
                    for dx in 0..<cellW {
                        let idx = (r * cellH + dy) * gridW + (c * cellW + dx)
                        salSum += saliency[idx]
                        motSum += motion[idx]
                        count += 1
                    }
                }
                let avgSal = salSum / count
                let avgMot = motSum / count
                let rect = CGRect(
                    x: CGFloat(c) / CGFloat(cols) * dispW,
                    y: CGFloat(r) / CGFloat(rows) * dispH,
                    width: dispW / CGFloat(cols),
                    height: dispH / CGFloat(rows)
                )
                if avgMot > 0.06 {
                    peaks.append((avgMot * 3.0, true, r, c, rect))
                } else if avgSal > 0.08 {
                    peaks.append((avgSal, false, r, c, rect))
                }
            }
        }

        peaks.sort { $0.score > $1.score }
        var targets: [ScreenTarget] = []
        for p in peaks.prefix(10) {
            if p.isMotion {
                targets.append(ScreenTarget(
                    id: "sck-motion-r\(p.row)-c\(p.col)",
                    kind: .motionTransient,
                    frame: p.rect,
                    appName: "Screen",
                    role: "Motion",
                    title: "Active Visual Motion",
                    basePrior: 0.75,
                    dynamicBoost: min(1.5, Double(p.score) * 2.5)
                ))
            } else {
                targets.append(ScreenTarget(
                    id: "sck-sal-r\(p.row)-c\(p.col)",
                    kind: .visualSaliencyPeak,
                    frame: p.rect,
                    appName: "Screen",
                    role: "Saliency",
                    title: "Visual Content Region",
                    basePrior: min(0.90, 0.35 + Double(p.score) * 1.8),
                    dynamicBoost: 0
                ))
            }
        }

        lock.withLock {
            self.cachedSaliencyTargets = targets
        }
    }
}
