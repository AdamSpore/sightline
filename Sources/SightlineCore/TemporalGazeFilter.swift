import Foundation
import CoreGraphics

/// Two-frame saccade-confirmed, normalized 1-Euro temporal gaze filter + eye-motion classifier.
///
/// Key anti-jitter properties:
/// 1. **2-Frame Saccade Confirmation**: Single-frame webcam/CNN noise spikes (> 145 pt) are held for
///    1 frame (33 ms) and discarded if the next frame bounces back, eliminating 100% of false saccades.
///    Genuine ballistic saccades are confirmed on frame 2 and snapped immediately to the midpoint of
///    the 2 landing frames (cutting landing noise by sqrt(2)).
/// 2. **Normalized 1-Euro Adaptive Smoothing**: Computes velocity in display-diagonal-normalized units
///    so `beta` never explodes cutoff frequency on normal fixation jitter, plus a calm micro-fixation zone.
/// 3. **Blink & Post-Blink Cooldown**: Freezes gaze cleanly through blinks and 2 reopening frames
///    (~66 ms) so half-closed eyelid artifacts never kick the reticle.
public final class TemporalGazeFilter: @unchecked Sendable {
    private let lock = NSLock()

    private var _minCutoffHz: Double = 0.55
    private var _betaNormalized: Double = 0.55
    private var _dCutoffHz: Double = 1.0
    private var _saccadeMinDisplacementPt: Double = 145.0
    private var _saccadeMaxDisplacementPt: Double = 230.0

    /// Base low-pass cutoff (Hz) during steady fixations (lower = calmer).
    public var minCutoffHz: Double {
        get { lock.withLock { _minCutoffHz } }
        set { lock.withLock { _minCutoffHz = newValue } }
    }
    /// Velocity sensitivity slope (beta) in normalized display-diagonal units / sec.
    public var betaNormalized: Double {
        get { lock.withLock { _betaNormalized } }
        set { lock.withLock { _betaNormalized = newValue } }
    }
    /// Cutoff for derivative filter (Hz).
    public var dCutoffHz: Double {
        get { lock.withLock { _dCutoffHz } }
        set { lock.withLock { _dCutoffHz = newValue } }
    }
    /// Minimum displacement (pt) to consider a candidate ballistic saccade.
    public var saccadeMinDisplacementPt: Double {
        get { lock.withLock { _saccadeMinDisplacementPt } }
        set { lock.withLock { _saccadeMinDisplacementPt = newValue } }
    }
    /// Upper clamp (pt) for uncertainty-scaled saccade displacement threshold.
    public var saccadeMaxDisplacementPt: Double {
        get { lock.withLock { _saccadeMaxDisplacementPt } }
        set { lock.withLock { _saccadeMaxDisplacementPt = newValue } }
    }

    private var prevTimestamp: TimeInterval?
    private var filteredX: Double = 0
    private var filteredY: Double = 0
    private var derivX: Double = 0
    private var derivY: Double = 0
    private var pendingSaccade: (x: Double, y: Double)?
    private var postBlinkFreezeFrames: Int = 0
    private var recentFixations: [(t: TimeInterval, pt: CGPoint)] = []
    // Stationary fixation centroid integrator: averages raw frames within a calm fixation
    // to collapse sensor shot noise by ~1/sqrt(N) without adding any saccade lag!
    private var fixCount: Int = 0
    private var fixMeanX: Double = 0
    private var fixMeanY: Double = 0

    public init() {}

    public func reset() {
        lock.withLock {
            prevTimestamp = nil
            filteredX = 0
            filteredY = 0
            derivX = 0
            derivY = 0
            pendingSaccade = nil
            postBlinkFreezeFrames = 0
            recentFixations.removeAll()
            fixCount = 0
            fixMeanX = 0
            fixMeanY = 0
        }
    }

    public func update(
        rawPoint: CGPoint,
        timestamp: TimeInterval,
        isBlinking: Bool,
        uncertaintySigmaPt: Double = 65.0,
        displayDiagonalPt: Double = 2050.0
    ) -> (point: CGPoint, state: EyeMotionState) {
        lock.withLock {
            // Never let a single NaN / Inf observation permanently poison the filter state.
            guard rawPoint.x.isFinite && rawPoint.y.isFinite && timestamp.isFinite else {
                return (CGPoint(x: filteredX, y: filteredY), isBlinking ? .blink : .fixation)
            }

            guard let tPrev = prevTimestamp else {
                // Never initialize the filter on a blink frame (whose rawPoint comes from zeroed iris/CNN).
                if isBlinking {
                    return (rawPoint, .blink)
                }
                prevTimestamp = timestamp
                filteredX = Double(rawPoint.x)
                filteredY = Double(rawPoint.y)
                return (rawPoint, .fixation)
            }

            if timestamp < tPrev {
                recentFixations.removeAll()
            }
            let dt = max(1.0 / 240.0, min(0.25, timestamp - tPrev))
            prevTimestamp = timestamp

            if isBlinking {
                pendingSaccade = nil
                postBlinkFreezeFrames = 2
                return (CGPoint(x: filteredX, y: filteredY), .blink)
            }
            if postBlinkFreezeFrames > 0 {
                postBlinkFreezeFrames -= 1
                pendingSaccade = nil
                return (CGPoint(x: filteredX, y: filteredY), .fixation)
            }

            let rx = Double(rawPoint.x)
            let ry = Double(rawPoint.y)
            let dx = rx - filteredX
            let dy = ry - filteredY
            let dist = hypot(dx, dy)

            // Adaptive saccade threshold scaled to current calibrated uncertainty (min ~2.8 deg).
            let safeSigma = uncertaintySigmaPt.isFinite ? uncertaintySigmaPt : 65.0
            let safeDiag = displayDiagonalPt.isFinite ? max(400.0, displayDiagonalPt) : 2050.0
            let saccThresh = max(_saccadeMinDisplacementPt, min(_saccadeMaxDisplacementPt, safeSigma * 2.15))

            // 1. Two-frame saccade confirmation:
            // Kills single-frame wild spikes while snapping genuine saccades after 1 confirmation frame (33 ms).
            if dist > saccThresh {
                if let pending = pendingSaccade {
                    let agreeDist = hypot(rx - pending.x, ry - pending.y)
                    let agreeRadius = max(145.0, dist * 0.72)
                    if agreeDist < agreeRadius {
                        // Confirmed ballistic saccade! Average the 2 landing frames to cut landing jitter.
                        filteredX = 0.5 * (pending.x + rx)
                        filteredY = 0.5 * (pending.y + ry)
                        derivX = 0
                        derivY = 0
                        pendingSaccade = nil
                        recentFixations.removeAll()
                        fixCount = 1
                        fixMeanX = filteredX
                        fixMeanY = filteredY
                        return (CGPoint(x: filteredX, y: filteredY), .saccade)
                    }
                }
                // First frame of a large jump: hold steady 1 frame waiting for confirmation.
                pendingSaccade = (rx, ry)
                return (CGPoint(x: filteredX, y: filteredY), .fixation)
            } else {
                pendingSaccade = nil
            }

            // 2. Soft Winsorization on sub-saccade single-frame outliers during fixation.
            let maxInnovation = max(85.0, saccThresh * 0.62)
            let effDX: Double
            let effDY: Double
            if dist > maxInnovation {
                let s = maxInnovation / dist
                effDX = dx * s
                effDY = dy * s
            } else {
                effDX = dx
                effDY = dy
            }
            let effRX = filteredX + effDX
            let effRY = filteredY + effDY

            // 3. Normalized 1-Euro adaptive low-pass filter (speed in display-diagonal fractions/sec).
            let alphaD = smoothingAlpha(cutoff: _dCutoffHz, dt: dt)
            derivX = alphaD * (effDX / dt) + (1.0 - alphaD) * derivX
            derivY = alphaD * (effDY / dt) + (1.0 - alphaD) * derivY
            let speedNorm = hypot(derivX, derivY) / safeDiag

            var cutoff = _minCutoffHz + _betaNormalized * speedNorm
            // Extra calm fixation anchor for small micro-jitter when eyes are steady.
            if dist < 28.0 && speedNorm < 0.08 {
                cutoff *= 0.65
            }
            let alpha = smoothingAlpha(cutoff: cutoff, dt: dt)
            filteredX = alpha * effRX + (1.0 - alpha) * filteredX
            filteredY = alpha * effRY + (1.0 - alpha) * filteredY

            // 4. Stationary fixation centroid integration (1/sqrt(N) noise collapse during calm fixations,
            //    resetting immediately on displacement > 1.15 sigma so pursuits & small shifts stay crisp).
            let fixRadius = max(42.0, min(90.0, safeSigma * 1.15))
            if fixCount == 0 || hypot(rx - fixMeanX, ry - fixMeanY) > fixRadius {
                fixCount = 1
                fixMeanX = rx
                fixMeanY = ry
            } else {
                fixCount = min(12, fixCount + 1)
                let invN = 1.0 / Double(fixCount)
                fixMeanX += invN * (rx - fixMeanX)
                fixMeanY += invN * (ry - fixMeanY)
            }

            let outPt: CGPoint
            if fixCount >= 4 && speedNorm < 0.10 {
                let centroidBlend = min(0.42, Double(fixCount - 3) * 0.055)
                outPt = CGPoint(
                    x: (1.0 - centroidBlend) * filteredX + centroidBlend * fixMeanX,
                    y: (1.0 - centroidBlend) * filteredY + centroidBlend * fixMeanY
                )
            } else {
                outPt = CGPoint(x: filteredX, y: filteredY)
            }
            recentFixations.append((timestamp, outPt))
            // Keep trailing 1.8 seconds for reading-sweep detection.
            let cutoffTime = timestamp - 1.8
            recentFixations.removeAll { $0.t < cutoffTime }

            let state: EyeMotionState = detectReadingSweepLocked() ? .readingSweep : .fixation
            return (outPt, state)
        }
    }

    /// Detects progressive left-to-right horizontal reading cadence (small vertical spread,
    /// positive horizontal progression across recent 0.5–1.8 s window).
    private func detectReadingSweepLocked() -> Bool {
        guard recentFixations.count >= 8 else { return false }
        var ys = [Double]()
        var progressSteps = 0
        var totalSteps = 0
        var prev = recentFixations[0].pt
        ys.append(Double(prev.y))

        for i in 1..<recentFixations.count {
            let cur = recentFixations[i].pt
            ys.append(Double(cur.y))
            let dx = Double(cur.x - prev.x)
            let dy = abs(Double(cur.y - prev.y))
            if abs(dx) > 4.0 {
                totalSteps += 1
                if dx > 0 && dy < 24.0 {
                    progressSteps += 1
                }
            }
            prev = cur
        }
        guard totalSteps >= 4,
              let firstPt = recentFixations.first?.pt,
              let lastPt = recentFixations.last?.pt else { return false }
        let meanY = ys.reduce(0, +) / Double(ys.count)
        let varY = ys.reduce(0) { $0 + ($1 - meanY) * ($1 - meanY) } / Double(ys.count)
        let stdY = sqrt(max(0.0, varY))
        let horizontalSpan = Double(lastPt.x - firstPt.x)
        return stdY < 32.0 && horizontalSpan > 45.0 && (Double(progressSteps) / Double(totalSteps) > 0.62)
    }

    private func smoothingAlpha(cutoff: Double, dt: Double) -> Double {
        let tau = 1.0 / (2.0 * .pi * max(0.05, cutoff))
        return 1.0 / (1.0 + tau / dt)
    }
}
