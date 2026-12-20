import Foundation
import CoreGraphics

/// Timestamped raw webcam observation captured in lockstep with the smooth-pursuit stimulus trajectory.
public struct RawPursuitFrame: Sendable {
    /// Elapsed monotonic time since the trajectory started (seconds), derived from the frame's
    /// pipeline capture timestamp (`systemUptime`) rather than UI timer ticks.
    public let elapsedSec: TimeInterval
    public let observation: GazeObservation

    public init(elapsedSec: TimeInterval, observation: GazeObservation) {
        self.elapsedSec = elapsedSec
        self.observation = observation
    }
}

/// Instantaneous state of the smooth-pursuit calibration stimulus at any elapsed time `t`.
public struct SmoothPursuitStimulusState: Sendable, Equatable {
    /// Normalized screen coordinate in [0, 1] x [0, 1].
    public let point: CGPoint
    /// True while the target is holding stationary at one of the 9 anchor micro-pauses.
    public let isPaused: Bool
    /// Anchor index (0...8) when `isPaused == true`, else `nil`.
    public let pauseAnchorIndex: Int?
    /// Fraction of the current micro-pause elapsed in [0, 1] (used to contract the visual halo).
    public let pauseProgress: Double
    /// Instantaneous normalized screen speed (display widths/sec).
    public let speedNormPerSec: Double
    /// Overall trajectory progress in [0, 1].
    public let overallProgress: Double
}

/// Result of converting raw timestamped smooth-pursuit frames into lag-compensated,
/// outlier-trimmed, spatially balanced `CalibrationSample`s.
public struct SmoothPursuitBuildResult: Sendable {
    public let samples: [CalibrationSample]
    /// Auto-estimated total latency (camera + pipeline + human pursuit lag) in milliseconds.
    public let estimatedLagMs: Double
    public let anchorSampleCount: Int
    public let pursuitSampleCount: Int
    public let rejectedOutlierCount: Int
    public let occupiedSpatialBins: Int

    public init(
        samples: [CalibrationSample],
        estimatedLagMs: Double,
        anchorSampleCount: Int,
        pursuitSampleCount: Int,
        rejectedOutlierCount: Int,
        occupiedSpatialBins: Int
    ) {
        self.samples = samples
        self.estimatedLagMs = estimatedLagMs
        self.anchorSampleCount = anchorSampleCount
        self.pursuitSampleCount = pursuitSampleCount
        self.rejectedOutlierCount = rejectedOutlierCount
        self.occupiedSpatialBins = occupiedSpatialBins
    }
}

/// Research-grounded Hybrid Smooth-Pursuit + Anchor-Pause Trajectory (~33s):
/// - Covers the ACTUAL macOS Menu Bar line (`y ≈ 0.016`, with automatic camera-notch clearance dip
///   on notched MacBooks) AND a bidirectional opposing upper-toolbar sweep (`y = 0.085`) so top menu
///   buttons (Apple menu, App menus, Wi-Fi, Clock, Sightline icon) are interpolated rather than extrapolated!
/// - Covers all 4 corners, all 4 edges, and 6 vertical bands (Menu Bar, upper toolbar, upper-mid,
///   center, lower-mid, Dock) via smooth cosine ease-in-out segments (~5.5-7.5 deg/s).
/// - Embeds 11 brief stationary micro-pauses (0.46-0.56s) at canonical anchors (including 5 across the
///   top band) so the calibrator gets zero-lag stationary frames for exact pipeline-lag (`Δt*`) solving
///   and Wiener per-channel noise estimation.
public struct SmoothPursuitTrajectory: Sendable {
    public struct Segment: Sendable {
        public let startTime: TimeInterval
        public let duration: TimeInterval
        public let from: CGPoint
        public let to: CGPoint
        public let isPause: Bool
        public let pauseAnchorIndex: Int?
        /// Optional quadratic Bezier control point for smooth continuous interior turns.
        public let controlPoint: CGPoint?

        public var endTime: TimeInterval { startTime + duration }
    }

    public let segments: [Segment]
    public let totalDuration: TimeInterval
    public let hasCameraNotch: Bool
    public let menuBarCenterNormY: CGFloat
    public let notchDipNormY: CGFloat

    public init(
        hasCameraNotch: Bool = true,
        menuBarCenterNormY: CGFloat = 0.017,
        notchDipNormY: CGFloat = 0.050
    ) {
        let clampedMenuY = max(0.012, min(0.032, menuBarCenterNormY))
        let clampedDipY = hasCameraNotch ? max(clampedMenuY + 0.025, min(0.075, notchDipNormY)) : clampedMenuY
        self.hasCameraNotch = hasCameraNotch
        self.menuBarCenterNormY = clampedMenuY
        self.notchDipNormY = clampedDipY

        // Canonical waypoints:
        // - Top Menu Bar band (y ≈ 0.017): Apple menu (0.035), App menus (0.36), notch dip (0.50, 0.050),
        //   Right menu extras (0.64), Clock/Control Center (0.965)
        // - Upper Toolbar band (y = 0.085): opposing R -> L sweep across browser tabs & window toolbars
        // - Perimeter + Interior S-Wave: full edges, Dock (0.94), and interior rows (0.27, 0.73)
        let center       = CGPoint(x: 0.500, y: 0.500)
        let upperBarR    = CGPoint(x: 0.940, y: 0.085)
        let upperBarMid  = CGPoint(x: 0.500, y: 0.085)
        let upperBarL    = CGPoint(x: 0.050, y: 0.085)
        let menuLeft     = CGPoint(x: 0.035, y: clampedMenuY)
        let menuMidLeft  = CGPoint(x: 0.360, y: clampedMenuY)
        let menuNotchDip = CGPoint(x: 0.500, y: clampedDipY)
        let menuMidRight = CGPoint(x: 0.640, y: clampedMenuY)
        let menuRight    = CGPoint(x: 0.965, y: clampedMenuY)
        let midRight     = CGPoint(x: 0.950, y: 0.500)
        let botRight     = CGPoint(x: 0.950, y: 0.940)
        let botMid       = CGPoint(x: 0.500, y: 0.940)
        let botLeft      = CGPoint(x: 0.050, y: 0.940)
        let midLeft      = CGPoint(x: 0.050, y: 0.500)
        let upperLeft    = CGPoint(x: 0.220, y: 0.270)
        let upperRight   = CGPoint(x: 0.780, y: 0.270)
        let lowerRight   = CGPoint(x: 0.780, y: 0.730)
        let lowerLeft    = CGPoint(x: 0.220, y: 0.730)

        var segs: [Segment] = []
        var t: TimeInterval = 0.0

        func addPause(at pt: CGPoint, duration: TimeInterval, anchorIndex: Int) {
            segs.append(Segment(
                startTime: t, duration: duration,
                from: pt, to: pt,
                isPause: true, pauseAnchorIndex: anchorIndex,
                controlPoint: nil
            ))
            t += duration
        }

        func addGlide(from: CGPoint, to: CGPoint, duration: TimeInterval, control: CGPoint? = nil) {
            segs.append(Segment(
                startTime: t, duration: duration,
                from: from, to: to,
                isPause: false, pauseAnchorIndex: nil,
                controlPoint: control
            ))
            t += duration
        }

        // 1. Center anchor + Upper-Toolbar opposing sweep (R -> L at y = 0.085)
        addPause(at: center, duration: 0.54, anchorIndex: 0)
        addGlide(from: center, to: upperBarR, duration: 1.95)
        addGlide(from: upperBarR, to: upperBarMid, duration: 1.65)
        addPause(at: upperBarMid, duration: 0.48, anchorIndex: 1)
        addGlide(from: upperBarMid, to: upperBarL, duration: 1.65)

        // 2. Dedicated macOS Menu Bar sweep (L -> R right along y ≈ 0.017, dipping cleanly under camera notch!)
        addGlide(from: upperBarL, to: menuLeft, duration: 0.65, control: CGPoint(x: 0.028, y: 0.048))
        addPause(at: menuLeft, duration: 0.54, anchorIndex: 2)
        addGlide(from: menuLeft, to: menuMidLeft, duration: 1.45)
        addPause(at: menuMidLeft, duration: 0.48, anchorIndex: 3)
        if hasCameraNotch {
            // Smooth curve cleanly underneath the MacBook camera notch without losing sight of the pinpoint
            addGlide(from: menuMidLeft, to: menuNotchDip, duration: 0.85, control: CGPoint(x: 0.42, y: clampedDipY))
            addGlide(from: menuNotchDip, to: menuMidRight, duration: 0.85, control: CGPoint(x: 0.58, y: clampedDipY))
        } else {
            addGlide(from: menuMidLeft, to: menuMidRight, duration: 1.35)
        }
        addPause(at: menuMidRight, duration: 0.48, anchorIndex: 4)
        addGlide(from: menuMidRight, to: menuRight, duration: 1.45)
        addPause(at: menuRight, duration: 0.54, anchorIndex: 5)

        // 3. Full perimeter (right edge -> bottom Dock -> left edge)
        addGlide(from: menuRight, to: midRight, duration: 1.60)
        addPause(at: midRight, duration: 0.50, anchorIndex: 6)
        addGlide(from: midRight, to: botRight, duration: 1.50)
        addPause(at: botRight, duration: 0.54, anchorIndex: 7)
        addGlide(from: botRight, to: botMid, duration: 1.80)
        addPause(at: botMid, duration: 0.50, anchorIndex: 8)
        addGlide(from: botMid, to: botLeft, duration: 1.80)
        addPause(at: botLeft, duration: 0.54, anchorIndex: 9)
        addGlide(from: botLeft, to: midLeft, duration: 1.50)
        addPause(at: midLeft, duration: 0.50, anchorIndex: 10)

        // 4. Continuous interior S-wave covering upper row (y=0.27, L->R), right interior,
        //    lower row (y=0.73, R->L), all 4 mid-quadrants, and returning gently to center
        addGlide(from: midLeft, to: upperLeft, duration: 1.25, control: CGPoint(x: 0.08, y: 0.29))
        addGlide(from: upperLeft, to: upperRight, duration: 2.25)
        addGlide(from: upperRight, to: lowerRight, duration: 1.65, control: CGPoint(x: 0.84, y: 0.50))
        addGlide(from: lowerRight, to: lowerLeft, duration: 2.25)
        addGlide(from: lowerLeft, to: center, duration: 1.45, control: CGPoint(x: 0.26, y: 0.54))

        self.segments = segs
        self.totalDuration = t
    }

    /// Evaluates the exact analytical stimulus position & state at `elapsedSec` (clamped to `[0, totalDuration]`).
    public func state(at elapsedSec: TimeInterval) -> SmoothPursuitStimulusState {
        guard !segments.isEmpty, totalDuration > 0 else {
            return SmoothPursuitStimulusState(
                point: CGPoint(x: 0.5, y: 0.5),
                isPaused: true, pauseAnchorIndex: 0, pauseProgress: 0,
                speedNormPerSec: 0, overallProgress: 0
            )
        }
        let t = max(0.0, min(totalDuration, elapsedSec.isFinite ? elapsedSec : 0.0))
        let overall = max(0.0, min(1.0, t / totalDuration))

        // Binary search or linear scan (only ~22 segments — < 50 ns)
        let seg = segments.first(where: { t <= $0.endTime }) ?? segments.last!
        let localT = max(0.0, min(seg.duration, t - seg.startTime))
        let u = seg.duration > 1e-6 ? (localT / seg.duration) : 1.0

        if seg.isPause {
            return SmoothPursuitStimulusState(
                point: seg.from,
                isPaused: true,
                pauseAnchorIndex: seg.pauseAnchorIndex,
                pauseProgress: u,
                speedNormPerSec: 0.0,
                overallProgress: overall
            )
        }

        // Cosine ease-in-out: s(u) = 0.5*(1 - cos(pi*u)), ds/du = 0.5*pi*sin(pi*u)
        let s = 0.5 * (1.0 - cos(.pi * u))
        let dsdt = (0.5 * .pi * sin(.pi * u)) / max(1e-6, seg.duration)

        let pt: CGPoint
        let dpds: CGPoint
        if let ctrl = seg.controlPoint {
            let om = 1.0 - s
            let x = om * om * Double(seg.from.x) + 2.0 * om * s * Double(ctrl.x) + s * s * Double(seg.to.x)
            let y = om * om * Double(seg.from.y) + 2.0 * om * s * Double(ctrl.y) + s * s * Double(seg.to.y)
            pt = CGPoint(x: x, y: y)
            let dx = 2.0 * om * Double(ctrl.x - seg.from.x) + 2.0 * s * Double(seg.to.x - ctrl.x)
            let dy = 2.0 * om * Double(ctrl.y - seg.from.y) + 2.0 * s * Double(seg.to.y - ctrl.y)
            dpds = CGPoint(x: dx, y: dy)
        } else {
            let x = Double(seg.from.x) + s * Double(seg.to.x - seg.from.x)
            let y = Double(seg.from.y) + s * Double(seg.to.y - seg.from.y)
            pt = CGPoint(x: x, y: y)
            dpds = CGPoint(x: Double(seg.to.x - seg.from.x), y: Double(seg.to.y - seg.from.y))
        }

        let speed = hypot(Double(dpds.x), Double(dpds.y)) * dsdt
        return SmoothPursuitStimulusState(
            point: pt,
            isPaused: false,
            pauseAnchorIndex: nil,
            pauseProgress: 0.0,
            speedNormPerSec: speed,
            overallProgress: overall
        )
    }

    /// Samples a short look-ahead path preview (`lookAheadSeconds`) ahead of `elapsedSec`
    /// so the user's peripheral vision smoothly anticipates curves (converting reactive pursuit to predictive pursuit!).
    public func previewPath(from elapsedSec: TimeInterval, lookAheadSeconds: TimeInterval = 0.65, steps: Int = 14) -> [CGPoint] {
        guard steps >= 2, totalDuration > 0 else { return [] }
        let start = max(0.0, min(totalDuration, elapsedSec))
        let end = min(totalDuration, start + max(0.05, lookAheadSeconds))
        guard end > start + 1e-4 else { return [] }
        var pts: [CGPoint] = []
        pts.reserveCapacity(steps)
        for i in 0..<steps {
            let frac = Double(i) / Double(steps - 1)
            let t = start + frac * (end - start)
            pts.append(state(at: t).point)
        }
        return pts
    }
}

/// Converts raw timestamped smooth-pursuit frames into lag-compensated, outlier-trimmed,
/// spatially balanced calibration samples ready for `PersonalCalibrator`.
public enum SmoothPursuitCalibration {

    /// Solves exact pipeline + human pursuit latency `Δt*`, rejects catch-up saccade/glance outliers,
    /// and balances pursuit sample weights across a 5x5 spatial grid alongside the 9 zero-lag anchors.
    public static func buildCalibratedSamples(
        frames: [RawPursuitFrame],
        trajectory: SmoothPursuitTrajectory = SmoothPursuitTrajectory()
    ) -> SmoothPursuitBuildResult {
        let validFrames = frames
            .filter {
                $0.elapsedSec.isFinite &&
                $0.elapsedSec >= 0.0 &&
                $0.elapsedSec <= trajectory.totalDuration + 0.35 &&
                !$0.observation.eyeFeatures.isBlinking
            }
            .sorted { $0.elapsedSec < $1.elapsedSec }

        guard validFrames.count >= 12 else {
            return SmoothPursuitBuildResult(
                samples: [],
                estimatedLagMs: 0,
                anchorSampleCount: 0,
                pursuitSampleCount: 0,
                rejectedOutlierCount: 0,
                occupiedSpatialBins: 0
            )
        }

        // 1. Partition frames into settled stationary anchor frames (zero-lag) vs moving pursuit frames.
        //    Skip the first 100 ms of each micro-pause so deceleration/arrival lag never contaminates anchors.
        var anchorEntries: [(frame: RawPursuitFrame, anchorIndex: Int, target: CGPoint, feat: [Double])] = []
        var movingEntries: [(frame: RawPursuitFrame, feat: [Double])] = []

        for f in validFrames {
            let feat = f.observation.buildFeatureVector()
            guard feat.allSatisfy(\.isFinite) else { continue }
            let st = trajectory.state(at: f.elapsedSec)
            if st.isPaused, let aIdx = st.pauseAnchorIndex {
                // Guarantee the dot has ALREADY been stationary at this anchor for >= 170ms
                // (or >= 80ms for initial center anchor 0 where eyes already rest during warmup)
                // so arrival deceleration lag never contaminates stationary anchors.
                let isSettled = (aIdx == 0)
                    ? (f.elapsedSec >= 0.08)
                    : (trajectory.state(at: max(0.0, f.elapsedSec - 0.17)).pauseAnchorIndex == aIdx)
                if isSettled {
                    anchorEntries.append((f, aIdx, st.point, feat))
                }
            } else if f.elapsedSec >= 0.20 && f.elapsedSec <= trajectory.totalDuration {
                movingEntries.append((f, feat))
            }
        }

        // 2. Auto-estimate exact total lag Δt* in [0, 240 ms] (20 ms coarse sweep + 10 ms fine polish).
        let compactExtractor: (GazeObservation) -> [Double] = { obs in
            let ny = obs.neural.yawDeg / 35.0
            let np = obs.neural.pitchDeg / 35.0
            let ty = obs.neural.trYawDeg / 35.0
            let tp = obs.neural.trPitchDeg / 35.0
            let vx = 0.5 * Double(obs.eyeFeatures.leftVisionPupilOffset.x + obs.eyeFeatures.rightVisionPupilOffset.x)
            let vy = 0.5 * Double(obs.eyeFeatures.leftVisionPupilOffset.y + obs.eyeFeatures.rightVisionPupilOffset.y)
            let distCM = max(25.0, min(130.0, obs.headPose.estimatedDistanceCM))
            let rx = (obs.neural.rayScreenXCM != 0.0 || obs.neural.rayScreenYCM != 0.0)
                ? obs.neural.rayScreenXCM / 20.0
                : distCM * tan(max(-1.1, min(1.1, obs.neural.yawDeg * .pi / 180.0))) / 20.0
            let ry = (obs.neural.rayScreenXCM != 0.0 || obs.neural.rayScreenYCM != 0.0)
                ? obs.neural.rayScreenYCM / 20.0
                : distCM * tan(max(-1.1, min(1.1, -obs.neural.pitchDeg * .pi / 180.0))) / 20.0
            return [1.0, vx, vy, ny, np, ty, tp, rx, ry]
        }

        let distinctAnchors = Set(anchorEntries.map(\.anchorIndex))
        let anchorCompactModel: (wx: [Double], wy: [Double])? = {
            guard distinctAnchors.count >= 4, anchorEntries.count >= 12 else { return nil }
            let xs = anchorEntries.map { compactExtractor($0.frame.observation) }
            let tx = anchorEntries.map { Double($0.target.x) }
            let ty = anchorEntries.map { Double($0.target.y) }
            return fitSmallRidge(X: xs, tx: tx, ty: ty, lambda: 0.35)
        }()

        let movingCompactX = movingEntries.map { compactExtractor($0.frame.observation) }

        func lagLoss(for lagSec: TimeInterval) -> Double {
            guard !movingEntries.isEmpty else { return 0.0 }
            let movingTargets: [CGPoint] = movingEntries.map {
                trajectory.state(at: max(0.0, $0.frame.elapsedSec - lagSec)).point
            }

            let model: (wx: [Double], wy: [Double])
            if let anchorModel = anchorCompactModel {
                model = anchorModel
            } else {
                // Fallback if anchors were sparse: self-consistent bidirectional regression residual!
                guard let selfModel = fitSmallRidge(
                    X: movingCompactX,
                    tx: movingTargets.map { Double($0.x) },
                    ty: movingTargets.map { Double($0.y) },
                    lambda: 0.5
                ) else { return Double.greatestFiniteMagnitude }
                model = selfModel
            }

            // Robust Huber loss (delta = 0.06 normalized screen units) prevents distracted glances from skewing lag.
            let delta = 0.06
            var loss = 0.0
            for i in 0..<movingEntries.count {
                let px = dot(movingCompactX[i], model.wx)
                let py = dot(movingCompactX[i], model.wy)
                let e = hypot(px - Double(movingTargets[i].x), py - Double(movingTargets[i].y))
                if e <= delta {
                    loss += 0.5 * e * e
                } else {
                    loss += delta * (e - 0.5 * delta)
                }
            }
            return loss / Double(movingEntries.count)
        }

        var bestLag: TimeInterval = 0.08
        if movingEntries.count >= 15 {
            var bestLoss = Double.greatestFiniteMagnitude
            // Coarse sweep 0...240 ms in 20 ms steps
            for step in 0...12 {
                let candidate = Double(step) * 0.020
                let l = lagLoss(for: candidate)
                if l < bestLoss {
                    bestLoss = l
                    bestLag = candidate
                }
            }
            // Fine 10 ms polish around coarse optimum
            for delta in [-0.010, 0.010] {
                let candidate = max(0.0, min(0.250, bestLag + delta))
                let l = lagLoss(for: candidate)
                if l < bestLoss {
                    bestLoss = l
                    bestLag = candidate
                }
            }
        } else {
            bestLag = 0.0
        }

        // 3. Apply lag compensation to moving frames and reject catch-up saccade / glance outliers.
        var lagAlignedMoving: [(frame: RawPursuitFrame, target: CGPoint, feat: [Double], compact: [Double])] = []
        lagAlignedMoving.reserveCapacity(movingEntries.count)
        for (idx, item) in movingEntries.enumerated() {
            let alignedT = max(0.0, item.frame.elapsedSec - bestLag)
            let alignedState = trajectory.state(at: alignedT)
            // If lag pushed this frame back into a pause, skip double-counting it as moving.
            if alignedState.isPaused { continue }
            lagAlignedMoving.append((item.frame, alignedState.point, item.feat, movingCompactX[idx]))
        }

        // Fit combined low-degree smooth predictor (anchors + lag-aligned pursuit) for robust outlier gating.
        var allCompactX: [[Double]] = anchorEntries.map { compactExtractor($0.frame.observation) }
        var allCompactTX: [Double] = anchorEntries.map { Double($0.target.x) }
        var allCompactTY: [Double] = anchorEntries.map { Double($0.target.y) }
        for m in lagAlignedMoving {
            allCompactX.append(m.compact)
            allCompactTX.append(Double(m.target.x))
            allCompactTY.append(Double(m.target.y))
        }

        var acceptedMoving = lagAlignedMoving
        var rejectedCount = 0
        if lagAlignedMoving.count >= 20,
           let gateModel = fitSmallRidge(X: allCompactX, tx: allCompactTX, ty: allCompactTY, lambda: 0.35) {
            let residuals: [Double] = lagAlignedMoving.map { m in
                let px = dot(m.compact, gateModel.wx)
                let py = dot(m.compact, gateModel.wy)
                return hypot(px - Double(m.target.x), py - Double(m.target.y))
            }
            let sortedRes = residuals.sorted()
            let med = sortedRes[sortedRes.count / 2]
            let absDevs = residuals.map { abs($0 - med) }.sorted()
            let mad = max(0.012, absDevs[absDevs.count / 2] * 1.4826)
            let threshold = max(0.075, med + 2.6 * mad)

            // Cap drops at <= 25% of moving frames so genuine edge curvature is never over-trimmed.
            let maxDrops = max(1, Int(Double(lagAlignedMoving.count) * 0.25))
            let outlierIdxs = residuals.enumerated()
                .filter { $0.element > threshold }
                .sorted { $0.element > $1.element }
                .prefix(maxDrops)
                .map(\.offset)
            let dropSet = Set(outlierIdxs)
            rejectedCount = dropSet.count
            acceptedMoving = lagAlignedMoving.enumerated().compactMap { dropSet.contains($0.offset) ? nil : $0.element }
        }

        // 4. Build spatially balanced CalibrationSamples:
        //    - Anchors: up to 10 evenly-spaced settled frames per anchor (weight ~1.4 each, total ~11-14 per anchor).
        //    - Pursuit: binned into 5x5 spatial cells; each occupied cell keeps up to 12 evenly-spaced frames
        //      whose total weight equals ~10.0 (balanced cleanly with anchors regardless of local speed or FPS!).
        var outSamples: [CalibrationSample] = []

        var anchorsByIdx: [Int: [(frame: RawPursuitFrame, target: CGPoint, feat: [Double])]] = [:]
        for a in anchorEntries {
            anchorsByIdx[a.anchorIndex, default: []].append((a.frame, a.target, a.feat))
        }
        var anchorCount = 0
        for aIdx in anchorsByIdx.keys.sorted() {
            let list = evenSubsample(anchorsByIdx[aIdx] ?? [], maxCount: 10)
            let perFrameW = list.isEmpty ? 1.4 : min(1.8, 12.0 / Double(list.count))
            for item in list {
                outSamples.append(CalibrationSample(
                    timestamp: item.frame.observation.timestamp,
                    features: item.feat,
                    poseVector: item.frame.observation.poseVector,
                    targetNorm: item.target,
                    weight: perFrameW,
                    source: .explicitDot,
                    groupID: "anchor_\(aIdx)"
                ))
                anchorCount += 1
            }
        }

        var bins: [String: [(frame: RawPursuitFrame, target: CGPoint, feat: [Double])]] = [:]
        for m in acceptedMoving {
            let bx = max(0, min(4, Int(Double(m.target.x) * 5.0)))
            let yVal = Double(m.target.y)
            // Dedicated fine vertical binning at the top edge:
            //   band 0: Menu Bar band (y < 0.055) -> never diluted by lower rows!
            //   band 1: Upper Toolbar band (0.055 ..< 0.22)
            //   band 2: Upper-mid (0.22 ..< 0.42)
            //   band 3: Center (0.42 ..< 0.62)
            //   band 4: Lower-mid (0.62 ..< 0.82)
            //   band 5: Bottom Dock band (y >= 0.82)
            let by: Int = {
                if yVal < 0.055 { return 0 }
                if yVal < 0.220 { return 1 }
                if yVal < 0.420 { return 2 }
                if yVal < 0.620 { return 3 }
                if yVal < 0.820 { return 4 }
                return 5
            }()
            let key = "pursuit_\(by)_\(bx)"
            bins[key, default: []].append((m.frame, m.target, m.feat))
        }
        var pursuitCount = 0
        for key in bins.keys.sorted() {
            let list = evenSubsample(bins[key] ?? [], maxCount: 12)
            // Equal spatial weight per zone (~10.5 total per bin; slightly boosted ~12.0 for Menu Bar band 0
            // so the steep top-bezel optics near the webcam get crisp weight without extrapolating!).
            let isMenuBarBand = key.hasPrefix("pursuit_0_")
            let binBudget = isMenuBarBand ? 12.0 : 10.5
            let perFrameW = list.isEmpty ? 0.90 : min(1.5, binBudget / Double(list.count))
            for item in list {
                outSamples.append(CalibrationSample(
                    timestamp: item.frame.observation.timestamp,
                    features: item.feat,
                    poseVector: item.frame.observation.poseVector,
                    targetNorm: item.target,
                    weight: perFrameW,
                    source: .smoothPursuit,
                    groupID: key
                ))
                pursuitCount += 1
            }
        }

        return SmoothPursuitBuildResult(
            samples: outSamples,
            estimatedLagMs: bestLag * 1000.0,
            anchorSampleCount: anchorCount,
            pursuitSampleCount: pursuitCount,
            rejectedOutlierCount: rejectedCount,
            occupiedSpatialBins: bins.count
        )
    }

    // MARK: - Helpers

    private static func evenSubsample<T>(_ items: [T], maxCount: Int) -> [T] {
        guard items.count > maxCount, maxCount > 0 else { return items }
        if maxCount == 1 { return [items[items.count / 2]] }
        var out: [T] = []
        out.reserveCapacity(maxCount)
        let step = Double(items.count - 1) / Double(maxCount - 1)
        for i in 0..<maxCount {
            let idx = min(items.count - 1, Int((Double(i) * step).rounded()))
            out.append(items[idx])
        }
        return out
    }

    private static func dot(_ a: [Double], _ b: [Double]) -> Double {
        var s = 0.0
        for i in 0..<min(a.count, b.count) { s += a[i] * b[i] }
        return s
    }

    private static func fitSmallRidge(
        X: [[Double]],
        tx: [Double],
        ty: [Double],
        lambda: Double
    ) -> (wx: [Double], wy: [Double])? {
        guard let first = X.first, !first.isEmpty, X.count == tx.count, X.count == ty.count else { return nil }
        let d = first.count
        var A = [Double](repeating: 0.0, count: d * d)
        var bx = [Double](repeating: 0.0, count: d)
        var by = [Double](repeating: 0.0, count: d)

        for i in 0..<X.count {
            let xi = X[i]
            guard xi.count == d else { continue }
            for r in 0..<d {
                let xir = xi[r]
                bx[r] += xir * tx[i]
                by[r] += xir * ty[i]
                let rowOff = r * d
                for c in r..<d {
                    A[rowOff + c] += xir * xi[c]
                }
            }
        }
        for r in 0..<d {
            A[r * d + r] += (r == 0 ? 1e-6 : lambda)
            for c in 0..<r {
                A[r * d + c] = A[c * d + r]
            }
        }

        // Cholesky SPD solve
        var L = [Double](repeating: 0.0, count: d * d)
        for i in 0..<d {
            for j in 0...i {
                var sum = A[i * d + j]
                for k in 0..<j { sum -= L[i * d + k] * L[j * d + k] }
                if i == j {
                    guard sum > 1e-12 else { return nil }
                    L[i * d + j] = sqrt(sum)
                } else {
                    L[i * d + j] = sum / L[j * d + j]
                }
            }
        }

        func solve(_ b: [Double]) -> [Double] {
            var y = [Double](repeating: 0.0, count: d)
            for i in 0..<d {
                var s = b[i]
                for k in 0..<i { s -= L[i * d + k] * y[k] }
                y[i] = s / L[i * d + i]
            }
            var x = [Double](repeating: 0.0, count: d)
            for i in stride(from: d - 1, through: 0, by: -1) {
                var s = y[i]
                for k in (i + 1)..<d { s -= L[k * d + i] * x[k] }
                x[i] = s / L[i * d + i]
            }
            return x
        }

        return (solve(bx), solve(by))
    }
}
