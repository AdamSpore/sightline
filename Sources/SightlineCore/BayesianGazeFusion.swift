import Foundation
import CoreGraphics

/// Screen-Content-Aware Bayesian Gaze Fusion Engine:
/// 1. Evaluates posterior P(T_i | z_cam, Sigma, S, dS, H) over candidate UI & saliency targets.
/// 2. Uses Fitts'-law center-peaking inside UI boxes (V2P, arXiv:2508.13634).
/// 3. Includes an explicit background/blank-space hypothesis T_empty so it NEVER hallucinates
///    a snap when the user is staring at empty space.
/// 4. Caps prior pull strictly to <= maxPullSigma * sigma from the raw webcam observation.
/// 5. Uses Schmitt-trigger hysteresis, 2-frame target-switch confirmation, and smooth pull easing
///    to completely eliminate neurotic target flickering and jump discontinuities.
/// 6. Implements Carr-style reading-line vertical-drift correction during left-to-right reading sweeps.
public final class BayesianGazeFusion: @unchecked Sendable {
    private let lock = NSLock()

    private var _maxPullSigma: Double = 1.50
    private var _backgroundPriorWeight: Double = 0.85
    private var _minSnapPosterior: Double = 0.48
    private var _keepLockPosterior: Double = 0.28
    private var _hysteresisBoost: Double = 1.70
    private var _pullSmoothingTau: Double = 0.060

    /// Maximum pull distance as a multiple of calibrated webcam sigma (prevents aggressive hallucination).
    public var maxPullSigma: Double {
        get { lock.withLock { _maxPullSigma } }
        set { lock.withLock { _maxPullSigma = newValue } }
    }
    /// Prior weight of the explicit "blank space / off-target" hypothesis.
    public var backgroundPriorWeight: Double {
        get { lock.withLock { _backgroundPriorWeight } }
        set { lock.withLock { _backgroundPriorWeight = newValue } }
    }
    /// Posterior probability required to enter lock on a new target.
    public var minSnapPosterior: Double {
        get { lock.withLock { _minSnapPosterior } }
        set { lock.withLock { _minSnapPosterior = newValue } }
    }
    /// Lower posterior threshold to maintain an existing lock (Schmitt trigger prevents boundary flicker).
    public var keepLockPosterior: Double {
        get { lock.withLock { _keepLockPosterior } }
        set { lock.withLock { _keepLockPosterior = newValue } }
    }
    /// Hysteresis boost for keeping the currently locked target.
    public var hysteresisBoost: Double {
        get { lock.withLock { _hysteresisBoost } }
        set { lock.withLock { _hysteresisBoost = newValue } }
    }
    /// Time constant (seconds) for smoothly easing the fused pull offset (eliminates jump teleports).
    public var pullSmoothingTau: Double {
        get { lock.withLock { _pullSmoothingTau } }
        set { lock.withLock { _pullSmoothingTau = newValue } }
    }

    private var lockedTarget: ScreenTarget?
    private var lastTopCandidates: [ScreenTarget] = []
    private var lastSnapConfidence: Double = 0
    private var pendingSwitchID: String?
    private var pendingSwitchFrames: Int = 0
    private var pendingDropFrames: Int = 0

    private var smoothedPullX: Double = 0
    private var smoothedPullY: Double = 0
    private var lastTimestamp: TimeInterval?

    private var readingDriftHistory: [Double] = []
    private var currentReadingDriftPt: Double = 0

    // Progressive fixation-centroid accumulation: averages out single-frame webcam noise
    // during steady fixations and gently sharpens effective sigma over ~350 ms (reset on saccade).
    private var fixationFrames: Int = 0
    private var fixationMeanX: Double = 0
    private var fixationMeanY: Double = 0

    // Frozen top-3 candidate order while user is explicitly cycling via Option+Tab
    // so small frame-to-frame gaze jitter never re-orders candidates mid-cycle!
    private var frozenCycleIDs: [String] = []
    private var lastPresentedCandidateIDs: [String] = []
    private var lastSeenCycleOffset: Int = 0
    private var cycleInvalidated: Bool = false

    /// Returns true when the latest `fuse(...)` call invalidated an active Option+Tab cycle
    /// (e.g., gaze smoothly drifted to a different cluster or onto blank space without a ballistic saccade),
    /// allowing the engine to reset its stored `candidateCycleOffset` back to 0 in lockstep.
    public var isCycleInvalidated: Bool {
        lock.withLock { cycleInvalidated }
    }

    public init() {}

    public func reset() {
        lock.withLock {
            lockedTarget = nil
            lastTopCandidates.removeAll()
            lastSnapConfidence = 0
            pendingSwitchID = nil
            pendingSwitchFrames = 0
            pendingDropFrames = 0
            smoothedPullX = 0
            smoothedPullY = 0
            lastTimestamp = nil
            readingDriftHistory.removeAll()
            currentReadingDriftPt = 0
            fixationFrames = 0
            fixationMeanX = 0
            fixationMeanY = 0
            frozenCycleIDs.removeAll()
            lastPresentedCandidateIDs.removeAll()
            lastSeenCycleOffset = 0
            cycleInvalidated = false
        }
    }

    public func fuse(
        filteredRawPoint: CGPoint,
        sigmaX: Double,
        sigmaY: Double,
        motionState: EyeMotionState,
        isCalibrated: Bool,
        candidates: [ScreenTarget],
        cursorLocalPoint: CGPoint?,
        cursorRecentlyMoved: Bool,
        cursorVelocityPtPerSec: CGPoint = .zero,
        recentlyTyped: Bool = false,
        candidateCycleOffset: Int = 0,
        timestamp: TimeInterval,
        enableScreenFusion: Bool = true
    ) -> FusedGazeState {
        lock.withLock {
            // Never let a non-finite raw coordinate or sigma poison smoothed pull / fixation state.
            let sx = max(24.0, sigmaX.isFinite ? sigmaX : 65.0)
            let sy = max(28.0, sigmaY.isFinite ? sigmaY : 65.0)
            guard filteredRawPoint.x.isFinite && filteredRawPoint.y.isFinite && timestamp.isFinite else {
                return FusedGazeState(
                    timestamp: timestamp.isFinite ? timestamp : (lastTimestamp ?? 0),
                    filteredRawPoint: .zero,
                    fusedPoint: .zero,
                    sigmaX: sx,
                    sigmaY: sy,
                    motionState: .fixation,
                    snappedTarget: nil,
                    topCandidates: [],
                    snapConfidence: 0,
                    readingVerticalDriftPt: currentReadingDriftPt,
                    isCalibrated: isCalibrated
                )
            }

            let dt: Double
            if let prevT = lastTimestamp {
                dt = max(1.0 / 240.0, min(0.25, timestamp - prevT))
            } else {
                dt = 1.0 / 30.0
            }
            lastTimestamp = timestamp

            // Preserve locked target, topCandidates, and smooth pull across short natural blinks
            // so Option+Space, Option+Tab, cursor warp, and WebSocket consumers don't drop lock on blink!
            if motionState == .blink && enableScreenFusion {
                return FusedGazeState(
                    timestamp: timestamp,
                    filteredRawPoint: filteredRawPoint,
                    fusedPoint: CGPoint(
                        x: filteredRawPoint.x + CGFloat(smoothedPullX),
                        y: filteredRawPoint.y + CGFloat(smoothedPullY)
                    ),
                    sigmaX: sx,
                    sigmaY: sy,
                    motionState: .blink,
                    snappedTarget: lockedTarget,
                    topCandidates: lastTopCandidates,
                    snapConfidence: lastSnapConfidence,
                    readingVerticalDriftPt: currentReadingDriftPt,
                    isCalibrated: isCalibrated
                )
            }

            guard enableScreenFusion, !candidates.isEmpty, motionState != .saccade, motionState != .blink else {
                if motionState == .saccade || !enableScreenFusion || candidates.isEmpty {
                    lockedTarget = nil
                    lastTopCandidates.removeAll()
                    lastSnapConfidence = 0
                    pendingSwitchID = nil
                    pendingSwitchFrames = 0
                    pendingDropFrames = 0
                    smoothedPullX = 0
                    smoothedPullY = 0
                    fixationFrames = 0
                    frozenCycleIDs.removeAll()
                    lastPresentedCandidateIDs.removeAll()
                    cycleInvalidated = true
                }
                return FusedGazeState(
                    timestamp: timestamp,
                    filteredRawPoint: filteredRawPoint,
                    fusedPoint: filteredRawPoint,
                    sigmaX: sx,
                    sigmaY: sy,
                    motionState: motionState,
                    snappedTarget: nil,
                    topCandidates: [],
                    snapConfidence: 0,
                    readingVerticalDriftPt: currentReadingDriftPt,
                    isCalibrated: isCalibrated
                )
            }

            // Progressive fixation sharpening: during a steady fixation, accumulate the running
            // gaze centroid and gently shrink effective uncertainty (~1/sqrt(1 + 0.14*N), down to ~0.63x)
            // so dense Chrome tabs and toolbar buttons resolve crisply as you hold gaze for 200-350 ms.
            var queryPoint = filteredRawPoint
            var evalSX = sx
            var evalSY = sy
            if motionState == .fixation {
                let rx = Double(filteredRawPoint.x)
                let ry = Double(filteredRawPoint.y)
                let meanSigma = 0.5 * (sx + sy)
                if fixationFrames == 0 || hypot(rx - fixationMeanX, ry - fixationMeanY) > meanSigma * 0.72 {
                    fixationFrames = 1
                    fixationMeanX = rx
                    fixationMeanY = ry
                } else {
                    fixationFrames = min(14, fixationFrames + 1)
                    let invN = 1.0 / Double(fixationFrames)
                    fixationMeanX += invN * (rx - fixationMeanX)
                    fixationMeanY += invN * (ry - fixationMeanY)
                }
                if fixationFrames >= 3 {
                    let centroidBlend = min(0.62, Double(fixationFrames - 2) * 0.09)
                    queryPoint = CGPoint(
                        x: CGFloat((1.0 - centroidBlend) * rx + centroidBlend * fixationMeanX),
                        y: CGFloat((1.0 - centroidBlend) * ry + centroidBlend * fixationMeanY)
                    )
                    let sharpen = 1.0 / sqrt(1.0 + 0.14 * Double(min(fixationFrames, 12) - 1))
                    evalSX = max(18.0, sx * sharpen)
                    evalSY = max(20.0, sy * sharpen)
                }
            } else {
                fixationFrames = 0
            }

            // Apply learned reading vertical drift during active reading sweeps;
            // clear stale history once drift decays back to zero so new paragraphs start fresh.
            if motionState == .readingSweep {
                queryPoint.y += CGFloat(currentReadingDriftPt)
            } else {
                currentReadingDriftPt *= 0.96
                if abs(currentReadingDriftPt) < 0.5 {
                    currentReadingDriftPt = 0
                    readingDriftHistory.removeAll()
                }
            }

            // Detect fresh Option+Tab press or wrap-back-to-0 transition cleanly.
            let wrappedBackToZero = (lastSeenCycleOffset > 0 && candidateCycleOffset == 0)
            let wrappedOriginID = wrappedBackToZero ? frozenCycleIDs.first : nil
            if candidateCycleOffset != lastSeenCycleOffset {
                lastSeenCycleOffset = candidateCycleOffset
                cycleInvalidated = false
            }
            if candidateCycleOffset == 0 {
                cycleInvalidated = false
            }

            // Check whether fine-grained Accessibility UI elements exist nearby; if so, strongly
            // subordinate coarse ScreenCaptureKit saliency grid boxes so real UI controls always win.
            let hasNearbyAXTarget = candidates.contains { t in
                guard t.kind != .visualSaliencyPeak && t.kind != .motionTransient else { return false }
                let r = t.frame
                guard !r.isNull, !r.isInfinite,
                      r.origin.x.isFinite, r.origin.y.isFinite,
                      r.width.isFinite, r.height.isFinite,
                      r.width >= 0, r.height >= 0 else { return false }
                let cx = min(max(queryPoint.x, r.minX), r.maxX)
                let cy = min(max(queryPoint.y, r.minY), r.maxY)
                let d = hypot(Double(queryPoint.x - cx) / evalSX, Double(queryPoint.y - cy) / evalSY)
                return d.isFinite && d < 1.85
            }

            // Evaluate unnormalized posteriors for each candidate inside 2.5 sigma.
            // Keep hysteresis-free `baseWeight` separate from `weight` so Option+Tab candidate ordering
            // never flips when hysteresis is active or released!
            var scores: [(target: ScreenTarget, weight: Double, baseWeight: Double, targetPoint: CGPoint)] = []
            scores.reserveCapacity(candidates.count)
            let previousID = lockedTarget?.id
            let activeCycleCheck = (candidateCycleOffset > 0 && !cycleInvalidated)

            for target in candidates {
                let rect = target.frame
                guard !rect.isNull, !rect.isInfinite,
                      rect.origin.x.isFinite, rect.origin.y.isFinite,
                      rect.width.isFinite, rect.height.isFinite,
                      rect.width >= 0, rect.height >= 0,
                      target.basePrior.isFinite, target.dynamicBoost.isFinite else { continue }

                let clampedX = min(max(queryPoint.x, rect.minX), rect.maxX)
                let clampedY = min(max(queryPoint.y, rect.minY), rect.maxY)
                let boxDX = Double(queryPoint.x - clampedX)
                let boxDY = Double(queryPoint.y - clampedY)

                let centerDX = Double(queryPoint.x - rect.midX)
                let centerDY = Double(queryPoint.y - rect.midY)

                // Reject targets far outside the webcam's uncertainty cone (strictly guarding NaN!).
                let edgeMahal = hypot(boxDX / evalSX, boxDY / evalSY)
                guard edgeMahal.isFinite && edgeMahal <= 2.5 else { continue }

                // Combined box + subtle center-peaking Gaussian log-likelihood (V2P inspired).
                let effDX = boxDX + 0.18 * (centerDX - boxDX)
                let effDY = boxDY + 0.18 * (centerDY - boxDY)
                let lineSY = (motionState == .readingSweep && target.kind == .textLine) ? min(evalSY, 24.0) : evalSY
                let logLikelihood = -0.5 * ((effDX * effDX) / (evalSX * evalSX) + (effDY * effDY) / (lineSY * lineSY))

                var prior = max(0.05, target.basePrior + target.dynamicBoost)
                // Specificity bonus: prefer crisp individual buttons/icons/links over huge enclosing rows/cards.
                let area = max(100.0, Double(rect.width * rect.height))
                prior *= (1.0 + 0.35 / (1.0 + area / 12_000.0))

                if hasNearbyAXTarget && target.kind == .visualSaliencyPeak {
                    prior *= 0.15
                }
                if motionState == .readingSweep && target.kind == .textLine {
                    prior *= 1.55
                }
                if recentlyTyped && target.id.hasPrefix("ax-caret-") {
                    prior *= 1.65
                }
                if cursorRecentlyMoved, let cur = cursorLocalPoint {
                    if rect.insetBy(dx: -8, dy: -8).contains(cur) {
                        prior *= 1.32
                    } else {
                        let curDist = hypot(Double(cur.x - rect.midX), Double(cur.y - rect.midY))
                        if curDist < 120.0 {
                            prior *= 1.22
                        }
                    }

                    // "User See, User Point" cursor-trajectory directional cone boost:
                    // when the user is actively moving the pointer toward a control, boost targets
                    // lying inside the forward ~44 deg cone ahead of the cursor trajectory.
                    let speed = hypot(Double(cursorVelocityPtPerSec.x), Double(cursorVelocityPtPerSec.y))
                    if speed > 45.0 {
                        let vx = Double(cursorVelocityPtPerSec.x) / speed
                        let vy = Double(cursorVelocityPtPerSec.y) / speed
                        let toX = Double(rect.midX - cur.x)
                        let toY = Double(rect.midY - cur.y)
                        let dist = hypot(toX, toY)
                        if dist > 12.0 && dist < 300.0 {
                            let cosAngle = (toX * vx + toY * vy) / dist
                            if cosAngle > 0.72 {
                                let falloff = max(0.25, 1.0 - dist / 340.0)
                                prior *= (1.0 + 0.42 * cosAngle * falloff)
                            }
                        }
                    }
                }
                let likelihood = exp(logLikelihood)
                let baseWeight = prior * likelihood
                guard baseWeight.isFinite else { continue }
                let hystMult = (target.id == previousID && !activeCycleCheck) ? _hysteresisBoost : 1.0
                let unnormWeight = baseWeight * hystMult
                let anchorPt: CGPoint
                if target.kind == .textLine && rect.width > 160 {
                    anchorPt = CGPoint(x: clampedX, y: rect.midY)
                } else {
                    anchorPt = CGPoint(x: rect.midX, y: rect.midY)
                }
                scores.append((target, unnormWeight, baseWeight, anchorPt))
            }

            // Explicit background / blank-space hypothesis T_empty:
            let bgWeight = _backgroundPriorWeight * 0.70
            let totalWeight = bgWeight + scores.reduce(0.0) { $0 + $1.weight }

            let sortedScores = scores.sorted(by: { $0.weight > $1.weight })
            guard let best = sortedScores.first else {
                // No candidates anywhere inside 2.5 sigma -> drop lock immediately (zero blank-space hallucination!).
                lockedTarget = nil
                lastTopCandidates.removeAll()
                lastSnapConfidence = 0
                pendingSwitchID = nil
                pendingSwitchFrames = 0
                pendingDropFrames = 0
                smoothedPullX = 0
                smoothedPullY = 0
                frozenCycleIDs.removeAll()
                lastPresentedCandidateIDs.removeAll()
                cycleInvalidated = true
                return FusedGazeState(
                    timestamp: timestamp,
                    filteredRawPoint: filteredRawPoint,
                    fusedPoint: filteredRawPoint,
                    sigmaX: evalSX,
                    sigmaY: evalSY,
                    motionState: motionState,
                    snappedTarget: nil,
                    topCandidates: [],
                    snapConfidence: 0,
                    readingVerticalDriftPt: currentReadingDriftPt,
                    isCalibrated: isCalibrated
                )
            }

            // Collect up to 3 credible nearby UI candidates ranked strictly by hysteresis-free `baseWeight`
            // (excluding coarse ScreenCaptureKit saliency boxes whenever real Accessibility controls exist).
            let baseSorted = scores.sorted(by: { $0.baseWeight > $1.baseWeight })
            let filteredForCycle = baseSorted.filter { entry in
                if hasNearbyAXTarget && entry.target.kind == .visualSaliencyPeak { return false }
                return entry.baseWeight > bgWeight * 0.40
            }
            var topEntries = Array((filteredForCycle.isEmpty ? baseSorted : filteredForCycle).prefix(3))

            // When user is actively cycling via Option+Tab, preserve the frozen candidate list order;
            // if the user smoothly shifts gaze to a different cluster where < 2 frozen IDs remain,
            // exit cycling cleanly so the primary gazed control wins instead of a 2nd-best control!
            if candidateCycleOffset == 0 || cycleInvalidated {
                frozenCycleIDs.removeAll()
            } else {
                if frozenCycleIDs.isEmpty {
                    let seeded = lastPresentedCandidateIDs.compactMap { id in
                        scores.first(where: { $0.target.id == id })
                    }
                    if seeded.count >= 2 {
                        topEntries = seeded
                        frozenCycleIDs = seeded.map(\.target.id)
                    } else {
                        frozenCycleIDs = topEntries.map(\.target.id)
                    }
                } else {
                    let reordered = frozenCycleIDs.compactMap { id in
                        scores.first(where: { $0.target.id == id })
                    }
                    if reordered.count >= 2 {
                        topEntries = reordered
                    } else {
                        frozenCycleIDs.removeAll()
                        cycleInvalidated = true
                    }
                }
            }
            let effectiveCycleOffset = cycleInvalidated ? 0 : candidateCycleOffset
            var topCandidateTargets = topEntries.map(\.target)

            let bestPosterior = best.weight / max(1e-9, totalWeight)
            let foregroundProb = 1.0 - (bgWeight / max(1e-9, totalWeight))
            // Compare winner directly against blank-space hypothesis so dense toolbars/web pages
            // (with 15+ nearby buttons sharing softmax mass) still snap cleanly onto the winning control.
            let targetVsBg = best.weight / max(1e-9, best.weight + bgWeight)
            let beatsBackground = best.weight > bgWeight * 1.08 && foregroundProb >= 0.56

            // Determine winning target with Schmitt-trigger hysteresis & 2-frame switch confirmation
            // (or immediate candidate selection when the user explicitly cycles via Option+Tab).
            let activeEntry: (target: ScreenTarget, posterior: Double, vsBg: Double, targetPoint: CGPoint)?
            let canEngageCycle = (lockedTarget != nil)
                ? (bestPosterior >= _keepLockPosterior || beatsBackground)
                : (bestPosterior >= _minSnapPosterior || beatsBackground)

            if effectiveCycleOffset > 0 && topEntries.count > 1 && canEngageCycle {
                let idx = effectiveCycleOffset % topEntries.count
                let chosen = topEntries[idx]
                let chosenPost = chosen.weight / max(1e-9, totalWeight)
                let chosenVsBg = chosen.weight / max(1e-9, chosen.weight + bgWeight)
                pendingSwitchID = nil
                pendingSwitchFrames = 0
                pendingDropFrames = 0
                activeEntry = (chosen.target, chosenPost, chosenVsBg, chosen.targetPoint)
            } else if let originID = wrappedOriginID,
                      let originScore = scores.first(where: { $0.target.id == originID }),
                      canEngageCycle {
                // Cycling wrapped cleanly back to 1/N: return directly to index-0 origin candidate!
                let originPost = originScore.weight / max(1e-9, totalWeight)
                let originVsBg = originScore.weight / max(1e-9, originScore.weight + bgWeight)
                pendingSwitchID = nil
                pendingSwitchFrames = 0
                pendingDropFrames = 0
                activeEntry = (originScore.target, originPost, originVsBg, originScore.targetPoint)
            } else if let prev = lockedTarget, let prevScore = scores.first(where: { $0.target.id == prev.id }) {
                let prevPosterior = prevScore.weight / max(1e-9, totalWeight)
                let prevVsBg = prevScore.weight / max(1e-9, prevScore.weight + bgWeight)
                let prevStillValid = prevPosterior >= _keepLockPosterior || prevScore.weight > bgWeight * 0.85
                if best.target.id == prev.id {
                    pendingSwitchID = nil
                    pendingSwitchFrames = 0
                    if prevStillValid || beatsBackground {
                        pendingDropFrames = 0
                        activeEntry = (best.target, bestPosterior, targetVsBg, best.targetPoint)
                    } else {
                        pendingDropFrames += 1
                        if pendingDropFrames >= 2 {
                            activeEntry = nil
                        } else {
                            activeEntry = (prevScore.target, prevPosterior, prevVsBg, prevScore.targetPoint)
                        }
                    }
                } else if bestPosterior >= _minSnapPosterior || beatsBackground {
                    // Candidate B beat currently locked A: confirm for 2 frames before switching
                    // so transient 1-frame fluctuations between adjacent buttons never flicker.
                    if pendingSwitchID == best.target.id {
                        pendingSwitchFrames += 1
                    } else {
                        pendingSwitchID = best.target.id
                        pendingSwitchFrames = 1
                    }
                    if pendingSwitchFrames >= 2 || best.weight > prevScore.weight * 1.8 {
                        pendingSwitchID = nil
                        pendingSwitchFrames = 0
                        pendingDropFrames = 0
                        activeEntry = (best.target, bestPosterior, targetVsBg, best.targetPoint)
                    } else {
                        activeEntry = (prevScore.target, prevPosterior, prevVsBg, prevScore.targetPoint)
                    }
                } else if prevStillValid {
                    pendingSwitchID = nil
                    pendingSwitchFrames = 0
                    pendingDropFrames = 0
                    activeEntry = (prevScore.target, prevPosterior, prevVsBg, prevScore.targetPoint)
                } else {
                    pendingDropFrames += 1
                    activeEntry = pendingDropFrames >= 2 ? nil : (prevScore.target, prevPosterior, prevVsBg, prevScore.targetPoint)
                }
            } else {
                // Currently unlocked: require clean entry threshold (prevent hallucinated snaps).
                pendingSwitchID = nil
                pendingSwitchFrames = 0
                pendingDropFrames = 0
                if bestPosterior >= _minSnapPosterior || beatsBackground {
                    activeEntry = (best.target, bestPosterior, targetVsBg, best.targetPoint)
                } else {
                    activeEntry = nil
                }
            }

            guard let winner = activeEntry else {
                lockedTarget = nil
                lastTopCandidates = topCandidateTargets
                lastSnapConfidence = bestPosterior
                frozenCycleIDs.removeAll()
                lastPresentedCandidateIDs.removeAll()
                cycleInvalidated = true
                // Smoothly decay any residual pull back to raw point.
                let decay = exp(-dt / max(0.02, _pullSmoothingTau))
                smoothedPullX *= decay
                smoothedPullY *= decay
                if hypot(smoothedPullX, smoothedPullY) < 0.5 {
                    smoothedPullX = 0
                    smoothedPullY = 0
                }
                return FusedGazeState(
                    timestamp: timestamp,
                    filteredRawPoint: filteredRawPoint,
                    fusedPoint: CGPoint(
                        x: filteredRawPoint.x + CGFloat(smoothedPullX),
                        y: filteredRawPoint.y + CGFloat(smoothedPullY)
                    ),
                    sigmaX: evalSX,
                    sigmaY: evalSY,
                    motionState: motionState,
                    snappedTarget: nil,
                    topCandidates: topCandidateTargets,
                    snapConfidence: bestPosterior,
                    readingVerticalDriftPt: currentReadingDriftPt,
                    isCalibrated: isCalibrated
                )
            }

            let switchedNew = (lockedTarget?.id != winner.target.id)
            lockedTarget = winner.target

            // Maintain the Option+Tab index-0 invariant when not cycling: the currently snapped/highlighted
            // control must always occupy index 0 of `topCandidateTargets` so the HUD pill (`1/N`) matches
            // reality and pressing Option+Tab once always advances to a distinct second candidate.
            if effectiveCycleOffset == 0 {
                if let existingIdx = topCandidateTargets.firstIndex(where: { $0.id == winner.target.id }) {
                    if existingIdx != 0 {
                        let moved = topCandidateTargets.remove(at: existingIdx)
                        topCandidateTargets.insert(moved, at: 0)
                    }
                } else {
                    topCandidateTargets.insert(winner.target, at: 0)
                    if topCandidateTargets.count > 3 {
                        topCandidateTargets.removeLast(topCandidateTargets.count - 3)
                    }
                }
                lastPresentedCandidateIDs = topCandidateTargets.map(\.id)
            }

            // Update Carr-style reading vertical drift estimate when locked onto a textLine during reading.
            if motionState == .readingSweep && winner.target.kind == .textLine {
                let obsDriftY = Double(winner.target.frame.midY - filteredRawPoint.y)
                if abs(obsDriftY) < sy * 1.6 {
                    readingDriftHistory.append(obsDriftY)
                    if readingDriftHistory.count > 15 {
                        readingDriftHistory.removeFirst()
                    }
                    let sorted = readingDriftHistory.sorted()
                    currentReadingDriftPt = sorted[sorted.count / 2]
                }
            }

            // Desired pull toward snapped target anchor: use winner-vs-background dominance so dense
            // UI toolbars snap decisively onto the winning control while respecting maxPullSigma.
            let displayConf = max(winner.posterior, 0.5 * (winner.posterior + winner.vsBg))
            let blend = min(0.95, max(0.55, winner.vsBg))
            var targetDX = Double(winner.targetPoint.x - filteredRawPoint.x) * blend
            var targetDY = Double(winner.targetPoint.y - filteredRawPoint.y) * blend
            let pullMahal = hypot(targetDX / sx, targetDY / sy)
            if pullMahal > _maxPullSigma {
                let scale = _maxPullSigma / pullMahal
                targetDX *= scale
                targetDY *= scale
            }

            // Smooth pull transition so acquiring/switching a target glides cleanly instead of teleporting.
            let easeAlpha: Double
            if switchedNew && dt > 0.20 {
                easeAlpha = 1.0
            } else {
                easeAlpha = 1.0 - exp(-dt / max(0.02, _pullSmoothingTau))
            }
            smoothedPullX += easeAlpha * (targetDX - smoothedPullX)
            smoothedPullY += easeAlpha * (targetDY - smoothedPullY)

            // Enforce strict maxPullSigma cap on the smoothed pull as well.
            let smoothMahal = hypot(smoothedPullX / sx, smoothedPullY / sy)
            if smoothMahal > _maxPullSigma {
                let scale = _maxPullSigma / smoothMahal
                smoothedPullX *= scale
                smoothedPullY *= scale
            }

            lastTopCandidates = topCandidateTargets
            lastSnapConfidence = displayConf

            let fusedPoint = CGPoint(
                x: filteredRawPoint.x + CGFloat(smoothedPullX),
                y: filteredRawPoint.y + CGFloat(smoothedPullY)
            )

            return FusedGazeState(
                timestamp: timestamp,
                filteredRawPoint: filteredRawPoint,
                fusedPoint: fusedPoint,
                sigmaX: evalSX,
                sigmaY: evalSY,
                motionState: motionState,
                snappedTarget: winner.target,
                topCandidates: topCandidateTargets,
                snapConfidence: displayConf,
                readingVerticalDriftPt: currentReadingDriftPt,
                isCalibrated: isCalibrated
            )
        }
    }
}
