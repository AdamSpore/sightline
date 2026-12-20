import Foundation
import CoreGraphics

/// Pose-robust, low-jitter personal gaze calibrator combining:
/// 1. Physical standardization floors on 6DoF head pose & position (prevents tiny calibration
///    head shifts from exploding 500x when the user moves their head afterward).
/// 2. Per-dot robust MAD outlier trimming across fixed calibration targets.
/// 3. Empirical Within-Fixation Noise-Covariance Regularization (Wiener / Errors-in-Variables Ridge):
///    measures exact frame-to-frame noise variance σ²_noise across repeated fixed-dot frames on
///    this user's webcam and penalizes noisy channels directly so they cannot inject jitter.
/// 4. Exact Leave-One-Dot-Out (Group) Cross-Validation auto-tuning with nested Post-Ridge Affine
///    Gain Debiasing (2-stage Relaxed Ridge eliminates systematic edge shrinkage toward center).
/// 5. True 3D geometric head-translation compensation (pinhole projection of post-calibration Δfx, Δfy)
///    plus instant 1-point drift recenter (Option+R) and Huber-gated pre-click self-calibration.
public final class PersonalCalibrator: @unchecked Sendable {
    private let lock = NSLock()

    public static let currentProfileVersion = 6

    public struct SavedProfile: Codable, Sendable {
        public let version: Int
        public let updatedAt: TimeInterval
        public let explicitSamples: [CalibrationSample]
        public let implicitSamples: [CalibrationSample]
    }

    private var explicitSamples: [CalibrationSample] = []
    private var implicitSamples: [CalibrationSample] = []

    // Fitted linear ridge weights for normalized screen X and Y in [0, 1].
    private var weightsX: [Double] = []
    private var weightsY: [Double] = []
    // Post-Ridge affine gain debiasing + LODO-CV-validated vertical cubic S-curve (eyelid nonlinearity).
    private var affineGainX: Double = 1.0
    private var affineBiasX: Double = 0.0
    private var affineGainY: Double = 1.0
    private var affineBiasY: Double = 0.0
    private var verticalCubicC2: Double = 0.0
    private var verticalCubicC3: Double = 0.0
    // Instant 1-point drift recenter offset in normalized display units (reset on full recalibration).
    private var driftOffsetNormX: Double = 0.0
    private var driftOffsetNormY: Double = 0.0
    // Feature standardization stats (mean / std with physical floors, index 0 = bias).
    private var featMean: [Double] = []
    private var featStd: [Double] = []
    // Pose manifold stats for Mahalanobis head-drift uncertainty & 3D translation compensation.
    private var poseMean: [Double] = []
    private var poseVar: [Double] = []

    // Honest Leave-One-Dot-Out (or LOO fallback) RMSE in normalized display units (lock-protected).
    private var _looRMSEX: Double = 0.045
    private var _looRMSEY: Double = 0.055
    private var _isFitted: Bool = false
    private var implicitAcceptedTotal: Int = 0

    public var looRMSEX: Double { lock.withLock { _looRMSEX } }
    public var looRMSEY: Double { lock.withLock { _looRMSEY } }
    public var isFitted: Bool { lock.withLock { _isFitted } }

    private let maxImplicitSamples = 160
    private let profileURL: URL
    private let ioQueue = DispatchQueue(label: "com.sightline.cal-io", qos: .utility)
    private var profileGeneration: UInt64 = 0

    public init(profileURL: URL? = nil) {
        if let custom = profileURL {
            self.profileURL = custom
        } else {
            let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
                ?? URL(fileURLWithPath: NSTemporaryDirectory())
            let dir = appSupport.appendingPathComponent("Sightline", isDirectory: true)
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            self.profileURL = dir.appendingPathComponent("calibration.json")
        }
    }

    public var explicitCount: Int {
        lock.withLock { explicitSamples.count }
    }

    public var implicitCount: Int {
        lock.withLock { implicitSamples.count }
    }

    public var currentDriftOffsetNorm: CGPoint {
        lock.withLock { CGPoint(x: driftOffsetNormX, y: driftOffsetNormY) }
    }

    public func resetDriftOffset() {
        lock.withLock {
            driftOffsetNormX = 0.0
            driftOffsetNormY = 0.0
        }
    }

    /// Instant 1-point drift recenter (e.g. Option+R while looking directly at the cursor):
    /// measures the residual offset between the current debiased + 3D-compensated prediction
    /// and a known screen anchor without discarding the full multi-point calibration.
    @discardableResult
    public func applyDriftRecenter(
        observation: GazeObservation,
        knownLocalPoint: CGPoint,
        display: DisplayMetrics
    ) -> Bool {
        guard !observation.eyeFeatures.isBlinking else { return false }
        let w = Double(display.frameTopLeft.width)
        let h = Double(display.frameTopLeft.height)
        guard w > 10, h > 10 else { return false }

        let targetX = Double(knownLocalPoint.x) / w
        let targetY = Double(knownLocalPoint.y) / h
        guard targetX >= 0.0, targetX <= 1.0, targetY >= 0.0, targetY <= 1.0 else { return false }

        return lock.withLock {
            guard _isFitted, !weightsX.isEmpty else { return false }
            let base = predictNormalizedBaseLocked(observation: observation, display: display)
            guard base.x.isFinite && base.y.isFinite else { return false }
            let dx = targetX - base.x
            let dy = targetY - base.y
            // Guard against accidental hotkeys when user was clearly looking elsewhere on screen.
            guard hypot(dx, dy) <= 0.28 else { return false }
            driftOffsetNormX = max(-0.18, min(0.18, dx))
            driftOffsetNormY = max(-0.18, min(0.18, dy))
            return true
        }
    }

    public func clearAll() {
        let gen: UInt64 = lock.withLock {
            profileGeneration &+= 1
            explicitSamples.removeAll()
            implicitSamples.removeAll()
            implicitAcceptedTotal = 0
            weightsX.removeAll()
            weightsY.removeAll()
            affineGainX = 1.0
            affineBiasX = 0.0
            affineGainY = 1.0
            affineBiasY = 0.0
            verticalCubicC2 = 0.0
            verticalCubicC3 = 0.0
            driftOffsetNormX = 0.0
            driftOffsetNormY = 0.0
            _isFitted = false
            return profileGeneration
        }
        let url = profileURL
        ioQueue.async { [weak self] in
            guard let self else { return }
            let stillCurrent = self.lock.withLock { self.profileGeneration == gen }
            if stillCurrent {
                try? FileManager.default.removeItem(at: url)
            }
        }
    }

    public func replaceExplicitSamples(_ samples: [CalibrationSample], keepImplicit: Bool = false) {
        let clean = samples.filter(Self.isFiniteSample)
        lock.withLock {
            profileGeneration &+= 1
            explicitSamples = trimOutliersByDotGroup(clean)
            if !keepImplicit {
                implicitSamples.removeAll()
                implicitAcceptedTotal = 0
            }
            driftOffsetNormX = 0.0
            driftOffsetNormY = 0.0
            refitLocked()
        }
        saveProfile()
    }

    /// Adds a single implicit ground-truth sample (e.g., pre-click gaze, Option+Space confirmed press,
    /// or steady active typing caret) with strict Huber / Mahalanobis outlier rejection so blind
    /// actions NEVER corrupt calibration.
    @discardableResult
    public func addImplicitSample(
        observation: GazeObservation,
        targetLocalPoint: CGPoint,
        display: DisplayMetrics,
        source: CalibrationSampleSource = .implicitClick,
        baseWeight: Double = 0.45,
        maxMahalanobis: Double = 2.8
    ) -> Bool {
        guard !observation.eyeFeatures.isBlinking else { return false }
        guard display.frameTopLeft.width > 10, display.frameTopLeft.height > 10 else { return false }

        let normPt = CGPoint(
            x: Double(targetLocalPoint.x / display.frameTopLeft.width),
            y: Double(targetLocalPoint.y / display.frameTopLeft.height)
        )
        guard normPt.x >= 0.0, normPt.x <= 1.0, normPt.y >= 0.0, normPt.y <= 1.0 else {
            return false
        }

        let rawFeats = observation.buildFeatureVector()
        let rawPose = observation.poseVector
        guard rawFeats.allSatisfy(\.isFinite), rawPose.allSatisfy(\.isFinite) else { return false }

        let (accepted, shouldSave): (Bool, Bool) = lock.withLock {
            let addedWeight: Double
            if _isFitted {
                let currentPred = predictLocked(observation: observation, display: display)
                let errX = Double(targetLocalPoint.x - currentPred.rawPoint.x)
                let errY = Double(targetLocalPoint.y - currentPred.rawPoint.y)
                let mahalanobis = hypot(errX / max(26.0, currentPred.sigmaX), errY / max(26.0, currentPred.sigmaY))
                let normErr = hypot(
                    errX / Double(display.frameTopLeft.width),
                    errY / Double(display.frameTopLeft.height)
                )
                // Reject obvious no-look clicks (> maxMahalanobis sigma or > 18% of screen diagonal).
                if !mahalanobis.isFinite || mahalanobis > maxMahalanobis || normErr > 0.18 {
                    return (false, false)
                }
                // Huber down-weighting for moderately noisy samples.
                let huberWeight = mahalanobis <= 1.35 ? baseWeight : (baseWeight * 1.35 / mahalanobis)
                addedWeight = huberWeight
                let sample = CalibrationSample(
                    timestamp: observation.timestamp,
                    features: rawFeats,
                    poseVector: rawPose,
                    targetNorm: normPt,
                    weight: huberWeight,
                    source: source
                )
                implicitSamples.append(sample)
            } else {
                // Before explicit calibration, collect conservative bootstrap clicks.
                addedWeight = 0.5
                let sample = CalibrationSample(
                    timestamp: observation.timestamp,
                    features: rawFeats,
                    poseVector: rawPose,
                    targetNorm: normPt,
                    weight: addedWeight,
                    source: source
                )
                implicitSamples.append(sample)
            }

            if implicitSamples.count > maxImplicitSamples {
                implicitSamples.removeFirst(implicitSamples.count - maxImplicitSamples)
            }
            implicitAcceptedTotal += 1
            profileGeneration &+= 1

            if explicitSamples.count >= 5 || implicitSamples.count >= 12 {
                // Decay manual Option+R drift offset gently in proportion to this click's weight share
                // so a handful of clicks never erase a recent recenter before refit absorbs it.
                let totalW = explicitSamples.reduce(0.0) { $0 + $1.weight } + implicitSamples.reduce(0.0) { $0 + $1.weight }
                let decay = max(0.88, 1.0 - addedWeight / max(5.0, totalW))
                driftOffsetNormX *= decay
                driftOffsetNormY *= decay
                refitLocked()
            }
            return (true, implicitAcceptedTotal % 5 == 0)
        }

        if accepted && shouldSave {
            saveProfile()
        }
        return accepted
    }

    public func predict(observation: GazeObservation, display: DisplayMetrics) -> CalibratedGaze {
        lock.withLock {
            predictLocked(observation: observation, display: display)
        }
    }

    private func predictLocked(observation: GazeObservation, display: DisplayMetrics) -> CalibratedGaze {
            let w = Double(display.frameTopLeft.width)
            let h = Double(display.frameTopLeft.height)

            guard _isFitted, !weightsX.isEmpty else {
                // Uncalibrated geometric fallback using physics-based 3D gaze-ray intersection (arXiv:2502.04074)
                // when available, else canonical laptop 3D gaze + viewing distance:
                let distCM = max(30.0, observation.headPose.estimatedDistanceCM)
                let screenWCM = max(20.0, Double(display.physicalSizeMM.width) / 10.0)
                let screenHCM = max(12.0, Double(display.physicalSizeMM.height) / 10.0)
                let xCM: Double
                let yCM: Double
                if observation.neural.rayScreenXCM != 0.0 || observation.neural.rayScreenYCM != 0.0 {
                    if observation.neural.hasTransformerModel &&
                        (observation.neural.trRayScreenXCM != 0.0 || observation.neural.trRayScreenYCM != 0.0) {
                        xCM = 0.55 * observation.neural.rayScreenXCM + 0.45 * observation.neural.trRayScreenXCM
                        yCM = 0.55 * observation.neural.rayScreenYCM + 0.45 * observation.neural.trRayScreenYCM
                    } else {
                        xCM = observation.neural.rayScreenXCM
                        yCM = observation.neural.rayScreenYCM
                    }
                } else {
                    let yawDeg = observation.neural.yawDeg.isFinite ? max(-60.0, min(60.0, observation.neural.yawDeg)) : 0.0
                    let pitchDeg = observation.neural.pitchDeg.isFinite ? max(-60.0, min(60.0, observation.neural.pitchDeg)) : -10.0
                    xCM = distCM * tan(yawDeg * .pi / 180.0)
                    yCM = distCM * tan(-pitchDeg * .pi / 180.0)
                }
                let nx = min(1.05, max(-0.05, 0.5 + xCM / screenWCM))
                let ny = min(1.05, max(-0.05, yCM / screenHCM))
                let rawPt = CGPoint(x: nx * w, y: ny * h)
                let uncPt = display.degreesToPoints(3.8, viewingDistanceCM: distCM)
                return CalibratedGaze(
                    timestamp: observation.timestamp,
                    rawPoint: rawPt,
                    sigmaX: uncPt,
                    sigmaY: uncPt * 1.15,
                    isCalibrated: false,
                    confidence: 0.25
                )
            }

            let base = predictNormalizedBaseLocked(observation: observation, display: display)
            let rawPredX = base.x + driftOffsetNormX
            let rawPredY = base.y + driftOffsetNormY
            let predX = rawPredX.isFinite ? rawPredX : 0.5
            let predY = rawPredY.isFinite ? rawPredY : 0.5

            // Calibrated predictive uncertainty (arXiv:2501.12801):
            // honest Leave-One-Dot-Out RMSE inflated by head-pose Mahalanobis drift & eyelid droop.
            let pose = observation.poseVector
            var poseDriftSq = 0.0
            for i in 0..<min(pose.count, poseMean.count) {
                let d = (pose[i].isFinite ? pose[i] : poseMean[i]) - poseMean[i]
                poseDriftSq += (d * d) / max(0.015, poseVar[i])
            }
            let poseFactor = 1.0 + 0.14 * max(0.0, sqrt(poseDriftSq / max(1.0, Double(poseMean.count))) - 1.0)
            let neuralStdFactor = 1.0 + 0.02 * max(0.0, 0.5 * (observation.neural.yawStdDeg + observation.neural.pitchStdDeg) - 8.0)
            let earPenalty = observation.eyeFeatures.meanEAR < 0.18 ? 1.25 : 1.0
            let scale = min(2.6, poseFactor * neuralStdFactor * earPenalty)

            let sigmaX = max(26.0, min(w * 0.22, _looRMSEX * w * scale))
            let sigmaY = max(30.0, min(h * 0.26, _looRMSEY * h * scale))
            let conf = max(0.15, min(0.99, 1.0 / scale))

            let clampedX = min(w * 1.04, max(-w * 0.04, predX * w))
            let clampedY = min(h * 1.04, max(-h * 0.04, predY * h))

            return CalibratedGaze(
                timestamp: observation.timestamp,
                rawPoint: CGPoint(x: clampedX, y: clampedY),
                sigmaX: sigmaX,
                sigmaY: sigmaY,
                isCalibrated: true,
                confidence: conf
            )
    }

    /// Computes debiased Ridge prediction + true 3D geometric head-translation compensation
    /// in normalized [0, 1] display coordinates (before adding 1-point drift recenter offset).
    private func predictNormalizedBaseLocked(
        observation: GazeObservation,
        display: DisplayMetrics
    ) -> (x: Double, y: Double) {
        let rawFeat = observation.buildFeatureVector()
        let z = standardizeLocked(rawFeat)
        let ridgeX = dot(z, weightsX)
        let ridgeY = dot(z, weightsY)
        var predX = affineGainX * ridgeX + affineBiasX
        var predY = applyVerticalPostMap(
            ridgeY,
            gain: affineGainY,
            bias: affineBiasY,
            c2: verticalCubicC2,
            c3: verticalCubicC3
        )

        // 3D Geometric Head-Translation Compensation:
        // When the user slides sideways or slouches after static calibration, a pure rigid translation
        // of the head shifts the screen intersection point by the exact physical head displacement.
        // In v6 (57-D), the 3D ray-plane intersection channels (22..25) already absorb most head translation,
        // so we scale the residual fallback conservatively to avoid double-counting.
        if poseMean.count >= 5, featStd.count >= 25 {
            let dfx = observation.headPose.faceCenterX - poseMean[3]
            let dfy = observation.headPose.faceCenterY - poseMean[4]
            guard dfx.isFinite && dfy.isFinite else { return (predX, predY) }
            let deadzone = 0.018
            let effX = softThreshold(dfx, deadzone: deadzone)
            let effY = softThreshold(dfy, deadzone: deadzone)

            if effX != 0.0 || effY != 0.0 {
                let distCM = max(30.0, min(110.0, observation.headPose.estimatedDistanceCM))
                let screenWCM = max(20.0, Double(display.physicalSizeMM.width) / 10.0)
                let screenHCM = max(12.0, Double(display.physicalSizeMM.height) / 10.0)
                // MacBook webcam horizontal FOV ~70 deg (tan 35° = 0.7002), 16:9 vertical half-tan ~0.3939.
                let geomSlopeX = (2.0 * distCM * 0.7002) / screenWCM
                let geomSlopeY = (2.0 * distCM * 0.3939) / screenHCM

                let isV6 = (rawFeat.count == 57)
                let fxIdx = isV6 ? 40 : ((rawFeat.count == 34 || rawFeat.count == 32) ? 23 : (rawFeat.count == 29 ? 20 : -1))
                let fyIdx = isV6 ? 41 : ((rawFeat.count == 34 || rawFeat.count == 32) ? 24 : (rawFeat.count == 29 ? 21 : -1))
                let learnedSlopeX = (fxIdx > 0 && fxIdx < weightsX.count)
                    ? max(0.0, affineGainX * weightsX[fxIdx] / max(1e-4, featStd[fxIdx]))
                    : 0.0
                let learnedSlopeY = (fyIdx > 0 && fyIdx < weightsY.count)
                    ? max(0.0, affineGainY * weightsY[fyIdx] / max(1e-4, featStd[fyIdx]))
                    : 0.0

                let blendX = isV6 ? 0.32 : 0.52
                let blendY = isV6 ? 0.28 : 0.45
                let residualSlopeX = max(0.0, geomSlopeX - learnedSlopeX) * blendX
                let residualSlopeY = max(0.0, geomSlopeY - learnedSlopeY) * blendY

                predX += max(-0.12, min(0.12, effX * residualSlopeX))
                predY += max(-0.12, min(0.12, effY * residualSlopeY))
            }
        }

        return (predX, predY)
    }

    private func applyVerticalPostMap(
        _ rawPredY: Double,
        gain: Double,
        bias: Double,
        c2: Double,
        c3: Double
    ) -> Double {
        let lin = gain * rawPredY + bias
        guard c2 != 0.0 || c3 != 0.0 else { return lin }
        let u = max(-0.62, min(0.62, lin - 0.5))
        return lin + c2 * (u * u - 0.08) + c3 * (u * u * u)
    }

    private func softThreshold(_ v: Double, deadzone: Double) -> Double {
        if v > deadzone { return v - deadzone }
        if v < -deadzone { return v + deadzone }
        return 0.0
    }

    public func currentLOOErrorDegrees(display: DisplayMetrics, viewingDistanceCM: Double = 60.0) -> Double? {
        lock.withLock {
            guard _isFitted else { return nil }
            let dxPt = _looRMSEX * Double(display.frameTopLeft.width)
            let dyPt = _looRMSEY * Double(display.frameTopLeft.height)
            let cm = display.pointsToCM(CGPoint(x: dxPt, y: dyPt))
            return display.cmToDegrees(cm, viewingDistanceCM: viewingDistanceCM)
        }
    }

    // MARK: - Persistence

    public func saveProfile() {
        let (profile, gen) = lock.withLock {
            (
                SavedProfile(
                    version: Self.currentProfileVersion,
                    updatedAt: Date().timeIntervalSince1970,
                    explicitSamples: explicitSamples,
                    implicitSamples: implicitSamples
                ),
                profileGeneration
            )
        }
        let url = profileURL
        ioQueue.async { [weak self] in
            guard let self else { return }
            guard self.lock.withLock({ self.profileGeneration == gen }) else { return }
            guard let data = try? JSONEncoder().encode(profile) else { return }
            guard self.lock.withLock({ self.profileGeneration == gen }) else { return }
            try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? data.write(to: url, options: .atomic)
        }
    }

    /// Waits for any queued asynchronous profile save or delete to finish on disk.
    public func flushPendingDiskIO() {
        ioQueue.sync {}
    }

    @discardableResult
    public func loadProfileIfAvailable() -> Bool {
        guard let data = try? Data(contentsOf: profileURL),
              let profile = try? JSONDecoder().decode(SavedProfile.self, from: data) else {
            return false
        }
        let expectedDim = GazeObservation(
            timestamp: 0,
            headPose: HeadPose(),
            eyeFeatures: EyePatchFeatures(),
            neural: NeuralGazeOutput()
        ).buildFeatureVector().count

        guard profile.version == Self.currentProfileVersion else {
            return false
        }
        let validExplicit = Array(profile.explicitSamples.filter { $0.features.count == expectedDim && Self.isFiniteSample($0) }.suffix(2000))
        let validImplicit = Array(profile.implicitSamples.filter { $0.features.count == expectedDim && Self.isFiniteSample($0) }.suffix(maxImplicitSamples))
        guard validExplicit.count + validImplicit.count >= 6 else {
            return false
        }

        return lock.withLock {
            profileGeneration &+= 1
            explicitSamples = validExplicit
            implicitSamples = validImplicit
            implicitAcceptedTotal = validImplicit.count
            refitLocked()
            return _isFitted
        }
    }

    private static func isFiniteSample(_ s: CalibrationSample) -> Bool {
        s.weight.isFinite && s.weight > 0 && s.weight <= 1000.0 &&
            s.targetNorm.x.isFinite && s.targetNorm.y.isFinite &&
            s.targetNorm.x >= -0.25 && s.targetNorm.x <= 1.25 &&
            s.targetNorm.y >= -0.25 && s.targetNorm.y <= 1.25 &&
            !s.features.isEmpty && s.features.allSatisfy { $0.isFinite && abs($0) < 1e6 } &&
            !s.poseVector.isEmpty && s.poseVector.allSatisfy { $0.isFinite && abs($0) < 1e6 }
    }

    // MARK: - Per-Dot Robust Outlier Trimming

    private func isHeadPoseGroup(_ groupKey: String) -> Bool {
        groupKey == "head_tilt" || groupKey.hasPrefix("head_pose")
    }

    /// Removes transient blink-edge or saccade-lag outlier frames within each stationary calibration dot.
    private func trimOutliersByDotGroup(_ samples: [CalibrationSample]) -> [CalibrationSample] {
        guard !samples.isEmpty else { return [] }
        // Group stationary explicit dots (skip trimming head_tilt / head_pose_* where pose variance is intentional).
        var groupedIndices: [String: [Int]] = [:]
        for (idx, s) in samples.enumerated() where s.source == .explicitDot {
            let gid = dotGroupKey(for: s)
            if isHeadPoseGroup(gid) { continue }
            groupedIndices[gid, default: []].append(idx)
        }

        var dropIndices = Set<Int>()
        for (_, rawIdxs) in groupedIndices where rawIdxs.count >= 5 {
            let dim = samples[rawIdxs[0]].features.count
            let idxs = rawIdxs.filter { samples[$0].features.count == dim }
            guard idxs.count >= 5 else { continue }
            // Focus outlier detection on the primary gaze channels (indices 1..2 Vision pupil, 7..8 iris).
            let checkCols = [1, 2, 7, 8].filter { $0 < dim }
            guard !checkCols.isEmpty else { continue }

            var medians: [Double] = []
            var mads: [Double] = []
            for col in checkCols {
                let vals = idxs.map { samples[$0].features[col] }.sorted()
                let med = vals[vals.count / 2]
                let absDevs = vals.map { abs($0 - med) }.sorted()
                // Physical resolution floor (0.015 eye-scale units) prevents quantized / repeated
                // sub-pixel values from collapsing MAD to 0 and falsely flagging normal frames.
                let mad = max(0.015, absDevs[absDevs.count / 2] * 1.4826)
                medians.append(med)
                mads.append(mad)
            }

            var scored: [(idx: Int, score: Double)] = []
            for idx in idxs {
                var sumSq = 0.0
                for (k, col) in checkCols.enumerated() {
                    let z = (samples[idx].features[col] - medians[k]) / mads[k]
                    sumSq += z * z
                }
                scored.append((idx, sqrt(sumSq / Double(checkCols.count))))
            }

            // Never drop more than 35% of a dot's frames.
            let maxDrops = max(1, Int(Double(idxs.count) * 0.35))
            var dropped = 0
            for item in scored.sorted(by: { $0.score > $1.score }) {
                if dropped >= maxDrops { break }
                if item.score > 2.6 {
                    dropIndices.insert(item.idx)
                    dropped += 1
                }
            }
        }

        return samples.enumerated().compactMap { dropIndices.contains($0.offset) ? nil : $0.element }
    }

    private func dotGroupKey(for sample: CalibrationSample) -> String {
        if let explicit = sample.groupID, !explicit.isEmpty {
            return explicit
        }
        let gx = Int(round(Double(sample.targetNorm.x) * 20.0))
        let gy = Int(round(Double(sample.targetNorm.y) * 20.0))
        return "dot_\(gx)_\(gy)"
    }

    // MARK: - Fitting Engine (Physical Floors + Empirical Σ_noise Ridge + Exact LODO CV)

    private func refitLocked() {
        let rawAll = explicitSamples + implicitSamples
        guard let firstValid = rawAll.first(where: Self.isFiniteSample),
              firstValid.features.count > 1,
              !firstValid.poseVector.isEmpty else {
            _isFitted = false
            return
        }
        let dim = firstValid.features.count
        let pDim = firstValid.poseVector.count
        let all = rawAll.filter {
            Self.isFiniteSample($0) && $0.features.count == dim && $0.poseVector.count == pDim
        }
        guard all.count >= 5 else {
            _isFitted = false
            return
        }

        let n = all.count
        let floors = physicalStdFloors(dim: dim)

        // 0. Partition stationary fixed-dot groups and compute balanced + MAC-Gaze time-decayed sample weights:
        //    - Cap total head-pose decoupling weight (`head_tilt` / `head_pose_*`) proportionally so
        //      head-turn + posture-shift frames cleanly decouple 6DoF pose without overwhelming grid dots.
        //    - Apply exponential time-decay (20-min tau, 0.25 floor) to implicit samples so recent clicks
        //      and typing carets smoothly absorb lighting & posture drift (arXiv:2505.22769).
        var fixedDotGroups: [(key: String, indices: [Int], target: CGPoint)] = []
        var groupMap: [String: [Int]] = [:]
        var headPoseGroups: [String: [Int]] = [:]
        var headTiltIndices: [Int] = []
        var pursuitIndices: [Int] = []
        var pursuitBinMap: [String: [Int]] = [:]
        var latestImplicitTS: TimeInterval = 0.0
        for (i, s) in all.enumerated() {
            if s.source == .explicitDot {
                let key = dotGroupKey(for: s)
                if isHeadPoseGroup(key) {
                    headTiltIndices.append(i)
                    headPoseGroups[key, default: []].append(i)
                } else {
                    groupMap[key, default: []].append(i)
                }
            } else if s.source == .smoothPursuit {
                pursuitIndices.append(i)
                let key = dotGroupKey(for: s)
                pursuitBinMap[key, default: []].append(i)
            } else if s.source == .implicitClick || s.source == .implicitCaret {
                if s.timestamp.isFinite && s.timestamp > latestImplicitTS {
                    latestImplicitTS = s.timestamp
                }
            }
        }
        for (k, idxs) in groupMap.sorted(by: { $0.key < $1.key }) where idxs.count >= 2 {
            fixedDotGroups.append((k, idxs, all[idxs[0]].targetNorm))
        }
        var pursuitBinGroups: [(key: String, indices: [Int], meanTarget: CGPoint)] = []
        for (k, idxs) in pursuitBinMap.sorted(by: { $0.key < $1.key }) where !idxs.isEmpty {
            let inv = 1.0 / Double(idxs.count)
            var mx = 0.0, my = 0.0
            for idx in idxs {
                mx += Double(all[idx].targetNorm.x) * inv
                my += Double(all[idx].targetNorm.y) * inv
            }
            pursuitBinGroups.append((k, idxs, CGPoint(x: mx, y: my)))
        }

        var effWeights = all.map(\.weight)
        if !headPoseGroups.isEmpty && fixedDotGroups.count >= 4 {
            let dotWeightSum = fixedDotGroups.reduce(0.0) { acc, g in
                acc + g.indices.reduce(0.0) { $0 + effWeights[$1] }
            }
            let meanDotWeight = dotWeightSum / Double(fixedDotGroups.count)
            // Cap each head-pose decoupling group (e.g. `head_tilt` rotations & `head_pose_shift` lean)
            // independently to 1.5x one dot so neither crowds out the other nor overwhelms the spatial grid.
            let maxPerPoseGroupWeight = max(1.0, meanDotWeight * 1.5)
            for (_, idxs) in headPoseGroups {
                let rawGroupWeight = idxs.reduce(0.0) { $0 + effWeights[$1] }
                if rawGroupWeight > maxPerPoseGroupWeight {
                    let scale = maxPerPoseGroupWeight / rawGroupWeight
                    for idx in idxs {
                        effWeights[idx] *= scale
                    }
                }
            }
        }
        if latestImplicitTS > 0 {
            for i in 0..<n {
                let src = all[i].source
                if src == .implicitClick || src == .implicitCaret {
                    let age = max(0.0, latestImplicitTS - all[i].timestamp)
                    let recency = age.isFinite ? max(0.25, exp(-age / 1200.0)) : 1.0
                    effWeights[i] *= recency
                }
            }
        }

        // 1. Compute weighted feature mean & physically floored std (index 0 = bias).
        var mean = [Double](repeating: 0, count: dim)
        var variance = [Double](repeating: 0, count: dim)
        var wSum = 0.0
        for i in 0..<n {
            let wi = effWeights[i]
            wSum += wi
            for j in 1..<dim {
                mean[j] += wi * all[i].features[j]
            }
        }
        wSum = max(1e-6, wSum)
        for j in 1..<dim { mean[j] /= wSum }
        for i in 0..<n {
            let wi = effWeights[i]
            for j in 1..<dim {
                let d = all[i].features[j] - mean[j]
                variance[j] += wi * d * d
            }
        }
        var empVar = [Double](repeating: 1.0, count: dim)
        var std = [Double](repeating: 1.0, count: dim)
        for j in 1..<dim {
            let v = variance[j] / wSum
            empVar[j] = v
            std[j] = max(floors[j], sqrt(v))
        }
        featMean = mean
        featStd = std

        // Pose manifold mean & variance for Mahalanobis drift uncertainty.
        var pMean = [Double](repeating: 0, count: pDim)
        var pVar = [Double](repeating: 0, count: pDim)
        for i in 0..<n {
            let wi = effWeights[i]
            for j in 0..<pDim { pMean[j] += wi * all[i].poseVector[j] }
        }
        for j in 0..<pDim { pMean[j] /= wSum }
        for i in 0..<n {
            let wi = effWeights[i]
            for j in 0..<pDim {
                let d = all[i].poseVector[j] - pMean[j]
                pVar[j] += wi * d * d
            }
        }
        for j in 0..<pDim {
            pVar[j] = max(0.02, pVar[j] / wSum)
        }
        poseMean = pMean
        poseVar = pVar

        // Standardized design matrix Z (n x dim).
        var Z = [[Double]]()
        Z.reserveCapacity(n)
        for s in all {
            Z.append(standardizeLocked(s.features))
        }

        // 3. Measure true relative inverse-SNR² within-fixation noise variance from stationary
        // still-head dot groups: `rawWithinVar[j] / max(1e-8, empVar[j])`.
        let isV6Layout = (dim == 57)
        let hasModernLayout = (dim == 34 || dim == 32)
        let headPoseRange: ClosedRange<Int>? = isV6Layout ? (37...42) : (hasModernLayout ? (20...25) : ((dim == 29) ? (17...22) : nil))
        let headYawIdx: Int? = isV6Layout ? 37 : (hasModernLayout ? 20 : ((dim == 29) ? 17 : nil))
        let headPitchIdx: Int? = isV6Layout ? 38 : (hasModernLayout ? 21 : ((dim == 29) ? 18 : nil))

        var rawWithinVar = [Double](repeating: 0, count: dim)
        var noiseDoF = 0.0
        for g in fixedDotGroups where g.indices.count >= 3 {
            // Check whether head orientation stayed roughly still inside this dot group.
            if let yIdx = headYawIdx, let pIdx = headPitchIdx {
                let yaws = g.indices.map { all[$0].features[yIdx] }
                let pitches = g.indices.map { all[$0].features[pIdx] }
                let yawSpan = (yaws.max() ?? 0) - (yaws.min() ?? 0)
                let pitchSpan = (pitches.max() ?? 0) - (pitches.min() ?? 0)
                if yawSpan > 0.06 || pitchSpan > 0.06 {
                    continue
                }
            }
            let mCount = Double(g.indices.count)
            var gMean = [Double](repeating: 0, count: dim)
            for idx in g.indices {
                let fi = all[idx].features
                for j in 1..<dim { gMean[j] += fi[j] }
            }
            for j in 1..<dim { gMean[j] /= mCount }

            for idx in g.indices {
                let fi = all[idx].features
                for j in 1..<dim {
                    // Never penalize 6DoF head pose/position channels via fixation-noise variance;
                    // they are already guarded by physical std floors and base ridge lambdas.
                    if let hpRange = headPoseRange, hpRange.contains(j) { continue }
                    let dj = fi[j] - gMean[j]
                    rawWithinVar[j] += dj * dj
                }
            }
            noiseDoF += (mCount - 1.0)
        }
        var sigmaNoiseVar = [Double](repeating: 0, count: dim)
        if noiseDoF > 0 {
            for j in 1..<dim {
                if let hpRange = headPoseRange, hpRange.contains(j) { continue }
                let wv = rawWithinVar[j] / noiseDoF
                // Cap relative inverse-SNR² at 4.0 so ultra-low-signal channels stay smoothly damped
                // without destabilizing Cholesky conditioning.
                sigmaNoiseVar[j] = min(4.0, wv / max(1e-8, empVar[j]))
            }
        }

        // Precompute per-group mean standardized feature vectors for fast O(G) Post-Ridge affine debiasing
        // & vertical cubic S-curve fitting (including 5x5 smooth-pursuit spatial bins for dense vertical rows!).
        let groupMeanZ: [[Double]] = fixedDotGroups.map { g in
            var m = [Double](repeating: 0, count: dim)
            let inv = 1.0 / Double(max(1, g.indices.count))
            for idx in g.indices {
                let zi = Z[idx]
                for j in 0..<dim { m[j] += zi[j] * inv }
            }
            return m
        }
        let pursuitBinMeanZ: [[Double]] = pursuitBinGroups.map { b in
            var m = [Double](repeating: 0, count: dim)
            let inv = 1.0 / Double(max(1, b.indices.count))
            for idx in b.indices {
                let zi = Z[idx]
                for j in 0..<dim { m[j] += zi[j] * inv }
            }
            return m
        }

        // 4. Precompute total sufficient statistics (G_total = Z^T W Z, bx_total, by_total).
        var gTotal = [Double](repeating: 0, count: dim * dim)
        var bxTotal = [Double](repeating: 0, count: dim)
        var byTotal = [Double](repeating: 0, count: dim)
        accumulateNormalEquations(indices: Array(0..<n), samples: all, weights: effWeights, Z: Z, dim: dim, G: &gTotal, bx: &bxTotal, by: &byTotal)

        var baseLambdas = groupBaseLambdas(dim: dim, sampleCount: n)
        // If explicit lateral posture-shift calibration excited fx meaningfully (>= 3.5% frame span),
        // ease the fx ridge penalty slightly so the model can learn personal 3D head-translation compensation.
        if let shiftIdxs = headPoseGroups["head_pose_shift"], shiftIdxs.count >= 4 {
            let fxIdx = isV6Layout ? 40 : (hasModernLayout ? 23 : -1)
            if fxIdx > 0 && fxIdx < dim {
                let fxs = shiftIdxs.map { all[$0].features[fxIdx] }
                let span = (fxs.max() ?? 0) - (fxs.min() ?? 0)
                if span >= 0.035 {
                    baseLambdas[fxIdx] *= 0.40
                }
            }
        }

        // 5. Auto-tune (lambdaScale, noiseAlpha) INDEPENDENTLY for X and Y via EXACT Leave-One-Dot-Out CV
        // when >= 5 dot groups exist. Uses ONE shared Cholesky factor per grid point to solve both axes!
        var bestLambdaX = 1.0
        var bestNoiseX = noiseDoF > 0 ? 1.0 : 0.0
        var bestLambdaY = 1.0
        var bestNoiseY = noiseDoF > 0 ? 1.0 : 0.0
        var bestLooX = 0.045
        var bestLooY = 0.055
        var cachedGroupStats: [(G: [Double], bx: [Double], by: [Double], weight: Double)] = []

        if fixedDotGroups.count >= 5 {
            // Precompute per-group sufficient statistics (plus head_tilt if holding out center dot).
            cachedGroupStats.reserveCapacity(fixedDotGroups.count)
            let pursuitExclusionRadius = 0.14
            for g in fixedDotGroups {
                var idxs = g.indices
                // Prevent co-located head-pose frames from leaking when holding out that spatial dot.
                if !headTiltIndices.isEmpty {
                    let matchingPose = headTiltIndices.filter { pIdx in
                        let pt = all[pIdx].targetNorm
                        return hypot(Double(pt.x - g.target.x), Double(pt.y - g.target.y)) < 0.08
                    }
                    if !matchingPose.isEmpty {
                        idxs.append(contentsOf: matchingPose)
                    }
                }
                // Prevent nearby smooth-pursuit frames within a 0.14 spatial radius from leaking
                // into the LODO CV training fold for this held-out stationary anchor!
                if !pursuitIndices.isEmpty {
                    let nearbyPursuit = pursuitIndices.filter { pIdx in
                        let pt = all[pIdx].targetNorm
                        return hypot(Double(pt.x - g.target.x), Double(pt.y - g.target.y)) < pursuitExclusionRadius
                    }
                    if !nearbyPursuit.isEmpty {
                        idxs.append(contentsOf: nearbyPursuit)
                    }
                }
                var gG = [Double](repeating: 0, count: dim * dim)
                var gBx = [Double](repeating: 0, count: dim)
                var gBy = [Double](repeating: 0, count: dim)
                let gw = accumulateNormalEquations(indices: idxs, samples: all, weights: effWeights, Z: Z, dim: dim, G: &gG, bx: &gBx, by: &gBy)
                cachedGroupStats.append((gG, gBx, gBy, gw))
            }

            // When calibrated with dense spatial coverage (either >= 18 dots or >= 7 anchors + >= 12 pursuit bins),
            // include a lower regularization candidate (0.15) so LODO CV unlocks sharper fits if held-out error improves.
            let hasDenseCoverage = fixedDotGroups.count >= 18 || (fixedDotGroups.count >= 7 && pursuitBinGroups.count >= 12)
            let lambdaGrid = hasDenseCoverage
                ? [0.15, 0.5, 1.8, 5.5]
                : [0.25, 0.8, 2.2, 6.0]
            let noiseGrid = noiseDoF > 0 ? [0.25, 1.0, 3.0, 8.0] : [0.0]
            var bestObjectiveX = Double.greatestFiniteMagnitude
            var bestObjectiveY = Double.greatestFiniteMagnitude

            for lScale in lambdaGrid {
                for nAlpha in noiseGrid {
                    var sqErrX = 0.0
                    var sqErrY = 0.0
                    var jitterVarSumX = 0.0
                    var jitterVarSumY = 0.0
                    var evalCount = 0.0
                    var groupJitterCount = 0.0
                    var allSolved = true

                    for (gIdx, g) in fixedDotGroups.enumerated() {
                        let st = cachedGroupStats[gIdx]
                        let remW = max(1.0, wSum - st.weight)
                        var A = [Double](repeating: 0, count: dim * dim)
                        var bx = [Double](repeating: 0, count: dim)
                        var by = [Double](repeating: 0, count: dim)
                        for i in 0..<dim {
                            bx[i] = bxTotal[i] - st.bx[i]
                            by[i] = byTotal[i] - st.by[i]
                            let rowOff = i * dim
                            for j in i..<dim {
                                var v = gTotal[rowOff + j] - st.G[rowOff + j]
                                if i == j {
                                    v += baseLambdas[i] * lScale
                                    if i >= 1 && nAlpha > 0 {
                                        v += nAlpha * remW * sigmaNoiseVar[i]
                                    }
                                }
                                A[rowOff + j] = v
                                A[j * dim + i] = v
                            }
                        }

                        guard let L = choleskyFactor(A, dim: dim) else {
                            allSolved = false
                            break
                        }
                        let wx = choleskySolve(L, b: bx, dim: dim)
                        let wy = choleskySolve(L, b: by, dim: dim)

                        // Fit fold-internal Post-Ridge affine debiasing strictly on training dot groups != gIdx
                        // plus spatially disjoint smooth-pursuit bins (>= 0.14 away from held-out dot).
                        var trPredX: [Double] = []
                        var trTargX: [Double] = []
                        var trPredY: [Double] = []
                        var trTargY: [Double] = []
                        trPredX.reserveCapacity(fixedDotGroups.count + pursuitBinGroups.count)
                        trTargX.reserveCapacity(fixedDotGroups.count + pursuitBinGroups.count)
                        trPredY.reserveCapacity(fixedDotGroups.count + pursuitBinGroups.count)
                        trTargY.reserveCapacity(fixedDotGroups.count + pursuitBinGroups.count)
                        for otherIdx in 0..<fixedDotGroups.count where otherIdx != gIdx {
                            trPredX.append(dot(groupMeanZ[otherIdx], wx))
                            trTargX.append(Double(fixedDotGroups[otherIdx].target.x))
                            trPredY.append(dot(groupMeanZ[otherIdx], wy))
                            trTargY.append(Double(fixedDotGroups[otherIdx].target.y))
                        }
                        for (bIdx, b) in pursuitBinGroups.enumerated() {
                            if hypot(Double(b.meanTarget.x - g.target.x), Double(b.meanTarget.y - g.target.y)) >= 0.14 {
                                trPredX.append(dot(pursuitBinMeanZ[bIdx], wx))
                                trTargX.append(Double(b.meanTarget.x))
                                trPredY.append(dot(pursuitBinMeanZ[bIdx], wy))
                                trTargY.append(Double(b.meanTarget.y))
                            }
                        }
                        let foldDebiasX = fitAffineDebias(preds: trPredX, targets: trTargX)
                        let foldDebiasY = fitAffineDebias(preds: trPredY, targets: trTargY)

                        var pxs: [Double] = []
                        var pys: [Double] = []
                        pxs.reserveCapacity(g.indices.count)
                        pys.reserveCapacity(g.indices.count)
                        for idx in g.indices {
                            let zi = Z[idx]
                            let px = foldDebiasX.gain * dot(zi, wx) + foldDebiasX.bias
                            let py = foldDebiasY.gain * dot(zi, wy) + foldDebiasY.bias
                            pxs.append(px)
                            pys.append(py)
                            let ex = Double(all[idx].targetNorm.x) - px
                            let ey = Double(all[idx].targetNorm.y) - py
                            sqErrX += ex * ex
                            sqErrY += ey * ey
                            evalCount += 1.0
                        }
                        if pxs.count >= 2 {
                            let mx = pxs.reduce(0, +) / Double(pxs.count)
                            let my = pys.reduce(0, +) / Double(pys.count)
                            let vx = pxs.reduce(0) { $0 + ($1 - mx) * ($1 - mx) } / Double(pxs.count)
                            let vy = pys.reduce(0) { $0 + ($1 - my) * ($1 - my) } / Double(pys.count)
                            jitterVarSumX += vx
                            jitterVarSumY += vy
                            groupJitterCount += 1.0
                        }
                    }

                    guard allSolved, evalCount > 0 else { continue }
                    let mseX = sqErrX / evalCount
                    let mseY = sqErrY / evalCount
                    let meanJitX = groupJitterCount > 0 ? jitterVarSumX / groupJitterCount : 0.0
                    let meanJitY = groupJitterCount > 0 ? jitterVarSumY / groupJitterCount : 0.0
                    // Independently minimize held-out MSE + fixation jitter variance for X and Y!
                    let objX = mseX + 0.75 * meanJitX
                    let objY = mseY + 0.75 * meanJitY
                    if objX < bestObjectiveX {
                        bestObjectiveX = objX
                        bestLambdaX = lScale
                        bestNoiseX = nAlpha
                        bestLooX = sqrt(mseX)
                    }
                    if objY < bestObjectiveY {
                        bestObjectiveY = objY
                        bestLambdaY = lScale
                        bestNoiseY = nAlpha
                        bestLooY = sqrt(mseY)
                    }
                }
            }
        }

        // 6. Final fit on all samples using each axis's independently CV-selected (lambda, noiseAlpha).
        func makeRegularizedMatrix(lScale: Double, nAlpha: Double) -> [Double] {
            var mat = [Double](repeating: 0, count: dim * dim)
            for r in 0..<dim {
                let rowOff = r * dim
                for c in r..<dim {
                    var v = gTotal[rowOff + c]
                    if r == c {
                        v += baseLambdas[r] * lScale
                        if r >= 1 && nAlpha > 0 {
                            v += nAlpha * wSum * sigmaNoiseVar[r]
                        }
                    }
                    mat[rowOff + c] = v
                    mat[c * dim + r] = v
                }
            }
            return mat
        }

        let axMat = makeRegularizedMatrix(lScale: bestLambdaX, nAlpha: bestNoiseX)
        guard let Lx = choleskyFactor(axMat, dim: dim) else {
            _isFitted = false
            return
        }
        let Ly: [Double]
        if bestLambdaX == bestLambdaY && bestNoiseX == bestNoiseY {
            Ly = Lx
        } else {
            let ayMat = makeRegularizedMatrix(lScale: bestLambdaY, nAlpha: bestNoiseY)
            guard let factorY = choleskyFactor(ayMat, dim: dim) else {
                _isFitted = false
                return
            }
            Ly = factorY
        }

        let wx = choleskySolve(Lx, b: bxTotal, dim: dim)
        let wy = choleskySolve(Ly, b: byTotal, dim: dim)
        weightsX = wx
        weightsY = wy

        // 6b. Fit final Post-Ridge Affine Gain Debiasing + LODO-CV-validated vertical cubic S-curve
        // (eliminates Ridge edge shrinkage & top/bottom eyelid S-curvature without risking overfitting).
        verticalCubicC2 = 0.0
        verticalCubicC3 = 0.0
        if fixedDotGroups.count >= 5 {
            var predsX = groupMeanZ.map { dot($0, wx) }
            var targsX = fixedDotGroups.map { Double($0.target.x) }
            var predsY = groupMeanZ.map { dot($0, wy) }
            var targsY = fixedDotGroups.map { Double($0.target.y) }
            for (bIdx, b) in pursuitBinGroups.enumerated() {
                predsX.append(dot(pursuitBinMeanZ[bIdx], wx))
                targsX.append(Double(b.meanTarget.x))
                predsY.append(dot(pursuitBinMeanZ[bIdx], wy))
                targsY.append(Double(b.meanTarget.y))
            }
            let dx = fitAffineDebias(preds: predsX, targets: targsX)
            let dy = fitAffineDebias(preds: predsY, targets: targsY)
            affineGainX = dx.gain
            affineGainY = dy.gain
            if !implicitSamples.isEmpty {
                var sumPX = 0.0, sumTX = 0.0, sumPY = 0.0, sumTY = 0.0
                for i in 0..<n {
                    let w = effWeights[i]
                    sumPX += w * dot(Z[i], wx)
                    sumTX += w * Double(all[i].targetNorm.x)
                    sumPY += w * dot(Z[i], wy)
                    sumTY += w * Double(all[i].targetNorm.y)
                }
                affineBiasX = max(-0.18, min(0.18, (sumTX - affineGainX * sumPX) / wSum))
                affineBiasY = max(-0.18, min(0.18, (sumTY - affineGainY * sumPY) / wSum))
            } else {
                affineBiasX = dx.bias
                affineBiasY = dy.bias
            }

            // Evaluate regularized monotonic vertical cubic S-curve strictly inside LODO CV;
            // only enable if it beats linear affine debias by >= 2% on held-out dots!
            if fixedDotGroups.count >= 7 && cachedGroupStats.count == fixedDotGroups.count {
                var cubicSqErrY = 0.0
                var cubicEvalCount = 0.0
                var cubicValid = true
                for (gIdx, g) in fixedDotGroups.enumerated() {
                    let st = cachedGroupStats[gIdx]
                    let remW = max(1.0, wSum - st.weight)
                    var A = [Double](repeating: 0, count: dim * dim)
                    var by = [Double](repeating: 0, count: dim)
                    for i in 0..<dim {
                        by[i] = byTotal[i] - st.by[i]
                        let rowOff = i * dim
                        for j in i..<dim {
                            var v = gTotal[rowOff + j] - st.G[rowOff + j]
                            if i == j {
                                v += baseLambdas[i] * bestLambdaY
                                if i >= 1 && bestNoiseY > 0 {
                                    v += bestNoiseY * remW * sigmaNoiseVar[i]
                                }
                            }
                            A[rowOff + j] = v
                            A[j * dim + i] = v
                        }
                    }
                    guard let foldLy = choleskyFactor(A, dim: dim) else { cubicValid = false; break }
                    let foldWy = choleskySolve(foldLy, b: by, dim: dim)
                    var trPredY: [Double] = []
                    var trTargY: [Double] = []
                    for otherIdx in 0..<fixedDotGroups.count where otherIdx != gIdx {
                        trPredY.append(dot(groupMeanZ[otherIdx], foldWy))
                        trTargY.append(Double(fixedDotGroups[otherIdx].target.y))
                    }
                    for (bIdx, b) in pursuitBinGroups.enumerated() {
                        if hypot(Double(b.meanTarget.x - g.target.x), Double(b.meanTarget.y - g.target.y)) >= 0.14 {
                            trPredY.append(dot(pursuitBinMeanZ[bIdx], foldWy))
                            trTargY.append(Double(b.meanTarget.y))
                        }
                    }
                    let foldDy = fitAffineDebias(preds: trPredY, targets: trTargY)
                    let foldLinY = trPredY.map { foldDy.gain * $0 + foldDy.bias }
                    let foldC = fitMonotonicVerticalCubicResidual(linearPreds: foldLinY, targets: trTargY)
                    for idx in g.indices {
                        let py = applyVerticalPostMap(
                            dot(Z[idx], foldWy),
                            gain: foldDy.gain,
                            bias: foldDy.bias,
                            c2: foldC.c2,
                            c3: foldC.c3
                        )
                        let ey = Double(all[idx].targetNorm.y) - py
                        cubicSqErrY += ey * ey
                        cubicEvalCount += 1.0
                    }
                }
                if cubicValid && cubicEvalCount > 0 {
                    let cubicLooY = sqrt(cubicSqErrY / cubicEvalCount)
                    if cubicLooY < bestLooY * 0.98 {
                        let finalLinY = predsY.map { affineGainY * $0 + dy.bias }
                        let finalC = fitMonotonicVerticalCubicResidual(linearPreds: finalLinY, targets: targsY)
                        verticalCubicC2 = finalC.c2
                        verticalCubicC3 = finalC.c3
                        bestLooY = cubicLooY
                    }
                }
            }
        } else if n >= 8 {
            let predsX = Z.map { dot($0, wx) }
            let targsX = all.map { Double($0.targetNorm.x) }
            let predsY = Z.map { dot($0, wy) }
            let targsY = all.map { Double($0.targetNorm.y) }
            let dx = fitAffineDebias(preds: predsX, targets: targsX)
            let dy = fitAffineDebias(preds: predsY, targets: targsY)
            affineGainX = dx.gain
            affineBiasX = dx.bias
            affineGainY = dy.gain
            affineBiasY = dy.bias
        } else {
            affineGainX = 1.0
            affineBiasX = 0.0
            affineGainY = 1.0
            affineBiasY = 0.0
            verticalCubicC2 = 0.0
            verticalCubicC3 = 0.0
        }

        // 7. Set calibrated uncertainty sigma (exact Leave-One-Dot-Out RMSE when available, else hat-matrix LOO).
        if fixedDotGroups.count >= 5 {
            _looRMSEX = max(0.014, min(0.16, bestLooX))
            _looRMSEY = max(0.016, min(0.18, bestLooY))
        } else {
            var looSqX = 0.0
            var looSqY = 0.0
            var looWeightSum = 0.0
            for i in 0..<n {
                let zi = Z[i]
                let ex = Double(all[i].targetNorm.x) - (affineGainX * dot(zi, wx) + affineBiasX)
                let ey = Double(all[i].targetNorm.y) - (affineGainY * dot(zi, wy) + affineBiasY)
                let yVecX = forwardSubstitute(Lx, b: zi, dim: dim)
                let yVecY = forwardSubstitute(Ly, b: zi, dim: dim)
                var levX = 0.0
                var levY = 0.0
                for v in yVecX { levX += v * v }
                for v in yVecY { levY += v * v }
                let hiX = min(0.92, effWeights[i] * levX)
                let hiY = min(0.92, effWeights[i] * levY)
                let looEx = ex / max(0.08, 1.0 - hiX)
                let looEy = ey / max(0.08, 1.0 - hiY)
                looSqX += effWeights[i] * looEx * looEx
                looSqY += effWeights[i] * looEy * looEy
                looWeightSum += effWeights[i]
            }
            _looRMSEX = max(0.014, min(0.16, sqrt(looSqX / max(1e-6, looWeightSum))))
            _looRMSEY = max(0.016, min(0.18, sqrt(looSqY / max(1e-6, looWeightSum))))
        }

        _isFitted = true
    }

    /// 1D OLS gain/bias calibration on raw Ridge predictions (`target ≈ gain * pred + bias`).
    /// Clamped to `[0.85, 1.32]` so strong Ridge noise smoothing stays low-variance while
    /// removing the ~12–18% inward shrinkage near display corners and edges.
    private func fitAffineDebias(preds: [Double], targets: [Double]) -> (gain: Double, bias: Double) {
        let count = min(preds.count, targets.count)
        guard count >= 4 else { return (1.0, 0.0) }
        var meanP = 0.0
        var meanT = 0.0
        for i in 0..<count {
            meanP += preds[i]
            meanT += targets[i]
        }
        meanP /= Double(count)
        meanT /= Double(count)

        var varP = 0.0
        var covPT = 0.0
        for i in 0..<count {
            let dp = preds[i] - meanP
            let dt = targets[i] - meanT
            varP += dp * dp
            covPT += dp * dt
        }
        varP /= Double(count)
        covPT /= Double(count)

        guard varP > 0.008 else { return (1.0, 0.0) }
        let rawGain = covPT / varP
        let gain = max(0.85, min(1.32, rawGain))
        let bias = max(-0.18, min(0.18, meanT - gain * meanP))
        return (gain, bias)
    }

    /// Fits a heavily regularized, strictly monotonic 2-parameter cubic vertical residual
    /// `r(u) = c2*(u^2 - 0.08) + c3*u^3` on `u = linearPred - 0.5` to absorb top/bottom eyelid S-curvature.
    private func fitMonotonicVerticalCubicResidual(
        linearPreds: [Double],
        targets: [Double]
    ) -> (c2: Double, c3: Double) {
        let count = min(linearPreds.count, targets.count)
        guard count >= 6 else { return (0.0, 0.0) }
        var a00 = 0.08, a01 = 0.0, a11 = 0.08
        var b0 = 0.0, b1 = 0.0
        for i in 0..<count {
            let u = max(-0.6, min(0.6, linearPreds[i] - 0.5))
            let f0 = u * u - 0.08
            let f1 = u * u * u
            let r = targets[i] - linearPreds[i]
            a00 += f0 * f0
            a01 += f0 * f1
            a11 += f1 * f1
            b0 += f0 * r
            b1 += f1 * r
        }
        let det = a00 * a11 - a01 * a01
        guard det > 1e-9 else { return (0.0, 0.0) }
        var c2 = max(-0.24, min(0.24, (a11 * b0 - a01 * b1) / det))
        var c3 = max(-0.55, min(0.55, (-a01 * b0 + a00 * b1) / det))
        // Guarantee strict monotonicity across the entire screen range u in [-0.55, 0.55]:
        // d/du [u + c2*(u^2 - 0.08) + c3*u^3] = 1 + 2*c2*u + 3*c3*u^2 >= 0.45.
        for step in -11...11 {
            let u = Double(step) * 0.05
            let deriv = 1.0 + 2.0 * c2 * u + 3.0 * c3 * u * u
            if deriv < 0.45 {
                c2 *= 0.5
                c3 *= 0.5
                break
            }
        }
        return (c2, c3)
    }

    /// Physical minimum standard-deviation floors prevent zero-variance / micro-variance calibration
    /// features (especially head position fx, fy when sitting still) from getting amplified 500x.
    /// Non-pose cues keep light safety floors so empirical relative SNR governs their weight cleanly.
    private func physicalStdFloors(dim: Int) -> [Double] {
        var floors = [Double](repeating: 1e-4, count: dim)
        floors[0] = 1.0
        if dim == 57 {
            for j in 1...6 { floors[j] = 0.008 }    // canthus-anchored Vision pupils
            for j in 7...10 { floors[j] = 0.010 }   // roll-aligned Timm-Barth iris
            for j in 11...12 { floors[j] = 0.010 }  // EAR + upper-eyelid descent
            for j in 13...15 { floors[j] = 0.008 }  // HiFiGaze corneal glint cues
            for j in 16...21 { floors[j] = 0.025 }  // 3D-denorm MPIIFaceGaze, EyeCNN, GazeTR-Hybrid
            for j in 22...25 { floors[j] = 0.030 }  // physics 3D ray-plane screen intersections
            for j in 26...33 { floors[j] = 0.010 }  // neural quadratic & cubic vertical S-curve
            for j in 34...36 { floors[j] = 0.004 }  // pupil quadratic curvature
            for j in 37...39 { floors[j] = 0.13 }   // 3D head orientation (rad ~ 7.5 deg)
            for j in 40...41 { floors[j] = 0.08 }   // head translation fx, fy (8% of frame)
            floors[42] = 0.15                       // inverse viewing depth
            for j in 43..<dim { floors[j] = 0.012 } // face + eye + GazeTR CLS embeddings
            return floors
        }
        if dim == 34 || dim == 32 {
            for j in 1...6 { floors[j] = 0.008 }    // canthus-anchored Vision pupils
            for j in 7...10 { floors[j] = 0.010 }   // canthus-anchored Timm-Barth iris
            for j in 11...12 { floors[j] = 0.010 }  // EAR + upper-eyelid descent
            for j in 13...15 { floors[j] = 0.004 }  // clean pupil quadratic terms
            for j in 16...17 { floors[j] = 0.025 }  // canonical MPIIFaceGaze laptop yaw/pitch
            for j in 18...19 { floors[j] = 0.025 }  // canonical MPIIGaze eye-crop yaw/pitch
            for j in 20...22 { floors[j] = 0.13 }   // 3D head orientation (rad ~ 7.5 deg)
            for j in 23...24 { floors[j] = 0.08 }   // head translation fx, fy (8% of frame)
            floors[25] = 0.15                       // inverse viewing depth
            for j in 26..<dim { floors[j] = 0.012 } // top face + eye embeddings
            return floors
        }
        guard dim == 29 else { return floors }
        for j in 1...6 { floors[j] = 0.012 }
        for j in 7...10 { floors[j] = 0.015 }
        floors[11] = 0.018
        for j in 12...14 { floors[j] = 0.008 }
        for j in 15...16 { floors[j] = 0.08 }
        for j in 17...19 { floors[j] = 0.15 }
        for j in 20...21 { floors[j] = 0.08 }
        floors[22] = 0.15
        for j in 23..<dim { floors[j] = 0.025 }
        return floors
    }

    private func groupBaseLambdas(dim: Int, sampleCount: Int) -> [Double] {
        let sampleScale = max(0.45, min(2.0, 24.0 / Double(max(1, sampleCount))))
        var lambdas = [Double](repeating: 6.0 * sampleScale, count: dim)
        lambdas[0] = 1e-6 // unpenalized intercept
        if dim == 57 {
            for j in 1...2 { lambdas[j] = 0.45 * sampleScale }    // primary binocular Vision pupil
            for j in 3...6 { lambdas[j] = 1.3 * sampleScale }     // left/right Vision pupils
            for j in 7...10 { lambdas[j] = 1.6 * sampleScale }    // roll-aligned Timm-Barth iris
            for j in 11...12 { lambdas[j] = 0.85 * sampleScale }  // EAR + upper-eyelid descent
            for j in 13...15 { lambdas[j] = 1.8 * sampleScale }   // HiFiGaze corneal glint (Wiener self-gated)
            for j in 16...17 { lambdas[j] = 0.22 * sampleScale }  // ultra-clean Flip-TTA MPIIFaceGaze
            for j in 18...19 { lambdas[j] = 0.55 * sampleScale }  // quality-weighted MPIIGaze EyeCNN
            for j in 20...21 { lambdas[j] = 0.22 * sampleScale }  // ultra-clean Flip-TTA GazeTR-Hybrid
            for j in 22...25 { lambdas[j] = 0.30 * sampleScale }  // physics 3D ray-plane screen intersections
            for j in 26...33 { lambdas[j] = 1.4 * sampleScale }   // neural curvature & vertical S-curve
            for j in 34...36 { lambdas[j] = 4.0 * sampleScale }   // pupil quadratic terms
            for j in 37...39 { lambdas[j] = 3.2 * sampleScale }   // 3D head yaw/pitch/roll
            for j in 40...42 { lambdas[j] = 6.0 * sampleScale }   // head translation & depth
            for j in 43...50 { lambdas[j] = 6.0 * sampleScale }   // MPIIFaceGaze + EyeCNN embeddings
            for j in 51..<dim { lambdas[j] = 4.0 * sampleScale }  // GazeTR-Hybrid 32-D Transformer CLS embeddings
            return lambdas
        }
        if dim == 34 || dim == 32 {
            for j in 1...2 { lambdas[j] = 0.35 * sampleScale }    // primary binocular Vision pupil
            for j in 3...6 { lambdas[j] = 1.2 * sampleScale }     // left/right Vision pupils
            for j in 7...10 { lambdas[j] = 1.5 * sampleScale }    // canthus-anchored Timm-Barth iris
            for j in 11...12 { lambdas[j] = 0.9 * sampleScale }   // EAR + upper-eyelid descent (bottom-edge/Dock)
            for j in 13...15 { lambdas[j] = 4.0 * sampleScale }   // pupil quadratic terms
            for j in 16...17 { lambdas[j] = 1.0 * sampleScale }   // canonical MPIIFaceGaze laptop 3D gaze
            for j in 18...19 { lambdas[j] = 1.0 * sampleScale }   // canonical MPIIGaze binocular eye CNN
            for j in 20...22 { lambdas[j] = 3.2 * sampleScale }   // 3D head yaw/pitch/roll
            for j in 23...25 { lambdas[j] = 6.0 * sampleScale }   // head translation & depth
            for j in 26..<dim { lambdas[j] = 6.5 * sampleScale }  // top face + eye embeddings
            return lambdas
        }
        guard dim == 29 else { return lambdas }
        for j in 1...2 { lambdas[j] = 0.35 * sampleScale }
        for j in 3...6 { lambdas[j] = 1.2 * sampleScale }
        for j in 7...10 { lambdas[j] = 1.0 * sampleScale }
        lambdas[11] = 1.2 * sampleScale
        for j in 12...14 { lambdas[j] = 4.5 * sampleScale }
        for j in 15...16 { lambdas[j] = 2.8 * sampleScale }
        for j in 17...19 { lambdas[j] = 3.5 * sampleScale }
        for j in 20...22 { lambdas[j] = 6.0 * sampleScale }
        for j in 23..<dim { lambdas[j] = 10.0 * sampleScale }
        return lambdas
    }

    @discardableResult
    private func accumulateNormalEquations(
        indices: [Int],
        samples: [CalibrationSample],
        weights: [Double],
        Z: [[Double]],
        dim: Int,
        G: inout [Double],
        bx: inout [Double],
        by: inout [Double]
    ) -> Double {
        var totalW = 0.0
        for idx in indices {
            let zi = Z[idx]
            let wi = weights[idx]
            let tx = Double(samples[idx].targetNorm.x)
            let ty = Double(samples[idx].targetNorm.y)
            totalW += wi
            for r in 0..<dim {
                let wzr = wi * zi[r]
                bx[r] += wzr * tx
                by[r] += wzr * ty
                let rowOff = r * dim
                for c in r..<dim {
                    G[rowOff + c] += wzr * zi[c]
                }
            }
        }
        return totalW
    }

    private func standardizeLocked(_ raw: [Double]) -> [Double] {
        var out = [Double](repeating: 0, count: featMean.count)
        guard !raw.isEmpty else { return out }
        out[0] = 1.0
        for j in 1..<min(raw.count, featMean.count) {
            out[j] = raw[j].isFinite ? (raw[j] - featMean[j]) / featStd[j] : 0.0
        }
        return out
    }

    private func dot(_ a: [Double], _ b: [Double]) -> Double {
        var s = 0.0
        for i in 0..<min(a.count, b.count) { s += a[i] * b[i] }
        return s
    }

    // MARK: - Double-Precision Cholesky SPD Solver

    private func choleskyFactor(_ A: [Double], dim n: Int) -> [Double]? {
        var L = [Double](repeating: 0, count: n * n)
        for i in 0..<n {
            for j in 0...i {
                var sum = A[i * n + j]
                for k in 0..<j {
                    sum -= L[i * n + k] * L[j * n + k]
                }
                if i == j {
                    if sum <= 1e-12 { return nil }
                    L[i * n + j] = sqrt(sum)
                } else {
                    L[i * n + j] = sum / L[j * n + j]
                }
            }
        }
        return L
    }

    private func forwardSubstitute(_ L: [Double], b: [Double], dim n: Int) -> [Double] {
        var y = [Double](repeating: 0, count: n)
        for i in 0..<n {
            var sum = b[i]
            let rowOff = i * n
            for k in 0..<i { sum -= L[rowOff + k] * y[k] }
            y[i] = sum / L[rowOff + i]
        }
        return y
    }

    private func choleskySolve(_ L: [Double], b: [Double], dim n: Int) -> [Double] {
        let y = forwardSubstitute(L, b: b, dim: n)
        var x = [Double](repeating: 0, count: n)
        for i in stride(from: n - 1, through: 0, by: -1) {
            var sum = y[i]
            for k in (i + 1)..<n { sum -= L[k * n + i] * x[k] }
            x[i] = sum / L[i * n + i]
        }
        return x
    }
}
