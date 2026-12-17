import Foundation
import CoreGraphics

// MARK: - Canonical Coordinate Convention
// All screen coordinates in SightlineCore use Top-Left Display Points:
// origin (0, 0) at top-left of the active display, +x right, +y down.
// This matches Quartz (CGEvent / CGWarpMouseCursorPosition), AXUIElement,
// ScreenCaptureKit, and SwiftUI Canvas coordinates directly.

public struct DisplayMetrics: Sendable, Codable, Equatable {
    public let displayID: UInt32
    /// Display frame in Quartz global top-left coordinates.
    public let frameTopLeft: CGRect
    /// Physical panel dimensions in millimeters (from CGDisplayScreenSize).
    public let physicalSizeMM: CGSize
    public let backingScaleFactor: CGFloat

    public init(
        displayID: UInt32 = 0,
        frameTopLeft: CGRect = CGRect(x: 0, y: 0, width: 1728, height: 1117),
        physicalSizeMM: CGSize = CGSize(width: 345, height: 215),
        backingScaleFactor: CGFloat = 2.0
    ) {
        self.displayID = displayID
        self.frameTopLeft = frameTopLeft
        self.physicalSizeMM = physicalSizeMM
        self.backingScaleFactor = backingScaleFactor
    }

    public var pointsPerCMX: Double {
        guard physicalSizeMM.width.isFinite, frameTopLeft.width.isFinite,
              physicalSizeMM.width > 1, frameTopLeft.width > 1 else { return 50.0 }
        return Double(frameTopLeft.width) / (Double(physicalSizeMM.width) / 10.0)
    }

    public var pointsPerCMY: Double {
        guard physicalSizeMM.height.isFinite, frameTopLeft.height.isFinite,
              physicalSizeMM.height > 1, frameTopLeft.height > 1 else { return 50.0 }
        return Double(frameTopLeft.height) / (Double(physicalSizeMM.height) / 10.0)
    }

    public var averagePointsPerCM: Double {
        0.5 * (pointsPerCMX + pointsPerCMY)
    }

    public func pointsToCM(_ deltaPt: CGPoint) -> Double {
        guard deltaPt.x.isFinite && deltaPt.y.isFinite else { return 0 }
        let dxCM = Double(deltaPt.x) / pointsPerCMX
        let dyCM = Double(deltaPt.y) / pointsPerCMY
        return hypot(dxCM, dyCM)
    }

    public func cmToDegrees(_ cm: Double, viewingDistanceCM: Double) -> Double {
        guard cm.isFinite else { return 0 }
        let safeDist = viewingDistanceCM.isFinite ? viewingDistanceCM : 60.0
        let d = max(25.0, safeDist)
        return atan2(cm, d) * 180.0 / .pi
    }

    public func degreesToPoints(_ degrees: Double, viewingDistanceCM: Double) -> Double {
        guard degrees.isFinite else { return 0 }
        let clampedDeg = max(-85.0, min(85.0, degrees))
        let safeDist = viewingDistanceCM.isFinite ? viewingDistanceCM : 60.0
        let d = max(25.0, safeDist)
        let cm = d * tan(clampedDeg * .pi / 180.0)
        return cm * averagePointsPerCM
    }
}

// MARK: - Head & Eye Feature Vector

public struct HeadPose: Sendable, Codable, Equatable {
    /// Radians; positive = turning right (user's perspective mirrored).
    public let yaw: Double
    /// Radians; positive = tilting up.
    public let pitch: Double
    /// Radians; in-plane head roll.
    public let roll: Double
    /// Normalized face center in camera image [0, 1].
    public let faceCenterX: Double
    public let faceCenterY: Double
    /// Normalized face width in camera image [0, 1].
    public let faceWidthNorm: Double
    /// Estimated viewing distance from camera in cm (via inter-ocular / iris geometry).
    public let estimatedDistanceCM: Double

    public init(
        yaw: Double = 0,
        pitch: Double = 0,
        roll: Double = 0,
        faceCenterX: Double = 0.5,
        faceCenterY: Double = 0.5,
        faceWidthNorm: Double = 0.25,
        estimatedDistanceCM: Double = 60.0
    ) {
        self.yaw = yaw
        self.pitch = pitch
        self.roll = roll
        self.faceCenterX = faceCenterX
        self.faceCenterY = faceCenterY
        self.faceWidthNorm = faceWidthNorm
        self.estimatedDistanceCM = estimatedDistanceCM
    }
}

public struct EyePatchFeatures: Sendable, Codable, Equatable {
    /// Sub-pixel Timm-Barth gradient iris offset relative to eye box center [-0.5, 0.5].
    public let leftIrisOffset: CGPoint
    public let rightIrisOffset: CGPoint
    /// Apple Vision pupil offset relative to eye contour center [-0.5, 0.5].
    public let leftVisionPupilOffset: CGPoint
    public let rightVisionPupilOffset: CGPoint
    /// HiFiGaze-inspired corneal specular reflection offset relative to iris center [-0.5, 0.5].
    public let cornealReflectionOffset: CGPoint
    /// Eye Aspect Ratio (vertical / horizontal opening) for blink & eyelid occlusion detection.
    public let leftEAR: Double
    public let rightEAR: Double
    /// Upper-eyelid descent relative to skull-anchored canthus line (strong bottom-edge/Dock vertical cue).
    public let upperLidOffset: Double
    /// Whether eyes appear closed / blinking.
    public let isBlinking: Bool
    /// Confidence in sub-pixel iris localization [0, 1].
    public let irisConfidence: Double

    public var meanEAR: Double { 0.5 * (leftEAR + rightEAR) }

    public init(
        leftIrisOffset: CGPoint = .zero,
        rightIrisOffset: CGPoint = .zero,
        leftVisionPupilOffset: CGPoint = .zero,
        rightVisionPupilOffset: CGPoint = .zero,
        cornealReflectionOffset: CGPoint = .zero,
        leftEAR: Double = 0.28,
        rightEAR: Double = 0.28,
        upperLidOffset: Double = -0.22,
        isBlinking: Bool = false,
        irisConfidence: Double = 1.0
    ) {
        self.leftIrisOffset = leftIrisOffset
        self.rightIrisOffset = rightIrisOffset
        self.leftVisionPupilOffset = leftVisionPupilOffset
        self.rightVisionPupilOffset = rightVisionPupilOffset
        self.cornealReflectionOffset = cornealReflectionOffset
        self.leftEAR = leftEAR
        self.rightEAR = rightEAR
        self.upperLidOffset = upperLidOffset
        self.isBlinking = isBlinking
        self.irisConfidence = irisConfidence
    }
}

public struct NeuralGazeOutput: Sendable, Codable, Equatable {
    /// Full-face laptop gaze model (MPIIFaceGaze + Flip-TTA / MobileOne fallback) yaw & pitch in degrees.
    public let yawDeg: Double
    public let pitchDeg: Double
    /// Dedicated binocular 36x60 eye-crop CNN (MPIIGaze) yaw & pitch in degrees.
    public let eyeYawDeg: Double
    public let eyePitchDeg: Double
    /// Hybrid CNN-Transformer model (GazeTR-Hybrid + Flip-TTA, ETH-XGaze pretrained) yaw & pitch in degrees.
    public let trYawDeg: Double
    public let trPitchDeg: Double
    /// Physics-based 3D gaze-ray to screen-plane intersection (cm, user perspective: +x right, +y down).
    public let rayScreenXCM: Double
    public let rayScreenYCM: Double
    public let trRayScreenXCM: Double
    public let trRayScreenYCM: Double
    /// True when the GazeTR-Hybrid Transformer model ran on this frame.
    public let hasTransformerModel: Bool
    /// Uncertainty std in degrees (Flip-TTA symmetry + inter-model + binocular disagreement).
    public let yawStdDeg: Double
    public let pitchStdDeg: Double
    /// Full-face gaze-subspace embedding.
    public let embedding: [Double]
    /// Binocular eye-crop gaze-subspace embedding (6-D).
    public let eyeEmbedding: [Double]
    /// GazeTR-Hybrid Transformer CLS token readout embedding (8-D).
    public let trEmbedding: [Double]
    public let inferenceMs: Double
    public let backendLabel: String

    public init(
        yawDeg: Double = 0,
        pitchDeg: Double = 0,
        eyeYawDeg: Double = 0,
        eyePitchDeg: Double = 0,
        trYawDeg: Double? = nil,
        trPitchDeg: Double? = nil,
        rayScreenXCM: Double = 0,
        rayScreenYCM: Double = 0,
        trRayScreenXCM: Double = 0,
        trRayScreenYCM: Double = 0,
        hasTransformerModel: Bool = false,
        yawStdDeg: Double = 5.0,
        pitchStdDeg: Double = 5.0,
        embedding: [Double] = Array(repeating: 0, count: 12),
        eyeEmbedding: [Double] = Array(repeating: 0, count: 6),
        trEmbedding: [Double] = Array(repeating: 0, count: 8),
        inferenceMs: Double = 0,
        backendLabel: String = "GazeTR + MPIIFaceGaze + EyeCNN"
    ) {
        self.yawDeg = yawDeg
        self.pitchDeg = pitchDeg
        self.eyeYawDeg = eyeYawDeg
        self.eyePitchDeg = eyePitchDeg
        self.trYawDeg = trYawDeg ?? yawDeg
        self.trPitchDeg = trPitchDeg ?? pitchDeg
        self.rayScreenXCM = rayScreenXCM
        self.rayScreenYCM = rayScreenYCM
        self.trRayScreenXCM = trRayScreenXCM
        self.trRayScreenYCM = trRayScreenYCM
        self.hasTransformerModel = hasTransformerModel
        self.yawStdDeg = yawStdDeg
        self.pitchStdDeg = pitchStdDeg
        self.embedding = embedding
        self.eyeEmbedding = eyeEmbedding
        self.trEmbedding = trEmbedding
        self.inferenceMs = inferenceMs
        self.backendLabel = backendLabel
    }
}

public struct GazeObservation: Sendable, Codable {
    public let timestamp: TimeInterval
    public let headPose: HeadPose
    public let eyeFeatures: EyePatchFeatures
    public let neural: NeuralGazeOutput
    /// Screen brightness centroid in normalized [0, 1] screen coordinates (for corneal reflection coupling).
    public let screenBrightnessCentroid: CGPoint
    public let totalPipelineMs: Double

    public init(
        timestamp: TimeInterval,
        headPose: HeadPose,
        eyeFeatures: EyePatchFeatures,
        neural: NeuralGazeOutput,
        screenBrightnessCentroid: CGPoint = CGPoint(x: 0.5, y: 0.5),
        totalPipelineMs: Double = 0
    ) {
        self.timestamp = timestamp
        self.headPose = headPose
        self.eyeFeatures = eyeFeatures
        self.neural = neural
        self.screenBrightnessCentroid = screenBrightnessCentroid
        self.totalPipelineMs = totalPipelineMs
    }

    /// High-SNR, physically grounded 57-D feature vector fusing 3D perspective-normalized neural ensemble,
    /// physics-based 3D gaze-ray screen intersections (arXiv:2502.04074), neural eyelid S-curve polynomials,
    /// binocular canthus-anchored iris/pupils, and HiFiGaze screen-coupled corneal reflection cues:
    ///   0:       bias (1.0)
    ///   1..6:    canthus-anchored binocular Vision pupils (avgX, avgY, leftX, rightX, leftY, rightY)
    ///   7..10:   roll-aligned canthus-anchored sub-pixel Timm-Barth iris (avgX, avgY, leftX, rightX)
    ///   11..12:  eyelid vertical cues (meanEAR - 0.28, upperLidOffset + 0.22 for bottom-edge/Dock)
    ///   13..15:  HiFiGaze corneal glint cues (glintX, glintY, screen-brightness-coupled glintX)
    ///   16..17:  3D-denormalized Flip-TTA MPIIFaceGaze laptop 3D gaze (yaw, pitch)
    ///   18..19:  3D-denormalized quality-weighted MPIIGaze binocular eye-crop CNN gaze (eyeYaw, eyePitch)
    ///   20..21:  3D-denormalized Flip-TTA GazeTR-Hybrid Transformer 3D gaze (trYaw, trPitch)
    ///   22..25:  Physics-based 3D ray-plane screen intersections (rayX, rayY, trRayX, trRayY in 20cm units)
    ///   26..33:  Neural nonlinear curvature & vertical eyelid S-curve (ny^2, np^2, ny*np, np^3, ty^2, tp^2, ty*tp, tp^3)
    ///   34..36:  Binocular Vision pupil quadratic curvature (avgVisX^2, avgVisY^2, avgVisX*avgVisY)
    ///   37..42:  6DoF head pose & position (yaw, pitch, roll, fx, fy, invDepth)
    ///   43..46:  top-4 MPIIFaceGaze spatial-attention embeddings
    ///   47..50:  top-4 MPIIGaze binocular eye-crop embeddings
    ///   51..56:  top-6 GazeTR-Hybrid 32-D Transformer CLS embeddings
    public func buildFeatureVector() -> [Double] {
        let ny = neural.yawDeg / 35.0
        let np = neural.pitchDeg / 35.0
        let ey = neural.eyeYawDeg / 35.0
        let ep = neural.eyePitchDeg / 35.0
        let ty = neural.trYawDeg / 35.0
        let tp = neural.trPitchDeg / 35.0

        // Physics-based 3D gaze-ray screen intersection (auto-falls back to dist * tan(angle) when rayScreen == 0).
        let distCM = max(25.0, min(130.0, headPose.estimatedDistanceCM))
        let hasFaceRay = (neural.rayScreenXCM != 0.0 || neural.rayScreenYCM != 0.0)
        let rayX = hasFaceRay
            ? (neural.rayScreenXCM / 20.0)
            : (distCM * tan(max(-1.1, min(1.1, neural.yawDeg * .pi / 180.0))) / 20.0)
        let rayY = hasFaceRay
            ? (neural.rayScreenYCM / 20.0)
            : (distCM * tan(max(-1.1, min(1.1, -neural.pitchDeg * .pi / 180.0))) / 20.0)
        let hasTRRay = (neural.trRayScreenXCM != 0.0 || neural.trRayScreenYCM != 0.0)
        let trRayX = hasTRRay
            ? (neural.trRayScreenXCM / 20.0)
            : (distCM * tan(max(-1.1, min(1.1, neural.trYawDeg * .pi / 180.0))) / 20.0)
        let trRayY = hasTRRay
            ? (neural.trRayScreenYCM / 20.0)
            : (distCM * tan(max(-1.1, min(1.1, -neural.trPitchDeg * .pi / 180.0))) / 20.0)

        let leftVisX = Double(eyeFeatures.leftVisionPupilOffset.x)
        let rightVisX = Double(eyeFeatures.rightVisionPupilOffset.x)
        let leftVisY = Double(eyeFeatures.leftVisionPupilOffset.y)
        let rightVisY = Double(eyeFeatures.rightVisionPupilOffset.y)
        let avgVisX = 0.5 * (leftVisX + rightVisX)
        let avgVisY = 0.5 * (leftVisY + rightVisY)

        let leftIrisX = Double(eyeFeatures.leftIrisOffset.x)
        let rightIrisX = Double(eyeFeatures.rightIrisOffset.x)
        let avgIrisX = 0.5 * (leftIrisX + rightIrisX)
        let avgIrisY = 0.5 * Double(eyeFeatures.leftIrisOffset.y + eyeFeatures.rightIrisOffset.y)

        let glintX = Double(eyeFeatures.cornealReflectionOffset.x)
        let glintY = Double(eyeFeatures.cornealReflectionOffset.y)
        let brightX = screenBrightnessCentroid.x.isFinite ? Double(screenBrightnessCentroid.x) - 0.5 : 0.0
        let coupledGlintX = glintX - 0.08 * brightX

        let hy = headPose.yaw
        let hp = headPose.pitch
        let hr = headPose.roll
        let fx = headPose.faceCenterX - 0.5
        let fy = headPose.faceCenterY - 0.5
        let invDepth = 60.0 / distCM - 1.0

        var v: [Double] = [
            1.0,                                    // 0: bias
            avgVisX, avgVisY,                       // 1..2: rigid canthus-anchored Vision pupil
            leftVisX, rightVisX,                    // 3..4: binocular Vision X
            leftVisY, rightVisY,                    // 5..6: binocular Vision Y
            avgIrisX, avgIrisY,                     // 7..8: roll-aligned Timm-Barth iris
            leftIrisX, rightIrisX,                  // 9..10: binocular Timm-Barth X
            eyeFeatures.meanEAR - 0.28,             // 11: eyelid aperture
            eyeFeatures.upperLidOffset + 0.22,      // 12: upper-lid descent (bottom-edge/Dock cue)
            glintX, glintY, coupledGlintX,          // 13..15: HiFiGaze corneal glint + screen luminance coupling
            ny, np,                                 // 16..17: 3D-denorm Flip-TTA MPIIFaceGaze
            ey, ep,                                 // 18..19: 3D-denorm quality-weighted MPIIGaze EyeCNN
            ty, tp,                                 // 20..21: 3D-denorm Flip-TTA GazeTR-Hybrid Transformer
            rayX, rayY, trRayX, trRayY,             // 22..25: Physics-based 3D gaze-ray screen intersections
            ny * ny, np * np, ny * np, np * np * np,// 26..29: MPIIFaceGaze curvature + vertical eyelid S-curve
            ty * ty, tp * tp, ty * tp, tp * tp * tp,// 30..33: GazeTR curvature + vertical eyelid S-curve
            avgVisX * avgVisX,                      // 34: pupil quadratic curvature
            avgVisY * avgVisY,                      // 35
            avgVisX * avgVisY,                      // 36
            hy, hp, hr,                             // 37..39: 3D head orientation (rad)
            fx, fy, invDepth                        // 40..42: 3D head translation & depth
        ]
        // 43..46: top-4 MPIIFaceGaze spatial embeddings
        for i in 0..<4 {
            v.append(i < neural.embedding.count ? neural.embedding[i] : 0.0)
        }
        // 47..50: top-4 MPIIGaze binocular eye embeddings
        for i in 0..<4 {
            v.append(i < neural.eyeEmbedding.count ? neural.eyeEmbedding[i] : 0.0)
        }
        // 51..56: top-6 GazeTR-Hybrid Transformer CLS embeddings
        for i in 0..<6 {
            v.append(i < neural.trEmbedding.count ? neural.trEmbedding[i] : 0.0)
        }
        return v
    }

    /// Low-dimensional pose vector used for Mahalanobis pose-drift uncertainty.
    public var poseVector: [Double] {
        [
            headPose.yaw,
            headPose.pitch,
            headPose.roll,
            headPose.faceCenterX,
            headPose.faceCenterY,
            headPose.estimatedDistanceCM / 60.0
        ]
    }
}

// MARK: - Calibration & Raw Prediction

public enum CalibrationSampleSource: String, Sendable, Codable {
    case explicitDot
    case smoothPursuit
    case implicitClick
    case implicitCaret
}

public struct CalibrationSample: Sendable, Codable {
    public let timestamp: TimeInterval
    public let features: [Double]
    public let poseVector: [Double]
    /// Target in normalized display coordinates [0, 1] x [0, 1].
    public let targetNorm: CGPoint
    public let weight: Double
    public let source: CalibrationSampleSource
    /// Optional target cluster identifier (used for per-dot outlier trimming,
    /// empirical within-fixation noise covariance estimation, and exact Leave-One-Dot-Out CV).
    public let groupID: String?

    public init(
        timestamp: TimeInterval,
        features: [Double],
        poseVector: [Double],
        targetNorm: CGPoint,
        weight: Double,
        source: CalibrationSampleSource,
        groupID: String? = nil
    ) {
        self.timestamp = timestamp
        self.features = features
        self.poseVector = poseVector
        self.targetNorm = targetNorm
        self.weight = weight
        self.source = source
        self.groupID = groupID
    }
}

public struct CalibratedGaze: Sendable {
    public let timestamp: TimeInterval
    /// Raw calibrated gaze point in top-left display points.
    public let rawPoint: CGPoint
    /// Predictive 1-sigma uncertainty (points) along X and Y (arXiv:2501.12801 calibrated uncertainty).
    public let sigmaX: Double
    public let sigmaY: Double
    /// True if using fitted personal calibration; false if using uncalibrated 3D-ray fallback.
    public let isCalibrated: Bool
    /// Normalized confidence [0, 1].
    public let confidence: Double

    public init(
        timestamp: TimeInterval,
        rawPoint: CGPoint,
        sigmaX: Double,
        sigmaY: Double,
        isCalibrated: Bool,
        confidence: Double
    ) {
        self.timestamp = timestamp
        self.rawPoint = rawPoint
        self.sigmaX = sigmaX
        self.sigmaY = sigmaY
        self.isCalibrated = isCalibrated
        self.confidence = confidence
    }
}

// MARK: - Screen Content Targets & Bayesian Fusion Output

public enum ScreenTargetKind: String, Sendable, Codable {
    case button
    case link
    case tab
    case textField
    case textLine
    case menuItem
    case listRow
    case imageOrVideo
    case visualSaliencyPeak
    case motionTransient
    case genericControl
}

public struct ScreenTarget: Sendable, Codable, Equatable, Identifiable {
    public let id: String
    public let kind: ScreenTargetKind
    /// Bounding box in top-left display points.
    public let frame: CGRect
    public let appName: String
    public let role: String
    public let title: String
    /// Intrinsic bottom-up / structural prior weight (0.1 ... 3.0).
    public let basePrior: Double
    /// Dynamic motion / recency boost (0 ... 2.0).
    public let dynamicBoost: Double

    public var center: CGPoint {
        CGPoint(x: frame.midX, y: frame.midY)
    }

    public init(
        id: String,
        kind: ScreenTargetKind,
        frame: CGRect,
        appName: String,
        role: String,
        title: String,
        basePrior: Double = 1.0,
        dynamicBoost: Double = 0.0
    ) {
        self.id = id
        self.kind = kind
        self.frame = frame
        self.appName = appName
        self.role = role
        self.title = title
        self.basePrior = basePrior
        self.dynamicBoost = dynamicBoost
    }
}

public enum EyeMotionState: String, Sendable, Codable {
    case fixation
    case saccade
    case readingSweep
    case blink
}

public struct FusedGazeState: Sendable {
    public let timestamp: TimeInterval
    /// Temporally filtered calibrated webcam gaze (before screen-content snap).
    public let filteredRawPoint: CGPoint
    /// Final gaze estimate after Bayesian screen-content fusion (prior-pull capped!).
    public let fusedPoint: CGPoint
    public let sigmaX: Double
    public let sigmaY: Double
    public let motionState: EyeMotionState
    /// Best matched screen target, or nil when the background/blank-space hypothesis wins.
    public let snappedTarget: ScreenTarget?
    /// Top ranked nearby candidates inside the uncertainty cone (for Option+Tab micro-disambiguation).
    public let topCandidates: [ScreenTarget]
    /// Posterior probability of snappedTarget in [0, 1].
    public let snapConfidence: Double
    /// Dwell-to-click progress [0, 1] when hands-free dwell clicking is enabled.
    public let dwellProgress: Double
    /// Estimated reading vertical drift offset in points (from Carr-style reading-line alignment).
    public let readingVerticalDriftPt: Double
    public let isCalibrated: Bool

    public init(
        timestamp: TimeInterval,
        filteredRawPoint: CGPoint,
        fusedPoint: CGPoint,
        sigmaX: Double,
        sigmaY: Double,
        motionState: EyeMotionState,
        snappedTarget: ScreenTarget?,
        topCandidates: [ScreenTarget] = [],
        snapConfidence: Double,
        dwellProgress: Double = 0,
        readingVerticalDriftPt: Double = 0,
        isCalibrated: Bool
    ) {
        self.timestamp = timestamp
        self.filteredRawPoint = filteredRawPoint
        self.fusedPoint = fusedPoint
        self.sigmaX = sigmaX
        self.sigmaY = sigmaY
        self.motionState = motionState
        self.snappedTarget = snappedTarget
        self.topCandidates = topCandidates
        self.snapConfidence = snapConfidence
        self.dwellProgress = dwellProgress
        self.readingVerticalDriftPt = readingVerticalDriftPt
        self.isCalibrated = isCalibrated
    }
}

public struct VerificationReport: Sendable, Codable {
    public let timestamp: TimeInterval
    public let meanErrorDegrees: Double
    public let meanErrorCM: Double
    public let meanErrorPoints: Double
    public let precisionSDDegrees: Double
    public let sampleCount: Int

    public init(
        timestamp: TimeInterval,
        meanErrorDegrees: Double,
        meanErrorCM: Double,
        meanErrorPoints: Double,
        precisionSDDegrees: Double,
        sampleCount: Int
    ) {
        self.timestamp = timestamp
        self.meanErrorDegrees = meanErrorDegrees
        self.meanErrorCM = meanErrorCM
        self.meanErrorPoints = meanErrorPoints
        self.precisionSDDegrees = precisionSDDegrees
        self.sampleCount = sampleCount
    }
}

public struct TelemetrySnapshot: Sendable {
    public let fps: Double
    public let neuralMs: Double
    public let neuralBackendName: String
    public let totalPipelineMs: Double
    public let viewingDistanceCM: Double
    public let headPose: HeadPose
    public let eyeFeatures: EyePatchFeatures
    public let fused: FusedGazeState
    public let explicitCalibrationCount: Int
    public let implicitCalibrationCount: Int
    public let looErrorDegrees: Double?
    public let lastVerification: VerificationReport?
    public let candidateTargetCount: Int
    public let visibleTargets: [ScreenTarget]
    public let activeDisplay: DisplayMetrics
    public let isFaceDetected: Bool
    public let statusMessage: String
    /// Live, recent, and pinned gaze context prepared for AI desktop agents (e.g., OpenAI Skydive).
    public let agentContext: AgentGazeContext

    public init(
        fps: Double,
        neuralMs: Double,
        neuralBackendName: String = "MPIIFaceGaze + EyeCNN",
        totalPipelineMs: Double,
        viewingDistanceCM: Double,
        headPose: HeadPose,
        eyeFeatures: EyePatchFeatures,
        fused: FusedGazeState,
        explicitCalibrationCount: Int,
        implicitCalibrationCount: Int,
        looErrorDegrees: Double?,
        lastVerification: VerificationReport?,
        candidateTargetCount: Int,
        visibleTargets: [ScreenTarget] = [],
        activeDisplay: DisplayMetrics,
        isFaceDetected: Bool,
        statusMessage: String,
        agentContext: AgentGazeContext = .empty
    ) {
        self.fps = fps
        self.neuralMs = neuralMs
        self.neuralBackendName = neuralBackendName
        self.totalPipelineMs = totalPipelineMs
        self.viewingDistanceCM = viewingDistanceCM
        self.headPose = headPose
        self.eyeFeatures = eyeFeatures
        self.fused = fused
        self.explicitCalibrationCount = explicitCalibrationCount
        self.implicitCalibrationCount = implicitCalibrationCount
        self.looErrorDegrees = looErrorDegrees
        self.lastVerification = lastVerification
        self.candidateTargetCount = candidateTargetCount
        self.visibleTargets = visibleTargets
        self.activeDisplay = activeDisplay
        self.isFaceDetected = isFaceDetected
        self.statusMessage = statusMessage
        self.agentContext = agentContext
    }

    public static let idle = TelemetrySnapshot(
        fps: 0,
        neuralMs: 0,
        totalPipelineMs: 0,
        viewingDistanceCM: 60,
        headPose: HeadPose(),
        eyeFeatures: EyePatchFeatures(),
        fused: FusedGazeState(
            timestamp: 0,
            filteredRawPoint: .zero,
            fusedPoint: .zero,
            sigmaX: 80,
            sigmaY: 80,
            motionState: .fixation,
            snappedTarget: nil,
            snapConfidence: 0,
            isCalibrated: false
        ),
        explicitCalibrationCount: 0,
        implicitCalibrationCount: 0,
        looErrorDegrees: nil,
        lastVerification: nil,
        candidateTargetCount: 0,
        visibleTargets: [],
        activeDisplay: DisplayMetrics(),
        isFaceDetected: false,
        statusMessage: "Ready"
    )
}
