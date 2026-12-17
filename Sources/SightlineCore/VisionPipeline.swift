import Foundation
import Vision
import CoreVideo
import CoreGraphics
import simd

/// Combines Apple Vision (face detection, 6DoF head pose, 76 landmarks, pupils),
/// EyePatchAnalyzer (sub-pixel Timm-Barth iris + corneal reflection + EAR),
/// and CoreMLGazeRunner (MobileOne-S0 3D gaze + epistemic std + subspace embedding).
///
/// Key geometric invariant:
/// Both Vision pupil offsets and Timm-Barth iris centers are measured inside a
/// **skull-anchored, roll-invariant binocular canthal frame** (inner/outer eye corners
/// normalized by inter-ocular span), NEVER relative to moving upper-eyelid boxes.
/// This eliminates vertical gaze cancellation from eyelid droop and cuts landmark jitter.
public final class VisionPipeline: @unchecked Sendable {
    private let gazeRunner: CoreMLGazeRunner?
    private let sequenceHandler = VNSequenceRequestHandler()
    private let visionLock = NSLock()
    private let stateLock = NSLock()

    /// Approximate horizontal field of view of a built-in MacBook webcam (~70 deg when Center Stage is off).
    private var _horizontalFOVDegrees: Double = 70.0
    public var horizontalFOVDegrees: Double {
        get { stateLock.withLock { _horizontalFOVDegrees } }
        set { stateLock.withLock { _horizontalFOVDegrees = newValue } }
    }

    // Adaptive open-eye EAR baseline & blink transition guard (protects against pre/post-blink spikes
    // while preventing one-way upward ratcheting / permanent blink lockout for naturally narrow eyes).
    private var baselineEAR: Double = 0.28
    private var prevEAR: Double = 0.28
    private var postBlinkHoldFrames: Int = 0
    private var consecutiveBlinkFrames: Int = 0

    public init(gazeRunner: CoreMLGazeRunner? = nil) {
        self.gazeRunner = gazeRunner
    }

    public func resetTemporalState() {
        stateLock.withLock {
            baselineEAR = 0.28
            prevEAR = 0.28
            postBlinkHoldFrames = 0
            consecutiveBlinkFrames = 0
        }
        gazeRunner?.resetTemporalState()
    }

    /// Processes a single camera frame and returns a complete GazeObservation if a face is found.
    public func process(
        pixelBuffer: CVPixelBuffer,
        timestamp: TimeInterval,
        screenBrightnessCentroid: CGPoint = CGPoint(x: 0.5, y: 0.5)
    ) -> GazeObservation? {
        let t0 = CFAbsoluteTimeGetCurrent()

        // Stage 1: Fast face rectangle detection (rev 3 populates continuous yaw, pitch, roll on macOS).
        let rectRequest = VNDetectFaceRectanglesRequest()
        rectRequest.revision = VNDetectFaceRectanglesRequestRevision3
        do {
            try visionLock.withLock {
                try sequenceHandler.perform([rectRequest], on: pixelBuffer, orientation: .up)
            }
        } catch {
            return nil
        }

        guard let rectFaces = rectRequest.results, !rectFaces.isEmpty,
              let primaryRectFace = rectFaces.max(by: {
                  ($0.boundingBox.width * $0.boundingBox.height) < ($1.boundingBox.width * $1.boundingBox.height)
              }) else {
            gazeRunner?.resetTemporalState()
            return nil
        }

        // Stage 2: 76-point facial landmarks & sub-pixel pupils anchored on the primary face.
        let landmarkRequest = VNDetectFaceLandmarksRequest()
        landmarkRequest.revision = VNDetectFaceLandmarksRequestRevision3
        landmarkRequest.inputFaceObservations = [primaryRectFace]
        do {
            try visionLock.withLock {
                try sequenceHandler.perform([landmarkRequest], on: pixelBuffer, orientation: .up)
            }
        } catch {
            return nil
        }

        guard let face = landmarkRequest.results?.first else {
            return nil
        }

        let imgW = CGFloat(CVPixelBufferGetWidth(pixelBuffer))
        let imgH = CGFloat(CVPixelBufferGetHeight(pixelBuffer))
        let bbox = face.boundingBox

        // Convert eye contours and pupils into aspect-correct top-left image pixels.
        var leftEyePx: [CGPoint] = []
        var rightEyePx: [CGPoint] = []
        var leftPupilPx: CGPoint?
        var rightPupilPx: CGPoint?
        var noseTipPx: CGPoint?
        var mouthCenterPx: CGPoint?

        if let lm = face.landmarks {
            if let le = lm.leftEye {
                leftEyePx = le.normalizedPoints.map { toTopLeftPixel($0, bbox: bbox, imgW: imgW, imgH: imgH) }
                if let lp = lm.leftPupil?.normalizedPoints.first {
                    leftPupilPx = toTopLeftPixel(lp, bbox: bbox, imgW: imgW, imgH: imgH)
                }
            }
            if let re = lm.rightEye {
                rightEyePx = re.normalizedPoints.map { toTopLeftPixel($0, bbox: bbox, imgW: imgW, imgH: imgH) }
                if let rp = lm.rightPupil?.normalizedPoints.first {
                    rightPupilPx = toTopLeftPixel(rp, bbox: bbox, imgW: imgW, imgH: imgH)
                }
            }
            if let crest = lm.noseCrest?.normalizedPoints, let tip = crest.last {
                noseTipPx = toTopLeftPixel(tip, bbox: bbox, imgW: imgW, imgH: imgH)
            } else if let nosePts = lm.nose?.normalizedPoints, !nosePts.isEmpty {
                let c = centroid(of: nosePts.map { toTopLeftPixel($0, bbox: bbox, imgW: imgW, imgH: imgH) })
                noseTipPx = c
            }
            if let lips = lm.outerLips?.normalizedPoints, !lips.isEmpty {
                mouthCenterPx = centroid(of: lips.map { toTopLeftPixel($0, bbox: bbox, imgW: imgW, imgH: imgH) })
            }
        }

        // Build skull-anchored, roll-invariant binocular canthal frame.
        // We sort the two eye centroids by image X so axis u ALWAYS points image-left -> image-right.
        var uAxis = CGPoint(x: 1, y: 0)
        var vAxis = CGPoint(x: 0, y: 1) // points down in top-left pixel coordinates (+y screen)
        var leftCanthusMid = CGPoint.zero
        var rightCanthusMid = CGPoint.zero
        var leftCanthusWidth: CGFloat = 0
        var rightCanthusWidth: CGFloat = 0
        var interOcularPx: CGFloat = bbox.width * imgW * 0.42
        var eyeMidPx = CGPoint(x: bbox.midX * imgW, y: (1.0 - bbox.midY) * imgH)

        if !leftEyePx.isEmpty && !rightEyePx.isEmpty {
            let lc0 = centroid(of: leftEyePx)
            let rc0 = centroid(of: rightEyePx)
            let (firstC, secondC) = lc0.x <= rc0.x ? (lc0, rc0) : (rc0, lc0)
            let dx0 = secondC.x - firstC.x
            let dy0 = secondC.y - firstC.y
            let d0 = max(1.0, hypot(dx0, dy0))
            let u0 = CGPoint(x: dx0 / d0, y: dy0 / d0)

            let lGeom = canthusGeometry(contourPx: leftEyePx, along: u0)
            let rGeom = canthusGeometry(contourPx: rightEyePx, along: u0)
            leftCanthusMid = lGeom.midpoint
            leftCanthusWidth = lGeom.width
            rightCanthusMid = rGeom.midpoint
            rightCanthusWidth = rGeom.width

            let (mA, mB) = leftCanthusMid.x <= rightCanthusMid.x
                ? (leftCanthusMid, rightCanthusMid)
                : (rightCanthusMid, leftCanthusMid)
            let dx = mB.x - mA.x
            let dy = mB.y - mA.y
            let span = hypot(dx, dy)
            if span > 12.0 {
                interOcularPx = span
                uAxis = CGPoint(x: dx / span, y: dy / span)
                vAxis = CGPoint(x: -uAxis.y, y: uAxis.x)
                eyeMidPx = CGPoint(x: 0.5 * (mA.x + mB.x), y: 0.5 * (mA.y + mB.y))
            }
        } else if !leftEyePx.isEmpty {
            let lGeom = canthusGeometry(contourPx: leftEyePx, along: uAxis)
            leftCanthusMid = lGeom.midpoint
            leftCanthusWidth = lGeom.width
        } else if !rightEyePx.isEmpty {
            let rGeom = canthusGeometry(contourPx: rightEyePx, along: uAxis)
            rightCanthusMid = rGeom.midpoint
            rightCanthusWidth = rGeom.width
        }

        // Rigid bone-anchored scale for pupil & iris offsets (~0.30 * inter-ocular distance).
        let rigidEyeScale = max(12.0, interOcularPx * 0.30)

        // 1. Head pose (Vision rev-3 native yaw/pitch/roll with continuous landmark geometric fallback).
        let lmRoll = atan2(Double(uAxis.y), Double(uAxis.x))
        var lmYaw = 0.0
        var lmPitch = 0.0
        if let nose = noseTipPx, interOcularPx > 12.0 {
            let rel = CGPoint(x: nose.x - eyeMidPx.x, y: nose.y - eyeMidPx.y)
            let noseX = Double(rel.x * uAxis.x + rel.y * uAxis.y) / Double(interOcularPx)
            // User turning right shifts nose toward image-left (-u) -> positive yaw.
            lmYaw = max(-0.85, min(0.85, -atan(2.1 * noseX)))

            if let mouth = mouthCenterPx {
                let eyeToNose = Double(rel.x * vAxis.x + rel.y * vAxis.y) / Double(interOcularPx)
                let nm = CGPoint(x: mouth.x - nose.x, y: mouth.y - nose.y)
                let noseToMouth = Double(nm.x * vAxis.x + nm.y * vAxis.y) / Double(interOcularPx)
                let totalV = max(0.25, eyeToNose + noseToMouth)
                let ratio = eyeToNose / totalV
                // Tilting head up reduces eye-to-nose relative to nose-to-mouth -> positive pitch.
                lmPitch = max(-0.75, min(0.75, (0.55 - ratio) * 2.2))
            }
        }

        // Prefer Vision's continuous angles when populated (without rejecting exact 0.0 straight-ahead!),
        // falling back seamlessly to landmark geometry only when Vision leaves the property nil.
        // Per Apple Vision VNObservation.h:
        // - `face.yaw`:   positive = counterclockwise (user turning LEFT)  -> negate for canonical +RIGHT
        // - `face.pitch`: positive = nodding head DOWN                     -> negate for canonical +UP
        // - `face.roll`:  positive = counterclockwise in Y-up coords       -> negate for top-left +CW
        let visionYaw = face.yaw?.doubleValue ?? primaryRectFace.yaw?.doubleValue
        let visionPitch = face.pitch?.doubleValue ?? primaryRectFace.pitch?.doubleValue
        let visionRoll = face.roll?.doubleValue ?? primaryRectFace.roll?.doubleValue

        let yaw: Double
        if let vy = visionYaw, vy.isFinite {
            yaw = -vy
        } else {
            yaw = lmYaw
        }
        let pitch: Double
        if let vp = visionPitch, vp.isFinite {
            pitch = -vp
        } else {
            pitch = lmPitch
        }
        let roll: Double
        if let vr = visionRoll, vr.isFinite {
            roll = -vr
        } else {
            roll = lmRoll
        }

        // Convert inter-ocular pixel span to physical camera viewing distance (cm) using IPD = 6.3 cm.
        let interOcularNorm = Double(interOcularPx / max(1.0, imgW))
        let tanHalfFOV = tan((horizontalFOVDegrees * 0.5) * .pi / 180.0)
        let cosYaw = max(0.5, cos(yaw))
        let rawDistCM = (6.3 * cosYaw / max(0.03, interOcularNorm)) / (2.0 * tanHalfFOV)
        let clampedDistCM = min(130.0, max(25.0, rawDistCM))

        let headPose = HeadPose(
            yaw: yaw,
            pitch: pitch,
            roll: roll,
            faceCenterX: 1.0 - Double(bbox.midX), // mirrored user perspective
            faceCenterY: 1.0 - Double(bbox.midY), // top-left Y
            faceWidthNorm: Double(bbox.width),
            estimatedDistanceCM: clampedDistCM
        )

        // 2. Roll-invariant Eye Aspect Ratio (EAR) + separate upper-eyelid descent cue (bottom-edge/Dock)
        //    + adaptive blink & eyelid-closing guard.
        let leftEAR = rollInvariantEAR(contourPx: leftEyePx, midpoint: leftCanthusMid, width: leftCanthusWidth, vAxis: vAxis)
        let rightEAR = rollInvariantEAR(contourPx: rightEyePx, midpoint: rightCanthusMid, width: rightCanthusWidth, vAxis: vAxis)
        let meanEAR = 0.5 * (leftEAR + rightEAR)
        let leftUpperLid = upperLidRelativeOffset(contourPx: leftEyePx, midpoint: leftCanthusMid, rigidScale: rigidEyeScale, vAxis: vAxis)
        let rightUpperLid = upperLidRelativeOffset(contourPx: rightEyePx, midpoint: rightCanthusMid, rigidScale: rigidEyeScale, vAxis: vAxis)
        let meanUpperLid = 0.5 * (leftUpperLid + rightUpperLid)

        let isBlinking: Bool = stateLock.withLock {
            let adaptiveThresh = max(0.115, min(0.21, baselineEAR * 0.64))
            let earDelta = abs(meanEAR - prevEAR)
            let rapidClosing = (prevEAR - meanEAR) > 0.045 && meanEAR < baselineEAR * 0.80
            let rawBlink = meanEAR < adaptiveThresh || rapidClosing
            prevEAR = meanEAR

            if rawBlink {
                consecutiveBlinkFrames += 1
                // Real blinks last ~100–400 ms (3–12 frames). If EAR stays steady >= 0.11 for >= 25 frames (~0.8s),
                // the user's natural relaxed/downward-gaze eye opening is below the old threshold: adapt baseline
                // downward cleanly so narrow/hooded eyelids never get locked permanently in "Blink"!
                if consecutiveBlinkFrames >= 25 && meanEAR >= 0.11 && earDelta < 0.02 {
                    baselineEAR = 0.85 * baselineEAR + 0.15 * meanEAR
                    postBlinkHoldFrames = 0
                    return false
                }
                // Hold 2 extra frames after blink ends so half-open reopening artifacts never spike gaze.
                postBlinkHoldFrames = 2
                return true
            }
            consecutiveBlinkFrames = 0
            if postBlinkHoldFrames > 0 {
                postBlinkHoldFrames -= 1
                return true
            }
            // Gently adapt open-eye baseline in both directions when eyes are open & steady.
            if meanEAR > 0.13 && meanEAR < 0.48 && earDelta < 0.03 {
                baselineEAR = 0.96 * baselineEAR + 0.04 * meanEAR
            }
            return false
        }

        // 3. Skull-anchored Vision pupil offsets (mirrored X so +x = right on screen, +y = down on screen).
        // If glasses glare or head turn temporarily drops one pupil, mirror the valid eye cleanly
        // instead of averaging with (0, 0) (which would pull binocular gaze 50% toward screen center!).
        var leftVisOffset: CGPoint?
        var rightVisOffset: CGPoint?
        if let lp = leftPupilPx, leftCanthusWidth > 4.0 {
            let rel = CGPoint(x: lp.x - leftCanthusMid.x, y: lp.y - leftCanthusMid.y)
            leftVisOffset = CGPoint(
                x: -(rel.x * uAxis.x + rel.y * uAxis.y) / rigidEyeScale,
                y: (rel.x * vAxis.x + rel.y * vAxis.y) / rigidEyeScale
            )
        }
        if let rp = rightPupilPx, rightCanthusWidth > 4.0 {
            let rel = CGPoint(x: rp.x - rightCanthusMid.x, y: rp.y - rightCanthusMid.y)
            rightVisOffset = CGPoint(
                x: -(rel.x * uAxis.x + rel.y * uAxis.y) / rigidEyeScale,
                y: (rel.x * vAxis.x + rel.y * vAxis.y) / rigidEyeScale
            )
        }
        let resolvedLeftVis = leftVisOffset ?? rightVisOffset ?? .zero
        let resolvedRightVis = rightVisOffset ?? leftVisOffset ?? .zero

        // 4. High-res roll-aligned sub-pixel Timm-Barth iris localization inside canthus-anchored 40:24 crops.
        // Extracting strictly along (uAxis, vAxis) keeps the iris circular and eliminates roll-coupled vertical bias!
        var leftIris: CGPoint?
        var rightIris: CGPoint?
        var leftIrisConf = 0.0
        var rightIrisConf = 0.0
        var cornealSum = CGPoint.zero
        var cornealCount = 0
        var confSum = 0.0
        var confCount = 0

        if !isBlinking {
            if leftCanthusWidth >= 8.0 {
                let cropW = min(imgW - 2, max(leftCanthusWidth * 1.45, rigidEyeScale * 1.35))
                let cropH = min(imgH - 2, cropW * (24.0 / 40.0))
                if let lPatch = EyePatchAnalyzer.extractRotatedGrayscalePatch(
                    from: pixelBuffer,
                    center: leftCanthusMid,
                    widthPx: cropW,
                    heightPx: cropH,
                    uAxis: uAxis,
                    vAxis: vAxis,
                    targetWidth: 40,
                    targetHeight: 24,
                    mirrorHorizontally: false,
                    applyHistogramEqualization: false
                ) {
                    let res = EyePatchAnalyzer.localizeIris(grayscale: lPatch, width: 40, height: 24)
                    if res.confidence > 0.02 {
                        let duPx = (((res.irisCenter.x + 0.5) / 40.0) - 0.5) * cropW
                        let dvPx = (((res.irisCenter.y + 0.5) / 24.0) - 0.5) * cropH
                        leftIris = CGPoint(
                            x: -duPx / rigidEyeScale,
                            y: dvPx / rigidEyeScale
                        )
                        leftIrisConf = res.confidence
                        cornealSum.x += -res.cornealOffset.x
                        cornealSum.y += res.cornealOffset.y
                        cornealCount += 1
                        confSum += res.confidence
                        confCount += 1
                    }
                }
            }

            if rightCanthusWidth >= 8.0 {
                let cropW = min(imgW - 2, max(rightCanthusWidth * 1.45, rigidEyeScale * 1.35))
                let cropH = min(imgH - 2, cropW * (24.0 / 40.0))
                if let rPatch = EyePatchAnalyzer.extractRotatedGrayscalePatch(
                    from: pixelBuffer,
                    center: rightCanthusMid,
                    widthPx: cropW,
                    heightPx: cropH,
                    uAxis: uAxis,
                    vAxis: vAxis,
                    targetWidth: 40,
                    targetHeight: 24,
                    mirrorHorizontally: false,
                    applyHistogramEqualization: false
                ) {
                    let res = EyePatchAnalyzer.localizeIris(grayscale: rPatch, width: 40, height: 24)
                    if res.confidence > 0.02 {
                        let duPx = (((res.irisCenter.x + 0.5) / 40.0) - 0.5) * cropW
                        let dvPx = (((res.irisCenter.y + 0.5) / 24.0) - 0.5) * cropH
                        rightIris = CGPoint(
                            x: -duPx / rigidEyeScale,
                            y: dvPx / rigidEyeScale
                        )
                        rightIrisConf = res.confidence
                        cornealSum.x += -res.cornealOffset.x
                        cornealSum.y += res.cornealOffset.y
                        cornealCount += 1
                        confSum += res.confidence
                        confCount += 1
                    }
                }
            }
        }

        let resolvedLeftIris = leftIris ?? rightIris ?? .zero
        let resolvedRightIris = rightIris ?? leftIris ?? .zero
        let avgCorneal = cornealCount > 0
            ? CGPoint(x: cornealSum.x / CGFloat(cornealCount), y: cornealSum.y / CGFloat(cornealCount))
            : .zero
        let avgConf = confCount > 0 ? confSum / Double(confCount) : 0.0

        let eyeFeatures = EyePatchFeatures(
            leftIrisOffset: resolvedLeftIris,
            rightIrisOffset: resolvedRightIris,
            leftVisionPupilOffset: resolvedLeftVis,
            rightVisionPupilOffset: resolvedRightVis,
            cornealReflectionOffset: avgCorneal,
            leftEAR: leftEAR,
            rightEAR: rightEAR,
            upperLidOffset: meanUpperLid,
            isBlinking: isBlinking,
            irisConfidence: avgConf
        )

        // 5. Run 3D perspective-normalized laptop-domain CoreML ensemble:
        //    GazeTR-Hybrid + MPIIFaceGaze (both with built-in batch=2 Flip-TTA)
        //    + quality-weighted perspective-normalized MPIIGaze binocular 36x60 eye-crop CNN.
        var neural = NeuralGazeOutput(backendLabel: gazeRunner?.activeBackendName ?? "Geometric")
        if !isBlinking, let runner = gazeRunner {
            // Sort the two canthal centers by image X so image-left is always the user's right eye
            // (mirrored horizontally per ptgaze left-eye convention) and image-right is the user's left eye.
            var rightEye60x36Mirrored: [Float]?
            var leftEye60x36: [Float]?
            var rightEyeVirtRot: simd_double3x3?
            var leftEyeVirtRot: simd_double3x3?
            var rightEyeWeight = 0.5
            var leftEyeWeight = 0.5

            if leftCanthusWidth >= 8.0 && rightCanthusWidth >= 8.0 {
                let leftIsImageLeft = leftCanthusMid.x <= rightCanthusMid.x
                let imgLeftMid = leftIsImageLeft ? leftCanthusMid : rightCanthusMid
                let imgLeftW = leftIsImageLeft ? leftCanthusWidth : rightCanthusWidth
                let imgLeftEAR = leftIsImageLeft ? leftEAR : rightEAR
                let imgLeftConf = leftIsImageLeft ? leftIrisConf : rightIrisConf

                let imgRightMid = leftIsImageLeft ? rightCanthusMid : leftCanthusMid
                let imgRightW = leftIsImageLeft ? rightCanthusWidth : leftCanthusWidth
                let imgRightEAR = leftIsImageLeft ? rightEAR : leftEAR
                let imgRightConf = leftIsImageLeft ? rightIrisConf : leftIrisConf

                // Compute per-eye quality weights from openness (EAR), iris contrast, and head-yaw visibility:
                // turning head right (+yaw) turns nose bridge toward user's right eye (image-left),
                // giving user's left eye (image-right) cleaner unoccluded visibility.
                let yawBiasL = max(0.65, min(1.35, 1.0 + 0.55 * yaw))
                let yawBiasR = max(0.65, min(1.35, 1.0 - 0.55 * yaw))
                rightEyeWeight = max(0.15, min(1.0, imgLeftEAR / 0.24)) * (0.65 + 0.35 * min(1.0, imgLeftConf)) * yawBiasR
                leftEyeWeight = max(0.15, min(1.0, imgRightEAR / 0.24)) * (0.65 + 0.35 * min(1.0, imgRightConf)) * yawBiasL

                let depthMM = clampedDistCM * 10.0
                if let rNorm = PerspectiveNormalizer.computeNormalization(
                    imageWidth: Double(imgW),
                    imageHeight: Double(imgH),
                    horizontalFOVDegrees: horizontalFOVDegrees,
                    targetPixelTopLeft: imgLeftMid,
                    depthMM: depthMM,
                    headYawRad: yaw,
                    headRollRad: lmRoll,
                    roiWidth: 60.0,
                    roiHeight: 36.0,
                    focalNorm: 960.0,
                    distanceNormMM: 600.0
                ), let lNorm = PerspectiveNormalizer.computeNormalization(
                    imageWidth: Double(imgW),
                    imageHeight: Double(imgH),
                    horizontalFOVDegrees: horizontalFOVDegrees,
                    targetPixelTopLeft: imgRightMid,
                    depthMM: depthMM,
                    headYawRad: yaw,
                    headRollRad: lmRoll,
                    roiWidth: 60.0,
                    roiHeight: 36.0,
                    focalNorm: 960.0,
                    distanceNormMM: 600.0
                ) {
                    rightEye60x36Mirrored = PerspectiveNormalizer.warpToGrayscale(
                        source: pixelBuffer,
                        inverseHomography: rNorm.inverseHomography,
                        targetWidth: 60,
                        targetHeight: 36,
                        mirrorHorizontally: true,
                        applyHistogramEqualization: true
                    )
                    leftEye60x36 = PerspectiveNormalizer.warpToGrayscale(
                        source: pixelBuffer,
                        inverseHomography: lNorm.inverseHomography,
                        targetWidth: 60,
                        targetHeight: 36,
                        mirrorHorizontally: false,
                        applyHistogramEqualization: true
                    )
                    rightEyeVirtRot = rNorm.virtualRotation
                    leftEyeVirtRot = lNorm.virtualRotation
                } else {
                    let eyeW = max(max(imgLeftW, imgRightW) * 1.25, interOcularPx * 0.58)
                    let eyeH = eyeW * (36.0 / 60.0)
                    rightEye60x36Mirrored = EyePatchAnalyzer.extractRotatedGrayscalePatch(
                        from: pixelBuffer,
                        center: imgLeftMid,
                        widthPx: eyeW,
                        heightPx: eyeH,
                        uAxis: uAxis,
                        vAxis: vAxis,
                        targetWidth: 60,
                        targetHeight: 36,
                        mirrorHorizontally: true,
                        applyHistogramEqualization: true
                    )
                    leftEye60x36 = EyePatchAnalyzer.extractRotatedGrayscalePatch(
                        from: pixelBuffer,
                        center: imgRightMid,
                        widthPx: eyeW,
                        heightPx: eyeH,
                        uAxis: uAxis,
                        vAxis: vAxis,
                        targetWidth: 60,
                        targetHeight: 36,
                        mirrorHorizontally: false,
                        applyHistogramEqualization: true
                    )
                }
            }

            if let out = try? runner.predict(
                from: pixelBuffer,
                visionFaceRect: bbox,
                eyeMidTopLeftPx: (!leftEyePx.isEmpty && !rightEyePx.isEmpty) ? eyeMidPx : nil,
                interOcularPx: (!leftEyePx.isEmpty && !rightEyePx.isEmpty) ? interOcularPx : nil,
                vAxisTopLeft: vAxis,
                headYawRad: yaw,
                headPitchRad: pitch,
                headRollRad: lmRoll,
                horizontalFOVDegrees: horizontalFOVDegrees,
                viewingDistanceCM: clampedDistCM,
                rightEyeGray60x36Mirrored: rightEye60x36Mirrored,
                leftEyeGray60x36: leftEye60x36,
                rightEyeWeight: rightEyeWeight,
                leftEyeWeight: leftEyeWeight,
                rightEyeVirtualRotation: rightEyeVirtRot,
                leftEyeVirtualRotation: leftEyeVirtRot,
                mirrorHorizontally: true
            ) {
                neural = out
            }
        } else if isBlinking {
            gazeRunner?.resetNeuralMedian()
        }

        let totalMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        return GazeObservation(
            timestamp: timestamp,
            headPose: headPose,
            eyeFeatures: eyeFeatures,
            neural: neural,
            screenBrightnessCentroid: screenBrightnessCentroid,
            totalPipelineMs: totalMs
        )
    }

    // MARK: - Rigid Canthal Geometry Helpers

    private func toTopLeftPixel(_ normInFace: CGPoint, bbox: CGRect, imgW: CGFloat, imgH: CGFloat) -> CGPoint {
        let nx = bbox.origin.x + normInFace.x * bbox.width
        let ny = bbox.origin.y + normInFace.y * bbox.height
        return CGPoint(x: nx * imgW, y: (1.0 - ny) * imgH)
    }

    private func centroid(of points: [CGPoint]) -> CGPoint {
        guard !points.isEmpty else { return .zero }
        var sx: CGFloat = 0
        var sy: CGFloat = 0
        for p in points {
            sx += p.x
            sy += p.y
        }
        return CGPoint(x: sx / CGFloat(points.count), y: sy / CGFloat(points.count))
    }

    /// Finds the two extreme points along the binocular eye-line axis (medial & lateral canthi),
    /// returning their skull-anchored midpoint and inter-canthal width.
    private func canthusGeometry(contourPx: [CGPoint], along u: CGPoint) -> (midpoint: CGPoint, width: CGFloat) {
        guard !contourPx.isEmpty else { return (.zero, 0) }
        var minProj = CGFloat.greatestFiniteMagnitude
        var maxProj = -CGFloat.greatestFiniteMagnitude
        var pMin = contourPx[0]
        var pMax = contourPx[0]
        for p in contourPx {
            let proj = p.x * u.x + p.y * u.y
            if proj < minProj {
                minProj = proj
                pMin = p
            }
            if proj > maxProj {
                maxProj = proj
                pMax = p
            }
        }
        let mid = CGPoint(x: 0.5 * (pMin.x + pMax.x), y: 0.5 * (pMin.y + pMax.y))
        let w = hypot(pMax.x - pMin.x, pMax.y - pMin.y)
        return (mid, w)
    }

    /// Computes roll-invariant Eye Aspect Ratio (eyelid opening perpendicular to eye axis / canthus width).
    private func rollInvariantEAR(
        contourPx: [CGPoint],
        midpoint: CGPoint,
        width: CGFloat,
        vAxis: CGPoint
    ) -> Double {
        guard contourPx.count >= 4, width > 4.0 else { return 0.28 }
        var minV = CGFloat.greatestFiniteMagnitude
        var maxV = -CGFloat.greatestFiniteMagnitude
        for p in contourPx {
            let dv = (p.x - midpoint.x) * vAxis.x + (p.y - midpoint.y) * vAxis.y
            minV = min(minV, dv)
            maxV = max(maxV, dv)
        }
        let h = Double(maxV - minV)
        return max(0.02, min(0.65, h / Double(width)))
    }

    /// Computes skull-anchored upper-eyelid vertical position relative to the canthal line
    /// (negative = high open lid, moves toward 0 / positive as upper lid drops when looking down at Dock).
    private func upperLidRelativeOffset(
        contourPx: [CGPoint],
        midpoint: CGPoint,
        rigidScale: CGFloat,
        vAxis: CGPoint
    ) -> Double {
        guard contourPx.count >= 4, rigidScale > 4.0 else { return -0.22 }
        var minV = CGFloat.greatestFiniteMagnitude
        for p in contourPx {
            let dv = (p.x - midpoint.x) * vAxis.x + (p.y - midpoint.y) * vAxis.y
            if dv < minV { minV = dv }
        }
        return max(-0.65, min(0.35, Double(minV / rigidScale)))
    }
}
