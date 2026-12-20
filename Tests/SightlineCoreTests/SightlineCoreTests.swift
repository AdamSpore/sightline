import XCTest
import CoreVideo
import CoreGraphics
import Network
@testable import SightlineCore

final class SightlineCoreTests: XCTestCase {

    // MARK: - 1. CoreML MobileOne-S0 Gaze Runner

    func testLaptopDomainCoreMLBackbonesLoadAndRunFast() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let faceURL = repoRoot.appendingPathComponent("Resources/SightlineLaptopGaze.mlmodelc")
        let eyeURL = repoRoot.appendingPathComponent("Resources/SightlineEyeGaze.mlmodelc")
        XCTAssertTrue(FileManager.default.fileExists(atPath: faceURL.path), "SightlineLaptopGaze.mlmodelc must exist")
        XCTAssertTrue(FileManager.default.fileExists(atPath: eyeURL.path), "SightlineEyeGaze.mlmodelc must exist")

        let runner = try CoreMLGazeRunner(modelURL: faceURL, eyeModelURL: eyeURL)
        XCTAssertTrue(runner.activeBackendName.contains("MPIIFaceGaze"), "Expected MPIIFaceGaze backend, got \(runner.activeBackendName)")
        XCTAssertTrue(runner.activeBackendName.contains("EyeCNN"), "Expected binocular EyeCNN backend, got \(runner.activeBackendName)")

        var pb: CVPixelBuffer?
        XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, 224, 224, kCVPixelFormatType_32BGRA, nil, &pb), kCVReturnSuccess)
        let buffer = try XCTUnwrap(pb)
        CVPixelBufferLockBaseAddress(buffer, [])
        if let base = CVPixelBufferGetBaseAddress(buffer) {
            let stride = CVPixelBufferGetBytesPerRow(buffer)
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            for y in 0..<224 {
                for x in 0..<224 {
                    let p = y * stride + x * 4
                    ptr[p] = UInt8((x * 255) / 224)
                    ptr[p + 1] = UInt8((y * 255) / 224)
                    ptr[p + 2] = 140
                    ptr[p + 3] = 255
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(buffer, [])

        // Synthetic 60x36 grayscale eye patches (dark center iris on light sclera)
        var eyePatch = [Float](repeating: 0.78, count: 60 * 36)
        for y in 0..<36 {
            for x in 0..<60 {
                if hypot(Float(x) - 30.0, Float(y) - 18.0) < 9.0 {
                    eyePatch[y * 60 + x] = 0.16
                }
            }
        }

        // Warmup
        _ = try runner.predictRawFaceBuffer(buffer)
        _ = try runner.predictBinocularEyePatches(rightEyeMirrored: eyePatch, leftEye: eyePatch, headPitchRad: 0.05, headYawRad: -0.04)

        var totalFaceMs = 0.0
        var lastFace = NeuralGazeOutput()
        let runs = 15
        for _ in 0..<runs {
            lastFace = try runner.predictRawFaceBuffer(buffer)
            totalFaceMs += lastFace.inferenceMs
        }
        let avgFaceMs = totalFaceMs / Double(runs)

        let eyeT0 = CFAbsoluteTimeGetCurrent()
        var lastEye: (yawDeg: Double, pitchDeg: Double, disagreementYawDeg: Double, disagreementPitchDeg: Double, embedding: [Double])?
        for _ in 0..<runs {
            lastEye = try runner.predictBinocularEyePatches(
                rightEyeMirrored: eyePatch,
                leftEye: eyePatch,
                headPitchRad: 0.05,
                headYawRad: -0.04
            )
        }
        let avgEyeMs = (CFAbsoluteTimeGetCurrent() - eyeT0) * 1000.0 / Double(runs)
        let eyeOut = try XCTUnwrap(lastEye)

        XCTAssertTrue(lastFace.yawDeg.isFinite && abs(lastFace.yawDeg) <= 90)
        XCTAssertTrue(lastFace.pitchDeg.isFinite && abs(lastFace.pitchDeg) <= 90)
        XCTAssertEqual(lastFace.embedding.count, 6)
        XCTAssertTrue(eyeOut.yawDeg.isFinite && abs(eyeOut.yawDeg) <= 90)
        XCTAssertTrue(eyeOut.pitchDeg.isFinite && abs(eyeOut.pitchDeg) <= 90)
        XCTAssertEqual(eyeOut.embedding.count, 6)
        XCTAssertLessThan(avgFaceMs + avgEyeMs, 10.0, "Combined MPIIFaceGaze + EyeCNN latency should be < 10 ms")
        print(String(format: "[Bench] MPIIFaceGaze: %.2f ms | Binocular EyeCNN: %.2f ms", avgFaceMs, avgEyeMs))
    }

    // MARK: - 1b. Legacy CoreML MobileOne-S0 Gaze Runner Fallback

    func testCoreMLGazeRunnerLoadsAndRunsFast() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let modelURL = repoRoot.appendingPathComponent("Resources/SightlineGaze.mlmodelc")
        XCTAssertTrue(FileManager.default.fileExists(atPath: modelURL.path), "Compiled CoreML model must exist at \(modelURL.path)")

        let runner = try CoreMLGazeRunner(modelURL: modelURL)

        var pb: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault, 448, 448, kCVPixelFormatType_32BGRA, nil, &pb
        )
        XCTAssertEqual(status, kCVReturnSuccess)
        let buffer = try XCTUnwrap(pb)

        // Fill with a deterministic synthetic gradient
        CVPixelBufferLockBaseAddress(buffer, [])
        if let base = CVPixelBufferGetBaseAddress(buffer) {
            let stride = CVPixelBufferGetBytesPerRow(buffer)
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            for y in 0..<448 {
                for x in 0..<448 {
                    let p = y * stride + x * 4
                    ptr[p] = UInt8((x * 255) / 448)
                    ptr[p + 1] = UInt8((y * 255) / 448)
                    ptr[p + 2] = 128
                    ptr[p + 3] = 255
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(buffer, [])

        // Warmup
        _ = try runner.predictRawFaceBuffer(buffer)

        var totalMs = 0.0
        var lastOut = NeuralGazeOutput()
        let runs = 15
        for _ in 0..<runs {
            lastOut = try runner.predictRawFaceBuffer(buffer)
            totalMs += lastOut.inferenceMs
        }
        let avgMs = totalMs / Double(runs)

        XCTAssertTrue(lastOut.yawDeg.isFinite && abs(lastOut.yawDeg) <= 180)
        XCTAssertTrue(lastOut.pitchDeg.isFinite && abs(lastOut.pitchDeg) <= 180)
        XCTAssertGreaterThan(lastOut.yawStdDeg, 0.01)
        XCTAssertEqual(lastOut.embedding.count, 12)
        XCTAssertLessThan(avgMs, 15.0, "MobileOne-S0 CoreML inference should run well under 15 ms (got \(avgMs) ms)")
        print(String(format: "[Bench] CoreML SightlineGaze avg latency: %.2f ms", avgMs))
    }

    // MARK: - 2. Sub-Pixel Timm-Barth Iris + Corneal Specular Glint

    func testTimmBarthSubPixelIrisLocalization() {
        let w = 40
        let h = 24
        let trueCX: Float = 23.35
        let trueCY: Float = 11.70
        let radius: Float = 5.4

        // Render synthetic eye patch: bright sclera (0.85), dark iris circle (0.15), specular glint at (+1.8, -1.2)
        var patch = [Float](repeating: 0.85, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let d = hypot(Float(x) - trueCX, Float(y) - trueCY)
                // Smooth antialiased limbus edge
                let t = max(0, min(1, (d - (radius - 0.8)) / 1.6))
                var val: Float = 0.15 + 0.70 * t
                let gd = hypot(Float(x) - (trueCX + 1.8), Float(y) - (trueCY - 1.2))
                if gd < 1.1 {
                    val = min(1.0, val + 0.75 * (1.0 - gd / 1.1))
                }
                patch[y * w + x] = val
            }
        }

        let res = EyePatchAnalyzer.localizeIris(grayscale: patch, width: w, height: h)
        let err = hypot(Double(res.irisCenter.x) - Double(trueCX), Double(res.irisCenter.y) - Double(trueCY))
        XCTAssertLessThan(err, 0.75, "Sub-pixel Timm-Barth iris error should be < 0.75 px (got \(err))")
        XCTAssertGreaterThan(res.cornealOffset.x, 0.01, "Specular glint should be detected to the right of iris center")
        XCTAssertLessThan(res.cornealOffset.y, -0.01, "Specular glint should be detected above iris center")

        // Verify 256-bin histogram equalization expands low-contrast indoor eye patch cleanly to [0, 1]
        let dimPatch = patch.map { 0.20 + $0 * 0.25 }
        let eq = EyePatchAnalyzer.equalizeHistogram(dimPatch)
        XCTAssertEqual(eq.count, dimPatch.count)
        XCTAssertLessThan(eq.min() ?? 1.0, 0.05)
        XCTAssertGreaterThan(eq.max() ?? 0.0, 0.95)
    }

    // MARK: - 3. Personal Ridge/RBF Calibrator + Head Pose + Huber Outlier Rejection

    func testPersonalCalibratorAccuracyAndOutlierRejection() {
        let tmpURL = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("sightline-test-cal-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        let calibrator = PersonalCalibrator(profileURL: tmpURL)
        let display = DisplayMetrics()

        // Verify uncalibrated geometric fallback maps (-10 deg downward pitch, 0 deg yaw) near screen center!
        let uncalObs = GazeObservation(
            timestamp: 0.0,
            headPose: HeadPose(estimatedDistanceCM: 60.0),
            eyeFeatures: EyePatchFeatures(),
            neural: NeuralGazeOutput(yawDeg: 0.0, pitchDeg: -10.0)
        )
        let uncalPred = calibrator.predict(observation: uncalObs, display: display)
        XCTAssertFalse(uncalPred.isCalibrated)
        XCTAssertEqual(Double(uncalPred.rawPoint.x / display.frameTopLeft.width), 0.5, accuracy: 0.05)
        XCTAssertEqual(Double(uncalPred.rawPoint.y / display.frameTopLeft.height), 0.49, accuracy: 0.08)

        func syntheticObservation(targetNorm: CGPoint, headYaw: Double, headPitch: Double, t: TimeInterval) -> GazeObservation {
            // Realistic forward model with kappa offset (+3.5 deg yaw, -2.0 deg pitch) & head-pose coupling
            let gx = (Double(targetNorm.x) - 0.5) * 32.0 + 3.5 - headYaw * 24.0
            let gy = (Double(targetNorm.y) - 0.5) * 20.0 - 2.0 - headPitch * 18.0
            let irisX = (Double(targetNorm.x) - 0.5) * 0.28 - headYaw * 0.15
            let irisY = (Double(targetNorm.y) - 0.5) * 0.22 - headPitch * 0.12
            return GazeObservation(
                timestamp: t,
                headPose: HeadPose(yaw: headYaw, pitch: headPitch, roll: 0.02, faceCenterX: 0.5 + headYaw * 0.1, faceCenterY: 0.48, faceWidthNorm: 0.26, estimatedDistanceCM: 60.0),
                eyeFeatures: EyePatchFeatures(
                    leftIrisOffset: CGPoint(x: irisX, y: irisY),
                    rightIrisOffset: CGPoint(x: irisX * 0.98, y: irisY * 1.02),
                    leftVisionPupilOffset: CGPoint(x: irisX * 0.9, y: irisY * 0.9),
                    rightVisionPupilOffset: CGPoint(x: irisX * 0.9, y: irisY * 0.9),
                    cornealReflectionOffset: CGPoint(x: -irisX * 0.1, y: -irisY * 0.1),
                    leftEAR: 0.29,
                    rightEAR: 0.28,
                    isBlinking: false,
                    irisConfidence: 0.9
                ),
                neural: NeuralGazeOutput(yawDeg: gx, pitchDeg: gy, yawStdDeg: 5.0, pitchStdDeg: 5.0)
            )
        }

        // Build 9-point grid + tilted center poses (45 samples with explicit dot groupIDs)
        let xs: [CGFloat] = [0.1, 0.5, 0.9]
        let ys: [CGFloat] = [0.1, 0.5, 0.9]
        var samples: [CalibrationSample] = []
        var t = 1.0
        var dotIdx = 0
        for y in ys {
            for x in xs {
                for (hy, hp) in [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.14, -0.06), (-0.12, 0.07)] {
                    let pt = CGPoint(x: x, y: y)
                    let obs = syntheticObservation(targetNorm: pt, headYaw: hy, headPitch: hp, t: t)
                    samples.append(CalibrationSample(
                        timestamp: t,
                        features: obs.buildFeatureVector(),
                        poseVector: obs.poseVector,
                        targetNorm: pt,
                        weight: 1.0,
                        source: .explicitDot,
                        groupID: "dot_\(dotIdx)"
                    ))
                    t += 0.1
                }
                dotIdx += 1
            }
        }
        calibrator.replaceExplicitSamples(samples)
        XCTAssertTrue(calibrator.isFitted)

        // Evaluate on 4 unseen held-out targets under unseen head poses
        let unseen: [(CGPoint, Double, Double)] = [
            (CGPoint(x: 0.25, y: 0.30), 0.08, -0.03),
            (CGPoint(x: 0.75, y: 0.30), -0.09, 0.04),
            (CGPoint(x: 0.70, y: 0.75), 0.05, 0.05),
            (CGPoint(x: 0.30, y: 0.70), -0.06, -0.04)
        ]
        var totalDeg = 0.0
        for (pt, hy, hp) in unseen {
            let obs = syntheticObservation(targetNorm: pt, headYaw: hy, headPitch: hp, t: t)
            let pred = calibrator.predict(observation: obs, display: display)
            let targetPt = CGPoint(x: pt.x * display.frameTopLeft.width, y: pt.y * display.frameTopLeft.height)
            let errCM = display.pointsToCM(CGPoint(x: pred.rawPoint.x - targetPt.x, y: pred.rawPoint.y - targetPt.y))
            totalDeg += display.cmToDegrees(errCM, viewingDistanceCM: 60.0)
        }
        let meanDeg = totalDeg / Double(unseen.count)
        XCTAssertLessThan(meanDeg, 0.8, "Held-out synthetic accuracy should be < 0.8 deg (got \(meanDeg))")

        // Verify physical pose floors prevent small head shifts from blowing up gaze predictions!
        let stillObs = syntheticObservation(targetNorm: CGPoint(x: 0.5, y: 0.5), headYaw: 0, headPitch: 0, t: 9.0)
        let shiftedHeadObs = GazeObservation(
            timestamp: 9.1,
            headPose: HeadPose(
                yaw: 0, pitch: 0, roll: 0.02,
                faceCenterX: stillObs.headPose.faceCenterX + 0.015,
                faceCenterY: stillObs.headPose.faceCenterY + 0.015,
                faceWidthNorm: 0.26, estimatedDistanceCM: 60.0
            ),
            eyeFeatures: stillObs.eyeFeatures,
            neural: stillObs.neural
        )
        let pStill = calibrator.predict(observation: stillObs, display: display).rawPoint
        let pShifted = calibrator.predict(observation: shiftedHeadObs, display: display).rawPoint
        let headShiftDeltaPt = hypot(Double(pShifted.x - pStill.x), Double(pShifted.y - pStill.y))
        XCTAssertLessThan(headShiftDeltaPt, 55.0, "A ~1cm head shift must NOT explode calibrated gaze (got \(headShiftDeltaPt) pt)")

        // Verify Huber / Mahalanobis outlier gate REJECTS a blind no-look click across the screen!
        let lookTopLeft = syntheticObservation(targetNorm: CGPoint(x: 0.15, y: 0.15), headYaw: 0, headPitch: 0, t: 10.0)
        let wildClickBottomRight = CGPoint(x: display.frameTopLeft.width * 0.90, y: display.frameTopLeft.height * 0.90)
        let acceptedWild = calibrator.addImplicitSample(observation: lookTopLeft, targetLocalPoint: wildClickBottomRight, display: display)
        XCTAssertFalse(acceptedWild, "Outlier blind click must be rejected by implicit calibration gate")

        // Verify a genuine nearby pre-click sample IS accepted
        let genuineClick = CGPoint(x: display.frameTopLeft.width * 0.16, y: display.frameTopLeft.height * 0.16)
        let acceptedGood = calibrator.addImplicitSample(observation: lookTopLeft, targetLocalPoint: genuineClick, display: display)
        XCTAssertTrue(acceptedGood, "Consistent pre-click sample should be accepted")
    }

    func testCalibratorNoiseCovarianceRegularizationDampsNoisyNeuralChannel() {
        let tmpURL = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("sightline-test-noise-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        let calibrator = PersonalCalibrator(profileURL: tmpURL)
        let display = DisplayMetrics()

        // Verify uncalibrated geometric fallback maps (-10 deg downward pitch, 0 deg yaw) near screen center!
        let uncalObs = GazeObservation(
            timestamp: 0.0,
            headPose: HeadPose(estimatedDistanceCM: 60.0),
            eyeFeatures: EyePatchFeatures(),
            neural: NeuralGazeOutput(yawDeg: 0.0, pitchDeg: -10.0)
        )
        let uncalPred = calibrator.predict(observation: uncalObs, display: display)
        XCTAssertFalse(uncalPred.isCalibrated)
        XCTAssertEqual(Double(uncalPred.rawPoint.x / display.frameTopLeft.width), 0.5, accuracy: 0.05)
        XCTAssertEqual(Double(uncalPred.rawPoint.y / display.frameTopLeft.height), 0.49, accuracy: 0.08)

        // Construct 9 dots x 7 frames where Vision pupil is clean (±0.004 jitter)
        // while neural yaw/pitch have huge ±6 deg per-frame noise AND 1 frame has a massive outlier spike.
        var samples: [CalibrationSample] = []
        var t = 1.0
        let xs: [CGFloat] = [0.1, 0.5, 0.9]
        let ys: [CGFloat] = [0.1, 0.5, 0.9]
        let noiseSeq: [Double] = [-6.5, 5.8, -4.9, 6.2, -5.5, 4.7, -3.8]
        var dotIdx = 0
        for y in ys {
            for x in xs {
                for k in 0..<7 {
                    let pt = CGPoint(x: x, y: y)
                    let jitterVis = (k % 2 == 0 ? 0.003 : -0.003)
                    // Inject a massive outlier spike on k == 6 of dot 0 (should be trimmed by MAD!)
                    let outlierX = (dotIdx == 0 && k == 6) ? 0.45 : 0.0
                    let visX = (Double(x) - 0.5) * 0.25 + jitterVis + outlierX
                    let visY = (Double(y) - 0.5) * 0.20 - jitterVis
                    let noisyYaw = (Double(x) - 0.5) * 28.0 + noiseSeq[k]
                    let noisyPitch = (Double(y) - 0.5) * 18.0 - noiseSeq[(k + 2) % 7]
                    let obs = GazeObservation(
                        timestamp: t,
                        headPose: HeadPose(yaw: 0, pitch: 0, roll: 0, faceCenterX: 0.5, faceCenterY: 0.5, faceWidthNorm: 0.26, estimatedDistanceCM: 60),
                        eyeFeatures: EyePatchFeatures(
                            leftIrisOffset: CGPoint(x: visX * 0.85, y: visY * 0.85),
                            rightIrisOffset: CGPoint(x: visX * 0.85, y: visY * 0.85),
                            leftVisionPupilOffset: CGPoint(x: visX, y: visY),
                            rightVisionPupilOffset: CGPoint(x: visX, y: visY),
                            cornealReflectionOffset: .zero,
                            leftEAR: 0.28 - (Double(y) - 0.5) * 0.06,
                            rightEAR: 0.28 - (Double(y) - 0.5) * 0.06,
                            isBlinking: false,
                            irisConfidence: 0.9
                        ),
                        neural: NeuralGazeOutput(yawDeg: noisyYaw, pitchDeg: noisyPitch, yawStdDeg: 7.0, pitchStdDeg: 7.0)
                    )
                    samples.append(CalibrationSample(
                        timestamp: t,
                        features: obs.buildFeatureVector(),
                        poseVector: obs.poseVector,
                        targetNorm: pt,
                        weight: 1.0,
                        source: .explicitDot,
                        groupID: "dot_\(dotIdx)"
                    ))
                    t += 0.1
                }
                dotIdx += 1
            }
        }
        calibrator.replaceExplicitSamples(samples)
        XCTAssertTrue(calibrator.isFitted)

        // Evaluate jitter at fixed center (0.5, 0.5) when neural yaw/pitch swing wildly by +/- 6 deg!
        var xsOut: [Double] = []
        var ysOut: [Double] = []
        for k in 0..<7 {
            let obs = GazeObservation(
                timestamp: 20.0 + Double(k) * 0.033,
                headPose: HeadPose(yaw: 0, pitch: 0, roll: 0, faceCenterX: 0.5, faceCenterY: 0.5, faceWidthNorm: 0.26, estimatedDistanceCM: 60),
                eyeFeatures: EyePatchFeatures(
                    leftIrisOffset: .zero, rightIrisOffset: .zero,
                    leftVisionPupilOffset: .zero, rightVisionPupilOffset: .zero,
                    cornealReflectionOffset: .zero,
                    leftEAR: 0.28, rightEAR: 0.28, isBlinking: false, irisConfidence: 0.9
                ),
                neural: NeuralGazeOutput(yawDeg: noiseSeq[k], pitchDeg: -noiseSeq[(k + 2) % 7])
            )
            let pred = calibrator.predict(observation: obs, display: display)
            xsOut.append(Double(pred.rawPoint.x))
            ysOut.append(Double(pred.rawPoint.y))
        }
        let mx = xsOut.reduce(0, +) / Double(xsOut.count)
        let my = ysOut.reduce(0, +) / Double(ysOut.count)
        let sdX = sqrt(xsOut.reduce(0) { $0 + ($1 - mx) * ($1 - mx) } / Double(xsOut.count))
        let sdY = sqrt(ysOut.reduce(0) { $0 + ($1 - my) * ($1 - my) } / Double(ysOut.count))
        XCTAssertLessThan(sdX, 25.0, "Noise-covariance regularization must heavily damp noisy neural X jitter (got SD=\(sdX) pt)")
        XCTAssertLessThan(sdY, 25.0, "Noise-covariance regularization must heavily damp noisy neural Y jitter (got SD=\(sdY) pt)")
    }

    func testDriftRecenterAnd3DHeadTranslationCompensation() {
        let tmpURL = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("sightline-test-drift-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        let calibrator = PersonalCalibrator(profileURL: tmpURL)
        let display = DisplayMetrics()

        // Verify uncalibrated geometric fallback maps (-10 deg downward pitch, 0 deg yaw) near screen center!
        let uncalObs = GazeObservation(
            timestamp: 0.0,
            headPose: HeadPose(estimatedDistanceCM: 60.0),
            eyeFeatures: EyePatchFeatures(),
            neural: NeuralGazeOutput(yawDeg: 0.0, pitchDeg: -10.0)
        )
        let uncalPred = calibrator.predict(observation: uncalObs, display: display)
        XCTAssertFalse(uncalPred.isCalibrated)
        XCTAssertEqual(Double(uncalPred.rawPoint.x / display.frameTopLeft.width), 0.5, accuracy: 0.05)
        XCTAssertEqual(Double(uncalPred.rawPoint.y / display.frameTopLeft.height), 0.49, accuracy: 0.08)

        func makeObs(targetNorm: CGPoint, faceCenterX: Double = 0.5, faceCenterY: Double = 0.5, t: TimeInterval = 1.0) -> GazeObservation {
            let visX = (Double(targetNorm.x) - 0.5) * 0.26
            let visY = (Double(targetNorm.y) - 0.5) * 0.22
            let yaw = (Double(targetNorm.x) - 0.5) * 28.0
            let pitch = (Double(targetNorm.y) - 0.5) * 18.0
            return GazeObservation(
                timestamp: t,
                headPose: HeadPose(
                    yaw: 0, pitch: 0, roll: 0,
                    faceCenterX: faceCenterX, faceCenterY: faceCenterY,
                    faceWidthNorm: 0.26, estimatedDistanceCM: 60.0
                ),
                eyeFeatures: EyePatchFeatures(
                    leftIrisOffset: CGPoint(x: visX, y: visY),
                    rightIrisOffset: CGPoint(x: visX, y: visY),
                    leftVisionPupilOffset: CGPoint(x: visX, y: visY),
                    rightVisionPupilOffset: CGPoint(x: visX, y: visY),
                    cornealReflectionOffset: .zero,
                    leftEAR: 0.28 - (Double(targetNorm.y) - 0.5) * 0.05,
                    rightEAR: 0.28 - (Double(targetNorm.y) - 0.5) * 0.05,
                    upperLidOffset: -0.22 + (Double(targetNorm.y) - 0.5) * 0.14,
                    isBlinking: false,
                    irisConfidence: 0.95
                ),
                neural: NeuralGazeOutput(
                    yawDeg: yaw, pitchDeg: pitch,
                    eyeYawDeg: yaw, eyePitchDeg: pitch,
                    yawStdDeg: 3.5, pitchStdDeg: 3.5
                )
            )
        }

        // Fit on 9 stationary dots (still head at faceCenterX = 0.5)
        var samples: [CalibrationSample] = []
        let coords: [CGFloat] = [0.08, 0.50, 0.92]
        var idx = 0
        var t = 1.0
        for y in coords {
            for x in coords {
                let pt = CGPoint(x: x, y: y)
                for _ in 0..<6 {
                    let obs = makeObs(targetNorm: pt, t: t)
                    samples.append(CalibrationSample(
                        timestamp: t, features: obs.buildFeatureVector(), poseVector: obs.poseVector,
                        targetNorm: pt, weight: 1.0, source: .explicitDot, groupID: "g_\(idx)"
                    ))
                    t += 0.05
                }
                idx += 1
            }
        }
        calibrator.replaceExplicitSamples(samples)
        XCTAssertTrue(calibrator.isFitted)

        // 1. Verify Post-Ridge debiasing keeps far corner accurate (< 0.8 deg error, no severe shrinkage)
        let cornerObs = makeObs(targetNorm: CGPoint(x: 0.08, y: 0.92), t: 10.0)
        let cornerPred = calibrator.predict(observation: cornerObs, display: display)
        let cornerTrue = CGPoint(x: 0.08 * display.frameTopLeft.width, y: 0.92 * display.frameTopLeft.height)
        let cornerErrDeg = display.cmToDegrees(
            display.pointsToCM(CGPoint(x: cornerPred.rawPoint.x - cornerTrue.x, y: cornerPred.rawPoint.y - cornerTrue.y)),
            viewingDistanceCM: 60.0
        )
        XCTAssertLessThan(cornerErrDeg, 0.8, "Post-Ridge debiased corner error must be < 0.8 deg (got \(cornerErrDeg))")

        // 2. Verify 3D head-translation compensation moves gaze right when user slides head right (+0.07)
        let centerStill = calibrator.predict(observation: makeObs(targetNorm: CGPoint(x: 0.5, y: 0.5), faceCenterX: 0.50), display: display)
        let centerSlidRight = calibrator.predict(observation: makeObs(targetNorm: CGPoint(x: 0.5, y: 0.5), faceCenterX: 0.57), display: display)
        XCTAssertGreaterThan(centerSlidRight.rawPoint.x - centerStill.rawPoint.x, 40.0, "3D head translation right must shift gaze right")
        XCTAssertLessThan(centerSlidRight.rawPoint.x - centerStill.rawPoint.x, 260.0, "3D head translation compensation must remain safely bounded")

        // 3. Verify 1-point drift recenter (Option+R) cancels a systematic offset and rejects wild mismatches
        let driftedObs = makeObs(targetNorm: CGPoint(x: 0.44, y: 0.55), t: 12.0)
        let trueCenterPt = CGPoint(x: display.frameTopLeft.width * 0.50, y: display.frameTopLeft.height * 0.50)
        XCTAssertTrue(calibrator.applyDriftRecenter(observation: driftedObs, knownLocalPoint: trueCenterPt, display: display))
        let recentered = calibrator.predict(observation: driftedObs, display: display)
        XCTAssertEqual(recentered.rawPoint.x, trueCenterPt.x, accuracy: 4.0)
        XCTAssertEqual(recentered.rawPoint.y, trueCenterPt.y, accuracy: 4.0)

        // Wild far-corner anchor must be rejected without corrupting drift offset
        let farCornerPt = CGPoint(x: display.frameTopLeft.width * 0.95, y: display.frameTopLeft.height * 0.05)
        XCTAssertFalse(calibrator.applyDriftRecenter(observation: driftedObs, knownLocalPoint: farCornerPt, display: display))
    }

    // MARK: - 4. Bayesian Screen-Content Fusion + Anti-Hallucination + Reading-Line Drift

    func testBayesianFusionSnapsAndPreventsHallucination() {
        let fusion = BayesianGazeFusion()
        let btnA = ScreenTarget(
            id: "btn-save",
            kind: .button,
            frame: CGRect(x: 400, y: 300, width: 110, height: 34),
            appName: "Xcode",
            role: "AXButton",
            title: "Build",
            basePrior: 1.85
        )
        let btnB = ScreenTarget(
            id: "btn-cancel",
            kind: .button,
            frame: CGRect(x: 680, y: 300, width: 100, height: 34),
            appName: "Xcode",
            role: "AXButton",
            title: "Cancel",
            basePrior: 1.85
        )

        // Case 1: Raw gaze sits 35 pt below btnA inside sigma=65 -> should snap cleanly to btnA.
        let nearBtnA = CGPoint(x: 455, y: 352)
        let resSnap = fusion.fuse(
            filteredRawPoint: nearBtnA,
            sigmaX: 65,
            sigmaY: 65,
            motionState: .fixation,
            isCalibrated: true,
            candidates: [btnA, btnB],
            cursorLocalPoint: nil,
            cursorRecentlyMoved: false,
            timestamp: 1.0
        )
        XCTAssertEqual(resSnap.snappedTarget?.id, "btn-save")
        XCTAssertGreaterThan(resSnap.snapConfidence, 0.55)
        // Pull distance must remain strictly capped <= maxPullSigma * sigma
        let pullDist = hypot(Double(resSnap.fusedPoint.x - nearBtnA.x), Double(resSnap.fusedPoint.y - nearBtnA.y))
        XCTAssertLessThanOrEqual(pullDist, fusion.maxPullSigma * 65.0 + 1e-3)

        // Case 2: User stares at blank space 260 pt away -> background T_empty MUST win (zero hallucination!).
        let blankSpace = CGPoint(x: 120, y: 620)
        let resBlank = fusion.fuse(
            filteredRawPoint: blankSpace,
            sigmaX: 60,
            sigmaY: 60,
            motionState: .fixation,
            isCalibrated: true,
            candidates: [btnA, btnB],
            cursorLocalPoint: nil,
            cursorRecentlyMoved: false,
            timestamp: 2.0
        )
        XCTAssertNil(resBlank.snappedTarget, "Blank space should never hallucinate a distant button snap")
        XCTAssertEqual(resBlank.fusedPoint.x, blankSpace.x, accuracy: 0.001)
        XCTAssertEqual(resBlank.fusedPoint.y, blankSpace.y, accuracy: 0.001)

        // Case 3: Schmitt-trigger stability — once locked on btnA, a brief 1-frame excursion
        // slightly closer to btnB must not immediately flicker off btnA.
        let lock1 = fusion.fuse(
            filteredRawPoint: CGPoint(x: 455, y: 320),
            sigmaX: 70, sigmaY: 70, motionState: .fixation, isCalibrated: true,
            candidates: [btnA, btnB], cursorLocalPoint: nil, cursorRecentlyMoved: false, timestamp: 3.0
        )
        XCTAssertEqual(lock1.snappedTarget?.id, "btn-save")
        let blip = fusion.fuse(
            filteredRawPoint: CGPoint(x: 590, y: 320),
            sigmaX: 70, sigmaY: 70, motionState: .fixation, isCalibrated: true,
            candidates: [btnA, btnB], cursorLocalPoint: nil, cursorRecentlyMoved: false, timestamp: 3.033
        )
        XCTAssertEqual(blip.snappedTarget?.id, "btn-save", "Single-frame boundary fluctuation must keep existing lock without flicker")

        // Case 4: Dense toolbar (12 neighboring buttons + coarse saliency box) must snap cleanly
        // to the exact button under gaze rather than being diluted or stolen by coarse saliency.
        let denseFusion = BayesianGazeFusion()
        var toolbar: [ScreenTarget] = (0..<12).map { i in
            ScreenTarget(
                id: "tb-\(i)",
                kind: .button,
                frame: CGRect(x: CGFloat(100 + i * 52), y: 80, width: 44, height: 32),
                appName: "Chrome",
                role: "AXButton",
                title: "Tool \(i)",
                basePrior: 2.35
            )
        }
        toolbar.append(ScreenTarget(
            id: "sck-sal-r0-c2",
            kind: .visualSaliencyPeak,
            frame: CGRect(x: 320, y: 0, width: 220, height: 220),
            appName: "Screen",
            role: "Saliency",
            title: "Visual Content Region",
            basePrior: 0.90
        ))
        // Gaze right near Tool 5 (center x = 100 + 5*52 + 22 = 382, y = 96)
        let denseRes = denseFusion.fuse(
            filteredRawPoint: CGPoint(x: 385, y: 102),
            sigmaX: 65, sigmaY: 65, motionState: .fixation, isCalibrated: true,
            candidates: toolbar, cursorLocalPoint: nil, cursorRecentlyMoved: false, timestamp: 4.0
        )
        XCTAssertEqual(denseRes.snappedTarget?.id, "tb-5", "Dense toolbar must snap onto the exact Accessibility button under gaze")
    }

    func testReadingLineVerticalDriftCorrection() {
        let fusion = BayesianGazeFusion()
        let lines = (0..<3).map { i in
            ScreenTarget(
                id: "line-\(i)",
                kind: .textLine,
                frame: CGRect(x: 200, y: CGFloat(300 + i * 28), width: 600, height: 22),
                appName: "Safari",
                role: "AXTextLine",
                title: "Line \(i) of article text",
                basePrior: 1.25
            )
        }

        // Simulate user reading line-0 (center y=311) with +18 pt downward vertical drift (raw y=329)
        var lastState: FusedGazeState?
        for step in 0..<5 {
            lastState = fusion.fuse(
                filteredRawPoint: CGPoint(x: CGFloat(260 + step * 70), y: 318),
                sigmaX: 55,
                sigmaY: 55,
                motionState: .readingSweep,
                isCalibrated: true,
                candidates: lines,
                cursorLocalPoint: nil,
                cursorRecentlyMoved: false,
                timestamp: Double(step) * 0.2
            )
        }
        XCTAssertEqual(lastState?.snappedTarget?.id, "line-0")
        XCTAssertLessThan(lastState?.readingVerticalDriftPt ?? 0, 0, "Negative drift offset should pull drifted downward reading gaze back onto line-0")
    }

    func testCursorTrajectoryConeTypingCaretAndCandidateCycling() {
        let fusion = BayesianGazeFusion()
        let btnLeft = ScreenTarget(
            id: "btn-left",
            kind: .button,
            frame: CGRect(x: 420, y: 300, width: 80, height: 34),
            appName: "Safari",
            role: "AXButton",
            title: "Back",
            basePrior: 2.2
        )
        let btnRight = ScreenTarget(
            id: "btn-right",
            kind: .button,
            frame: CGRect(x: 540, y: 300, width: 80, height: 34),
            appName: "Safari",
            role: "AXButton",
            title: "Forward",
            basePrior: 2.2
        )

        // Gaze is dead-center between btnLeft (midX=460) and btnRight (midX=580).
        // Moving cursor rapidly rightward from (470, 317) toward btnRight boosts btnRight via forward cone!
        let trajRes = fusion.fuse(
            filteredRawPoint: CGPoint(x: 520, y: 317),
            sigmaX: 70,
            sigmaY: 70,
            motionState: .fixation,
            isCalibrated: true,
            candidates: [btnLeft, btnRight],
            cursorLocalPoint: CGPoint(x: 470, y: 317),
            cursorRecentlyMoved: true,
            cursorVelocityPtPerSec: CGPoint(x: 340, y: 0),
            recentlyTyped: false,
            candidateCycleOffset: 0,
            timestamp: 1.0
        )
        XCTAssertEqual(trajRes.snappedTarget?.id, "btn-right", "Forward cursor trajectory cone must break ties in favor of the target being approached")
        XCTAssertEqual(trajRes.topCandidates.count, 2, "Top nearby candidates should be populated for Option+Tab cycling")

        // Option+Tab (candidateCycleOffset = 1) must cleanly switch focus to the 2nd candidate
        // and stay frozen on it even if gaze jitters slightly toward the other button on the next frame!
        let cycled = fusion.fuse(
            filteredRawPoint: CGPoint(x: 520, y: 317),
            sigmaX: 70,
            sigmaY: 70,
            motionState: .fixation,
            isCalibrated: true,
            candidates: [btnLeft, btnRight],
            cursorLocalPoint: CGPoint(x: 470, y: 317),
            cursorRecentlyMoved: true,
            cursorVelocityPtPerSec: CGPoint(x: 340, y: 0),
            recentlyTyped: false,
            candidateCycleOffset: 1,
            timestamp: 1.05
        )
        XCTAssertEqual(cycled.snappedTarget?.id, "btn-left", "Option+Tab candidate cycle offset must select secondary candidate")
        let cycledJitter = fusion.fuse(
            filteredRawPoint: CGPoint(x: 505, y: 317),
            sigmaX: 70,
            sigmaY: 70,
            motionState: .fixation,
            isCalibrated: true,
            candidates: [btnLeft, btnRight],
            cursorLocalPoint: CGPoint(x: 470, y: 317),
            cursorRecentlyMoved: true,
            cursorVelocityPtPerSec: CGPoint(x: 340, y: 0),
            recentlyTyped: false,
            candidateCycleOffset: 1,
            timestamp: 1.09
        )
        XCTAssertEqual(cycledJitter.snappedTarget?.id, "btn-left", "Frozen Option+Tab cycle list must not flip under minor gaze jitter")

        // Active typing caret boost when user recently typed
        let caretFusion = BayesianGazeFusion()
        let caret = ScreenTarget(
            id: "ax-caret-Notes",
            kind: .textField,
            frame: CGRect(x: 540, y: 300, width: 28, height: 24),
            appName: "Notes",
            role: "AXTextCaret",
            title: "Hello world",
            basePrior: 2.35,
            dynamicBoost: 0.45
        )
        let typingRes = caretFusion.fuse(
            filteredRawPoint: CGPoint(x: 520, y: 312),
            sigmaX: 70,
            sigmaY: 70,
            motionState: .fixation,
            isCalibrated: true,
            candidates: [btnLeft, caret],
            cursorLocalPoint: nil,
            cursorRecentlyMoved: false,
            cursorVelocityPtPerSec: .zero,
            recentlyTyped: true,
            candidateCycleOffset: 0,
            timestamp: 2.0
        )
        XCTAssertEqual(typingRes.snappedTarget?.id, "ax-caret-Notes", "Active typing caret must win when user is actively typing")

        // Progressive fixation sharpening: steady noisy frames around Tab A (x=300) next to Tab B (x=355)
        // must accumulate centroid & sharpen effective sigma so Tab A locks with high confidence.
        let tabFusion = BayesianGazeFusion()
        let tabA = ScreenTarget(id: "tab-a", kind: .tab, frame: CGRect(x: 275, y: 40, width: 50, height: 28), appName: "Chrome", role: "AXTab", title: "Docs", basePrior: 2.15)
        let tabB = ScreenTarget(id: "tab-b", kind: .tab, frame: CGRect(x: 330, y: 40, width: 50, height: 28), appName: "Chrome", role: "AXTab", title: "Mail", basePrior: 2.15)
        var lastTabRes: FusedGazeState?
        for i in 0..<8 {
            let jitter: CGFloat = (i % 2 == 0) ? 14 : -14
            lastTabRes = tabFusion.fuse(
                filteredRawPoint: CGPoint(x: 300 + jitter, y: 54),
                sigmaX: 68, sigmaY: 68,
                motionState: .fixation, isCalibrated: true,
                candidates: [tabA, tabB],
                cursorLocalPoint: nil, cursorRecentlyMoved: false,
                timestamp: 5.0 + Double(i) * 0.033
            )
        }
        XCTAssertEqual(lastTabRes?.snappedTarget?.id, "tab-a")
        XCTAssertGreaterThan(lastTabRes?.snapConfidence ?? 0, 0.65)
    }

    // MARK: - 5. Two-Frame Confirmed Saccade & Normalized 1-Euro Temporal Filter

    func testTemporalFilterSmoothsFixationRejectsSpikesAndSnapsConfirmedSaccade() {
        let filter = TemporalGazeFilter()
        // Steady fixation around (500, 400) with +/- 28 pt webcam jitter
        var outPt = CGPoint.zero
        for i in 0..<12 {
            let jitter: CGFloat = (i % 2 == 0) ? 28 : -28
            let (pt, state) = filter.update(
                rawPoint: CGPoint(x: 500 + jitter, y: 400 - jitter),
                timestamp: Double(i) * (1.0 / 30.0),
                isBlinking: false
            )
            outPt = pt
            XCTAssertEqual(state, .fixation)
        }
        XCTAssertLessThan(abs(outPt.x - 500), 8.0, "Fixation jitter should be strongly damped")

        // Single-frame 350 pt wild spike MUST be rejected without twitching or firing .saccade!
        let preSpike = outPt
        let (spikePt, spikeState) = filter.update(rawPoint: CGPoint(x: 850, y: 120), timestamp: 0.43, isBlinking: false)
        XCTAssertEqual(spikeState, .fixation, "Single-frame spike must not trigger false saccade")
        XCTAssertEqual(spikePt.x, preSpike.x, accuracy: 0.01, "Reticle must stay rock-steady during 1-frame spike")

        // Next frame returns to fixation -> spike completely discarded!
        let (recoverPt, recoverState) = filter.update(rawPoint: CGPoint(x: 504, y: 398), timestamp: 0.46, isBlinking: false)
        XCTAssertEqual(recoverState, .fixation)
        XCTAssertLessThan(abs(recoverPt.x - 500), 10.0)

        // Genuine 2-frame ballistic saccade to (950, 400): frame 1 holds, frame 2 confirms & snaps!
        let (_, sacc1State) = filter.update(rawPoint: CGPoint(x: 945, y: 405), timestamp: 0.50, isBlinking: false)
        XCTAssertEqual(sacc1State, .fixation)
        let (sacc2Pt, sacc2State) = filter.update(rawPoint: CGPoint(x: 955, y: 395), timestamp: 0.533, isBlinking: false)
        XCTAssertEqual(sacc2State, .saccade)
        XCTAssertEqual(sacc2Pt.x, 950, accuracy: 0.01)
        XCTAssertEqual(sacc2Pt.y, 400, accuracy: 0.01)

        // Blink -> freezes position cleanly, including 2-frame post-blink eyelid-reopening cooldown
        let (blinkPt, blinkState) = filter.update(rawPoint: CGPoint(x: 950, y: 980), timestamp: 0.566, isBlinking: true)
        XCTAssertEqual(blinkState, .blink)
        XCTAssertEqual(blinkPt.y, 400, accuracy: 0.01)
        let (postBlink1, _) = filter.update(rawPoint: CGPoint(x: 950, y: 760), timestamp: 0.60, isBlinking: false)
        XCTAssertEqual(postBlink1.y, 400, accuracy: 0.01, "Post-blink cooldown must reject reopening eyelid dip")
    }

    // MARK: - 6. ScreenCaptureKit Saliency & Motion Kernel

    func testScreenSaliencyDetectsMotionAndLuminanceCentroid() throws {
        let analyzer = ScreenSaliencyAnalyzer()

        func makeBuffer(brightTopRight: Bool) throws -> CVPixelBuffer {
            var pb: CVPixelBuffer?
            XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, 320, 200, kCVPixelFormatType_32BGRA, nil, &pb), kCVReturnSuccess)
            let buf = try XCTUnwrap(pb)
            CVPixelBufferLockBaseAddress(buf, [])
            if let base = CVPixelBufferGetBaseAddress(buf) {
                let stride = CVPixelBufferGetBytesPerRow(buf)
                let ptr = base.assumingMemoryBound(to: UInt8.self)
                for y in 0..<200 {
                    for x in 0..<320 {
                        let p = y * stride + x * 4
                        let isPopup = brightTopRight && x >= 220 && x < 300 && y >= 15 && y < 75
                        let v: UInt8 = isPopup ? 245 : 24
                        ptr[p] = v; ptr[p + 1] = v; ptr[p + 2] = v; ptr[p + 3] = 255
                    }
                }
            }
            CVPixelBufferUnlockBaseAddress(buf, [])
            return buf
        }

        analyzer.analyze(pixelBuffer: try makeBuffer(brightTopRight: false))
        analyzer.analyze(pixelBuffer: try makeBuffer(brightTopRight: true))

        let centroid = analyzer.latestBrightnessCentroid()
        XCTAssertGreaterThan(centroid.x, 0.65, "Brightness centroid should shift right toward bright popup")
        XCTAssertLessThan(centroid.y, 0.35, "Brightness centroid should shift up toward bright popup")

        let targets = analyzer.latestSaliencyTargets()
        XCTAssertTrue(targets.contains(where: { $0.kind == .motionTransient }), "Appearing bright popup should emit a motion transient target")
        XCTAssertTrue(targets.allSatisfy { $0.id.contains("-r") && $0.id.contains("-c") }, "Saliency target IDs must be spatially keyed by grid row/col")
    }

    // MARK: - 7. Adversarial NaN / Corrupt Input / Concurrency / Multi-Display Immunity

    func testAdversarialNaNAndCorruptInputImmunity() {
        // 1. TemporalGazeFilter must survive NaN on frame 1, mid-fixation, and backward clock jumps!
        let filter = TemporalGazeFilter()
        let (p0, _) = filter.update(rawPoint: CGPoint(x: Double.nan, y: Double.infinity), timestamp: 1.0, isBlinking: false)
        XCTAssertTrue(p0.x.isFinite && p0.y.isFinite)
        let (p1, _) = filter.update(rawPoint: CGPoint(x: 420, y: 310), timestamp: 1.033, isBlinking: false)
        XCTAssertEqual(p1.x, 420, accuracy: 0.01)
        let (pNan, _) = filter.update(rawPoint: CGPoint(x: Double.nan, y: 500), timestamp: 1.066, isBlinking: false)
        XCTAssertEqual(pNan.x, 420, accuracy: 0.01, "NaN frame must hold previous finite gaze without poisoning filter")
        let (pBack, _) = filter.update(rawPoint: CGPoint(x: 425, y: 312), timestamp: 0.50, isBlinking: false)
        XCTAssertTrue(pBack.x.isFinite && pBack.y.isFinite)

        // 2. BayesianGazeFusion must survive NaN coordinates/sigma and recover cleanly!
        let fusion = BayesianGazeFusion()
        let btn = ScreenTarget(id: "b1", kind: .button, frame: CGRect(x: 400, y: 300, width: 80, height: 30), appName: "App", role: "AXButton", title: "OK")
        let nanFused = fusion.fuse(
            filteredRawPoint: CGPoint(x: Double.nan, y: 315),
            sigmaX: Double.nan, sigmaY: Double.infinity,
            motionState: .fixation, isCalibrated: true,
            candidates: [btn], cursorLocalPoint: nil, cursorRecentlyMoved: false, timestamp: 1.0
        )
        XCTAssertTrue(nanFused.fusedPoint.x.isFinite && nanFused.fusedPoint.y.isFinite)
        XCTAssertNil(nanFused.snappedTarget)
        let cleanFused = fusion.fuse(
            filteredRawPoint: CGPoint(x: 440, y: 315),
            sigmaX: 55, sigmaY: 55,
            motionState: .fixation, isCalibrated: true,
            candidates: [btn], cursorLocalPoint: nil, cursorRecentlyMoved: false, timestamp: 1.05
        )
        XCTAssertEqual(cleanFused.snappedTarget?.id, "b1")

        // 3. PersonalCalibrator must ignore NaN and mismatched-dimension samples without crashing!
        let tmpURL = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("sightline-nan-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: tmpURL) }
        let cal = PersonalCalibrator(profileURL: tmpURL)
        let display = DisplayMetrics()
        let baseObs = GazeObservation(timestamp: 1.0, headPose: HeadPose(), eyeFeatures: EyePatchFeatures(), neural: NeuralGazeOutput())
        var validSamples: [CalibrationSample] = []
        for i in 0..<8 {
            let nx = CGFloat(0.15 + 0.1 * Double(i))
            let obs = GazeObservation(
                timestamp: Double(i),
                headPose: HeadPose(),
                eyeFeatures: EyePatchFeatures(leftVisionPupilOffset: CGPoint(x: Double(nx - 0.5) * 0.2, y: 0), rightVisionPupilOffset: CGPoint(x: Double(nx - 0.5) * 0.2, y: 0)),
                neural: NeuralGazeOutput(yawDeg: Double(nx - 0.5) * 20.0, pitchDeg: -10.0)
            )
            validSamples.append(CalibrationSample(timestamp: Double(i), features: obs.buildFeatureVector(), poseVector: obs.poseVector, targetNorm: CGPoint(x: nx, y: 0.5), weight: 1.0, source: .explicitDot))
        }
        // Inject corrupt NaN and wrong-length samples alongside valid ones
        var corruptFeats = baseObs.buildFeatureVector()
        corruptFeats[1] = Double.nan
        validSamples.append(CalibrationSample(timestamp: 9.0, features: corruptFeats, poseVector: baseObs.poseVector, targetNorm: CGPoint(x: 0.5, y: 0.5), weight: 1.0, source: .explicitDot))
        validSamples.append(CalibrationSample(timestamp: 10.0, features: [1.0, 2.0], poseVector: baseObs.poseVector, targetNorm: CGPoint(x: 0.5, y: 0.5), weight: 1.0, source: .explicitDot))
        cal.replaceExplicitSamples(validSamples)
        XCTAssertTrue(cal.isFitted)

        let nanObs = GazeObservation(
            timestamp: 11.0,
            headPose: HeadPose(yaw: Double.nan),
            eyeFeatures: EyePatchFeatures(),
            neural: NeuralGazeOutput(yawDeg: Double.nan, pitchDeg: Double.infinity)
        )
        let pred = cal.predict(observation: nanObs, display: display)
        XCTAssertTrue(pred.rawPoint.x.isFinite && pred.rawPoint.y.isFinite)
        XCTAssertFalse(cal.addImplicitSample(observation: nanObs, targetLocalPoint: CGPoint(x: 500, y: 500), display: display))
    }

    func testEdgeCropClampingMultiDisplayAndConcurrentCoreML() throws {
        // 1. Multi-display negative origin coordinate round-trip
        let leftMonitor = DisplayMetrics(
            displayID: 2,
            frameTopLeft: CGRect(x: -1920, y: -120, width: 1920, height: 1080),
            physicalSizeMM: CGSize(width: 530, height: 300),
            backingScaleFactor: 2.0
        )
        let localPt = CGPoint(x: 640, y: 420)
        let globalPt = GeometryUtils.localToGlobal(localPt, display: leftMonitor)
        XCTAssertEqual(globalPt.x, -1280, accuracy: 0.001)
        XCTAssertEqual(globalPt.y, 300, accuracy: 0.001)
        let roundTrip = GeometryUtils.globalToLocal(globalPt, display: leftMonitor)
        XCTAssertEqual(roundTrip.x, localPt.x, accuracy: 0.001)
        XCTAssertEqual(roundTrip.y, localPt.y, accuracy: 0.001)

        // 2. Edge-touching BiPlanar & BGRA crops must clamp weights strictly to [0, 1] (zero extrapolation!)
        for fmt in [kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, kCVPixelFormatType_32BGRA] {
            var pb: CVPixelBuffer?
            XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, 128, 96, fmt, nil, &pb), kCVReturnSuccess)
            let buf = try XCTUnwrap(pb)
            let edgeRect = CGRect(x: 100, y: 76, width: 40, height: 30) // spills past (128, 96)
            let patch = try XCTUnwrap(EyePatchAnalyzer.extractGrayscalePatch(from: buf, pixelRect: edgeRect, targetWidth: 40, targetHeight: 24))
            XCTAssertTrue(patch.allSatisfy { $0.isFinite && $0 >= 0.0 && $0 <= 1.0 })
            let rot = try XCTUnwrap(EyePatchAnalyzer.extractRotatedGrayscalePatch(
                from: buf, center: CGPoint(x: 120, y: 90), widthPx: 30, heightPx: 18,
                uAxis: CGPoint(x: 1, y: 0), vAxis: CGPoint(x: 0, y: 1),
                targetWidth: 60, targetHeight: 36, mirrorHorizontally: true, applyHistogramEqualization: true
            ))
            XCTAssertTrue(rot.allSatisfy { $0.isFinite && $0 >= 0.0 && $0 <= 1.0 })
            XCTAssertNil(EyePatchAnalyzer.extractGrayscalePatch(from: buf, pixelRect: edgeRect, targetWidth: 0, targetHeight: 24))
        }

        // 3. Concurrent CoreMLGazeRunner.predict stress test (verifies thread safety under TSan/ASan!)
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let faceURL = repoRoot.appendingPathComponent("Resources/SightlineLaptopGaze.mlmodelc")
        let eyeURL = repoRoot.appendingPathComponent("Resources/SightlineEyeGaze.mlmodelc")
        let runner = try CoreMLGazeRunner(modelURL: faceURL, eyeModelURL: eyeURL)

        var camPB: CVPixelBuffer?
        XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, 320, 240, kCVPixelFormatType_32BGRA, nil, &camPB), kCVReturnSuccess)
        struct SendablePB: @unchecked Sendable { let buffer: CVPixelBuffer }
        let camBox = SendablePB(buffer: try XCTUnwrap(camPB))
        let eyePatch = [Float](repeating: 0.5, count: 60 * 36)

        let group = DispatchGroup()
        let queue = DispatchQueue(label: "com.sightline.test.concurrent", attributes: .concurrent)
        for _ in 0..<8 {
            group.enter()
            queue.async {
                defer { group.leave() }
                if let out = try? runner.predict(
                    from: camBox.buffer,
                    visionFaceRect: CGRect(x: 0.3, y: 0.3, width: 0.4, height: 0.4),
                    eyeMidTopLeftPx: CGPoint(x: 160, y: 100),
                    interOcularPx: 60,
                    headYawRad: 0.05, headPitchRad: -0.02, headRollRad: 0.01,
                    rightEyeGray60x36Mirrored: eyePatch, leftEyeGray60x36: eyePatch
                ) {
                    XCTAssertTrue(out.yawDeg.isFinite && out.pitchDeg.isFinite)
                    XCTAssertTrue(out.eyeYawDeg.isFinite && out.eyePitchDeg.isFinite)
                }
            }
        }
        XCTAssertEqual(group.wait(timeout: .now() + 10.0), .success)
    }

    // MARK: - 14. Live Loopback WebSocket Broadcast, Backpressure & Clean Close

    func testGazeStreamServerLiveWebSocketBroadcast() async throws {
        let port: UInt16 = 19421 + UInt16.random(in: 0..<500)
        let server = GazeStreamServer(port: port)
        server.start()
        defer { server.stop() }

        // Give NWListener a brief moment to finish binding on 127.0.0.1.
        try await Task.sleep(nanoseconds: 150_000_000)

        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }
        let url = try XCTUnwrap(URL(string: "ws://127.0.0.1:\(port)"))
        let wsTask = session.webSocketTask(with: url)
        wsTask.resume()

        // Wait until the server registers the connection as `.ready`.
        let readyDeadline = Date().addingTimeInterval(4.0)
        while server.connectedClientCount < 1 && Date() < readyDeadline {
            try await Task.sleep(nanoseconds: 25_000_000)
        }
        XCTAssertEqual(server.connectedClientCount, 1, "WebSocket server should report 1 ready client")

        // 1. Broadcast a realistic calibrated snapshot with a snapped Accessibility target.
        let target = ScreenTarget(
            id: "ws-btn-1",
            kind: .button,
            frame: CGRect(x: 420, y: 210, width: 96, height: 34),
            appName: "Safari",
            role: "AXButton",
            title: "Reload",
            basePrior: 2.35
        )
        let fused = FusedGazeState(
            timestamp: 123.45,
            filteredRawPoint: CGPoint(x: 462, y: 229),
            fusedPoint: CGPoint(x: 468, y: 227),
            sigmaX: 38.0,
            sigmaY: 42.0,
            motionState: .fixation,
            snappedTarget: target,
            topCandidates: [target],
            snapConfidence: 0.91,
            readingVerticalDriftPt: -4.0,
            isCalibrated: true
        )
        let snap = TelemetrySnapshot(
            fps: 30,
            neuralMs: 1.4,
            neuralBackendName: "MPIIFaceGaze + EyeCNN",
            totalPipelineMs: 5.2,
            viewingDistanceCM: 58.0,
            headPose: HeadPose(yaw: 0.04, pitch: -0.02, roll: 0.01),
            eyeFeatures: EyePatchFeatures(),
            fused: fused,
            explicitCalibrationCount: 90,
            implicitCalibrationCount: 12,
            looErrorDegrees: 1.45,
            lastVerification: nil,
            candidateTargetCount: 8,
            visibleTargets: [target],
            activeDisplay: DisplayMetrics(),
            isFaceDetected: true,
            statusMessage: "Locked: Safari · Reload"
        )
        server.broadcast(snapshot: snap)

        let msg1 = try await wsTask.receive()
        guard case .string(let jsonText1) = msg1 else {
            return XCTFail("Expected text WebSocket frame")
        }
        let decoded1 = try JSONDecoder().decode(GazeStreamServer.StreamPayload.self, from: Data(jsonText1.utf8))
        XCTAssertTrue(decoded1.isCalibrated)
        XCTAssertTrue(decoded1.isFaceDetected)
        XCTAssertEqual(decoded1.fusedX, 468.0, accuracy: 0.01)
        XCTAssertEqual(decoded1.fusedY, 227.0, accuracy: 0.01)
        XCTAssertEqual(decoded1.snappedTarget?.title, "Reload")
        XCTAssertEqual(decoded1.snappedTarget?.appName, "Safari")

        // 2. Broadcast a snapshot containing NaN/Inf fields — server must sanitize cleanly instead of failing JSON encoding.
        let nanFused = FusedGazeState(
            timestamp: Double.nan,
            filteredRawPoint: CGPoint(x: CGFloat.nan, y: CGFloat.infinity),
            fusedPoint: CGPoint(x: -CGFloat.infinity, y: 100),
            sigmaX: Double.nan,
            sigmaY: Double.infinity,
            motionState: .fixation,
            snappedTarget: nil,
            topCandidates: [],
            snapConfidence: Double.nan,
            readingVerticalDriftPt: 0,
            isCalibrated: true
        )
        let nanSnap = TelemetrySnapshot(
            fps: 30, neuralMs: 1, neuralBackendName: "Test", totalPipelineMs: 1,
            viewingDistanceCM: Double.nan, headPose: HeadPose(yaw: Double.nan),
            eyeFeatures: EyePatchFeatures(), fused: nanFused,
            explicitCalibrationCount: 0, implicitCalibrationCount: 0,
            looErrorDegrees: nil, lastVerification: nil, candidateTargetCount: 0,
            activeDisplay: DisplayMetrics(), isFaceDetected: true, statusMessage: "NaN"
        )
        server.broadcast(snapshot: nanSnap)

        let msg2 = try await wsTask.receive()
        guard case .string(let jsonText2) = msg2 else {
            return XCTFail("Expected sanitized text WebSocket frame")
        }
        let decoded2 = try JSONDecoder().decode(GazeStreamServer.StreamPayload.self, from: Data(jsonText2.utf8))
        XCTAssertEqual(decoded2.rawX, 0.0, accuracy: 0.001)
        XCTAssertEqual(decoded2.fusedX, 0.0, accuracy: 0.001)
        XCTAssertEqual(decoded2.fusedY, 100.0, accuracy: 0.001)

        // 3. Clean WebSocket close must drop the server's client count back to 0 without spinning.
        wsTask.cancel(with: .normalClosure, reason: nil)
        let closeDeadline = Date().addingTimeInterval(3.0)
        while server.connectedClientCount > 0 && Date() < closeDeadline {
            try await Task.sleep(nanoseconds: 25_000_000)
        }
        XCTAssertEqual(server.connectedClientCount, 0, "Clean client close must remove connection from server")
    }

    // MARK: - 15. Calibration Save-vs-Clear Race, Option+Tab Index-0 Invariant & AX Safe Rect Guard

    func testCalibratorClearAllPreventsStaleDiskResurrection() {
        let tmpURL = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("sightline-clear-race-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        let cal = PersonalCalibrator(profileURL: tmpURL)
        var samples: [CalibrationSample] = []
        for i in 0..<10 {
            let nx = CGFloat(0.1 + 0.08 * Double(i))
            let ny = CGFloat(0.15 + 0.07 * Double(i % 4))
            let obs = GazeObservation(
                timestamp: Double(i),
                headPose: HeadPose(),
                eyeFeatures: EyePatchFeatures(
                    leftVisionPupilOffset: CGPoint(x: Double(nx - 0.5) * 0.25, y: Double(ny - 0.5) * 0.20),
                    rightVisionPupilOffset: CGPoint(x: Double(nx - 0.5) * 0.25, y: Double(ny - 0.5) * 0.20)
                ),
                neural: NeuralGazeOutput(yawDeg: Double(nx - 0.5) * 26.0, pitchDeg: Double(ny - 0.5) * 18.0 - 8.0)
            )
            samples.append(CalibrationSample(
                timestamp: Double(i),
                features: obs.buildFeatureVector(),
                poseVector: obs.poseVector,
                targetNorm: CGPoint(x: nx, y: ny),
                weight: 1.0,
                source: .explicitDot,
                groupID: "d_\(i)"
            ))
        }

        // Rapidly alternate fit+save and clearAll() — the final clearAll() MUST win and leave zero file on disk!
        for _ in 0..<15 {
            cal.replaceExplicitSamples(samples)
            cal.clearAll()
        }
        cal.flushPendingDiskIO()
        XCTAssertFalse(cal.isFitted)
        XCTAssertFalse(FileManager.default.fileExists(atPath: tmpURL.path), "Stale async save must NEVER resurrect cleared calibration.json")

        // Now save cleanly, flush, and verify reload round-trip succeeds!
        cal.replaceExplicitSamples(samples)
        cal.flushPendingDiskIO()
        XCTAssertTrue(FileManager.default.fileExists(atPath: tmpURL.path))
        let reloaded = PersonalCalibrator(profileURL: tmpURL)
        XCTAssertTrue(reloaded.loadProfileIfAvailable())
        XCTAssertTrue(reloaded.isFitted)
        XCTAssertEqual(reloaded.explicitCount, cal.explicitCount)
    }

    func testOptionTabIndexZeroInvariantAndAXSafeRectGuard() {
        // 1. Option+Tab index-0 invariant under Schmitt-trigger hysteresis
        let fusion = BayesianGazeFusion()
        let btnA = ScreenTarget(id: "btnA", kind: .button, frame: CGRect(x: 400, y: 300, width: 64, height: 32), appName: "App", role: "AXButton", title: "A", basePrior: 2.3)
        let btnB = ScreenTarget(id: "btnB", kind: .button, frame: CGRect(x: 472, y: 300, width: 64, height: 32), appName: "App", role: "AXButton", title: "B", basePrior: 2.3)
        let btnC = ScreenTarget(id: "btnC", kind: .button, frame: CGRect(x: 436, y: 342, width: 64, height: 32), appName: "App", role: "AXButton", title: "C", basePrior: 2.3)
        let candidates = [btnA, btnB, btnC]

        // Frame 1: lock squarely onto btnA
        let f1 = fusion.fuse(
            filteredRawPoint: btnA.center, sigmaX: 55, sigmaY: 55,
            motionState: .fixation, isCalibrated: true, candidates: candidates,
            cursorLocalPoint: nil, cursorRecentlyMoved: false, candidateCycleOffset: 0, timestamp: 1.00
        )
        XCTAssertEqual(f1.snappedTarget?.id, "btnA")

        // Frame 2: nudge gaze slightly closer to btnB — hysteresis keeps btnA locked for this frame,
        // and btnA MUST remain at index 0 of topCandidates so Option+Tab (offset = 1) advances to a DIFFERENT button!
        let slightlyTowardB = CGPoint(x: 478, y: 316)
        let f2 = fusion.fuse(
            filteredRawPoint: slightlyTowardB, sigmaX: 55, sigmaY: 55,
            motionState: .fixation, isCalibrated: true, candidates: candidates,
            cursorLocalPoint: nil, cursorRecentlyMoved: false, candidateCycleOffset: 0, timestamp: 1.033
        )
        XCTAssertEqual(f2.snappedTarget?.id, "btnA", "Hysteresis should keep btnA locked on a 1-frame shift")
        XCTAssertEqual(f2.topCandidates.first?.id, "btnA", "Currently snapped target must always sit at index 0 of topCandidates")
        XCTAssertGreaterThanOrEqual(f2.topCandidates.count, 3)

        // Frame 3: first Option+Tab press (offset = 1) must immediately jump to a DIFFERENT button (btnB)
        let f3 = fusion.fuse(
            filteredRawPoint: slightlyTowardB, sigmaX: 55, sigmaY: 55,
            motionState: .fixation, isCalibrated: true, candidates: candidates,
            cursorLocalPoint: nil, cursorRecentlyMoved: false, candidateCycleOffset: 1, timestamp: 1.066
        )
        XCTAssertNotEqual(f3.snappedTarget?.id, "btnA", "First Option+Tab press must jump off btnA onto second candidate")
        let secondID = f3.snappedTarget?.id

        // Frame 4: second Option+Tab press (offset = 2) advances to the 3rd unique candidate
        let f4 = fusion.fuse(
            filteredRawPoint: slightlyTowardB, sigmaX: 55, sigmaY: 55,
            motionState: .fixation, isCalibrated: true, candidates: candidates,
            cursorLocalPoint: nil, cursorRecentlyMoved: false, candidateCycleOffset: 2, timestamp: 1.100
        )
        XCTAssertNotNil(f4.snappedTarget)
        XCTAssertNotEqual(f4.snappedTarget?.id, "btnA")
        XCTAssertNotEqual(f4.snappedTarget?.id, secondID)

        // Frame 5: third Option+Tab press (offset = 3 -> 3 % 3 == 0) wraps cleanly back to btnA!
        let f5 = fusion.fuse(
            filteredRawPoint: slightlyTowardB, sigmaX: 55, sigmaY: 55,
            motionState: .fixation, isCalibrated: true, candidates: candidates,
            cursorLocalPoint: nil, cursorRecentlyMoved: false, candidateCycleOffset: 3, timestamp: 1.133
        )
        XCTAssertEqual(f5.snappedTarget?.id, "btnA", "Wrapping Option+Tab must return cleanly to btnA")

        // 2. AccessibilityScanner.isSafeRect guard must reject NaN / Inf / astronomical Electron rects
        XCTAssertTrue(AccessibilityScanner.isSafeRect(CGRect(x: -1920, y: -200, width: 120, height: 36)))
        XCTAssertFalse(AccessibilityScanner.isSafeRect(.null))
        XCTAssertFalse(AccessibilityScanner.isSafeRect(.infinite))
        XCTAssertFalse(AccessibilityScanner.isSafeRect(CGRect(x: CGFloat.nan, y: 10, width: 50, height: 20)))
        XCTAssertFalse(AccessibilityScanner.isSafeRect(CGRect(x: 10, y: 10, width: CGFloat.infinity, height: 20)))
        XCTAssertFalse(AccessibilityScanner.isSafeRect(CGRect(x: 1e18, y: 10, width: 50, height: 20)))
        XCTAssertFalse(AccessibilityScanner.isSafeRect(CGRect(x: 10, y: 10, width: -5, height: 20)))
    }

    // MARK: - 16. MPIIGaze Canonical Yaw/Pitch Sign Convention & Deep NaN/Degenerate Safety

    func testMPIIGazeBinocularSignConventionsAndDeepNaNSafety() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let faceURL = repoRoot.appendingPathComponent("Resources/SightlineLaptopGaze.mlmodelc")
        let eyeURL = repoRoot.appendingPathComponent("Resources/SightlineEyeGaze.mlmodelc")
        let runner = try CoreMLGazeRunner(modelURL: faceURL, eyeModelURL: eyeURL)

        func syntheticAlmondEye(irisDX: Float, irisDY: Float, mirror: Bool) -> [Float] {
            var raw = [Float](repeating: 0.58, count: 60 * 36)
            for r in 0..<36 {
                for c in 0..<60 {
                    let x = mirror ? Float(59 - c) : Float(c)
                    let y = Float(r)
                    var val: Float = 0.62 - 0.14 * max(0, (10.0 - y) / 10.0)
                    let nx = (x - 29.5) / 21.0
                    let ny = (y - 18.0) / 9.0
                    let almond = nx * nx + (ny / max(0.2, 1.0 - 0.35 * abs(nx))) * (ny / max(0.2, 1.0 - 0.35 * abs(nx)))
                    if almond < 1.0 {
                        val = 0.88 - 0.08 * abs(nx)
                        let d = hypot(x - (29.5 + irisDX), y - (18.0 + irisDY))
                        if d < 8.5 {
                            val = 0.24
                            if d < 3.6 { val = 0.06 }
                        }
                    } else if almond < 1.22 && y < 18.0 {
                        val = 0.18
                    }
                    raw[r * 60 + c] = val
                }
            }
            return EyePatchAnalyzer.equalizeHistogram(raw)
        }

        func syntheticEyePatches(irisDX: Float, irisDY: Float = 0) -> (rightMirrored: [Float], left: [Float]) {
            (
                syntheticAlmondEye(irisDX: irisDX, irisDY: irisDY, mirror: true),
                syntheticAlmondEye(irisDX: irisDX, irisDY: irisDY, mirror: false)
            )
        }

        // 1. User looking RIGHT (iris shifted to image-left dx=-7) must produce strictly MORE POSITIVE canonical yaw
        //    than user looking LEFT (iris shifted to image-right dx=+7), and looking UP (dy=-3) > DOWN (dy=+3).
        let rightLook = syntheticEyePatches(irisDX: -7)
        let leftLook = syntheticEyePatches(irisDX: 7)
        let upLook = syntheticEyePatches(irisDX: 0, irisDY: -3)
        let downLook = syntheticEyePatches(irisDX: 0, irisDY: 3)
        let outLookRight = try XCTUnwrap(runner.predictBinocularEyePatches(
            rightEyeMirrored: rightLook.rightMirrored, leftEye: rightLook.left,
            headPitchRad: 0, headYawRad: 0
        ))
        let outLookLeft = try XCTUnwrap(runner.predictBinocularEyePatches(
            rightEyeMirrored: leftLook.rightMirrored, leftEye: leftLook.left,
            headPitchRad: 0, headYawRad: 0
        ))
        let outLookUp = try XCTUnwrap(runner.predictBinocularEyePatches(
            rightEyeMirrored: upLook.rightMirrored, leftEye: upLook.left,
            headPitchRad: 0, headYawRad: 0
        ))
        let outLookDown = try XCTUnwrap(runner.predictBinocularEyePatches(
            rightEyeMirrored: downLook.rightMirrored, leftEye: downLook.left,
            headPitchRad: 0, headYawRad: 0
        ))
        XCTAssertGreaterThan(
            outLookRight.yawDeg, outLookLeft.yawDeg + 5.0,
            "Looking RIGHT must produce strictly higher canonical yawDeg than looking LEFT (R=\(outLookRight.yawDeg), L=\(outLookLeft.yawDeg))"
        )
        XCTAssertGreaterThan(
            outLookUp.pitchDeg, outLookDown.pitchDeg + 1.5,
            "Looking UP must produce strictly higher canonical pitchDeg than looking DOWN (U=\(outLookUp.pitchDeg), D=\(outLookDown.pitchDeg))"
        )

        // 2. Canonical headYawRad (+ = turning RIGHT) & headPitchRad (+ = tilting UP) must agree in sign
        //    with canonical output yawDeg (+ = RIGHT) & pitchDeg (+ = UP) — never fighting the eye image!
        let centerEyes = syntheticEyePatches(irisDX: 0)
        let outYawNeg = try XCTUnwrap(runner.predictBinocularEyePatches(
            rightEyeMirrored: centerEyes.rightMirrored, leftEye: centerEyes.left,
            headPitchRad: 0, headYawRad: -0.25
        ))
        let outYawPos = try XCTUnwrap(runner.predictBinocularEyePatches(
            rightEyeMirrored: centerEyes.rightMirrored, leftEye: centerEyes.left,
            headPitchRad: 0, headYawRad: 0.25
        ))
        XCTAssertGreaterThan(
            outYawPos.yawDeg, outYawNeg.yawDeg + 0.5,
            "Positive canonical headYawRad (+RIGHT) must shift eye CNN yawDeg positively (pos=\(outYawPos.yawDeg), neg=\(outYawNeg.yawDeg))"
        )

        let outPitchNeg = try XCTUnwrap(runner.predictBinocularEyePatches(
            rightEyeMirrored: centerEyes.rightMirrored, leftEye: centerEyes.left,
            headPitchRad: -0.25, headYawRad: 0
        ))
        let outPitchPos = try XCTUnwrap(runner.predictBinocularEyePatches(
            rightEyeMirrored: centerEyes.rightMirrored, leftEye: centerEyes.left,
            headPitchRad: 0.25, headYawRad: 0
        ))
        XCTAssertGreaterThan(
            outPitchPos.pitchDeg, outPitchNeg.pitchDeg,
            "Positive canonical headPitchRad (+UP) must shift eye CNN pitchDeg positively (pos=\(outPitchPos.pitchDeg), neg=\(outPitchNeg.pitchDeg))"
        )

        // 3. Symmetric centered synthetic eyes must cancel nasal bias to ~0 deg yaw.
        let outCenter = try XCTUnwrap(runner.predictBinocularEyePatches(
            rightEyeMirrored: centerEyes.rightMirrored, leftEye: centerEyes.left,
            headPitchRad: 0, headYawRad: 0
        ))
        XCTAssertEqual(outCenter.yawDeg, 0.0, accuracy: 0.25)

        // 4. Deep NaN / Inf / degenerate-geometry immunity across EyePatchAnalyzer, TemporalGazeFilter, DisplayMetrics & CoreMLGazeRunner
        let eqBad = EyePatchAnalyzer.equalizeHistogram([Float.nan, Float.infinity, -Float.infinity, 0.2, 0.8])
        XCTAssertEqual(eqBad.count, 5)
        XCTAssertTrue(eqBad.allSatisfy { $0.isFinite && $0 >= 0 && $0 <= 1 })

        var pb: CVPixelBuffer?
        XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, 128, 96, kCVPixelFormatType_32BGRA, nil, &pb), kCVReturnSuccess)
        let buf = try XCTUnwrap(pb)
        XCTAssertNil(EyePatchAnalyzer.extractGrayscalePatch(from: buf, pixelRect: CGRect(x: CGFloat.nan, y: 0, width: 20, height: 12)))
        XCTAssertNil(EyePatchAnalyzer.extractRotatedGrayscalePatch(
            from: buf, center: CGPoint(x: CGFloat.nan, y: 40), widthPx: 30, heightPx: 18,
            uAxis: CGPoint(x: 1, y: 0), vAxis: CGPoint(x: 0, y: 1)
        ))

        let tf = TemporalGazeFilter()
        _ = tf.update(rawPoint: CGPoint(x: 500, y: 400), timestamp: 1.0, isBlinking: false)
        let afterNanMeta = tf.update(
            rawPoint: CGPoint(x: 505, y: 402), timestamp: 1.033, isBlinking: false,
            uncertaintySigmaPt: Double.nan, displayDiagonalPt: Double.nan
        )
        XCTAssertTrue(afterNanMeta.point.x.isFinite && afterNanMeta.point.y.isFinite)

        let zeroDisplay = DisplayMetrics(displayID: 0, frameTopLeft: .zero, physicalSizeMM: .zero, backingScaleFactor: 2.0)
        XCTAssertTrue(zeroDisplay.pointsToCM(CGPoint(x: 100, y: 100)).isFinite)
        XCTAssertTrue(zeroDisplay.cmToDegrees(Double.nan, viewingDistanceCM: Double.nan).isFinite)
        XCTAssertTrue(zeroDisplay.degreesToPoints(90.0, viewingDistanceCM: 60.0).isFinite)

        // CoreMLGazeRunner must not poison crop EMA on a NaN face bbox
        _ = try runner.predict(
            from: buf,
            visionFaceRect: CGRect(x: CGFloat.nan, y: 0.3, width: 0.4, height: 0.4),
            headRollRad: Double.nan
        )
        let afterGood = try runner.predict(
            from: buf,
            visionFaceRect: CGRect(x: 0.25, y: 0.25, width: 0.5, height: 0.5),
            headRollRad: 0.02
        )
        XCTAssertTrue(afterGood.yawDeg.isFinite && afterGood.pitchDeg.isFinite)
    }

    // MARK: - 17. SightlineEngine Init Hygiene, Pref Persistence, Visible-Area Culling & Lifecycle Thrashing

    @MainActor
    func testEngineInitNoSideEffectsAndPrefPersistence() {
        let suiteName = "com.sightline.test.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let engine1 = SightlineEngine(userDefaults: defaults)
        // init() must NEVER fire @Published didSet or pollute UserDefaults with default values.
        XCTAssertNil(defaults.object(forKey: "sightline.pref.webSocket"))
        XCTAssertNil(defaults.object(forKey: "sightline.pref.dwellClick"))
        XCTAssertFalse(engine1.isDwellClickEnabled)
        XCTAssertFalse(engine1.isGazeWarpEnabled)
        XCTAssertFalse(engine1.isGazeScrollEnabled)
        XCTAssertTrue(engine1.isScreenFusionEnabled)

        // Mutating preferences after init must persist cleanly across relaunch.
        engine1.isDwellClickEnabled = true
        engine1.isGazeWarpEnabled = true
        engine1.isScreenFusionEnabled = false
        let engine2 = SightlineEngine(userDefaults: defaults)
        XCTAssertTrue(engine2.isDwellClickEnabled)
        XCTAssertTrue(engine2.isGazeWarpEnabled)
        XCTAssertFalse(engine2.isScreenFusionEnabled)
    }

    func testVisibleAreaCullingMPIIFaceGazeSignsAndLifecycleThrashing() async throws {
        // 1. Visible-area fraction filters auto-hidden Dock icons & offscreen scrolled elements
        let viewport = CGRect(x: 0, y: 0, width: 1728, height: 1117)
        let normalBtn = CGRect(x: 200, y: 120, width: 80, height: 32)
        let hiddenDockIcon = CGRect(x: 600, y: 1115, width: 56, height: 56) // peeking 2 pt when auto-hidden
        let offscreen = CGRect(x: -200, y: 100, width: 80, height: 32)
        let halfVisible = CGRect(x: 1688, y: 300, width: 80, height: 40)
        XCTAssertEqual(AccessibilityScanner.visibleAreaFraction(normalBtn, in: viewport), 1.0, accuracy: 0.001)
        XCTAssertLessThan(AccessibilityScanner.visibleAreaFraction(hiddenDockIcon, in: viewport), 0.10)
        XCTAssertEqual(AccessibilityScanner.visibleAreaFraction(offscreen, in: viewport), 0.0, accuracy: 0.001)
        XCTAssertEqual(AccessibilityScanner.visibleAreaFraction(halfVisible, in: viewport), 0.50, accuracy: 0.001)

        // 2. Empirical MPIIFaceGaze canonical sign check (+yaw = RIGHT, +pitch = UP)
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let faceURL = repoRoot.appendingPathComponent("Resources/SightlineLaptopGaze.mlmodelc")
        let runner = try CoreMLGazeRunner(modelURL: faceURL)

        func makeSyntheticFace(pupilDX: Float, pupilDY: Float) throws -> CVPixelBuffer {
            var pb: CVPixelBuffer?
            XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, 224, 224, kCVPixelFormatType_32BGRA, nil, &pb), kCVReturnSuccess)
            let buf = try XCTUnwrap(pb)
            CVPixelBufferLockBaseAddress(buf, [])
            let stride = CVPixelBufferGetBytesPerRow(buf)
            let ptr = CVPixelBufferGetBaseAddress(buf)!.assumingMemoryBound(to: UInt8.self)
            for y in 0..<224 {
                for x in 0..<224 {
                    let p = y * stride + x * 4
                    let fx = (Float(x) - 112) / 72.0
                    let fy = (Float(y) - 112) / 92.0
                    var r: Float = 40, g: Float = 40, b: Float = 45
                    if fx * fx + fy * fy < 1.0 {
                        r = 205; g = 165; b = 140
                        if abs(Float(y) - 58) < 4 && (abs(Float(x) - 62) < 22 || abs(Float(x) - 162) < 22) {
                            r = 45; g = 35; b = 30
                        }
                        for ex in [62.0 as Float, 162.0] {
                            let edx = (Float(x) - ex) / 18.0
                            let edy = (Float(y) - 79.0) / 8.0
                            if edx * edx + edy * edy < 1.0 {
                                r = 235; g = 235; b = 235
                                if hypot(Float(x) - (ex + pupilDX), Float(y) - (79.0 + pupilDY)) < 6.5 {
                                    r = 25; g = 25; b = 25
                                }
                            }
                        }
                        if abs(Float(x) - 112) < 8 && y > 88 && y < 138 { r = 185; g = 145; b = 120 }
                        if abs(Float(y) - 164) < 5 && abs(Float(x) - 112) < 22 { r = 160; g = 85; b = 85 }
                    }
                    ptr[p] = UInt8(b); ptr[p + 1] = UInt8(g); ptr[p + 2] = UInt8(r); ptr[p + 3] = 255
                }
            }
            CVPixelBufferUnlockBaseAddress(buf, [])
            return buf
        }

        let faceRight = try runner.predictRawFaceBuffer(try makeSyntheticFace(pupilDX: -6, pupilDY: 0))
        let faceLeft = try runner.predictRawFaceBuffer(try makeSyntheticFace(pupilDX: 6, pupilDY: 0))
        let faceUp = try runner.predictRawFaceBuffer(try makeSyntheticFace(pupilDX: 0, pupilDY: -3))
        let faceDown = try runner.predictRawFaceBuffer(try makeSyntheticFace(pupilDX: 0, pupilDY: 3))
        XCTAssertGreaterThan(faceRight.yawDeg, faceLeft.yawDeg + 5.0)
        XCTAssertGreaterThan(faceUp.pitchDeg, faceDown.pitchDeg + 3.0)

        // 3. Rapid start/stop lifecycle thrashing on GazeStreamServer & ScreenSaliencyAnalyzer (TSan/ASan stress)
        let port: UInt16 = 20421 + UInt16.random(in: 0..<500)
        let ws = GazeStreamServer(port: port)
        let sck = ScreenSaliencyAnalyzer()
        for _ in 0..<8 {
            ws.start()
            ws.stop()
            await sck.stop()
        }
        try await Task.sleep(nanoseconds: 50_000_000)
        XCTAssertEqual(ws.connectedClientCount, 0)
        XCTAssertFalse(sck.isRunning)
    }

    // MARK: - 18. Extreme-Weight Overflow Guard, Deleted-Dir Save Recovery & Partial Calibration Protection

    @MainActor
    func testCalibratorOverflowGuardDeletedDirSaveAndPartialCalibrationProtection() {
        let tmpDir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("sightline-deldir-\(UUID().uuidString)", isDirectory: true)
        let profileURL = tmpDir.appendingPathComponent("calibration.json")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        // Start with a nonexistent parent directory — saveProfile() must recreate it cleanly!
        let cal = PersonalCalibrator(profileURL: profileURL)
        var samples: [CalibrationSample] = []
        for i in 0..<12 {
            let nx = CGFloat(0.1 + 0.07 * Double(i))
            let ny = CGFloat(0.15 + 0.2 * Double(i % 4))
            let obs = GazeObservation(
                timestamp: Double(i),
                headPose: HeadPose(),
                eyeFeatures: EyePatchFeatures(
                    leftVisionPupilOffset: CGPoint(x: Double(nx - 0.5) * 0.25, y: Double(ny - 0.5) * 0.20),
                    rightVisionPupilOffset: CGPoint(x: Double(nx - 0.5) * 0.25, y: Double(ny - 0.5) * 0.20)
                ),
                neural: NeuralGazeOutput(yawDeg: Double(nx - 0.5) * 26.0, pitchDeg: Double(ny - 0.5) * 18.0 - 8.0)
            )
            samples.append(CalibrationSample(
                timestamp: Double(i), features: obs.buildFeatureVector(), poseVector: obs.poseVector,
                targetNorm: CGPoint(x: nx, y: ny), weight: 1.0, source: .explicitDot, groupID: "g_\(i)"
            ))
        }
        // Inject corrupt astronomical weight (1e200) and feature (1e100) that would overflow d*d to Inf!
        var hugeFeats = samples[0].features
        hugeFeats[1] = 1e100
        samples.append(CalibrationSample(
            timestamp: 99, features: hugeFeats, poseVector: samples[0].poseVector,
            targetNorm: CGPoint(x: 0.5, y: 0.5), weight: 1.0, source: .explicitDot
        ))
        samples.append(CalibrationSample(
            timestamp: 100, features: samples[0].features, poseVector: samples[0].poseVector,
            targetNorm: CGPoint(x: 0.5, y: 0.5), weight: 1e200, source: .explicitDot
        ))

        cal.replaceExplicitSamples(samples)
        cal.flushPendingDiskIO()
        XCTAssertTrue(cal.isFitted)
        XCTAssertEqual(cal.explicitCount, 12, "Astronomical weight/feature samples must be rejected")
        XCTAssertTrue(FileManager.default.fileExists(atPath: profileURL.path), "saveProfile must recreate deleted parent dir")

        let pred = cal.predict(
            observation: GazeObservation(timestamp: 101, headPose: HeadPose(), eyeFeatures: EyePatchFeatures(), neural: NeuralGazeOutput()),
            display: DisplayMetrics()
        )
        XCTAssertTrue(pred.rawPoint.x.isFinite && pred.rawPoint.y.isFinite)

        // Verify SightlineEngine rejects an empty/partial calibration without crashing & rejects recenter when no live face
        let suiteName = "com.sightline.test.partial.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }
        let engine = SightlineEngine(userDefaults: defaults)
        engine.beginExplicitCalibration()
        let acceptedCount = engine.finishExplicitCalibration(keepImplicit: false)
        XCTAssertEqual(acceptedCount, 0)
        XCTAssertFalse(engine.recenterDriftAtCurrentCursor(), "Must not recenter when no live face has been observed")
    }

    // MARK: - 19. Implicit Drift Survival After Debias, WebSocket Stop/Start Rebind & Blink/NaN/Overflow Guards

    func testImplicitCalibrationPreservesDriftAfterPostRidgeDebias() {
        let tmpURL = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("sightline-imp-drift-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        let cal = PersonalCalibrator(profileURL: tmpURL)
        let display = DisplayMetrics()

        func makeObs(nx: Double, ny: Double, t: TimeInterval) -> GazeObservation {
            let visX = (nx - 0.5) * 0.28
            let visY = (ny - 0.5) * 0.22
            return GazeObservation(
                timestamp: t,
                headPose: HeadPose(),
                eyeFeatures: EyePatchFeatures(
                    leftIrisOffset: CGPoint(x: visX, y: visY),
                    rightIrisOffset: CGPoint(x: visX, y: visY),
                    leftVisionPupilOffset: CGPoint(x: visX, y: visY),
                    rightVisionPupilOffset: CGPoint(x: visX, y: visY)
                ),
                neural: NeuralGazeOutput(yawDeg: (nx - 0.5) * 28.0, pitchDeg: (ny - 0.5) * 18.0 - 8.0)
            )
        }

        // Fit 9 explicit dots (3 frames each)
        var samples: [CalibrationSample] = []
        var t = 1.0
        var dot = 0
        for ny in [0.15, 0.50, 0.85] {
            for nx in [0.15, 0.50, 0.85] {
                for _ in 0..<3 {
                    let obs = makeObs(nx: nx, ny: ny, t: t)
                    samples.append(CalibrationSample(
                        timestamp: t, features: obs.buildFeatureVector(), poseVector: obs.poseVector,
                        targetNorm: CGPoint(x: nx, y: ny), weight: 1.0, source: .explicitDot, groupID: "dot_\(dot)"
                    ))
                    t += 0.1
                }
                dot += 1
            }
        }
        cal.replaceExplicitSamples(samples)
        let centerObs = makeObs(nx: 0.50, ny: 0.50, t: 10.0)
        let beforeX = Double(cal.predict(observation: centerObs, display: display).rawPoint.x)

        // Feed 20 implicit clicks consistently shifted +45 pt right (~+0.026 normalized X):
        // Post-Ridge affine debiasing MUST NOT cancel the intercept shift learned from implicit clicks!
        let shiftedClickX = beforeX + 45.0
        let centerY = Double(display.frameTopLeft.height) * 0.5
        for k in 0..<20 {
            let ok = cal.addImplicitSample(
                observation: makeObs(nx: 0.50, ny: 0.50, t: 20.0 + Double(k) * 0.5),
                targetLocalPoint: CGPoint(x: shiftedClickX, y: centerY),
                display: display,
                source: .implicitClick
            )
            XCTAssertTrue(ok)
        }
        let afterX = Double(cal.predict(observation: centerObs, display: display).rawPoint.x)
        XCTAssertGreaterThan(
            afterX - beforeX, 8.0,
            "Implicit clicks must actually shift calibrated gaze toward drifted clicks instead of being cancelled by explicit-only affine bias (delta=\(afterX - beforeX) pt)"
        )
    }

    func testGazeStreamServerImmediateStopStartRebindWithoutEADDRINUSE() async throws {
        let port: UInt16 = 21421 + UInt16.random(in: 0..<500)
        let server = GazeStreamServer(port: port)
        server.start()
        defer { server.stop() }
        try await Task.sleep(nanoseconds: 150_000_000)

        let session1 = URLSession(configuration: .ephemeral)
        defer { session1.invalidateAndCancel() }
        let url = try XCTUnwrap(URL(string: "ws://127.0.0.1:\(port)"))
        let ws1 = session1.webSocketTask(with: url)
        ws1.resume()

        let d1 = Date().addingTimeInterval(3.0)
        while server.connectedClientCount < 1 && Date() < d1 {
            try await Task.sleep(nanoseconds: 25_000_000)
        }
        XCTAssertEqual(server.connectedClientCount, 1)

        // Stop MUST drop connectedClientCount synchronously to 0, and immediate start() MUST rebind cleanly (no EADDRINUSE)!
        server.stop()
        XCTAssertEqual(server.connectedClientCount, 0, "stop() must clear connectedClientCount synchronously")
        server.start()

        try await Task.sleep(nanoseconds: 200_000_000)
        let session2 = URLSession(configuration: .ephemeral)
        defer { session2.invalidateAndCancel() }
        let ws2 = session2.webSocketTask(with: url)
        ws2.resume()

        let d2 = Date().addingTimeInterval(3.0)
        while server.connectedClientCount < 1 && Date() < d2 {
            try await Task.sleep(nanoseconds: 25_000_000)
        }
        XCTAssertEqual(server.connectedClientCount, 1, "Immediate stop()->start() must rebind cleanly without EADDRINUSE")

        server.broadcast(snapshot: .idle)
        let msg = try await ws2.receive()
        if case .string(let txt) = msg {
            let decoded = try JSONDecoder().decode(GazeStreamServer.StreamPayload.self, from: Data(txt.utf8))
            XCTAssertFalse(decoded.isFaceDetected)
        } else {
            XCTFail("Expected JSON text frame after rebind")
        }
        ws2.cancel(with: .normalClosure, reason: nil)
    }

    func testBlinkPreservationNaNTargetCycleExitClampAndHugeEyeCropGuards() throws {
        // 1. BayesianGazeFusion: preserve lock during blink, ignore NaN ScreenTarget, exit cycling on cluster move
        let fusion = BayesianGazeFusion()
        let btnA = ScreenTarget(id: "btnA", kind: .button, frame: CGRect(x: 400, y: 300, width: 64, height: 32), appName: "App", role: "AXButton", title: "A", basePrior: 2.3)
        let btnB = ScreenTarget(id: "btnB", kind: .button, frame: CGRect(x: 472, y: 300, width: 64, height: 32), appName: "App", role: "AXButton", title: "B", basePrior: 2.3)
        let nanBtn = ScreenTarget(id: "nanBtn", kind: .button, frame: CGRect(x: CGFloat.nan, y: 300, width: 64, height: 32), appName: "App", role: "AXButton", title: "Bad", basePrior: Double.nan)

        let f1 = fusion.fuse(
            filteredRawPoint: btnA.center, sigmaX: 55, sigmaY: 55,
            motionState: .fixation, isCalibrated: true, candidates: [btnA, btnB, nanBtn],
            cursorLocalPoint: nil, cursorRecentlyMoved: false, candidateCycleOffset: 0, timestamp: 1.00
        )
        XCTAssertEqual(f1.snappedTarget?.id, "btnA", "NaN target must not poison valid candidates")
        XCTAssertTrue(f1.snapConfidence.isFinite)

        // Blink frame must preserve snappedTarget & topCandidates!
        let fBlink = fusion.fuse(
            filteredRawPoint: btnA.center, sigmaX: 55, sigmaY: 55,
            motionState: .blink, isCalibrated: true, candidates: [btnA, btnB],
            cursorLocalPoint: nil, cursorRecentlyMoved: false, candidateCycleOffset: 0, timestamp: 1.033
        )
        XCTAssertEqual(fBlink.snappedTarget?.id, "btnA", "Natural blink must preserve locked target")
        XCTAssertFalse(fBlink.topCandidates.isEmpty)

        // Cycle onto btnB (offset = 1), then smoothly shift to a totally new button cluster [btnD, btnE]
        _ = fusion.fuse(
            filteredRawPoint: btnA.center, sigmaX: 55, sigmaY: 55,
            motionState: .fixation, isCalibrated: true, candidates: [btnA, btnB],
            cursorLocalPoint: nil, cursorRecentlyMoved: false, candidateCycleOffset: 1, timestamp: 1.066
        )
        let btnD = ScreenTarget(id: "btnD", kind: .button, frame: CGRect(x: 520, y: 340, width: 64, height: 32), appName: "App", role: "AXButton", title: "D", basePrior: 2.3)
        let btnE = ScreenTarget(id: "btnE", kind: .button, frame: CGRect(x: 595, y: 340, width: 64, height: 32), appName: "App", role: "AXButton", title: "E", basePrior: 2.3)
        // Confirm across 2 frames looking directly at btnD with stale candidateCycleOffset = 1
        _ = fusion.fuse(
            filteredRawPoint: btnD.center, sigmaX: 55, sigmaY: 55,
            motionState: .fixation, isCalibrated: true, candidates: [btnD, btnE],
            cursorLocalPoint: nil, cursorRecentlyMoved: false, candidateCycleOffset: 1, timestamp: 1.100
        )
        let fNewCluster = fusion.fuse(
            filteredRawPoint: btnD.center, sigmaX: 55, sigmaY: 55,
            motionState: .fixation, isCalibrated: true, candidates: [btnD, btnE],
            cursorLocalPoint: nil, cursorRecentlyMoved: false, candidateCycleOffset: 1, timestamp: 1.133
        )
        XCTAssertEqual(fNewCluster.snappedTarget?.id, "btnD", "Moving to a new cluster must exit stale cycling and pick primary target btnD")

        // 2. TemporalGazeFilter: frame-1 blink after reset must NOT poison frame-2 initialization!
        let tf = TemporalGazeFilter()
        let b1 = tf.update(rawPoint: CGPoint(x: 10, y: 10), timestamp: 1.0, isBlinking: true)
        XCTAssertEqual(b1.state, .blink)
        let o2 = tf.update(rawPoint: CGPoint(x: 900, y: 600), timestamp: 1.033, isBlinking: false)
        XCTAssertEqual(Double(o2.point.x), 900.0, accuracy: 0.01)
        XCTAssertEqual(Double(o2.point.y), 600.0, accuracy: 0.01)

        // 3. GeometryUtils.clampToDisplay NaN & tiny-display safety + DisplayMetrics Infinity safety
        let normalDisp = DisplayMetrics()
        let clampedNaN = GeometryUtils.clampToDisplay(CGPoint(x: CGFloat.nan, y: CGFloat.nan), display: normalDisp, margin: 4)
        XCTAssertTrue(clampedNaN.x.isFinite && clampedNaN.y.isFinite)
        let tinyDisp = DisplayMetrics(displayID: 0, frameTopLeft: .zero, physicalSizeMM: .zero, backingScaleFactor: 2.0)
        let clampedTiny = GeometryUtils.clampToDisplay(CGPoint(x: 50, y: 50), display: tinyDisp, margin: 4)
        XCTAssertEqual(clampedTiny, .zero)
        let infDisp = DisplayMetrics(
            displayID: 0,
            frameTopLeft: CGRect(x: 0, y: 0, width: CGFloat.infinity, height: CGFloat.infinity),
            physicalSizeMM: CGSize(width: CGFloat.infinity, height: CGFloat.infinity),
            backingScaleFactor: 2.0
        )
        XCTAssertTrue(infDisp.pointsToCM(CGPoint(x: 0, y: 10)).isFinite)

        // 4. EyePatchAnalyzer.extractRotatedGrayscalePatch with giant finite coords must NOT trap
        var pb: CVPixelBuffer?
        XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, 128, 96, kCVPixelFormatType_32BGRA, nil, &pb), kCVReturnSuccess)
        let buf = try XCTUnwrap(pb)
        let hugeCrop = EyePatchAnalyzer.extractRotatedGrayscalePatch(
            from: buf, center: CGPoint(x: 1e20, y: -1e20), widthPx: 40, heightPx: 24,
            uAxis: CGPoint(x: 1, y: 0), vAxis: CGPoint(x: 0, y: 1)
        )
        XCTAssertNotNil(hugeCrop)
        XCTAssertTrue(hugeCrop?.allSatisfy(\.isFinite) == true)
    }

    // MARK: - 20. OpenAI Skydive Mode: Fixation Context, Agent-Glance Retention, Pinning & Synthetic Filter

    func testAgentGazeContextTrackerDwellBlinkGhostRetentionAndPinning() {
        let tracker = AgentGazeContextTracker()
        let safariBtn = ScreenTarget(
            id: "ax-safari-checkout",
            kind: .button,
            frame: CGRect(x: 420, y: 260, width: 120, height: 36),
            appName: "Safari",
            role: "AXButton",
            title: "Checkout",
            basePrior: 2.2
        )
        let chatGPTBar = ScreenTarget(
            id: "ax-chatgpt-bar",
            kind: .textField,
            frame: CGRect(x: 500, y: 960, width: 420, height: 48),
            appName: "ChatGPT",
            role: "AXTextField",
            title: "Ask Skydive",
            basePrior: 2.0
        )
        let xcodeBtn = ScreenTarget(
            id: "ax-xcode-run",
            kind: .button,
            frame: CGRect(x: 120, y: 60, width: 44, height: 28),
            appName: "Xcode",
            role: "AXButton",
            title: "Run",
            basePrior: 2.2
        )

        func makeFused(target: ScreenTarget?, pt: CGPoint, state: EyeMotionState = .fixation, t: TimeInterval) -> FusedGazeState {
            FusedGazeState(
                timestamp: t,
                filteredRawPoint: pt,
                fusedPoint: target?.center ?? pt,
                sigmaX: 48,
                sigmaY: 48,
                motionState: state,
                snappedTarget: target,
                snapConfidence: target != nil ? 0.92 : 0.0,
                isCalibrated: true
            )
        }

        // 1. Fixate on Safari "Checkout" for 0.6s
        _ = tracker.update(fused: makeFused(target: safariBtn, pt: safariBtn.center, t: 10.0), now: 10.0)
        let afterDwell = tracker.update(fused: makeFused(target: safariBtn, pt: safariBtn.center, t: 10.6), now: 10.6)
        XCTAssertEqual(afterDwell.currentFixation?.target?.id, safariBtn.id)
        XCTAssertEqual(afterDwell.currentFixation?.dwellSeconds ?? 0, 0.6, accuracy: 0.01)
        XCTAssertNil(afterDwell.previousFixation)

        // 2. Short natural blink (0.20s) preserves fixation and pauses dwell without dropping it
        _ = tracker.update(fused: makeFused(target: safariBtn, pt: safariBtn.center, state: .blink, t: 10.8), now: 10.8)
        let afterBlink = tracker.update(fused: makeFused(target: safariBtn, pt: safariBtn.center, t: 11.0), now: 11.0)
        XCTAssertEqual(afterBlink.currentFixation?.target?.id, safariBtn.id)
        XCTAssertEqual(afterBlink.currentFixation?.dwellSeconds ?? 0, 0.8, accuracy: 0.02)

        // 3. Glance down at ChatGPT / Skydive bar while finishing a sentence:
        //    Safari "Checkout" must become previousFixation and stay retained beyond 3.5s (up to 6.5s)!
        let glanceAtSkydive = tracker.update(fused: makeFused(target: chatGPTBar, pt: chatGPTBar.center, t: 11.1), now: 11.1)
        XCTAssertEqual(glanceAtSkydive.currentFixation?.target?.id, chatGPTBar.id)
        XCTAssertEqual(glanceAtSkydive.previousFixation?.target?.id, safariBtn.id)

        let stillAtSkydive45sLater = tracker.update(fused: makeFused(target: chatGPTBar, pt: chatGPTBar.center, t: 15.6), now: 15.6)
        XCTAssertEqual(
            stillAtSkydive45sLater.previousFixation?.target?.id,
            safariBtn.id,
            "Glancing at ChatGPT/Skydive UI must preserve the last non-agent fixation for up to 6.5s"
        )

        // 4. Moving away from ChatGPT onto Xcode "Run" must NOT replace previousFixation with ChatGPT!
        let onXcode = tracker.update(fused: makeFused(target: xcodeBtn, pt: xcodeBtn.center, t: 15.8), now: 15.8)
        XCTAssertEqual(onXcode.currentFixation?.target?.id, xcodeBtn.id)
        XCTAssertNotEqual(onXcode.previousFixation?.target?.appName, "ChatGPT")

        // 5. Pinning (Option + G) locks current target, survives looking elsewhere, and toggles off cleanly
        let pinned = tracker.togglePin(now: 16.0)
        XCTAssertEqual(pinned?.target?.id, xcodeBtn.id)
        let afterCanvasLook = tracker.update(fused: makeFused(target: nil, pt: CGPoint(x: 800, y: 500), t: 16.5), now: 16.5)
        XCTAssertEqual(afterCanvasLook.pinnedFixation?.target?.id, xcodeBtn.id)
        XCTAssertNil(afterCanvasLook.currentFixation?.target)
        let snippet = afterCanvasLook.formattedPromptSnippet()
        XCTAssertTrue(snippet.contains("Pinned:"))
        XCTAssertTrue(snippet.contains("Run"))
        XCTAssertTrue(snippet.contains("Canvas"))

        XCTAssertNil(tracker.togglePin(now: 16.7), "Second togglePin must unpin cleanly")
        XCTAssertNil(tracker.latestSnapshot(now: 16.7).pinnedFixation)

        // 6. Verify Skydive custom instructions document the clean eye reticle (no PREV EYE or UI box clutter)
        let instructions = AgentGazeContext.skydiveCustomInstructions
        XCTAssertTrue(instructions.contains("USER EYES"))
        XCTAssertTrue(instructions.contains("PINNED EYE TARGET"))
        XCTAssertFalse(instructions.contains("PREV EYE"))
    }

    @MainActor
    func testSyntheticEventFilteringSkydivePrefsAndEnrichedWebSocketPayload() async throws {
        // 1. Verify synthetic event filtering protects calibration from Skydive / ChatGPT clicks
        let ownPID: pid_t = 4242
        let chatGPTPID: pid_t = 9001
        let otherToolPID: pid_t = 7777
        let lookup: (pid_t) -> String? = { pid in
            switch pid {
            case chatGPTPID: return "com.openai.chat"
            case otherToolPID: return "com.example.helper"
            default: return nil
            }
        }
        // Hardware HID events (sourcePID == 0) must NEVER be ignored
        XCTAssertFalse(ImplicitCalibrationMonitor.shouldIgnoreSyntheticEvent(
            sourcePID: 0, ownPID: ownPID, filterAllExternalSynthetic: true, bundleIdentifierLookup: lookup
        ))
        // Sightline's own synthetic events must ALWAYS be ignored
        XCTAssertTrue(ImplicitCalibrationMonitor.shouldIgnoreSyntheticEvent(
            sourcePID: Int64(ownPID), ownPID: ownPID, filterAllExternalSynthetic: false, bundleIdentifierLookup: lookup
        ))
        // ChatGPT / Skydive synthetic events must ALWAYS be ignored even when Skydive Mode is off
        XCTAssertTrue(ImplicitCalibrationMonitor.shouldIgnoreSyntheticEvent(
            sourcePID: Int64(chatGPTPID), ownPID: ownPID, filterAllExternalSynthetic: false, bundleIdentifierLookup: lookup
        ))
        // Generic external synthetic events are ignored when Skydive Mode filterAllExternalSynthetic is ON
        XCTAssertFalse(ImplicitCalibrationMonitor.shouldIgnoreSyntheticEvent(
            sourcePID: Int64(otherToolPID), ownPID: ownPID, filterAllExternalSynthetic: false, bundleIdentifierLookup: lookup
        ))
        XCTAssertTrue(ImplicitCalibrationMonitor.shouldIgnoreSyntheticEvent(
            sourcePID: Int64(otherToolPID), ownPID: ownPID, filterAllExternalSynthetic: true, bundleIdentifierLookup: lookup
        ))

        // 2. Verify SightlineEngine persists Skydive toggles and auto-shows overlay when enabling Skydive Mode
        let suiteName = "com.sightline.test.skydive.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let engine1 = SightlineEngine(userDefaults: defaults)
        XCTAssertFalse(engine1.isSkydiveModeEnabled, "Skydive Mode must default OFF for Zoom/screen-share privacy")
        XCTAssertFalse(engine1.showAgentTelemetryStrip, "Corner metadata card must default OFF so Skydive Mode shows only user eyes")
        XCTAssertFalse(engine1.showRecentFixationGhost, "Previous-look indicator must default OFF")
        engine1.isOverlayVisible = false
        engine1.isSkydiveModeEnabled = true
        XCTAssertTrue(engine1.isOverlayVisible, "Enabling Skydive Mode must automatically ensure HUD overlay is visible")
        engine1.showAgentTelemetryStrip = true
        engine1.showRecentFixationGhost = true
        engine1.isPinGazeHotkeyEnabled = false

        let engine2 = SightlineEngine(userDefaults: defaults)
        XCTAssertTrue(engine2.isSkydiveModeEnabled)
        XCTAssertTrue(engine2.showAgentTelemetryStrip)
        XCTAssertTrue(engine2.showRecentFixationGhost)
        XCTAssertFalse(engine2.isPinGazeHotkeyEnabled)

        // 3. Verify GazeStreamServer broadcasts enriched dwell / previous / pinned / skydive fields
        let port: UInt16 = 22421 + UInt16.random(in: 0..<500)
        let server = GazeStreamServer(port: port)
        server.start()
        defer { server.stop() }
        try await Task.sleep(nanoseconds: 150_000_000)

        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }
        let ws = session.webSocketTask(with: try XCTUnwrap(URL(string: "ws://127.0.0.1:\(port)")))
        ws.resume()

        let deadline = Date().addingTimeInterval(3.0)
        while server.connectedClientCount < 1 && Date() < deadline {
            try await Task.sleep(nanoseconds: 25_000_000)
        }
        XCTAssertEqual(server.connectedClientCount, 1)

        let btn = ScreenTarget(
            id: "btn-send", kind: .button, frame: CGRect(x: 300, y: 200, width: 80, height: 32),
            appName: "Mail", role: "AXButton", title: "Send"
        )
        let prevBtn = ScreenTarget(
            id: "btn-draft", kind: .button, frame: CGRect(x: 100, y: 200, width: 80, height: 32),
            appName: "Mail", role: "AXButton", title: "Attach"
        )
        let agentCtx = AgentGazeContext(
            currentFixation: AgentFixationRecord(target: btn, gazePoint: btn.center, startedAt: 10.0, lastSeenAt: 11.5, snapConfidence: 0.91),
            previousFixation: AgentFixationRecord(target: prevBtn, gazePoint: prevBtn.center, startedAt: 8.0, lastSeenAt: 9.8, snapConfidence: 0.88),
            pinnedFixation: AgentFixationRecord(target: prevBtn, gazePoint: prevBtn.center, startedAt: 8.0, lastSeenAt: 11.5, snapConfidence: 0.88),
            capturedAt: 11.5
        )
        let richSnap = TelemetrySnapshot(
            fps: 30, neuralMs: 2.1, totalPipelineMs: 6.5, viewingDistanceCM: 58,
            headPose: HeadPose(), eyeFeatures: EyePatchFeatures(),
            fused: FusedGazeState(
                timestamp: 11.5, filteredRawPoint: btn.center, fusedPoint: btn.center,
                sigmaX: 40, sigmaY: 40, motionState: .fixation, snappedTarget: btn,
                snapConfidence: 0.91, isCalibrated: true
            ),
            explicitCalibrationCount: 45, implicitCalibrationCount: 12,
            looErrorDegrees: 1.4, lastVerification: nil, candidateTargetCount: 8,
            activeDisplay: DisplayMetrics(), isFaceDetected: true,
            statusMessage: "Locked: Mail · Send",
            agentContext: agentCtx
        )

        server.broadcast(snapshot: richSnap, skydiveModeEnabled: true)
        let msg = try await ws.receive()
        if case .string(let txt) = msg {
            let decoded = try JSONDecoder().decode(GazeStreamServer.StreamPayload.self, from: Data(txt.utf8))
            XCTAssertEqual(decoded.skydiveModeEnabled, true)
            XCTAssertEqual(decoded.dwellSeconds ?? 0, 1.5, accuracy: 0.01)
            XCTAssertEqual(decoded.snappedTarget?.title, "Send")
            XCTAssertEqual(decoded.previousTarget?.title, "Attach")
            XCTAssertEqual(decoded.pinnedTarget?.title, "Attach")
        } else {
            XCTFail("Expected JSON text frame")
        }
        ws.cancel(with: .normalClosure, reason: nil)
    }

    // MARK: - 21. Final Regression Guards: Dock Z-Order, EADDRINUSE Backoff, Cycle Sync & Blank-Space Guard

    func testAccessibilityWindowZOrderExcludesDockAndSystemCanvases() {
        let display = DisplayMetrics(
            displayID: 1,
            frameTopLeft: CGRect(x: 0, y: 0, width: 1728, height: 1117),
            physicalSizeMM: CGSize(width: 344, height: 222),
            backingScaleFactor: 2.0
        )
        let rawWindows: [AccessibilityScanner.VisibleWindow] = [
            // macOS Dock & Notification Center full-screen transparent backing windows
            .init(pid: 100, layer: 20, boundsGlobal: CGRect(x: 0, y: 0, width: 1728, height: 1117), ownerName: "Dock"),
            .init(pid: 101, layer: 21, boundsGlobal: CGRect(x: 0, y: 0, width: 1728, height: 1117), ownerName: "Notification Center"),
            // Third-party full-screen transparent overlay canvas at layer > 0
            .init(pid: 102, layer: 3, boundsGlobal: CGRect(x: 0, y: 0, width: 1728, height: 1117), ownerName: "ScreenAnnotator"),
            // Real floating app panel (Raycast / Spotlight)
            .init(pid: 200, layer: 8, boundsGlobal: CGRect(x: 500, y: 260, width: 720, height: 440), ownerName: "Raycast"),
            // Front normal window (Chrome) and background normal window (Terminal)
            .init(pid: 300, layer: 0, boundsGlobal: CGRect(x: 0, y: 33, width: 1728, height: 1084), ownerName: "Google Chrome"),
            .init(pid: 400, layer: 0, boundsGlobal: CGRect(x: 0, y: 33, width: 1728, height: 1084), ownerName: "Terminal")
        ]

        let appWindows = AccessibilityScanner.filterAppWindows(rawWindows, display: display)
        XCTAssertEqual(appWindows.map(\.pid), [200, 300, 400], "Dock, Notification Center, and full-screen layer>0 overlays must be excluded while keeping floating panels and normal windows")

        // Chrome button outside Raycast MUST NOT be occluded by Dock or Notification Center
        XCTAssertFalse(AccessibilityScanner.isTargetOccluded(
            targetCenterGlobal: CGPoint(x: 120, y: 120),
            targetAppName: "Google Chrome",
            targetRole: "AXButton",
            ownerPID: 300,
            occludingWindows: appWindows
        ))
        // Chrome button directly behind Raycast floating panel MUST be occluded
        XCTAssertTrue(AccessibilityScanner.isTargetOccluded(
            targetCenterGlobal: CGPoint(x: 700, y: 400),
            targetAppName: "Google Chrome",
            targetRole: "AXButton",
            ownerPID: 300,
            occludingWindows: appWindows
        ))
        // Raycast's own button MUST NOT be occluded
        XCTAssertFalse(AccessibilityScanner.isTargetOccluded(
            targetCenterGlobal: CGPoint(x: 700, y: 400),
            targetAppName: "Raycast",
            targetRole: "AXButton",
            ownerPID: 200,
            occludingWindows: appWindows
        ))
        // Background Terminal behind Chrome MUST be occluded
        XCTAssertTrue(AccessibilityScanner.isTargetOccluded(
            targetCenterGlobal: CGPoint(x: 120, y: 120),
            targetAppName: "Terminal",
            targetRole: "AXButton",
            ownerPID: 400,
            occludingWindows: appWindows
        ))
        // Menu Bar items are NEVER occluded by normal or floating windows
        XCTAssertFalse(AccessibilityScanner.isTargetOccluded(
            targetCenterGlobal: CGPoint(x: 700, y: 12),
            targetAppName: "Google Chrome",
            targetRole: "AXMenuBarItem",
            ownerPID: 300,
            occludingWindows: appWindows
        ))
    }

    func testGazeStreamServerDoesNotSpinOnPortConflict() async throws {
        let port: UInt16 = 23421 + UInt16.random(in: 0..<500)
        let blockerParams = NWParameters.tcp
        blockerParams.requiredLocalEndpoint = NWEndpoint.hostPort(
            host: NWEndpoint.Host("127.0.0.1"),
            port: try XCTUnwrap(NWEndpoint.Port(rawValue: port))
        )
        let blocker = try NWListener(using: blockerParams)
        let blockerQueue = DispatchQueue(label: "com.sightline.test.blocker")
        let readyExp = expectation(description: "blocker ready")
        blocker.stateUpdateHandler = { state in
            if case .ready = state {
                readyExp.fulfill()
            }
        }
        blocker.newConnectionHandler = { conn in conn.cancel() }
        blocker.start(queue: blockerQueue)
        defer { blocker.cancel() }
        await fulfillment(of: [readyExp], timeout: 3.0)

        let server = GazeStreamServer(port: port)
        server.start()
        defer { server.stop() }

        // Wait 350 ms — previously EADDRINUSE spun ~7,000 times; with exponential backoff (0.5s first delay)
        // at most 1-2 failed attempts should occur in 350 ms.
        try await Task.sleep(nanoseconds: 350_000_000)
        let failures = server.bindFailureCount
        XCTAssertGreaterThanOrEqual(failures, 1, "Expected occupied port to register a bind failure")
        XCTAssertLessThanOrEqual(failures, 2, "Expected backoff (no tight spin loop), got \(failures) failures in 350 ms")

        server.stop()
        try await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertEqual(server.connectedClientCount, 0)
    }

    func testCandidateCycleInvalidationSyncAndBlankSpaceUnlockGuard() {
        let fusion = BayesianGazeFusion()
        let btnA = ScreenTarget(id: "btnA", kind: .button, frame: CGRect(x: 400, y: 300, width: 64, height: 32), appName: "App", role: "AXButton", title: "A", basePrior: 2.3)
        let btnB = ScreenTarget(id: "btnB", kind: .button, frame: CGRect(x: 472, y: 300, width: 64, height: 32), appName: "App", role: "AXButton", title: "B", basePrior: 2.3)

        // 1. Lock btnA, then cycle to btnB (offset = 1)
        let f1 = fusion.fuse(
            filteredRawPoint: btnA.center, sigmaX: 55, sigmaY: 55,
            motionState: .fixation, isCalibrated: true, candidates: [btnA, btnB],
            cursorLocalPoint: nil, cursorRecentlyMoved: false, candidateCycleOffset: 0, timestamp: 1.00
        )
        XCTAssertEqual(f1.snappedTarget?.id, "btnA")
        let f2 = fusion.fuse(
            filteredRawPoint: btnA.center, sigmaX: 55, sigmaY: 55,
            motionState: .fixation, isCalibrated: true, candidates: [btnA, btnB],
            cursorLocalPoint: nil, cursorRecentlyMoved: false, candidateCycleOffset: 1, timestamp: 1.033
        )
        XCTAssertEqual(f2.snappedTarget?.id, "btnB")
        XCTAssertFalse(fusion.isCycleInvalidated)

        // 2. Smoothly drift to new cluster [btnD, btnE] without a ballistic saccade:
        //    BayesianGazeFusion must flag isCycleInvalidated == true so SightlineEngine resets offset -> 0!
        let btnD = ScreenTarget(id: "btnD", kind: .button, frame: CGRect(x: 520, y: 340, width: 64, height: 32), appName: "App", role: "AXButton", title: "D", basePrior: 2.3)
        let btnE = ScreenTarget(id: "btnE", kind: .button, frame: CGRect(x: 595, y: 340, width: 64, height: 32), appName: "App", role: "AXButton", title: "E", basePrior: 2.3)
        let fDrift = fusion.fuse(
            filteredRawPoint: btnD.center, sigmaX: 55, sigmaY: 55,
            motionState: .fixation, isCalibrated: true, candidates: [btnD, btnE],
            cursorLocalPoint: nil, cursorRecentlyMoved: false, candidateCycleOffset: 1, timestamp: 1.066
        )
        XCTAssertTrue(fusion.isCycleInvalidated, "Smoothly moving to a new cluster must report isCycleInvalidated == true")
        XCTAssertEqual(fDrift.snappedTarget?.id, "btnD")

        // Engine resets stored offset -> 0 on the next frame, then a single Option+Tab (offset = 1) selects btnE!
        let fSynced = fusion.fuse(
            filteredRawPoint: btnD.center, sigmaX: 55, sigmaY: 55,
            motionState: .fixation, isCalibrated: true, candidates: [btnD, btnE],
            cursorLocalPoint: nil, cursorRecentlyMoved: false, candidateCycleOffset: 0, timestamp: 1.100
        )
        XCTAssertEqual(fSynced.snappedTarget?.id, "btnD")
        let fNextTab = fusion.fuse(
            filteredRawPoint: btnD.center, sigmaX: 55, sigmaY: 55,
            motionState: .fixation, isCalibrated: true, candidates: [btnD, btnE],
            cursorLocalPoint: nil, cursorRecentlyMoved: false, candidateCycleOffset: 1, timestamp: 1.133
        )
        XCTAssertEqual(fNextTab.snappedTarget?.id, "btnE", "After synced reset, first Option+Tab on new cluster must advance to btnE (2/2)")

        // 3. Unlocked blank-space guard: staring ~2.15 sigma away from two controls must NOT snap
        //    even if candidateCycleOffset > 0 is passed!
        fusion.reset()
        let blankGaze = CGPoint(x: btnA.center.x, y: btnA.center.y - 135) // ~2.16 sigma above [btnA, btnB]
        let fBlank = fusion.fuse(
            filteredRawPoint: blankGaze, sigmaX: 55, sigmaY: 55,
            motionState: .fixation, isCalibrated: true, candidates: [btnA, btnB],
            cursorLocalPoint: nil, cursorRecentlyMoved: false, candidateCycleOffset: 1, timestamp: 2.00
        )
        XCTAssertNil(fBlank.snappedTarget, "Blank space near weak candidates must stay unlocked even if cycle offset > 0")
        XCTAssertTrue(fusion.isCycleInvalidated)
    }

    // MARK: - 22. GazeTR-Hybrid Transformer, Built-In Flip-TTA, 3D Perspective Normalization & V6 Calibration

    func testGazeTRHybridFlipTTAEnsembleSignsAndAntisymmetry() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let faceURL = repoRoot.appendingPathComponent("Resources/SightlineLaptopGaze.mlmodelc")
        let trURL = repoRoot.appendingPathComponent("Resources/SightlineGazeTR.mlmodelc")
        let eyeURL = repoRoot.appendingPathComponent("Resources/SightlineEyeGaze.mlmodelc")
        XCTAssertTrue(FileManager.default.fileExists(atPath: trURL.path), "SightlineGazeTR.mlmodelc must exist")

        let runner = try CoreMLGazeRunner(modelURL: faceURL, eyeModelURL: eyeURL, gazeTRModelURL: trURL)
        XCTAssertTrue(runner.hasTransformerModel)
        XCTAssertTrue(runner.activeBackendName.contains("GazeTR"))
        XCTAssertTrue(runner.activeBackendName.contains("Flip-TTA"))

        func makeSyntheticFaceBuffer(irisDX: Double, irisDY: Double) throws -> CVPixelBuffer {
            var pb: CVPixelBuffer?
            XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, 224, 224, kCVPixelFormatType_32BGRA, nil, &pb), kCVReturnSuccess)
            let buf = try XCTUnwrap(pb)
            CVPixelBufferLockBaseAddress(buf, [])
            defer { CVPixelBufferUnlockBaseAddress(buf, []) }
            let base = CVPixelBufferGetBaseAddress(buf)!.assumingMemoryBound(to: UInt8.self)
            let bpr = CVPixelBufferGetBytesPerRow(buf)
            for y in 0..<224 {
                let row = base + y * bpr
                for x in 0..<224 {
                    let fx = Double(x), fy = Double(y)
                    // Background -> face oval -> eyes -> irises (centered at 111.5 on 0...223 for exact mirror symmetry)
                    var r = 165.0, g = 138.0, b = 122.0
                    let faceDist = hypot((fx - 111.5) / 84.0, (fy - 115.0) / 103.0)
                    if faceDist <= 1.0 {
                        r = 208.0; g = 170.0; b = 146.0
                    }
                    // Nose shadow
                    if fy >= 74 && fy <= 132 && abs(fx - 111.5) <= (fy - 74.0) * 0.22 {
                        r = 186.0; g = 148.0; b = 125.0
                    }
                    // Mouth
                    if hypot((fx - 111.5) / 26.0, (fy - 166.0) / 6.0) <= 1.0 {
                        r = 135.0; g = 76.0; b = 72.0
                    }
                    for cx in [61.5, 161.5] {
                        // Brow
                        if hypot((fx - cx) / 24.0, (fy - 59.0) / 4.0) <= 1.0 {
                            r = 58.0; g = 42.0; b = 34.0
                        }
                        // Sclera almond
                        if hypot((fx - cx) / 22.0, (fy - 79.0) / 10.0) <= 1.0 {
                            r = 242.0; g = 240.0; b = 238.0
                            let dIris = hypot(fx - (cx + irisDX), fy - (79.0 + irisDY))
                            if dIris <= 9.0 {
                                r = 74.0; g = 56.0; b = 44.0
                            }
                            if dIris <= 4.0 {
                                r = 16.0; g = 14.0; b = 14.0
                            }
                        }
                    }
                    let off = x * 4
                    row[off] = UInt8(b)
                    row[off + 1] = UInt8(g)
                    row[off + 2] = UInt8(r)
                    row[off + 3] = 255
                }
            }
            return buf
        }

        // User looking RIGHT -> iris shifted IMAGE-LEFT (irisDX = -6)
        let outRight = try runner.predictRawFaceBuffer(try makeSyntheticFaceBuffer(irisDX: -6, irisDY: 0))
        let outLeft = try runner.predictRawFaceBuffer(try makeSyntheticFaceBuffer(irisDX: +6, irisDY: 0))
        let outUp = try runner.predictRawFaceBuffer(try makeSyntheticFaceBuffer(irisDX: 0, irisDY: -4))
        let outDown = try runner.predictRawFaceBuffer(try makeSyntheticFaceBuffer(irisDX: 0, irisDY: +4))

        XCTAssertTrue(outRight.hasTransformerModel)
        XCTAssertEqual(outRight.trEmbedding.count, 8)
        XCTAssertTrue(outRight.trEmbedding.allSatisfy(\.isFinite))

        // Canonical signs: +yaw = user looking RIGHT, +pitch = user looking UP
        XCTAssertGreaterThan(outRight.yawDeg, outLeft.yawDeg + 2.0, "MPIIFaceGaze + Flip-TTA must satisfy yawRight > yawLeft")
        XCTAssertGreaterThan(outUp.pitchDeg, outDown.pitchDeg + 2.0, "MPIIFaceGaze + Flip-TTA must satisfy pitchUp > pitchDown")
        XCTAssertGreaterThan(outRight.trYawDeg, outLeft.trYawDeg + 5.0, "GazeTR-Hybrid + Flip-TTA must satisfy trYawRight > trYawLeft")
        XCTAssertGreaterThan(outUp.trPitchDeg, outDown.trPitchDeg + 5.0, "GazeTR-Hybrid + Flip-TTA must satisfy trPitchUp > trPitchDown")

        // Built-in Flip-TTA MUST guarantee near-exact horizontal antisymmetry on mirror-symmetric faces!
        XCTAssertEqual(outRight.yawDeg + outLeft.yawDeg, 0.0, accuracy: 0.25, "Flip-TTA MPIIFaceGaze must be horizontally antisymmetric")
        XCTAssertEqual(outRight.trYawDeg + outLeft.trYawDeg, 0.0, accuracy: 0.25, "Flip-TTA GazeTR-Hybrid must be horizontally antisymmetric")
    }

    func testPerspectiveNormalization3DRayProjectionAndWarping() throws {
        // 1. User sitting significantly off-center to image-right (u=1350, v=540 in 1920x1080) at Z=600mm,
        //    looking directly into the camera lens -> virtual normalized gaze is (0 deg, 0 deg)!
        let norm = try XCTUnwrap(PerspectiveNormalizer.computeNormalization(
            imageWidth: 1920,
            imageHeight: 1080,
            horizontalFOVDegrees: 70.0,
            targetPixelTopLeft: CGPoint(x: 1350, y: 540),
            depthMM: 600.0,
            headYawRad: 0.0,
            headRollRad: 0.0,
            roiWidth: 224,
            roiHeight: 224
        ))

        let denormCenter = PerspectiveNormalizer.denormalizeGaze(
            yawNormDeg: 0.0,
            pitchNormDeg: 0.0,
            virtualRotation: norm.virtualRotation
        )
        // Looking back at the camera lens from image-right requires positive real-camera yaw (aiming image-left)!
        XCTAssertGreaterThan(denormCenter.yawCamDeg, 10.0)
        XCTAssertEqual(denormCenter.pitchCamDeg, 0.0, accuracy: 0.05)

        // Exact 3D ray-plane intersection MUST land right on the camera lens (0.0, 0.0) cm!
        let hitLens = PerspectiveNormalizer.projectGazeRayToScreenCM(
            center3DMM: norm.targetCenter3DMM,
            unitRayCam: denormCenter.unitRayCam
        )
        XCTAssertEqual(hitLens.xCM, 0.0, accuracy: 0.02, "Off-axis user looking at lens must project exactly to (0, 0) cm")
        XCTAssertEqual(hitLens.yCM, 0.0, accuracy: 0.02)

        // 2. Viewing-distance multiplicative scaling: leaning 2x farther doubles screen X displacement for fixed angle!
        let normNear = try XCTUnwrap(PerspectiveNormalizer.computeNormalization(
            imageWidth: 1920, imageHeight: 1080, horizontalFOVDegrees: 70.0,
            targetPixelTopLeft: CGPoint(x: 960, y: 540), depthMM: 400.0,
            headYawRad: 0.0, headRollRad: 0.0, roiWidth: 224, roiHeight: 224
        ))
        let normFar = try XCTUnwrap(PerspectiveNormalizer.computeNormalization(
            imageWidth: 1920, imageHeight: 1080, horizontalFOVDegrees: 70.0,
            targetPixelTopLeft: CGPoint(x: 960, y: 540), depthMM: 800.0,
            headYawRad: 0.0, headRollRad: 0.0, roiWidth: 224, roiHeight: 224
        ))
        let rayNear = PerspectiveNormalizer.denormalizeGaze(yawNormDeg: 15.0, pitchNormDeg: -10.0, virtualRotation: normNear.virtualRotation)
        let rayFar = PerspectiveNormalizer.denormalizeGaze(yawNormDeg: 15.0, pitchNormDeg: -10.0, virtualRotation: normFar.virtualRotation)
        let hitNear = PerspectiveNormalizer.projectGazeRayToScreenCM(center3DMM: normNear.targetCenter3DMM, unitRayCam: rayNear.unitRayCam)
        let hitFar = PerspectiveNormalizer.projectGazeRayToScreenCM(center3DMM: normFar.targetCenter3DMM, unitRayCam: rayFar.unitRayCam)
        XCTAssertEqual(hitFar.xCM / hitNear.xCM, 2.0, accuracy: 0.01)
        XCTAssertEqual(hitFar.yCM / hitNear.yCM, 2.0, accuracy: 0.01)

        // 3. Verify warpToBGRA and warpToGrayscale place targetPixelTopLeft (1260, 420) dead-center in warped ROI!
        var srcBGRA: CVPixelBuffer?
        XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, 1920, 1080, kCVPixelFormatType_32BGRA, nil, &srcBGRA), kCVReturnSuccess)
        let srcBuf = try XCTUnwrap(srcBGRA)
        CVPixelBufferLockBaseAddress(srcBuf, [])
        let srcPtr = CVPixelBufferGetBaseAddress(srcBuf)!.assumingMemoryBound(to: UInt8.self)
        let srcBPR = CVPixelBufferGetBytesPerRow(srcBuf)
        memset(srcPtr, 0, srcBPR * 1080)
        // Paint bright 11x11 beacon centered at (1260, 420)
        for dy in -5...5 {
            for dx in -5...5 {
                let off = (420 + dy) * srcBPR + (1260 + dx) * 4
                srcPtr[off] = 255; srcPtr[off + 1] = 255; srcPtr[off + 2] = 255; srcPtr[off + 3] = 255
            }
        }
        CVPixelBufferUnlockBaseAddress(srcBuf, [])

        let warpNorm = try XCTUnwrap(PerspectiveNormalizer.computeNormalization(
            imageWidth: 1920, imageHeight: 1080, horizontalFOVDegrees: 70.0,
            targetPixelTopLeft: CGPoint(x: 1260, y: 420), depthMM: 600.0,
            headYawRad: 0.0, headRollRad: 0.12, roiWidth: 224, roiHeight: 224
        ))
        var dstBGRA: CVPixelBuffer?
        XCTAssertEqual(CVPixelBufferCreate(kCFAllocatorDefault, 224, 224, kCVPixelFormatType_32BGRA, nil, &dstBGRA), kCVReturnSuccess)
        let dstBuf = try XCTUnwrap(dstBGRA)
        XCTAssertTrue(PerspectiveNormalizer.warpToBGRA(source: srcBuf, destination: dstBuf, inverseHomography: warpNorm.inverseHomography))
        CVPixelBufferLockBaseAddress(dstBuf, .readOnly)
        let dstPtr = CVPixelBufferGetBaseAddress(dstBuf)!.assumingMemoryBound(to: UInt8.self)
        let dstBPR = CVPixelBufferGetBytesPerRow(dstBuf)
        let centerVal = dstPtr[112 * dstBPR + 112 * 4]
        let cornerVal = dstPtr[10 * dstBPR + 10 * 4]
        CVPixelBufferUnlockBaseAddress(dstBuf, .readOnly)
        XCTAssertGreaterThan(centerVal, 200, "Perspective warp must map target pixel straight to ROI center (112, 112)")
        XCTAssertEqual(cornerVal, 0)

        let grayNorm = try XCTUnwrap(PerspectiveNormalizer.computeNormalization(
            imageWidth: 1920, imageHeight: 1080, horizontalFOVDegrees: 70.0,
            targetPixelTopLeft: CGPoint(x: 1260, y: 420), depthMM: 600.0,
            headYawRad: 0.0, headRollRad: 0.0, roiWidth: 60, roiHeight: 36
        ))
        let grayPatch = try XCTUnwrap(PerspectiveNormalizer.warpToGrayscale(
            source: srcBuf, inverseHomography: grayNorm.inverseHomography, targetWidth: 60, targetHeight: 36
        ))
        XCTAssertGreaterThan(grayPatch[18 * 60 + 30], 0.85, "Grayscale perspective warp must center beacon at (30, 18)")
    }

    func testV6CalibrationHeadTiltBalanceMACGazeDecayCornealGlintAndFixationCentroid() {
        // 1. Verify v6 57-D feature vector layout includes corneal glint, GazeTR, 3D ray, S-curve, and CLS embeddings
        let sampleObs = GazeObservation(
            timestamp: 1.0,
            headPose: HeadPose(yaw: 0.05, pitch: -0.02, roll: 0.01, faceCenterX: 0.52, faceCenterY: 0.48, estimatedDistanceCM: 55),
            eyeFeatures: EyePatchFeatures(
                leftIrisOffset: CGPoint(x: 0.1, y: -0.05),
                rightIrisOffset: CGPoint(x: 0.1, y: -0.05),
                leftVisionPupilOffset: CGPoint(x: 0.12, y: -0.04),
                rightVisionPupilOffset: CGPoint(x: 0.12, y: -0.04),
                cornealReflectionOffset: CGPoint(x: 0.03, y: -0.02)
            ),
            neural: NeuralGazeOutput(
                yawDeg: 10, pitchDeg: -8, eyeYawDeg: 9.5, eyePitchDeg: -7.5,
                trYawDeg: 10.2, trPitchDeg: -8.1,
                rayScreenXCM: 9.8, rayScreenYCM: 7.9, trRayScreenXCM: 10.0, trRayScreenYCM: 8.0,
                hasTransformerModel: true,
                embedding: [0.1, 0.2, 0.3, 0.4],
                eyeEmbedding: [0.5, 0.6, 0.7, 0.8],
                trEmbedding: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
            ),
            screenBrightnessCentroid: CGPoint(x: 0.75, y: 0.5)
        )
        let fv = sampleObs.buildFeatureVector()
        XCTAssertEqual(fv.count, 57)
        XCTAssertEqual(fv[13], 0.03, accuracy: 1e-6, "Corneal glint X must sit at index 13")
        XCTAssertEqual(fv[14], -0.02, accuracy: 1e-6, "Corneal glint Y must sit at index 14")
        XCTAssertNotEqual(fv[15], fv[13], "Screen-brightness-coupled glint must respond to brightness centroid")
        XCTAssertEqual(fv[20], 10.2 / 35.0, accuracy: 1e-6, "GazeTR yaw must sit at index 20")
        XCTAssertEqual(fv[22], 9.8 / 20.0, accuracy: 1e-6, "3D ray screen X must sit at index 22")
        XCTAssertEqual(fv[56], 0.6, accuracy: 1e-6, "6th GazeTR CLS embedding must sit at index 56")

        // 2. Verify head_tilt weight balancing + MAC-Gaze exponential recency decay on implicit clicks
        let tmpURL = FileManager.default.temporaryDirectory.appendingPathComponent("sightline_v6_\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: tmpURL) }
        let cal = PersonalCalibrator(profileURL: tmpURL)
        let disp = DisplayMetrics(displayID: 1, frameTopLeft: CGRect(x: 0, y: 0, width: 1728, height: 1117), physicalSizeMM: CGSize(width: 344, height: 222), backingScaleFactor: 2.0)

        func makeSyntheticObs(tx: Double, ty: Double, t: TimeInterval, driftX: Double = 0.0) -> GazeObservation {
            let yaw = (tx - 0.5 + driftX) * 32.0
            let pitch = -(ty - 0.5) * 20.0 - 8.0
            let rayX = 55.0 * tan(yaw * .pi / 180.0)
            let rayY = 55.0 * tan(-pitch * .pi / 180.0)
            return GazeObservation(
                timestamp: t,
                headPose: HeadPose(estimatedDistanceCM: 55),
                eyeFeatures: EyePatchFeatures(
                    leftIrisOffset: CGPoint(x: (tx - 0.5 + driftX) * 0.2, y: (ty - 0.5) * 0.12),
                    rightIrisOffset: CGPoint(x: (tx - 0.5 + driftX) * 0.2, y: (ty - 0.5) * 0.12),
                    leftVisionPupilOffset: CGPoint(x: (tx - 0.5 + driftX) * 0.22, y: (ty - 0.5) * 0.14),
                    rightVisionPupilOffset: CGPoint(x: (tx - 0.5 + driftX) * 0.22, y: (ty - 0.5) * 0.14)
                ),
                neural: NeuralGazeOutput(
                    yawDeg: yaw, pitchDeg: pitch, eyeYawDeg: yaw, eyePitchDeg: pitch,
                    trYawDeg: yaw, trPitchDeg: pitch,
                    rayScreenXCM: rayX, rayScreenYCM: rayY, trRayScreenXCM: rayX, trRayScreenYCM: rayY,
                    hasTransformerModel: true
                )
            )
        }

        let dots: [(Double, Double)] = [
            (0.06, 0.05), (0.50, 0.05), (0.94, 0.05),
            (0.06, 0.50), (0.50, 0.50), (0.94, 0.50),
            (0.06, 0.94), (0.50, 0.94), (0.94, 0.94)
        ]
        var explicit: [CalibrationSample] = []
        var ts = 10.0
        for (i, d) in dots.enumerated() {
            for _ in 0..<6 {
                let o = makeSyntheticObs(tx: d.0, ty: d.1, t: ts)
                explicit.append(CalibrationSample(timestamp: ts, features: o.buildFeatureVector(), poseVector: o.poseVector, targetNorm: CGPoint(x: d.0, y: d.1), weight: 1.4, source: .explicitDot, groupID: "grid_\(i)"))
                ts += 0.05
            }
        }
        // Dump 80 extra head_tilt samples on center (0.5, 0.5) — head_tilt balancing must keep grid corners accurate!
        for _ in 0..<80 {
            let o = makeSyntheticObs(tx: 0.50, ty: 0.50, t: ts)
            explicit.append(CalibrationSample(timestamp: ts, features: o.buildFeatureVector(), poseVector: o.poseVector, targetNorm: CGPoint(x: 0.5, y: 0.5), weight: 1.0, source: .explicitDot, groupID: "head_tilt"))
            ts += 0.05
        }
        cal.replaceExplicitSamples(explicit)
        let cornerObs = makeSyntheticObs(tx: 0.94, ty: 0.94, t: ts)
        let cornerPred = cal.predict(observation: cornerObs, display: disp)
        XCTAssertEqual(Double(cornerPred.rawPoint.x) / 1728.0, 0.94, accuracy: 0.03, "Balanced head_tilt must not shrink corner accuracy")

        // MAC-Gaze exponential recency decay: add 10 stale clicks at t=100 (0 drift),
        // then 10 recent clicks at t=4000 (+0.032 shift = ~55 pt, cleanly inside 2.8 sigma Mahalanobis gate).
        let testObs = makeSyntheticObs(tx: 0.50, ty: 0.50, t: 4100.0)
        let baseX = Double(cal.predict(observation: testObs, display: disp).rawPoint.x)
        var acceptedStale = 0
        for k in 0..<10 {
            let o = makeSyntheticObs(tx: 0.50, ty: 0.50, t: 100.0 + Double(k))
            if cal.addImplicitSample(observation: o, targetLocalPoint: CGPoint(x: 0.50 * 1728.0, y: 0.50 * 1117.0), display: disp) {
                acceptedStale += 1
            }
        }
        var acceptedRecent = 0
        for k in 0..<10 {
            let o = makeSyntheticObs(tx: 0.50, ty: 0.50, t: 4000.0 + Double(k))
            if cal.addImplicitSample(observation: o, targetLocalPoint: CGPoint(x: 0.532 * 1728.0, y: 0.50 * 1117.0), display: disp) {
                acceptedRecent += 1
            }
        }
        XCTAssertEqual(acceptedStale, 10)
        XCTAssertEqual(acceptedRecent, 10)
        let adaptedX = Double(cal.predict(observation: testObs, display: disp).rawPoint.x)
        // Also compare against reversed timestamps (where +0.032 clicks are stale and 0-drift clicks are recent)
        let calRev = PersonalCalibrator(profileURL: tmpURL.appendingPathExtension("rev"))
        defer { try? FileManager.default.removeItem(at: tmpURL.appendingPathExtension("rev")) }
        calRev.replaceExplicitSamples(explicit)
        for k in 0..<10 {
            let o = makeSyntheticObs(tx: 0.50, ty: 0.50, t: 100.0 + Double(k))
            _ = calRev.addImplicitSample(observation: o, targetLocalPoint: CGPoint(x: 0.532 * 1728.0, y: 0.50 * 1117.0), display: disp)
        }
        for k in 0..<10 {
            let o = makeSyntheticObs(tx: 0.50, ty: 0.50, t: 4000.0 + Double(k))
            _ = calRev.addImplicitSample(observation: o, targetLocalPoint: CGPoint(x: 0.50 * 1728.0, y: 0.50 * 1117.0), display: disp)
        }
        let adaptedRevX = Double(calRev.predict(observation: testObs, display: disp).rawPoint.x)
        XCTAssertGreaterThan(adaptedX - baseX, 2.0, "Recent shifted clicks must pull calibration toward current drift")
        XCTAssertGreaterThan(adaptedX, adaptedRevX + 1.5, "MAC-Gaze exponential time decay must weight recent clicks significantly higher than 1-hour-old clicks")

        // 3. TemporalGazeFilter stationary fixation centroid integration reduces jitter while snapping saccades
        let tf = TemporalGazeFilter()
        var jitteredRaw: [Double] = []
        var filteredOut: [Double] = []
        let offsets: [Double] = [14, -12, 16, -15, 11, -13, 15, -14, 12, -16, 13, -11]
        var tNow = 1.0
        for off in offsets {
            let rx = 500.0 + off
            jitteredRaw.append(rx)
            let res = tf.update(rawPoint: CGPoint(x: rx, y: 400.0), timestamp: tNow, isBlinking: false, uncertaintySigmaPt: 50.0)
            filteredOut.append(Double(res.point.x))
            tNow += 0.033
        }
        let rawSpread = jitteredRaw.suffix(6).map { abs($0 - 500.0) }.reduce(0, +) / 6.0
        let filtSpread = filteredOut.suffix(6).map { abs($0 - 500.0) }.reduce(0, +) / 6.0
        XCTAssertLessThan(filtSpread, rawSpread * 0.35, "Fixation centroid integration must sharply cut stationary jitter")

        // Confirm 2-frame ballistic saccade still snaps immediately!
        _ = tf.update(rawPoint: CGPoint(x: 1100, y: 400), timestamp: tNow, isBlinking: false)
        let sacc = tf.update(rawPoint: CGPoint(x: 1110, y: 400), timestamp: tNow + 0.033, isBlinking: false)
        XCTAssertEqual(sacc.state, .saccade)
        XCTAssertEqual(Double(sacc.point.x), 1105.0, accuracy: 1.0)
    }

    // MARK: - 23. Precision 25-Point (5x5) Calibration, Multi-Pose Head Shift & Warmup Readiness

    @MainActor
    func testPrecision25PointCalibrationMultiPoseShiftAndEngineReadiness() {
        let tmpURL = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("sightline-prec25-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        let cal = PersonalCalibrator(profileURL: tmpURL)
        let disp = DisplayMetrics(
            displayID: 1,
            frameTopLeft: CGRect(x: 0, y: 0, width: 1728, height: 1117),
            physicalSizeMM: CGSize(width: 344, height: 222),
            backingScaleFactor: 2.0
        )

        // Realistic physically consistent v6 forward model: vertical eyelid S-curve + 3D head turn + lateral lean fx
        func makeV6Obs(
            tx: Double, ty: Double,
            headYaw: Double = 0.0, headPitch: Double = 0.0,
            faceCenterX: Double = 0.50,
            t: TimeInterval
        ) -> GazeObservation {
            let ux = tx - 0.5
            let uy = ty - 0.5
            let distCM = 58.0
            let screenXCM = ux * 34.4
            let screenYCM = ty * 22.2
            // Real pinhole head displacement in cm (70 deg horizontal FOV -> 2 * 58 * tan(35°) ≈ 81.2 cm)
            let headXCM = (faceCenterX - 0.5) * 81.2
            let trueYawDeg = atan2(screenXCM - headXCM, distCM) * 180.0 / .pi
            // Eyelid vertical S-curve nonlinearity near top/bottom edges
            let truePitchDeg = -atan2(screenYCM, distCM) * 180.0 / .pi - 2.4 * (uy * uy * uy) * 18.0
            let yawEff = trueYawDeg + 2.2 // personal kappa offset
            let pitchEff = truePitchDeg - 1.5
            // Perspective-normalized 3D ray intersection back onto screen plane (cm)
            let rayXCM = headXCM + distCM * tan(yawEff * .pi / 180.0)
            let rayYCM = distCM * tan((-pitchEff) * .pi / 180.0)
            let visX = (trueYawDeg / 34.0) * 0.26 - headYaw * 0.14
            let visY = uy * 0.20 + 0.03 * (uy * uy * uy) - headPitch * 0.12
            return GazeObservation(
                timestamp: t,
                headPose: HeadPose(
                    yaw: headYaw, pitch: headPitch, roll: 0.0,
                    faceCenterX: faceCenterX, faceCenterY: 0.50,
                    faceWidthNorm: 0.26, estimatedDistanceCM: distCM
                ),
                eyeFeatures: EyePatchFeatures(
                    leftIrisOffset: CGPoint(x: visX * 0.9, y: visY * 0.9),
                    rightIrisOffset: CGPoint(x: visX * 0.9, y: visY * 0.9),
                    leftVisionPupilOffset: CGPoint(x: visX, y: visY),
                    rightVisionPupilOffset: CGPoint(x: visX, y: visY),
                    cornealReflectionOffset: CGPoint(x: -visX * 0.1, y: -visY * 0.1),
                    leftEAR: 0.28 - uy * 0.06,
                    rightEAR: 0.28 - uy * 0.06,
                    upperLidOffset: -0.22 + uy * 0.14,
                    isBlinking: false,
                    irisConfidence: 0.95
                ),
                neural: NeuralGazeOutput(
                    yawDeg: yawEff - headYaw * 16.0, pitchDeg: pitchEff - headPitch * 14.0,
                    eyeYawDeg: yawEff * 0.98 - headYaw * 16.0, eyePitchDeg: pitchEff * 0.98 - headPitch * 14.0,
                    trYawDeg: yawEff * 1.01 - headYaw * 16.0, trPitchDeg: pitchEff * 1.01 - headPitch * 14.0,
                    rayScreenXCM: rayXCM, rayScreenYCM: rayYCM,
                    trRayScreenXCM: rayXCM, trRayScreenYCM: rayYCM,
                    hasTransformerModel: true,
                    yawStdDeg: 2.5, pitchStdDeg: 2.8
                )
            )
        }

        // Build exact 5x5 Precision grid (25 dots x 6 frames) + head_tilt + head_pose_shift
        let cols = [0.05, 0.275, 0.50, 0.725, 0.95]
        let rows = [0.05, 0.275, 0.50, 0.725, 0.94]
        var samples: [CalibrationSample] = []
        var t = 1.0
        var dotIdx = 0
        for ry in rows {
            for cx in cols {
                for _ in 0..<6 {
                    let obs = makeV6Obs(tx: cx, ty: ry, t: t)
                    samples.append(CalibrationSample(
                        timestamp: t, features: obs.buildFeatureVector(), poseVector: obs.poseVector,
                        targetNorm: CGPoint(x: cx, y: ry), weight: 1.35, source: .explicitDot,
                        groupID: String(format: "prec_%02d", dotIdx)
                    ))
                    t += 0.05
                }
                dotIdx += 1
            }
        }
        // Stage 2: 4-direction head turn samples (`head_tilt`)
        for (hy, hp) in [(-0.14, 0.0), (-0.08, 0.0), (0.08, 0.0), (0.14, 0.0), (0.0, 0.07), (0.0, -0.07), (-0.11, 0.05), (0.11, -0.05)] {
            let obs = makeV6Obs(tx: 0.5, ty: 0.5, headYaw: hy, headPitch: hp, t: t)
            samples.append(CalibrationSample(
                timestamp: t, features: obs.buildFeatureVector(), poseVector: obs.poseVector,
                targetNorm: CGPoint(x: 0.5, y: 0.5), weight: 0.45, source: .explicitDot,
                groupID: "head_tilt"
            ))
            t += 0.08
        }
        // Stage 3: Lateral posture shift samples (`head_pose_shift`) — must NOT be trimmed by stationary MAD!
        for fx in [0.46, 0.475, 0.49, 0.51, 0.525, 0.54] {
            let obs = makeV6Obs(tx: 0.5, ty: 0.5, faceCenterX: fx, t: t)
            samples.append(CalibrationSample(
                timestamp: t, features: obs.buildFeatureVector(), poseVector: obs.poseVector,
                targetNorm: CGPoint(x: 0.5, y: 0.5), weight: 0.45, source: .explicitDot,
                groupID: "head_pose_shift"
            ))
            t += 0.08
        }

        cal.replaceExplicitSamples(samples)
        XCTAssertTrue(cal.isFitted)
        XCTAssertEqual(cal.explicitCount, samples.count, "Neither stationary clean dots nor head_pose_shift lean samples should be trimmed")

        // Verify genuinely disjoint held-out targets (including under unseen head turn + lateral lean!)
        let unseenChecks: [(Double, Double, Double, Double, Double)] = [
            (0.17, 0.17, 0.0, 0.0, 0.50),
            (0.83, 0.17, 0.09, -0.04, 0.50),
            (0.83, 0.82, -0.08, 0.04, 0.50),
            (0.17, 0.82, 0.0, 0.0, 0.535),
            (0.62, 0.39, 0.05, 0.02, 0.465)
        ]
        var totalDeg = 0.0
        for (ux, uy, hy, hp, fx) in unseenChecks {
            let obs = makeV6Obs(tx: ux, ty: uy, headYaw: hy, headPitch: hp, faceCenterX: fx, t: t)
            let pred = cal.predict(observation: obs, display: disp)
            let targetPt = CGPoint(x: ux * disp.frameTopLeft.width, y: uy * disp.frameTopLeft.height)
            let cm = disp.pointsToCM(CGPoint(x: pred.rawPoint.x - targetPt.x, y: pred.rawPoint.y - targetPt.y))
            totalDeg += disp.cmToDegrees(cm, viewingDistanceCM: 58.0)
            t += 0.05
        }
        let meanDeg = totalDeg / Double(unseenChecks.count)
        XCTAssertLessThan(meanDeg, 0.75, "25-pt Precision + multi-pose calibration must achieve < 0.75 deg on disjoint unseen targets & poses (got \(meanDeg))")

        // Verify SightlineEngine cold-start readiness guards & preferPrecisionCalibration persistence
        let suiteName = "com.sightline.test.prec25.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let eng1 = SightlineEngine(userDefaults: defaults)
        XCTAssertTrue(eng1.preferPrecisionCalibration, "Precision 25-pt calibration should be enabled by default")
        XCTAssertFalse(eng1.hasFreshFaceObservation(), "Fresh face observation must be false before camera frames arrive")
        XCTAssertNil(eng1.latestLiveHeadPose(), "Live head pose must be nil before camera frames arrive")

        eng1.preferPrecisionCalibration = false
        let eng2 = SightlineEngine(userDefaults: defaults)
        XCTAssertFalse(eng2.preferPrecisionCalibration, "Calibration preset preference must persist in UserDefaults")
    }

    // MARK: - 24. Hybrid Smooth-Pursuit Calibration: Trajectory, Auto-Lag Solver, Outlier Trimming & Accuracy

    func testSmoothPursuitCalibrationAutoLagRecoveryOutlierTrimmingAndAccuracy() {
        let trajectory = SmoothPursuitTrajectory(hasCameraNotch: true, menuBarCenterNormY: 0.017, notchDipNormY: 0.050)
        XCTAssertGreaterThan(trajectory.totalDuration, 30.0)
        XCTAssertLessThan(trajectory.totalDuration, 38.0)

        // Starts and ends cleanly at screen center (0.50, 0.50)
        let startSt = trajectory.state(at: 0.0)
        let endSt = trajectory.state(at: trajectory.totalDuration)
        XCTAssertEqual(Double(startSt.point.x), 0.50, accuracy: 0.005)
        XCTAssertEqual(Double(startSt.point.y), 0.50, accuracy: 0.005)
        XCTAssertEqual(Double(endSt.point.x), 0.50, accuracy: 0.005)
        XCTAssertEqual(Double(endSt.point.y), 0.50, accuracy: 0.005)

        // Verify smooth velocity bounds, all 11 pause anchors, true Menu Bar reach (y <= 0.02),
        // camera-notch clearance at top-center, and preview look-ahead
        var maxSpeed = 0.0
        var seenAnchors = Set<Int>()
        var minX = 1.0, maxX = 0.0, minY = 1.0, maxY = 0.0
        var sampleT = 0.0
        while sampleT <= trajectory.totalDuration {
            let st = trajectory.state(at: sampleT)
            maxSpeed = max(maxSpeed, st.speedNormPerSec)
            if st.isPaused, let idx = st.pauseAnchorIndex { seenAnchors.insert(idx) }
            let sx = Double(st.point.x)
            let sy = Double(st.point.y)
            minX = min(minX, sx); maxX = max(maxX, sx)
            minY = min(minY, sy); maxY = max(maxY, sy)
            // Must never hide inside the physical MacBook Pro camera notch (x in 0.45..0.55, y < 0.036)!
            if abs(sx - 0.50) < 0.045 && sy < 0.12 {
                XCTAssertGreaterThanOrEqual(sy, 0.040, "Notched trajectory must dip cleanly beneath the camera notch at x=\(sx), y=\(sy)")
            }
            sampleT += 0.05
        }
        XCTAssertEqual(seenAnchors.count, 11, "Trajectory must include all 11 stationary micro-pause anchors (including 5 top/menu-bar anchors)")
        XCTAssertLessThanOrEqual(minX, 0.04)
        XCTAssertGreaterThanOrEqual(maxX, 0.96)
        XCTAssertLessThanOrEqual(minY, 0.02, "Trajectory must reach right onto the macOS Menu Bar line (got minY=\(minY))")
        XCTAssertGreaterThanOrEqual(maxY, 0.93)
        XCTAssertLessThanOrEqual(maxSpeed, 0.50, "Pursuit speed must stay smooth without ballistic jumps (got \(maxSpeed))")

        let preview = trajectory.previewPath(from: 2.0, lookAheadSeconds: 0.65, steps: 12)
        XCTAssertEqual(preview.count, 12)
        XCTAssertTrue(preview.allSatisfy { $0.x.isFinite && $0.y.isFinite })

        // Synthesize realistic 30 Hz webcam stream with a known true latency of 120 ms (0.120s),
        // personal kappa offset, vertical eyelid S-curve, and 15 injected distracted-glance outliers!
        let disp = DisplayMetrics(
            displayID: 1,
            frameTopLeft: CGRect(x: 0, y: 0, width: 1728, height: 1117),
            physicalSizeMM: CGSize(width: 344, height: 222),
            backingScaleFactor: 2.0
        )
        func makeV6Obs(
            tx: Double, ty: Double,
            headYaw: Double = 0.0, headPitch: Double = 0.0,
            faceCenterX: Double = 0.50,
            t: TimeInterval
        ) -> GazeObservation {
            let ux = tx - 0.5
            let uy = ty - 0.5
            let distCM = 58.0
            let screenXCM = ux * 34.4
            let screenYCM = ty * 22.2
            let headXCM = (faceCenterX - 0.5) * 81.2
            let trueYawDeg = atan2(screenXCM - headXCM, distCM) * 180.0 / .pi
            let truePitchDeg = -atan2(screenYCM, distCM) * 180.0 / .pi - 2.3 * (uy * uy * uy) * 18.0
            let yawEff = trueYawDeg + 2.4
            let pitchEff = truePitchDeg - 1.6
            let rayXCM = headXCM + distCM * tan(yawEff * .pi / 180.0)
            let rayYCM = distCM * tan((-pitchEff) * .pi / 180.0)
            let visX = (trueYawDeg / 34.0) * 0.26 - headYaw * 0.14
            let visY = uy * 0.20 + 0.03 * (uy * uy * uy) - headPitch * 0.12
            return GazeObservation(
                timestamp: t,
                headPose: HeadPose(
                    yaw: headYaw, pitch: headPitch, roll: 0.0,
                    faceCenterX: faceCenterX, faceCenterY: 0.50,
                    faceWidthNorm: 0.26, estimatedDistanceCM: distCM
                ),
                eyeFeatures: EyePatchFeatures(
                    leftIrisOffset: CGPoint(x: visX * 0.9, y: visY * 0.9),
                    rightIrisOffset: CGPoint(x: visX * 0.9, y: visY * 0.9),
                    leftVisionPupilOffset: CGPoint(x: visX, y: visY),
                    rightVisionPupilOffset: CGPoint(x: visX, y: visY),
                    cornealReflectionOffset: CGPoint(x: -visX * 0.1, y: -visY * 0.1),
                    leftEAR: 0.28 - uy * 0.06,
                    rightEAR: 0.28 - uy * 0.06,
                    upperLidOffset: -0.22 + uy * 0.14,
                    isBlinking: false,
                    irisConfidence: 0.95
                ),
                neural: NeuralGazeOutput(
                    yawDeg: yawEff - headYaw * 16.0, pitchDeg: pitchEff - headPitch * 14.0,
                    eyeYawDeg: yawEff * 0.98 - headYaw * 16.0, eyePitchDeg: pitchEff * 0.98 - headPitch * 14.0,
                    trYawDeg: yawEff * 1.01 - headYaw * 16.0, trPitchDeg: pitchEff * 1.01 - headPitch * 14.0,
                    rayScreenXCM: rayXCM, rayScreenYCM: rayYCM,
                    trRayScreenXCM: rayXCM, trRayScreenYCM: rayYCM,
                    hasTransformerModel: true,
                    yawStdDeg: 2.4, pitchStdDeg: 2.7
                )
            )
        }

        let trueLagSec = 0.120 // 120 ms true camera + human smooth pursuit latency
        var rawFrames: [RawPursuitFrame] = []
        let dt = 1.0 / 30.0
        var t = 0.0
        var frameIdx = 0
        var injectedOutliers = 0
        while t <= trajectory.totalDuration + 0.15 {
            let stNow = trajectory.state(at: t)
            let delayedPt = trajectory.state(at: max(0.0, t - trueLagSec)).point
            var lookX = Double(delayedPt.x)
            var lookY = Double(delayedPt.y)
            // Inject 15 wild distracted glances strictly during moving segments
            if !stNow.isPaused && frameIdx % 42 == 17 && injectedOutliers < 15 {
                lookX = 1.0 - lookX
                lookY = 1.0 - lookY
                injectedOutliers += 1
            }
            let obs = makeV6Obs(tx: lookX, ty: lookY, t: 100.0 + t)
            rawFrames.append(RawPursuitFrame(elapsedSec: t, observation: obs))
            t += dt
            frameIdx += 1
        }

        let built = SmoothPursuitCalibration.buildCalibratedSamples(frames: rawFrames, trajectory: trajectory)
        XCTAssertEqual(built.estimatedLagMs, 120.0, accuracy: 20.0, "Auto-lag solver must recover 120 ms true lag within ±20 ms (got \(built.estimatedLagMs) ms)")
        XCTAssertGreaterThanOrEqual(built.rejectedOutlierCount, 12, "Outlier gate must reject injected glance/saccade spikes (rejected \(built.rejectedOutlierCount))")
        XCTAssertGreaterThanOrEqual(built.anchorSampleCount, 70)
        XCTAssertGreaterThanOrEqual(built.occupiedSpatialBins, 18, "Smooth glide with dedicated top Menu Bar band must cover >= 18 spatial zones (got \(built.occupiedSpatialBins))")
        let menuBarSamples = built.samples.filter { ($0.groupID ?? "").hasPrefix("pursuit_0_") }
        XCTAssertGreaterThanOrEqual(menuBarSamples.count, 20, "Dedicated top Menu Bar spatial band must receive dense pursuit coverage")

        // Combine with Stage 2 head_tilt + Stage 3 head_pose_shift and fit PersonalCalibrator
        var allSamples = built.samples
        var poseT = 200.0
        for (hy, hp) in [(-0.14, 0.0), (-0.08, 0.0), (0.08, 0.0), (0.14, 0.0), (0.0, 0.07), (0.0, -0.07)] {
            let obs = makeV6Obs(tx: 0.5, ty: 0.5, headYaw: hy, headPitch: hp, t: poseT)
            allSamples.append(CalibrationSample(
                timestamp: poseT, features: obs.buildFeatureVector(), poseVector: obs.poseVector,
                targetNorm: CGPoint(x: 0.5, y: 0.5), weight: 0.45, source: .explicitDot, groupID: "head_tilt"
            ))
            poseT += 0.08
        }
        for fx in [0.46, 0.475, 0.49, 0.51, 0.525, 0.54] {
            let obs = makeV6Obs(tx: 0.5, ty: 0.5, faceCenterX: fx, t: poseT)
            allSamples.append(CalibrationSample(
                timestamp: poseT, features: obs.buildFeatureVector(), poseVector: obs.poseVector,
                targetNorm: CGPoint(x: 0.5, y: 0.5), weight: 0.45, source: .explicitDot, groupID: "head_pose_shift"
            ))
            poseT += 0.08
        }

        let tmpURL = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("sightline-pursuit-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: tmpURL) }
        let cal = PersonalCalibrator(profileURL: tmpURL)
        cal.replaceExplicitSamples(allSamples)
        XCTAssertTrue(cal.isFitted)

        // Verify accuracy on BOTH the 5 held-out verification targets AND actual top Menu Bar buttons (y = 0.017)!
        let unseenChecks: [(Double, Double, Double, Double, Double)] = [
            (0.17, 0.17, 0.0, 0.0, 0.50),
            (0.83, 0.17, 0.09, -0.04, 0.50),
            (0.83, 0.82, -0.08, 0.04, 0.50),
            (0.17, 0.82, 0.0, 0.0, 0.535),
            (0.62, 0.39, 0.05, 0.02, 0.465),
            // Real macOS Menu Bar buttons: Apple/File menu (top-left), Edit/View menu, Sightline/Clock (top-right)
            (0.08, 0.017, 0.0, 0.0, 0.50),
            (0.24, 0.017, 0.0, 0.0, 0.50),
            (0.88, 0.017, 0.0, 0.0, 0.50)
        ]
        var totalDeg = 0.0
        for (ux, uy, hy, hp, fx) in unseenChecks {
            let obs = makeV6Obs(tx: ux, ty: uy, headYaw: hy, headPitch: hp, faceCenterX: fx, t: poseT)
            let pred = cal.predict(observation: obs, display: disp)
            let targetPt = CGPoint(x: ux * disp.frameTopLeft.width, y: uy * disp.frameTopLeft.height)
            let cm = disp.pointsToCM(CGPoint(x: pred.rawPoint.x - targetPt.x, y: pred.rawPoint.y - targetPt.y))
            totalDeg += disp.cmToDegrees(cm, viewingDistanceCM: 58.0)
            poseT += 0.05
        }
        let meanDeg = totalDeg / Double(unseenChecks.count)
        XCTAssertLessThan(meanDeg, 0.65, "Hybrid smooth-pursuit + auto-lag + multi-pose calibration must achieve < 0.65 deg on disjoint unseen targets (got \(meanDeg))")
    }
}
