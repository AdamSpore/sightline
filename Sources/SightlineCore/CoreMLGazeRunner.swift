import Foundation
import CoreML
import CoreImage
import CoreVideo
import simd

/// Runs Sightline's on-device 3-model CoreML gaze ensemble on Apple Neural Engine (~4.5 ms total)
/// using Zhang/Sugano 3D perspective data normalization + built-in batch=2 Horizontal-Flip TTA:
/// 1. Primary Full-Face Laptop Model (`SightlineLaptopGaze.mlmodelc` — MPIIFaceGaze resnet_simple
///    with built-in Flip-TTA, 224x224, ~1.3 ms ANE), with fallback to `SightlineGaze.mlmodelc` (MobileOne-S0).
/// 2. Hybrid CNN-Transformer Model (`SightlineGazeTR.mlmodelc` — GazeTR-Hybrid ResNet-18 + 6-layer
///    Transformer pretrained on ETH-XGaze with built-in Flip-TTA, 224x224, ~2.9 ms ANE).
/// 3. Dedicated Binocular Eye-Crop Model (`SightlineEyeGaze.mlmodelc` — MPIIGaze resnet_preact,
///    batched [2, 1, 36, 60] perspective-normalized left+right eye crops + asymmetric eye weighting, ~0.28 ms ANE).
public final class CoreMLGazeRunner: @unchecked Sendable {
    private enum FaceModelKind {
        case laptopMPIIFaceGaze // 224x224, outputs gaze_angles [1,2] + gaze_embed [1,6] (+ optional flip_diff [1,2])
        case legacyMobileOne    // 448x448, outputs gaze_summary [1,4] + gaze_embedding [1,12]
    }

    private let faceModel: MLModel
    private let faceKind: FaceModelKind
    private let gazeTRModel: MLModel?
    private let eyeModel: MLModel?
    private let ciContext: CIContext
    private let rgbColorSpace = CGColorSpaceCreateDeviceRGB()
    private let faceInputBuffer: CVPixelBuffer
    private let eyeImgArray: MLMultiArray?
    private let eyePoseArray: MLMultiArray?
    private let eyeFeatureProvider: MLDictionaryFeatureProvider?
    private let inputSize: Int
    private let stateLock = NSLock()
    private let inferenceLock = NSLock()

    public let activeBackendName: String
    public var hasTransformerModel: Bool { gazeTRModel != nil }

    // Stabilized face-center & metric depth state to eliminate Vision landmark micro-jitter in virtual camera.
    private var smoothCX: CGFloat?
    private var smoothCY: CGFloat?
    private var smoothSide: CGFloat?
    private var smoothDepthMM: Double?

    // 3-frame median spike filters for full-face, Transformer, and binocular eye-crop neural angles.
    private var recentYawDeg: [Double] = []
    private var recentPitchDeg: [Double] = []
    private var recentEyeYawDeg: [Double] = []
    private var recentEyePitchDeg: [Double] = []
    private var recentTRYawDeg: [Double] = []
    private var recentTRPitchDeg: [Double] = []

    public enum RunnerError: Error, LocalizedError {
        case modelNotFound
        case bufferAllocationFailed
        case invalidOutputs

        public var errorDescription: String? {
            switch self {
            case .modelNotFound: return "No compiled CoreML gaze model (.mlmodelc) found in app bundle or Resources/."
            case .bufferAllocationFailed: return "Failed to allocate CVPixelBuffer for CoreML gaze input."
            case .invalidOutputs: return "CoreML gaze model returned unexpected output tensors."
            }
        }
    }

    public init(modelURL: URL? = nil, eyeModelURL: URL? = nil, gazeTRModelURL: URL? = nil) throws {
        let config = MLModelConfiguration()
        config.computeUnits = .all

        // 1. Resolve primary full-face model (preferring close-range laptop MPIIFaceGaze).
        let resolvedFaceURL: URL
        if let explicit = modelURL {
            resolvedFaceURL = explicit
        } else if let laptop = Self.resolveResource(named: "SightlineLaptopGaze", ext: "mlmodelc") {
            resolvedFaceURL = laptop
        } else if let legacy = Self.resolveResource(named: "SightlineGaze", ext: "mlmodelc") {
            resolvedFaceURL = legacy
        } else {
            throw RunnerError.modelNotFound
        }

        self.faceModel = try MLModel(contentsOf: resolvedFaceURL, configuration: config)
        if faceModel.modelDescription.outputDescriptionsByName["gaze_angles"] != nil {
            self.faceKind = .laptopMPIIFaceGaze
            self.inputSize = 224
        } else {
            self.faceKind = .legacyMobileOne
            self.inputSize = 448
        }

        // 2. Load GazeTR-Hybrid 224x224 Transformer ensemble model when running canonical 224x224 pipeline.
        if self.faceKind == .laptopMPIIFaceGaze {
            let resolvedTRURL = gazeTRModelURL ?? Self.resolveResource(named: "SightlineGazeTR", ext: "mlmodelc")
            if let tURL = resolvedTRURL, let loadedTR = try? MLModel(contentsOf: tURL, configuration: config) {
                self.gazeTRModel = loadedTR
            } else {
                self.gazeTRModel = nil
            }
        } else {
            self.gazeTRModel = nil
        }

        // 3. Optionally load dedicated binocular 36x60 eye-crop model (MPIIGaze).
        let resolvedEyeURL = eyeModelURL ?? Self.resolveResource(named: "SightlineEyeGaze", ext: "mlmodelc")
        if let eURL = resolvedEyeURL, let loadedEye = try? MLModel(contentsOf: eURL, configuration: config) {
            self.eyeModel = loadedEye
        } else {
            self.eyeModel = nil
        }

        switch (self.faceKind, self.gazeTRModel != nil, self.eyeModel != nil) {
        case (.laptopMPIIFaceGaze, true, true):
            self.activeBackendName = "GazeTR + MPIIFaceGaze + EyeCNN (Flip-TTA ANE)"
        case (.laptopMPIIFaceGaze, true, false):
            self.activeBackendName = "GazeTR + MPIIFaceGaze (Flip-TTA ANE)"
        case (.laptopMPIIFaceGaze, false, true):
            self.activeBackendName = "MPIIFaceGaze + EyeCNN ANE"
        case (.laptopMPIIFaceGaze, false, false):
            self.activeBackendName = "MPIIFaceGaze ANE"
        case (.legacyMobileOne, _, true):
            self.activeBackendName = "MobileOne + EyeCNN ANE"
        case (.legacyMobileOne, _, false):
            self.activeBackendName = "MobileOne-S0 ANE"
        }

        self.ciContext = CIContext(options: [.useSoftwareRenderer: false])

        var pb: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any]
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            inputSize,
            inputSize,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &pb
        )
        guard status == kCVReturnSuccess, let allocated = pb else {
            throw RunnerError.bufferAllocationFailed
        }
        self.faceInputBuffer = allocated

        if self.eyeModel != nil,
           let eImg = try? MLMultiArray(shape: [2, 1, 36, 60], dataType: .float32),
           let ePose = try? MLMultiArray(shape: [2, 2], dataType: .float32),
           let eProv = try? MLDictionaryFeatureProvider(dictionary: [
               "eye_images": MLFeatureValue(multiArray: eImg),
               "head_poses": MLFeatureValue(multiArray: ePose)
           ]) {
            self.eyeImgArray = eImg
            self.eyePoseArray = ePose
            self.eyeFeatureProvider = eProv
        } else {
            self.eyeImgArray = nil
            self.eyePoseArray = nil
            self.eyeFeatureProvider = nil
        }
    }

    private static func resolveResource(named name: String, ext: String) -> URL? {
        if let bundled = Bundle.main.url(forResource: name, withExtension: ext) {
            return bundled
        }
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        let devCompiled = cwd.appendingPathComponent("Resources/\(name).\(ext)")
        if FileManager.default.fileExists(atPath: devCompiled.path) {
            return devCompiled
        }
        return nil
    }

    public func resetTemporalState() {
        stateLock.withLock {
            smoothCX = nil
            smoothCY = nil
            smoothSide = nil
            smoothDepthMM = nil
            recentYawDeg.removeAll()
            recentPitchDeg.removeAll()
            recentEyeYawDeg.removeAll()
            recentEyePitchDeg.removeAll()
            recentTRYawDeg.removeAll()
            recentTRPitchDeg.removeAll()
        }
    }

    public func resetNeuralMedian() {
        stateLock.withLock {
            recentYawDeg.removeAll()
            recentPitchDeg.removeAll()
            recentEyeYawDeg.removeAll()
            recentEyePitchDeg.removeAll()
            recentTRYawDeg.removeAll()
            recentTRPitchDeg.removeAll()
        }
    }

    /// Runs the full 3D perspective-normalized laptop gaze ensemble (`GazeTR-Hybrid` + `MPIIFaceGaze`
    /// with built-in batch=2 Flip-TTA + quality-weighted binocular `MPIIGaze` eye-crop CNN) on Apple Neural Engine,
    /// de-rotating all virtual-camera 3D gaze vectors cleanly back into real camera space and projecting
    /// physics-based 3D gaze rays onto the display bezel plane.
    public func predict(
        from fullFrame: CVPixelBuffer,
        visionFaceRect: CGRect,
        eyeMidTopLeftPx: CGPoint? = nil,
        interOcularPx: CGFloat? = nil,
        vAxisTopLeft: CGPoint = CGPoint(x: 0, y: 1),
        headYawRad: Double = 0,
        headPitchRad: Double = 0,
        headRollRad: Double = 0,
        horizontalFOVDegrees: Double = 70.0,
        viewingDistanceCM: Double = 60.0,
        rightEyeGray60x36Mirrored: [Float]? = nil,
        leftEyeGray60x36: [Float]? = nil,
        rightEyeWeight: Double = 0.5,
        leftEyeWeight: Double = 0.5,
        rightEyeVirtualRotation: simd_double3x3? = nil,
        leftEyeVirtualRotation: simd_double3x3? = nil,
        mirrorHorizontally: Bool = true
    ) throws -> NeuralGazeOutput {
        let t0 = CFAbsoluteTimeGetCurrent()
        let imgW = CGFloat(CVPixelBufferGetWidth(fullFrame))
        let imgH = CGFloat(CVPixelBufferGetHeight(fullFrame))

        // Canonical MPIIFaceGaze / ETH-XGaze / GazeTR skull-anchored face center:
        // eye line sits 0.33 * interOcularPx above face center (y = 79 px inside 224x224).
        let rawSide: CGFloat
        let rawCX: CGFloat
        let rawCYTopLeft: CGFloat
        let isLandmarkAnchored = (faceKind == .laptopMPIIFaceGaze && eyeMidTopLeftPx != nil && (interOcularPx ?? 0) >= 16.0)
        if isLandmarkAnchored, let eyeMid = eyeMidTopLeftPx, let iod = interOcularPx {
            rawSide = min(min(imgW, imgH), max(32.0, iod * 2.24))
            rawCX = eyeMid.x + vAxisTopLeft.x * (iod * 0.33)
            rawCYTopLeft = eyeMid.y + vAxisTopLeft.y * (iod * 0.33)
        } else {
            let cropExpand: CGFloat = (faceKind == .laptopMPIIFaceGaze) ? 0.92 : 1.25
            rawSide = min(min(imgW, imgH), max(visionFaceRect.width * imgW, visionFaceRect.height * imgH) * cropExpand)
            rawCX = visionFaceRect.midX * imgW
            rawCYTopLeft = (1.0 - visionFaceRect.midY) * imgH
        }
        guard rawCX.isFinite && rawCYTopLeft.isFinite && rawSide.isFinite && rawSide > 16 else {
            return NeuralGazeOutput(backendLabel: activeBackendName)
        }

        let rawDepthMM = max(250.0, min(1300.0, (viewingDistanceCM.isFinite ? viewingDistanceCM : 60.0) * 10.0))

        // Adaptively stabilize face center & metric depth so landmark micro-jitter never shakes the virtual camera.
        let (cx, cyTopLeft, side, depthMM): (CGFloat, CGFloat, CGFloat, Double) = stateLock.withLock {
            guard let prevX = smoothCX, let prevY = smoothCY, let prevS = smoothSide, let prevD = smoothDepthMM else {
                smoothCX = rawCX
                smoothCY = rawCYTopLeft
                smoothSide = rawSide
                smoothDepthMM = rawDepthMM
                return (rawCX, rawCYTopLeft, rawSide, rawDepthMM)
            }
            let shift = hypot(rawCX - prevX, rawCYTopLeft - prevY)
            let sizeDiff = abs(rawSide - prevS)
            if shift > max(imgW, imgH) * 0.22 {
                smoothCX = rawCX
                smoothCY = rawCYTopLeft
                smoothSide = rawSide
                smoothDepthMM = rawDepthMM
                return (rawCX, rawCYTopLeft, rawSide, rawDepthMM)
            }
            let posAlpha: CGFloat = isLandmarkAnchored
                ? (shift < prevS * 0.012 ? 0.35 : 0.75)
                : (shift < prevS * 0.022 ? 0.12 : 0.42)
            let sizeAlpha: CGFloat = isLandmarkAnchored
                ? (sizeDiff < prevS * 0.018 ? 0.22 : 0.55)
                : (sizeDiff < prevS * 0.025 ? 0.10 : 0.35)
            let nx = prevX + posAlpha * (rawCX - prevX)
            let ny = prevY + posAlpha * (rawCYTopLeft - prevY)
            let ns = prevS + sizeAlpha * (rawSide - prevS)
            let nd = prevD + Double(sizeAlpha) * (rawDepthMM - prevD)
            smoothCX = nx
            smoothCY = ny
            smoothSide = ns
            smoothDepthMM = nd
            return (nx, ny, ns, nd)
        }

        // Compute true Zhang/Sugano 3D perspective normalization for canonical 224x224 face models.
        let perspectiveNorm: PerspectiveNormalizer.NormalizationResult?
        if faceKind == .laptopMPIIFaceGaze && isLandmarkAnchored {
            perspectiveNorm = PerspectiveNormalizer.computeNormalization(
                imageWidth: Double(imgW),
                imageHeight: Double(imgH),
                horizontalFOVDegrees: horizontalFOVDegrees,
                targetPixelTopLeft: CGPoint(x: cx, y: cyTopLeft),
                depthMM: depthMM,
                headYawRad: headYawRad,
                headRollRad: headRollRad,
                roiWidth: Double(inputSize),
                roiHeight: Double(inputSize),
                focalNorm: 960.0,
                distanceNormMM: 600.0
            )
        } else {
            perspectiveNorm = nil
        }

        // Warp face crop + execute full-face MPIIFaceGaze & GazeTR-Hybrid under inferenceLock.
        let (rawFace, trResult, faceFlipDiff): (NeuralGazeOutput, (yawDeg: Double, pitchDeg: Double, flipYaw: Double, flipPitch: Double, embed: [Double])?, (yaw: Double, pitch: Double)) = try inferenceLock.withLock {
            var didPerspectiveWarp = false
            if let norm = perspectiveNorm {
                didPerspectiveWarp = PerspectiveNormalizer.warpToBGRA(
                    source: fullFrame,
                    destination: faceInputBuffer,
                    inverseHomography: norm.inverseHomography
                )
            }
            if !didPerspectiveWarp {
                // Fallback 2D roll-aligned crop (used for legacy MobileOne 448x448 or missing landmarks).
                let cyBottomLeft = imgH - cyTopLeft
                var ciImg = CIImage(cvPixelBuffer: fullFrame).clampedToExtent()
                if faceKind == .laptopMPIIFaceGaze && headRollRad.isFinite && abs(headRollRad) > 0.015 && abs(headRollRad) < 0.55 {
                    let toOrigin = CGAffineTransform(translationX: -cx, y: -cyBottomLeft)
                    let rot = CGAffineTransform(rotationAngle: CGFloat(headRollRad))
                    let back = CGAffineTransform(translationX: cx, y: cyBottomLeft)
                    ciImg = ciImg.transformed(by: toOrigin.concatenating(rot).concatenating(back))
                }
                let squareCrop = CGRect(x: cx - side * 0.5, y: cyBottomLeft - side * 0.5, width: side, height: side)
                ciImg = ciImg.cropped(to: squareCrop)
                    .transformed(by: CGAffineTransform(translationX: -squareCrop.minX, y: -squareCrop.minY))
                let shouldMirror = (faceKind == .legacyMobileOne) && mirrorHorizontally
                if shouldMirror {
                    ciImg = ciImg
                        .transformed(by: CGAffineTransform(scaleX: -1, y: 1))
                        .transformed(by: CGAffineTransform(translationX: squareCrop.width, y: 0))
                }
                let scale = CGFloat(inputSize) / squareCrop.width
                ciImg = ciImg.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
                ciContext.render(
                    ciImg,
                    to: faceInputBuffer,
                    bounds: CGRect(x: 0, y: 0, width: inputSize, height: inputSize),
                    colorSpace: rgbColorSpace
                )
            }

            let (faceOut, flipDiff) = try predictRawFaceBufferWithFlipDiffLocked(faceInputBuffer, startTime: t0)
            let trOut = try? predictGazeTRLocked(faceInputBuffer)
            return (faceOut, trOut, flipDiff)
        }

        // De-normalize virtual-camera predictions back into real camera space + project 3D gaze rays to screen cm!
        var faceYawCam = rawFace.yawDeg
        var facePitchCam = rawFace.pitchDeg
        var rayScreenXCM = 0.0
        var rayScreenYCM = 0.0

        var trYawCam = rawFace.yawDeg
        var trPitchCam = rawFace.pitchDeg
        var trRayScreenXCM = 0.0
        var trRayScreenYCM = 0.0
        var trEmbed = Array(repeating: 0.0, count: 8)
        let hasTR = (trResult != nil)

        if let norm = perspectiveNorm {
            let denormFace = PerspectiveNormalizer.denormalizeGaze(
                yawNormDeg: rawFace.yawDeg,
                pitchNormDeg: rawFace.pitchDeg,
                virtualRotation: norm.virtualRotation
            )
            faceYawCam = denormFace.yawCamDeg
            facePitchCam = denormFace.pitchCamDeg
            let faceHit = PerspectiveNormalizer.projectGazeRayToScreenCM(
                center3DMM: norm.targetCenter3DMM,
                unitRayCam: denormFace.unitRayCam
            )
            rayScreenXCM = faceHit.xCM
            rayScreenYCM = faceHit.yCM

            if let tr = trResult {
                let denormTR = PerspectiveNormalizer.denormalizeGaze(
                    yawNormDeg: tr.yawDeg,
                    pitchNormDeg: tr.pitchDeg,
                    virtualRotation: norm.virtualRotation
                )
                trYawCam = denormTR.yawCamDeg
                trPitchCam = denormTR.pitchCamDeg
                trEmbed = tr.embed
                let trHit = PerspectiveNormalizer.projectGazeRayToScreenCM(
                    center3DMM: norm.targetCenter3DMM,
                    unitRayCam: denormTR.unitRayCam
                )
                trRayScreenXCM = trHit.xCM
                trRayScreenYCM = trHit.yCM
            } else {
                trYawCam = faceYawCam
                trPitchCam = facePitchCam
                trRayScreenXCM = rayScreenXCM
                trRayScreenYCM = rayScreenYCM
            }
        } else if let tr = trResult {
            trYawCam = tr.yawDeg
            trPitchCam = tr.pitchDeg
            trEmbed = tr.embed
        }

        // Run dedicated batched binocular 36x60 eye-crop CNN (~0.28 ms on ANE) with asymmetric quality weighting.
        var eyeYaw = faceYawCam
        var eyePitch = facePitchCam
        var eyeEmbed = Array(repeating: 0.0, count: 6)

        // Fuse live epistemic uncertainty: Flip-TTA symmetry + GazeTR vs MPIIFaceGaze + binocular disagreement!
        var yawStd = rawFace.yawStdDeg
        var pitchStd = rawFace.pitchStdDeg
        if faceFlipDiff.yaw > 0 || faceFlipDiff.pitch > 0 {
            yawStd = 0.65 * yawStd + 0.35 * max(1.8, faceFlipDiff.yaw * 1.1)
            pitchStd = 0.65 * pitchStd + 0.35 * max(1.8, faceFlipDiff.pitch * 1.1)
        }
        if let tr = trResult {
            let interYaw = abs(faceYawCam - trYawCam)
            let interPitch = abs(facePitchCam - trPitchCam)
            yawStd = 0.60 * yawStd + 0.20 * max(1.8, tr.flipYaw) + 0.20 * min(16.0, interYaw)
            pitchStd = 0.60 * pitchStd + 0.20 * max(1.8, tr.flipPitch) + 0.20 * min(16.0, interPitch)
        }

        if let rEye = rightEyeGray60x36Mirrored,
           let lEye = leftEyeGray60x36,
           let eyeRes = try? predictBinocularEyePatches(
                rightEyeMirrored: rEye,
                leftEye: lEye,
                headPitchRad: headPitchRad,
                headYawRad: headYawRad,
                rightEyeWeight: rightEyeWeight,
                leftEyeWeight: leftEyeWeight,
                rightEyeVirtualRotation: rightEyeVirtualRotation,
                leftEyeVirtualRotation: leftEyeVirtualRotation
           ) {
            eyeYaw = eyeRes.yawDeg
            eyePitch = eyeRes.pitchDeg
            eyeEmbed = eyeRes.embedding
            yawStd = max(2.0, min(18.0, 0.65 * yawStd + 0.35 * eyeRes.disagreementYawDeg))
            pitchStd = max(2.0, min(18.0, 0.65 * pitchStd + 0.35 * eyeRes.disagreementPitchDeg))
        }

        // Apply 3-frame median spike guards strictly on finite angles (never poison median with NaN/Inf).
        let (medYaw, medPitch, medEyeYaw, medEyePitch, medTRYaw, medTRPitch): (Double, Double, Double, Double, Double, Double) = stateLock.withLock {
            if faceYawCam.isFinite { recentYawDeg.append(faceYawCam) }
            if facePitchCam.isFinite { recentPitchDeg.append(facePitchCam) }
            if eyeYaw.isFinite { recentEyeYawDeg.append(eyeYaw) }
            if eyePitch.isFinite { recentEyePitchDeg.append(eyePitch) }
            if trYawCam.isFinite { recentTRYawDeg.append(trYawCam) }
            if trPitchCam.isFinite { recentTRPitchDeg.append(trPitchCam) }
            if recentYawDeg.count > 3 { recentYawDeg.removeFirst() }
            if recentPitchDeg.count > 3 { recentPitchDeg.removeFirst() }
            if recentEyeYawDeg.count > 3 { recentEyeYawDeg.removeFirst() }
            if recentEyePitchDeg.count > 3 { recentEyePitchDeg.removeFirst() }
            if recentTRYawDeg.count > 3 { recentTRYawDeg.removeFirst() }
            if recentTRPitchDeg.count > 3 { recentTRPitchDeg.removeFirst() }

            func median(_ arr: [Double]) -> Double {
                guard !arr.isEmpty else { return 0.0 }
                let s = arr.sorted()
                return s[s.count / 2]
            }
            return (
                median(recentYawDeg),
                median(recentPitchDeg),
                median(recentEyeYawDeg),
                median(recentEyePitchDeg),
                median(recentTRYawDeg),
                median(recentTRPitchDeg)
            )
        }

        let totalMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        return NeuralGazeOutput(
            yawDeg: medYaw,
            pitchDeg: medPitch,
            eyeYawDeg: medEyeYaw,
            eyePitchDeg: medEyePitch,
            trYawDeg: medTRYaw,
            trPitchDeg: medTRPitch,
            rayScreenXCM: rayScreenXCM,
            rayScreenYCM: rayScreenYCM,
            trRayScreenXCM: trRayScreenXCM,
            trRayScreenYCM: trRayScreenYCM,
            hasTransformerModel: hasTR,
            yawStdDeg: yawStd,
            pitchStdDeg: pitchStd,
            embedding: rawFace.embedding,
            eyeEmbedding: eyeEmbed,
            trEmbedding: trEmbed,
            inferenceMs: totalMs,
            backendLabel: activeBackendName
        )
    }

    /// Runs the batched [2, 1, 36, 60] binocular eye-crop MPIIGaze CNN (~0.28 ms on ANE)
    /// with optional per-eye 3D de-normalization and asymmetric quality weighting.
    public func predictBinocularEyePatches(
        rightEyeMirrored: [Float],
        leftEye: [Float],
        headPitchRad: Double,
        headYawRad: Double,
        rightEyeWeight: Double = 0.5,
        leftEyeWeight: Double = 0.5,
        rightEyeVirtualRotation: simd_double3x3? = nil,
        leftEyeVirtualRotation: simd_double3x3? = nil
    ) throws -> (yawDeg: Double, pitchDeg: Double, disagreementYawDeg: Double, disagreementPitchDeg: Double, embedding: [Double])? {
        guard let eyeModel,
              let imgArr = eyeImgArray,
              let poseArr = eyePoseArray,
              let provider = eyeFeatureProvider,
              rightEyeMirrored.count == 36 * 60,
              leftEye.count == 36 * 60 else { return nil }

        return try inferenceLock.withLock {
            let imgPtr = imgArr.dataPointer.assumingMemoryBound(to: Float.self)
            let batchStride = imgArr.strides[0].intValue
            let rowStride = imgArr.strides[2].intValue
            let colStride = imgArr.strides[3].intValue
            let planeCount = 36 * 60

            if batchStride == planeCount && rowStride == 60 && colStride == 1 {
                rightEyeMirrored.withUnsafeBufferPointer { src in
                    imgPtr.update(from: src.baseAddress!, count: planeCount)
                }
                leftEye.withUnsafeBufferPointer { src in
                    (imgPtr + planeCount).update(from: src.baseAddress!, count: planeCount)
                }
            } else {
                for r in 0..<36 {
                    let dstRow0 = r * rowStride
                    let dstRow1 = batchStride + r * rowStride
                    let srcRow = r * 60
                    for c in 0..<60 {
                        imgPtr[dstRow0 + c * colStride] = rightEyeMirrored[srcRow + c]
                        imgPtr[dstRow1 + c * colStride] = leftEye[srcRow + c]
                    }
                }
            }

            // Verified empirically on equalized almond eye patches in SightlineEyeGaze.mlmodelc (hysts/ptgaze):
            // Both MPIIFaceGaze and MPIIGaze use +yaw = user looking/turning RIGHT (iris shifted image-left)
            // and +pitch = looking/tilting UP. Horizontally mirroring the right eye (Batch 0) negates yaw:
            // - Batch 0 (horizontally mirrored right eye): poseYaw = -headYawRad, canonical yaw = -gazeArr[0]
            // - Batch 1 (unmirrored left eye):             poseYaw = +headYawRad, canonical yaw = +gazeArr[2]
            let posePtr = poseArr.dataPointer.assumingMemoryBound(to: Float.self)
            let pStride0 = poseArr.strides[0].intValue
            let pStride1 = poseArr.strides[1].intValue
            let safePitch = headPitchRad.isFinite ? Float(headPitchRad) : 0
            let safeYaw = headYawRad.isFinite ? Float(headYawRad) : 0
            posePtr[0] = safePitch
            posePtr[pStride1] = -safeYaw
            posePtr[pStride0] = safePitch
            posePtr[pStride0 + pStride1] = safeYaw

            let out = try eyeModel.prediction(from: provider)
            guard let gazeArr = out.featureValue(for: "eye_gaze")?.multiArrayValue,
                  let embedArr = out.featureValue(for: "eye_embed")?.multiArrayValue,
                  gazeArr.count >= 4,
                  embedArr.count >= 6 else {
                return nil
            }

            var rawRYaw = -gazeArr[0].doubleValue
            var rawRPitch = gazeArr[1].doubleValue
            var rawLYaw = gazeArr[2].doubleValue
            var rawLPitch = gazeArr[3].doubleValue
            guard rawRYaw.isFinite, rawRPitch.isFinite, rawLYaw.isFinite, rawLPitch.isFinite else {
                return nil
            }

            // De-normalize each eye's virtual-camera prediction back to real camera coordinates when available.
            if let rVirt = rightEyeVirtualRotation {
                let dR = PerspectiveNormalizer.denormalizeGaze(yawNormDeg: rawRYaw, pitchNormDeg: rawRPitch, virtualRotation: rVirt)
                rawRYaw = dR.yawCamDeg
                rawRPitch = dR.pitchCamDeg
            }
            if let lVirt = leftEyeVirtualRotation {
                let dL = PerspectiveNormalizer.denormalizeGaze(yawNormDeg: rawLYaw, pitchNormDeg: rawLPitch, virtualRotation: lVirt)
                rawLYaw = dL.yawCamDeg
                rawLPitch = dL.pitchCamDeg
            }

            // Asymmetric per-eye quality weighting (clamped to [0.15, 0.85] so one noisy/glared eye is damped
            // without discarding binocular redundancy).
            let safeRW = (rightEyeWeight.isFinite && rightEyeWeight > 0) ? rightEyeWeight : 0.5
            let safeLW = (leftEyeWeight.isFinite && leftEyeWeight > 0) ? leftEyeWeight : 0.5
            let rawFracR = safeRW / max(1e-6, safeRW + safeLW)
            let wR = max(0.15, min(0.85, rawFracR))
            let wL = 1.0 - wR

            let avgYaw = max(-90.0, min(90.0, wR * rawRYaw + wL * rawLYaw))
            let avgPitch = max(-90.0, min(90.0, wR * rawRPitch + wL * rawLPitch))
            let disYaw = abs(rawRYaw - rawLYaw)
            let disPitch = abs(rawRPitch - rawLPitch)

            var embed = [Double](repeating: 0, count: 6)
            for i in 0..<6 {
                let v = embedArr[i].doubleValue
                embed[i] = v.isFinite ? v : 0.0
            }
            return (avgYaw, avgPitch, disYaw, disPitch, embed)
        }
    }

    /// Directly runs CoreML inference on an already-sized face CVPixelBuffer (used in benchmarks & tests).
    public func predictRawFaceBuffer(
        _ buffer: CVPixelBuffer,
        startTime: CFAbsoluteTime = CFAbsoluteTimeGetCurrent()
    ) throws -> NeuralGazeOutput {
        try inferenceLock.withLock {
            let (faceOut, _) = try predictRawFaceBufferWithFlipDiffLocked(buffer, startTime: startTime)
            if let tr = try? predictGazeTRLocked(buffer) {
                return NeuralGazeOutput(
                    yawDeg: faceOut.yawDeg,
                    pitchDeg: faceOut.pitchDeg,
                    eyeYawDeg: faceOut.eyeYawDeg,
                    eyePitchDeg: faceOut.eyePitchDeg,
                    trYawDeg: tr.yawDeg,
                    trPitchDeg: tr.pitchDeg,
                    hasTransformerModel: true,
                    yawStdDeg: faceOut.yawStdDeg,
                    pitchStdDeg: faceOut.pitchStdDeg,
                    embedding: faceOut.embedding,
                    eyeEmbedding: faceOut.eyeEmbedding,
                    trEmbedding: tr.embed,
                    inferenceMs: (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0,
                    backendLabel: activeBackendName
                )
            }
            return faceOut
        }
    }

    private func predictGazeTRLocked(
        _ buffer: CVPixelBuffer
    ) throws -> (yawDeg: Double, pitchDeg: Double, flipYaw: Double, flipPitch: Double, embed: [Double])? {
        guard let trModel = gazeTRModel else { return nil }
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "face_image": MLFeatureValue(pixelBuffer: buffer)
        ])
        let out = try trModel.prediction(from: provider)
        guard let angArr = out.featureValue(for: "gaze_angles")?.multiArrayValue,
              let embArr = out.featureValue(for: "cls_embed")?.multiArrayValue,
              angArr.count >= 2,
              embArr.count >= 8 else {
            return nil
        }
        let rawY = angArr[0].doubleValue
        let rawP = angArr[1].doubleValue
        guard rawY.isFinite && rawP.isFinite else { return nil }
        let yawDeg = max(-90.0, min(90.0, rawY))
        let pitchDeg = max(-90.0, min(90.0, rawP))

        var flipY = 0.0
        var flipP = 0.0
        if let flipArr = out.featureValue(for: "flip_diff")?.multiArrayValue, flipArr.count >= 2 {
            let fy = flipArr[0].doubleValue
            let fp = flipArr[1].doubleValue
            flipY = fy.isFinite ? max(0.0, min(45.0, fy)) : 0.0
            flipP = fp.isFinite ? max(0.0, min(45.0, fp)) : 0.0
        }

        var embed = [Double](repeating: 0, count: 8)
        for i in 0..<8 {
            let v = embArr[i].doubleValue
            embed[i] = v.isFinite ? v : 0.0
        }
        return (yawDeg, pitchDeg, flipY, flipP, embed)
    }

    private func predictRawFaceBufferWithFlipDiffLocked(
        _ buffer: CVPixelBuffer,
        startTime: CFAbsoluteTime
    ) throws -> (NeuralGazeOutput, (yaw: Double, pitch: Double)) {
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "face_image": MLFeatureValue(pixelBuffer: buffer)
        ])
        let out = try faceModel.prediction(from: provider)

        switch faceKind {
        case .laptopMPIIFaceGaze:
            guard let angArr = out.featureValue(for: "gaze_angles")?.multiArrayValue,
                  let embArr = out.featureValue(for: "gaze_embed")?.multiArrayValue,
                  angArr.count >= 2,
                  embArr.count >= 6 else {
                throw RunnerError.invalidOutputs
            }
            let rawY = angArr[0].doubleValue
            let rawP = angArr[1].doubleValue
            let yawDeg = rawY.isFinite ? max(-90.0, min(90.0, rawY)) : 0.0
            let pitchDeg = rawP.isFinite ? max(-90.0, min(90.0, rawP)) : 0.0

            var flipY = 0.0
            var flipP = 0.0
            if let flipArr = out.featureValue(for: "flip_diff")?.multiArrayValue, flipArr.count >= 2 {
                let fy = flipArr[0].doubleValue
                let fp = flipArr[1].doubleValue
                flipY = fy.isFinite ? max(0.0, min(45.0, fy)) : 0.0
                flipP = fp.isFinite ? max(0.0, min(45.0, fp)) : 0.0
            }

            var embed = [Double](repeating: 0, count: 6)
            for i in 0..<6 {
                let v = embArr[i].doubleValue
                embed[i] = v.isFinite ? v : 0.0
            }
            let dtMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0
            let result = NeuralGazeOutput(
                yawDeg: yawDeg,
                pitchDeg: pitchDeg,
                eyeYawDeg: yawDeg,
                eyePitchDeg: pitchDeg,
                yawStdDeg: 4.0,
                pitchStdDeg: 4.2,
                embedding: embed,
                eyeEmbedding: Array(repeating: 0, count: 6),
                inferenceMs: dtMs,
                backendLabel: activeBackendName
            )
            return (result, (flipY, flipP))

        case .legacyMobileOne:
            guard let summaryArr = out.featureValue(for: "gaze_summary")?.multiArrayValue,
                  let embedArr = out.featureValue(for: "gaze_embedding")?.multiArrayValue,
                  summaryArr.count >= 4,
                  embedArr.count >= 12 else {
                throw RunnerError.invalidOutputs
            }
            let rawY = summaryArr[0].doubleValue
            let rawP = summaryArr[1].doubleValue
            let rawYS = summaryArr[2].doubleValue
            let rawPS = summaryArr[3].doubleValue
            let yawDeg = rawY.isFinite ? max(-180.0, min(180.0, rawY)) : 0.0
            let pitchDeg = rawP.isFinite ? max(-180.0, min(180.0, rawP)) : 0.0
            let yawStd = rawYS.isFinite ? max(0.5, min(60.0, rawYS)) : 8.0
            let pitchStd = rawPS.isFinite ? max(0.5, min(60.0, rawPS)) : 8.0
            var embed = [Double](repeating: 0, count: 12)
            for i in 0..<12 {
                let v = embedArr[i].doubleValue
                embed[i] = v.isFinite ? v : 0.0
            }
            let dtMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0
            let result = NeuralGazeOutput(
                yawDeg: yawDeg,
                pitchDeg: pitchDeg,
                eyeYawDeg: yawDeg,
                eyePitchDeg: pitchDeg,
                yawStdDeg: yawStd,
                pitchStdDeg: pitchStd,
                embedding: embed,
                eyeEmbedding: Array(repeating: 0, count: 6),
                inferenceMs: dtMs,
                backendLabel: activeBackendName
            )
            return (result, (0.0, 0.0))
        }
    }
}
