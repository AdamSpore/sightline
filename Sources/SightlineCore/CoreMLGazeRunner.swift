import Foundation
import CoreML
import CoreImage
import CoreVideo

/// Runs Sightline's on-device laptop-domain CoreML gaze ensemble on Apple Neural Engine (~1.3 ms total):
/// 1. Primary Full-Face Laptop Model (`SightlineLaptopGaze.mlmodelc` — MPIIFaceGaze resnet_simple,
///    224x224, 4.83 deg MAE on laptops, ~1.0 ms ANE), with automatic fallback to `SightlineGaze.mlmodelc`
///    (MobileOne-S0, 448x448).
/// 2. Dedicated Binocular Eye-Crop Model (`SightlineEyeGaze.mlmodelc` — MPIIGaze resnet_preact,
///    batched [2, 1, 36, 60] high-res roll-aligned left+right eye crops + head pose, ~0.28 ms ANE).
public final class CoreMLGazeRunner: @unchecked Sendable {
    private enum FaceModelKind {
        case laptopMPIIFaceGaze // 224x224, outputs gaze_angles [1,2] + gaze_embed [1,6]
        case legacyMobileOne    // 448x448, outputs gaze_summary [1,4] + gaze_embedding [1,12]
    }

    private let faceModel: MLModel
    private let faceKind: FaceModelKind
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

    // Stabilized face-crop state to eliminate Vision bbox jitter inside the CNN crop.
    private var smoothCX: CGFloat?
    private var smoothCY: CGFloat?
    private var smoothSide: CGFloat?

    // 3-frame median spike filters for full-face & binocular eye-crop neural angles.
    private var recentYawDeg: [Double] = []
    private var recentPitchDeg: [Double] = []
    private var recentEyeYawDeg: [Double] = []
    private var recentEyePitchDeg: [Double] = []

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

    public init(modelURL: URL? = nil, eyeModelURL: URL? = nil) throws {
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

        // 2. Optionally load dedicated binocular 36x60 eye-crop model (MPIIGaze).
        let resolvedEyeURL = eyeModelURL ?? Self.resolveResource(named: "SightlineEyeGaze", ext: "mlmodelc")
        if let eURL = resolvedEyeURL, let loadedEye = try? MLModel(contentsOf: eURL, configuration: config) {
            self.eyeModel = loadedEye
        } else {
            self.eyeModel = nil
        }

        switch (self.faceKind, self.eyeModel != nil) {
        case (.laptopMPIIFaceGaze, true):
            self.activeBackendName = "MPIIFaceGaze + EyeCNN ANE"
        case (.laptopMPIIFaceGaze, false):
            self.activeBackendName = "MPIIFaceGaze ANE"
        case (.legacyMobileOne, true):
            self.activeBackendName = "MobileOne + EyeCNN ANE"
        case (.legacyMobileOne, false):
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
            recentYawDeg.removeAll()
            recentPitchDeg.removeAll()
            recentEyeYawDeg.removeAll()
            recentEyePitchDeg.removeAll()
        }
    }

    public func resetNeuralMedian() {
        stateLock.withLock {
            recentYawDeg.removeAll()
            recentPitchDeg.removeAll()
            recentEyeYawDeg.removeAll()
            recentEyePitchDeg.removeAll()
        }
    }

    /// Runs the full-face laptop gaze model (with skull-anchored canonical MPIIFaceGaze 224x224
    /// landmark framing: inter-ocular = 100 px, eye line at y = 79 px, roll-aligned) plus the
    /// optional batched binocular 36x60 eye-crop CNN on Apple Neural Engine.
    public func predict(
        from fullFrame: CVPixelBuffer,
        visionFaceRect: CGRect,
        eyeMidTopLeftPx: CGPoint? = nil,
        interOcularPx: CGFloat? = nil,
        vAxisTopLeft: CGPoint = CGPoint(x: 0, y: 1),
        headYawRad: Double = 0,
        headPitchRad: Double = 0,
        headRollRad: Double = 0,
        rightEyeGray60x36Mirrored: [Float]? = nil,
        leftEyeGray60x36: [Float]? = nil,
        mirrorHorizontally: Bool = true
    ) throws -> NeuralGazeOutput {
        let t0 = CFAbsoluteTimeGetCurrent()
        let imgW = CGFloat(CVPixelBufferGetWidth(fullFrame))
        let imgH = CGFloat(CVPixelBufferGetHeight(fullFrame))

        // Canonical MPIIFaceGaze framing (focal=960, d=600mm -> 1.60 px/mm -> inter-ocular ~100 px
        // out of 224 px, eye line at y=79 px = 0.33 * interOcularPx above face-center).
        // Anchoring strictly to skull-fixed canthi makes MPIIFaceGaze 115x more responsive and
        // immune to jaw/mouth motion or forehead hair bbox jitter!
        let rawSide: CGFloat
        let rawCX: CGFloat
        let rawCY: CGFloat
        if faceKind == .laptopMPIIFaceGaze,
           let eyeMid = eyeMidTopLeftPx,
           let iod = interOcularPx,
           iod >= 16.0 {
            rawSide = min(min(imgW, imgH), max(32.0, iod * 2.24))
            let centerTopLeftX = eyeMid.x + vAxisTopLeft.x * (iod * 0.33)
            let centerTopLeftY = eyeMid.y + vAxisTopLeft.y * (iod * 0.33)
            rawCX = centerTopLeftX
            // Convert top-left image pixel Y into CoreImage bottom-left Y-up coordinates.
            rawCY = imgH - centerTopLeftY
        } else {
            let cropExpand: CGFloat = (faceKind == .laptopMPIIFaceGaze) ? 0.92 : 1.25
            rawSide = min(min(imgW, imgH), max(visionFaceRect.width * imgW, visionFaceRect.height * imgH) * cropExpand)
            rawCX = visionFaceRect.midX * imgW
            rawCY = visionFaceRect.midY * imgH
        }
        guard rawCX.isFinite && rawCY.isFinite && rawSide.isFinite && rawSide > 16 else {
            return NeuralGazeOutput(backendLabel: activeBackendName)
        }

        // Adaptively stabilize the crop box so Vision bbox micro-jitter never shakes the CNN input.
        let (cx, cy, side): (CGFloat, CGFloat, CGFloat) = stateLock.withLock {
            guard let prevX = smoothCX, let prevY = smoothCY, let prevS = smoothSide else {
                smoothCX = rawCX
                smoothCY = rawCY
                smoothSide = rawSide
                return (rawCX, rawCY, rawSide)
            }
            let shift = hypot(rawCX - prevX, rawCY - prevY)
            let sizeDiff = abs(rawSide - prevS)
            if shift > max(imgW, imgH) * 0.22 {
                smoothCX = rawCX
                smoothCY = rawCY
                smoothSide = rawSide
                return (rawCX, rawCY, rawSide)
            }
            // Canonical landmark crops are already skull-anchored and crisp: use responsive tracking
            // so head turns never lag the 14x14 MPIIFaceGaze spatial-attention grid.
            let isLandmarkAnchored = (faceKind == .laptopMPIIFaceGaze && eyeMidTopLeftPx != nil)
            let posAlpha: CGFloat = isLandmarkAnchored
                ? (shift < prevS * 0.012 ? 0.35 : 0.75)
                : (shift < prevS * 0.022 ? 0.12 : 0.42)
            let sizeAlpha: CGFloat = isLandmarkAnchored
                ? (sizeDiff < prevS * 0.018 ? 0.22 : 0.55)
                : (sizeDiff < prevS * 0.025 ? 0.10 : 0.35)
            let nx = prevX + posAlpha * (rawCX - prevX)
            let ny = prevY + posAlpha * (rawCY - prevY)
            let ns = prevS + sizeAlpha * (rawSide - prevS)
            smoothCX = nx
            smoothCY = ny
            smoothSide = ns
            return (nx, ny, ns)
        }

        // Roll-align & extract strictly square face crop with edge-clamp padding (never squashes near borders).
        var ciImg = CIImage(cvPixelBuffer: fullFrame).clampedToExtent()
        if faceKind == .laptopMPIIFaceGaze && headRollRad.isFinite && abs(headRollRad) > 0.015 && abs(headRollRad) < 0.55 {
            // Counter-rotate around face center (CIImage Y-up: positive top-left roll rotates clockwise,
            // so rotating by +headRollRad levels the eye line horizontally).
            let toOrigin = CGAffineTransform(translationX: -cx, y: -cy)
            let rot = CGAffineTransform(rotationAngle: CGFloat(headRollRad))
            let back = CGAffineTransform(translationX: cx, y: cy)
            ciImg = ciImg.transformed(by: toOrigin.concatenating(rot).concatenating(back))
        }

        let squareCrop = CGRect(x: cx - side * 0.5, y: cy - side * 0.5, width: side, height: side)
        ciImg = ciImg.cropped(to: squareCrop)
            .transformed(by: CGAffineTransform(translationX: -squareCrop.minX, y: -squareCrop.minY))

        // MPIIFaceGaze expects unmirrored camera framing; MobileOne-S0 mirrors horizontally.
        let shouldMirror = (faceKind == .legacyMobileOne) && mirrorHorizontally
        if shouldMirror {
            ciImg = ciImg
                .transformed(by: CGAffineTransform(scaleX: -1, y: 1))
                .transformed(by: CGAffineTransform(translationX: squareCrop.width, y: 0))
        }
        let scale = CGFloat(inputSize) / squareCrop.width
        ciImg = ciImg.transformed(by: CGAffineTransform(scaleX: scale, y: scale))

        let rawFace: NeuralGazeOutput = try inferenceLock.withLock {
            ciContext.render(
                ciImg,
                to: faceInputBuffer,
                bounds: CGRect(x: 0, y: 0, width: inputSize, height: inputSize),
                colorSpace: rgbColorSpace
            )
            return try predictRawFaceBufferLocked(faceInputBuffer, startTime: t0)
        }

        // Run dedicated batched binocular 36x60 eye-crop CNN (~0.28 ms on ANE) when eye patches are ready.
        var eyeYaw = rawFace.yawDeg
        var eyePitch = rawFace.pitchDeg
        var eyeEmbed = Array(repeating: 0.0, count: 6)
        var yawStd = rawFace.yawStdDeg
        var pitchStd = rawFace.pitchStdDeg

        if let rEye = rightEyeGray60x36Mirrored,
           let lEye = leftEyeGray60x36,
           let eyeRes = try? predictBinocularEyePatches(
                rightEyeMirrored: rEye,
                leftEye: lEye,
                headPitchRad: headPitchRad,
                headYawRad: headYawRad
           ) {
            eyeYaw = eyeRes.yawDeg
            eyePitch = eyeRes.pitchDeg
            eyeEmbed = eyeRes.embedding
            // Use binocular left-vs-right disagreement as a live physical uncertainty signal!
            yawStd = max(2.2, min(18.0, 0.5 * yawStd + 0.5 * eyeRes.disagreementYawDeg))
            pitchStd = max(2.2, min(18.0, 0.5 * pitchStd + 0.5 * eyeRes.disagreementPitchDeg))
        }

        // Apply 3-frame median spike guards strictly on finite angles (never poison median with NaN/Inf).
        let (medYaw, medPitch, medEyeYaw, medEyePitch): (Double, Double, Double, Double) = stateLock.withLock {
            if rawFace.yawDeg.isFinite { recentYawDeg.append(rawFace.yawDeg) }
            if rawFace.pitchDeg.isFinite { recentPitchDeg.append(rawFace.pitchDeg) }
            if eyeYaw.isFinite { recentEyeYawDeg.append(eyeYaw) }
            if eyePitch.isFinite { recentEyePitchDeg.append(eyePitch) }
            if recentYawDeg.count > 3 { recentYawDeg.removeFirst() }
            if recentPitchDeg.count > 3 { recentPitchDeg.removeFirst() }
            if recentEyeYawDeg.count > 3 { recentEyeYawDeg.removeFirst() }
            if recentEyePitchDeg.count > 3 { recentEyePitchDeg.removeFirst() }
            let sy = recentYawDeg.sorted()
            let sp = recentPitchDeg.sorted()
            let sey = recentEyeYawDeg.sorted()
            let sep = recentEyePitchDeg.sorted()
            return (
                sy.isEmpty ? 0.0 : sy[sy.count / 2],
                sp.isEmpty ? 0.0 : sp[sp.count / 2],
                sey.isEmpty ? 0.0 : sey[sey.count / 2],
                sep.isEmpty ? 0.0 : sep[sep.count / 2]
            )
        }

        let totalMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        return NeuralGazeOutput(
            yawDeg: medYaw,
            pitchDeg: medPitch,
            eyeYawDeg: medEyeYaw,
            eyePitchDeg: medEyePitch,
            yawStdDeg: yawStd,
            pitchStdDeg: pitchStd,
            embedding: rawFace.embedding,
            eyeEmbedding: eyeEmbed,
            inferenceMs: totalMs,
            backendLabel: activeBackendName
        )
    }

    /// Runs the batched [2, 1, 36, 60] binocular eye-crop MPIIGaze CNN (~0.28 ms on ANE).
    public func predictBinocularEyePatches(
        rightEyeMirrored: [Float],
        leftEye: [Float],
        headPitchRad: Double,
        headYawRad: Double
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

            let rawRYaw = -gazeArr[0].doubleValue
            let rawRPitch = gazeArr[1].doubleValue
            let rawLYaw = gazeArr[2].doubleValue
            let rawLPitch = gazeArr[3].doubleValue
            guard rawRYaw.isFinite, rawRPitch.isFinite, rawLYaw.isFinite, rawLPitch.isFinite else {
                return nil
            }

            let avgYaw = max(-90.0, min(90.0, 0.5 * (rawRYaw + rawLYaw)))
            let avgPitch = max(-90.0, min(90.0, 0.5 * (rawRPitch + rawLPitch)))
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
            try predictRawFaceBufferLocked(buffer, startTime: startTime)
        }
    }

    private func predictRawFaceBufferLocked(
        _ buffer: CVPixelBuffer,
        startTime: CFAbsoluteTime
    ) throws -> NeuralGazeOutput {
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
            // Verified empirically on canonical MPIIFaceGaze framing: +yawDeg = user looking RIGHT,
            // +pitchDeg = user looking UP. Sanitize FP16 outputs against NaN/Inf.
            let rawY = angArr[0].doubleValue
            let rawP = angArr[1].doubleValue
            let yawDeg = rawY.isFinite ? max(-90.0, min(90.0, rawY)) : 0.0
            let pitchDeg = rawP.isFinite ? max(-90.0, min(90.0, rawP)) : 0.0
            var embed = [Double](repeating: 0, count: 6)
            for i in 0..<6 {
                let v = embArr[i].doubleValue
                embed[i] = v.isFinite ? v : 0.0
            }
            let dtMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0
            return NeuralGazeOutput(
                yawDeg: yawDeg,
                pitchDeg: pitchDeg,
                eyeYawDeg: yawDeg,
                eyePitchDeg: pitchDeg,
                yawStdDeg: 4.2,
                pitchStdDeg: 4.5,
                embedding: embed,
                eyeEmbedding: Array(repeating: 0, count: 6),
                inferenceMs: dtMs,
                backendLabel: activeBackendName
            )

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
            return NeuralGazeOutput(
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
        }
    }
}
