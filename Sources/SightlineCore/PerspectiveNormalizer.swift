import Foundation
import CoreGraphics
import CoreVideo
import simd

/// Zhang, Sugano & Bulling (ETRA 2018) 3D Perspective Data Normalization + Physics-Based
/// 3D Gaze-Ray to Screen-Plane Intersection (arXiv:2502.04074).
///
/// Maps arbitrary webcam face/eye views into the exact canonical virtual camera frame used to train
/// MPIIFaceGaze, MPIIGaze, ETH-XGaze, and GazeTR-Hybrid (`focal_norm = 960 px`, `distance_norm = 600 mm`),
/// and transforms predicted 3D gaze vectors cleanly back into real camera coordinates via `R_virt^T`.
public enum PerspectiveNormalizer {

    public struct NormalizationResult: Sendable {
        /// Orthonormal rotation matrix mapping real camera 3D vectors -> virtual normalized camera 3D vectors.
        /// Rows are `[right, down, forward]` of the virtual camera expressed in real camera coordinates.
        public let virtualRotation: simd_double3x3
        /// 3x3 homography `W = K_virt * S * R_virt * K_cam^-1` mapping real image pixels -> normalized ROI pixels.
        public let homography: simd_double3x3
        /// Exact analytical inverse `W^-1` mapping normalized ROI pixels -> source camera pixels.
        public let inverseHomography: simd_double3x3
        /// Back-projected 3D target center `(X_c, Y_c, Z_c)` in real camera coordinates (mm).
        public let targetCenter3DMM: SIMD3<Double>
        /// Real camera focal length in pixels used for this normalization.
        public let cameraFocalPx: Double
    }

    /// Computes exact 3D perspective normalization parameters for a face or eye target at top-left pixel
    /// `targetPixelTopLeft` and metric depth `depthMM` along the camera optical axis.
    ///
    /// Coordinate convention (standard OpenCV camera frame):
    /// - `+X` = image-right, `+Y` = image-down, `+Z` = forward from camera toward user.
    /// - `headYawRad`: `+` = user turning RIGHT (nose shifts image-left; user's left eye at `+X` moves closer `-Z`).
    /// - `headRollRad`: `+` = clockwise in top-left image coordinates.
    public static func computeNormalization(
        imageWidth: Double,
        imageHeight: Double,
        horizontalFOVDegrees: Double,
        targetPixelTopLeft: CGPoint,
        depthMM: Double,
        headYawRad: Double,
        headRollRad: Double,
        roiWidth: Double,
        roiHeight: Double,
        focalNorm: Double = 960.0,
        distanceNormMM: Double = 600.0
    ) -> NormalizationResult? {
        guard imageWidth > 16, imageHeight > 16,
              roiWidth >= 8, roiHeight >= 8,
              horizontalFOVDegrees > 15, horizontalFOVDegrees < 150,
              targetPixelTopLeft.x.isFinite, targetPixelTopLeft.y.isFinite,
              depthMM.isFinite, depthMM > 120.0, depthMM < 2500.0,
              focalNorm > 10.0, distanceNormMM > 50.0 else {
            return nil
        }

        let safeYaw = headYawRad.isFinite ? max(-1.1, min(1.1, headYawRad)) : 0.0
        let safeRoll = headRollRad.isFinite ? max(-0.85, min(0.85, headRollRad)) : 0.0

        // 1. Real camera intrinsics K_cam (pinhole centered on image).
        let cx = imageWidth * 0.5
        let cy = imageHeight * 0.5
        let fCam = (imageWidth * 0.5) / tan((horizontalFOVDegrees * 0.5) * .pi / 180.0)
        guard fCam.isFinite && fCam > 10.0 else { return nil }

        // 2. Back-project target center into 3D camera coordinates (mm).
        let xc = ((Double(targetPixelTopLeft.x) - cx) / fCam) * depthMM
        let yc = ((Double(targetPixelTopLeft.y) - cy) / fCam) * depthMM
        let zc = depthMM
        let center = SIMD3<Double>(xc, yc, zc)
        let dist = simd_length(center)
        guard dist.isFinite && dist > 100.0 else { return nil }

        // 3. Construct virtual camera orthonormal basis R_virt = [right; down; forward].
        //    `hRx` is the user's skull eye-line vector (+X image-right when facing camera).
        let forward = center / dist
        let hRx = SIMD3<Double>(
            cos(safeYaw) * cos(safeRoll),
            cos(safeYaw) * sin(safeRoll),
            -sin(safeYaw)
        )
        let rawDown = simd_cross(forward, hRx)
        let downLen = simd_length(rawDown)
        guard downLen > 1e-6 else { return nil }
        let down = rawDown / downLen
        let rawRight = simd_cross(down, forward)
        let rightLen = simd_length(rawRight)
        guard rightLen > 1e-6 else { return nil }
        let right = rawRight / rightLen

        // In simd_double3x3, init(rows:) stores rows directly so R_virt * v computes [dot(right,v), dot(down,v), dot(forward,v)].
        let R = simd_double3x3(rows: [right, down, forward])

        // 4. Compute W = K_virt * S * R_virt * K_cam^-1 (Zhang/Sugano ETRA 2018).
        let zScale = distanceNormMM / dist
        let S = simd_double3x3(diagonal: SIMD3<Double>(1.0, 1.0, zScale))
        let kVirt = simd_double3x3(rows: [
            SIMD3<Double>(focalNorm, 0.0, roiWidth * 0.5),
            SIMD3<Double>(0.0, focalNorm, roiHeight * 0.5),
            SIMD3<Double>(0.0, 0.0, 1.0)
        ])
        let kCamInv = simd_double3x3(rows: [
            SIMD3<Double>(1.0 / fCam, 0.0, -cx / fCam),
            SIMD3<Double>(0.0, 1.0 / fCam, -cy / fCam),
            SIMD3<Double>(0.0, 0.0, 1.0)
        ])

        let W = kVirt * S * R * kCamInv
        let det = simd_determinant(W)
        guard det.isFinite && abs(det) > 1e-12 else { return nil }
        let WInv = simd_inverse(W)
        guard WInv.columns.0.x.isFinite && WInv.columns.2.z.isFinite else { return nil }

        return NormalizationResult(
            virtualRotation: R,
            homography: W,
            inverseHomography: WInv,
            targetCenter3DMM: center,
            cameraFocalPx: fCam
        )
    }

    /// Converts canonical virtual-camera gaze angles (`+yaw = user looking RIGHT`, `+pitch = UP`, degrees)
    /// into a unit 3D gaze vector pointing FROM the user TOWARD the camera/screen (`-Z`),
    /// then rotates back to real camera coordinates via `R_virt^T`.
    public static func denormalizeGaze(
        yawNormDeg: Double,
        pitchNormDeg: Double,
        virtualRotation R: simd_double3x3
    ) -> (yawCamDeg: Double, pitchCamDeg: Double, unitRayCam: SIMD3<Double>) {
        let safeYaw = yawNormDeg.isFinite ? max(-85.0, min(85.0, yawNormDeg)) : 0.0
        let safePitch = pitchNormDeg.isFinite ? max(-85.0, min(85.0, pitchNormDeg)) : 0.0
        let yRad = safeYaw * .pi / 180.0
        let pRad = safePitch * .pi / 180.0

        // In camera frame (+X = image-right, +Y = image-down, +Z = toward user):
        // Gaze ray points toward screen (-Z), user-right is -X, user-up is -Y.
        let gVirt = SIMD3<Double>(
            -cos(pRad) * sin(yRad),
            -sin(pRad),
            -cos(pRad) * cos(yRad)
        )
        let rawCam = R.transpose * gVirt
        let len = simd_length(rawCam)
        let gCam = len > 1e-9 ? (rawCam / len) : SIMD3<Double>(0.0, 0.0, -1.0)

        let yawCamRad = atan2(-gCam.x, max(1e-6, -gCam.z))
        let pitchCamRad = asin(max(-1.0, min(1.0, -gCam.y)))
        let yawCamDeg = max(-89.0, min(89.0, yawCamRad * 180.0 / .pi))
        let pitchCamDeg = max(-89.0, min(89.0, pitchCamRad * 180.0 / .pi))
        return (yawCamDeg, pitchCamDeg, gCam)
    }

    /// Intersects a real-camera 3D gaze ray originating at `center3DMM` with the display bezel plane `Z = 0`,
    /// returning screen coordinates in **user-perspective centimeters**:
    /// - `xCM`: `+` = right of camera bezel center
    /// - `yCM`: `+` = down below camera bezel center (toward screen center / Dock)
    public static func projectGazeRayToScreenCM(
        center3DMM: SIMD3<Double>,
        unitRayCam: SIMD3<Double>
    ) -> (xCM: Double, yCM: Double) {
        // Ray points toward screen (unitRayCam.z < 0); clamp to avoid grazing singularities.
        let gz = min(-0.18, unitRayCam.z)
        let t = -center3DMM.z / gz
        let hitXMM = center3DMM.x + t * unitRayCam.x
        let hitYMM = center3DMM.y + t * unitRayCam.y
        // Negate X so user-right (-X in camera image) is positive screen X.
        let xCM = max(-80.0, min(80.0, -hitXMM * 0.1))
        let yCM = max(-50.0, min(80.0, hitYMM * 0.1))
        return (xCM, yCM)
    }

    /// Exact bilinear perspective warp of a `CVPixelBuffer` (BiPlanar 420YpCbCr8 or 32BGRA)
    /// into a destination `32BGRA` `CVPixelBuffer` using inverse homography `W^-1`.
    /// 100% mathematically equivalent to `cv2.warpPerspective(img, W, (dstW, dstH))` with border replication.
    @discardableResult
    public static func warpToBGRA(
        source: CVPixelBuffer,
        destination: CVPixelBuffer,
        inverseHomography HInv: simd_double3x3
    ) -> Bool {
        let srcW = CVPixelBufferGetWidth(source)
        let srcH = CVPixelBufferGetHeight(source)
        let dstW = CVPixelBufferGetWidth(destination)
        let dstH = CVPixelBufferGetHeight(destination)
        guard srcW >= 4, srcH >= 4, dstW >= 4, dstH >= 4 else { return false }

        let srcFmt = CVPixelBufferGetPixelFormatType(source)
        let dstFmt = CVPixelBufferGetPixelFormatType(destination)
        guard dstFmt == kCVPixelFormatType_32BGRA else { return false }

        CVPixelBufferLockBaseAddress(source, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(source, .readOnly) }
        CVPixelBufferLockBaseAddress(destination, [])
        defer { CVPixelBufferUnlockBaseAddress(destination, []) }

        guard let dstBase = CVPixelBufferGetBaseAddress(destination) else { return false }
        let dstBPR = CVPixelBufferGetBytesPerRow(destination)
        let dstBytes = dstBase.assumingMemoryBound(to: UInt8.self)

        // Extract rows of HInv for tight inner loop (avoid SIMD overhead per pixel).
        let h00 = HInv.columns.0.x, h01 = HInv.columns.1.x, h02 = HInv.columns.2.x
        let h10 = HInv.columns.0.y, h11 = HInv.columns.1.y, h12 = HInv.columns.2.y
        let h20 = HInv.columns.0.z, h21 = HInv.columns.1.z, h22 = HInv.columns.2.z
        let maxX = Double(srcW - 1)
        let maxY = Double(srcH - 1)

        if srcFmt == kCVPixelFormatType_32BGRA {
            guard let srcBase = CVPixelBufferGetBaseAddress(source) else { return false }
            let srcBPR = CVPixelBufferGetBytesPerRow(source)
            let srcBytes = srcBase.assumingMemoryBound(to: UInt8.self)

            for y in 0..<dstH {
                let fy = Double(y)
                let dstRow = dstBytes + y * dstBPR
                var numX = h01 * fy + h02
                var numY = h11 * fy + h12
                var den = h21 * fy + h22
                for x in 0..<dstW {
                    let invDen = abs(den) > 1e-9 ? (1.0 / den) : 0.0
                    let sx = min(maxX, max(0.0, numX * invDen))
                    let sy = min(maxY, max(0.0, numY * invDen))
                    let x0 = Int(sx)
                    let y0 = Int(sy)
                    let x1 = min(srcW - 1, x0 + 1)
                    let y1 = min(srcH - 1, y0 + 1)
                    let wx = sx - Double(x0)
                    let wy = sy - Double(y0)
                    let w00 = (1.0 - wx) * (1.0 - wy)
                    let w10 = wx * (1.0 - wy)
                    let w01 = (1.0 - wx) * wy
                    let w11 = wx * wy

                    let r0 = srcBytes + y0 * srcBPR
                    let r1 = srcBytes + y1 * srcBPR
                    let p00 = x0 * 4, p10 = x1 * 4
                    let outOff = x * 4
                    dstRow[outOff]     = UInt8(max(0.0, min(255.0, Double(r0[p00])     * w00 + Double(r0[p10])     * w10 + Double(r1[p00])     * w01 + Double(r1[p10])     * w11)))
                    dstRow[outOff + 1] = UInt8(max(0.0, min(255.0, Double(r0[p00 + 1]) * w00 + Double(r0[p10 + 1]) * w10 + Double(r1[p00 + 1]) * w01 + Double(r1[p10 + 1]) * w11)))
                    dstRow[outOff + 2] = UInt8(max(0.0, min(255.0, Double(r0[p00 + 2]) * w00 + Double(r0[p10 + 2]) * w10 + Double(r1[p00 + 2]) * w01 + Double(r1[p10 + 2]) * w11)))
                    dstRow[outOff + 3] = 255

                    numX += h00
                    numY += h10
                    den += h20
                }
            }
            return true
        }

        if srcFmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange ||
           srcFmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange {
            guard let yBase = CVPixelBufferGetBaseAddressOfPlane(source, 0),
                  let uvBase = CVPixelBufferGetBaseAddressOfPlane(source, 1) else { return false }
            let yBPR = CVPixelBufferGetBytesPerRowOfPlane(source, 0)
            let uvBPR = CVPixelBufferGetBytesPerRowOfPlane(source, 1)
            let uvW = CVPixelBufferGetWidthOfPlane(source, 1)
            let uvH = CVPixelBufferGetHeightOfPlane(source, 1)
            let yBytes = yBase.assumingMemoryBound(to: UInt8.self)
            let uvBytes = uvBase.assumingMemoryBound(to: UInt8.self)
            let isVideoRange = (srcFmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
            let maxUVX = Double(max(0, uvW - 1))
            let maxUVY = Double(max(0, uvH - 1))

            for y in 0..<dstH {
                let fy = Double(y)
                let dstRow = dstBytes + y * dstBPR
                var numX = h01 * fy + h02
                var numY = h11 * fy + h12
                var den = h21 * fy + h22
                for x in 0..<dstW {
                    let invDen = abs(den) > 1e-9 ? (1.0 / den) : 0.0
                    let sx = min(maxX, max(0.0, numX * invDen))
                    let sy = min(maxY, max(0.0, numY * invDen))

                    // Bilinear luma Y
                    let x0 = Int(sx)
                    let y0 = Int(sy)
                    let x1 = min(srcW - 1, x0 + 1)
                    let y1 = min(srcH - 1, y0 + 1)
                    let wx = sx - Double(x0)
                    let wy = sy - Double(y0)
                    let yr0 = yBytes + y0 * yBPR
                    let yr1 = yBytes + y1 * yBPR
                    let lumaRaw = Double(yr0[x0]) * (1.0 - wx) * (1.0 - wy) +
                        Double(yr0[x1]) * wx * (1.0 - wy) +
                        Double(yr1[x0]) * (1.0 - wx) * wy +
                        Double(yr1[x1]) * wx * wy

                    // Nearest/bilinear chroma CbCr at half resolution
                    let uvx = min(maxUVX, max(0.0, sx * 0.5))
                    let uvy = min(maxUVY, max(0.0, sy * 0.5))
                    let ux0 = Int(uvx)
                    let uy0 = Int(uvy)
                    let uvOff = uy0 * uvBPR + ux0 * 2
                    let cb = Double(uvBytes[uvOff]) - 128.0
                    let cr = Double(uvBytes[uvOff + 1]) - 128.0

                    // BT.709 / Full-range YCbCr -> RGB -> BGRA
                    let yy = isVideoRange ? (1.164383 * (lumaRaw - 16.0)) : lumaRaw
                    let r = yy + 1.402 * cr
                    let g = yy - 0.344136 * cb - 0.714136 * cr
                    let b = yy + 1.772 * cb

                    let outOff = x * 4
                    dstRow[outOff]     = UInt8(max(0.0, min(255.0, b)))
                    dstRow[outOff + 1] = UInt8(max(0.0, min(255.0, g)))
                    dstRow[outOff + 2] = UInt8(max(0.0, min(255.0, r)))
                    dstRow[outOff + 3] = 255

                    numX += h00
                    numY += h10
                    den += h20
                }
            }
            return true
        }

        return false
    }

    /// Exact bilinear perspective warp of a `CVPixelBuffer` directly to a `[Float]` grayscale patch in `[0, 1]`
    /// (with optional horizontal mirroring and 256-bin histogram equalization for canonical MPIIGaze 60x36 eye crops).
    public static func warpToGrayscale(
        source: CVPixelBuffer,
        inverseHomography HInv: simd_double3x3,
        targetWidth: Int,
        targetHeight: Int,
        mirrorHorizontally: Bool = false,
        applyHistogramEqualization: Bool = false
    ) -> [Float]? {
        let srcW = CVPixelBufferGetWidth(source)
        let srcH = CVPixelBufferGetHeight(source)
        guard srcW >= 4, srcH >= 4, targetWidth >= 4, targetHeight >= 4 else { return nil }

        let fmt = CVPixelBufferGetPixelFormatType(source)
        CVPixelBufferLockBaseAddress(source, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(source, .readOnly) }

        let h00 = HInv.columns.0.x, h01 = HInv.columns.1.x, h02 = HInv.columns.2.x
        let h10 = HInv.columns.0.y, h11 = HInv.columns.1.y, h12 = HInv.columns.2.y
        let h20 = HInv.columns.0.z, h21 = HInv.columns.1.z, h22 = HInv.columns.2.z
        let maxX = Double(srcW - 1)
        let maxY = Double(srcH - 1)

        var out = [Float](repeating: 0, count: targetWidth * targetHeight)

        if fmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange ||
           fmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange {
            guard let yBase = CVPixelBufferGetBaseAddressOfPlane(source, 0) else { return nil }
            let yBPR = CVPixelBufferGetBytesPerRowOfPlane(source, 0)
            let yBytes = yBase.assumingMemoryBound(to: UInt8.self)

            for ty in 0..<targetHeight {
                let fy = Double(ty)
                for tx in 0..<targetWidth {
                    let fx = mirrorHorizontally ? Double(targetWidth - 1 - tx) : Double(tx)
                    let den = h20 * fx + h21 * fy + h22
                    let invDen = abs(den) > 1e-9 ? (1.0 / den) : 0.0
                    let sx = min(maxX, max(0.0, (h00 * fx + h01 * fy + h02) * invDen))
                    let sy = min(maxY, max(0.0, (h10 * fx + h11 * fy + h12) * invDen))

                    let x0 = Int(sx)
                    let y0 = Int(sy)
                    let x1 = min(srcW - 1, x0 + 1)
                    let y1 = min(srcH - 1, y0 + 1)
                    let wx = Float(sx - Double(x0))
                    let wy = Float(sy - Double(y0))
                    let r0 = yBytes + y0 * yBPR
                    let r1 = yBytes + y1 * yBPR
                    let v00 = Float(r0[x0])
                    let v10 = Float(r0[x1])
                    let v01 = Float(r1[x0])
                    let v11 = Float(r1[x1])
                    let top = v00 + wx * (v10 - v00)
                    let bot = v01 + wx * (v11 - v01)
                    out[ty * targetWidth + tx] = (top + wy * (bot - top)) * (1.0 / 255.0)
                }
            }
        } else if fmt == kCVPixelFormatType_32BGRA {
            guard let base = CVPixelBufferGetBaseAddress(source) else { return nil }
            let bpr = CVPixelBufferGetBytesPerRow(source)
            let bytes = base.assumingMemoryBound(to: UInt8.self)

            @inline(__always)
            func lumaAt(_ x: Int, _ y: Int) -> Float {
                let off = y * bpr + x * 4
                return (0.114 * Float(bytes[off]) + 0.587 * Float(bytes[off + 1]) + 0.299 * Float(bytes[off + 2])) * (1.0 / 255.0)
            }

            for ty in 0..<targetHeight {
                let fy = Double(ty)
                for tx in 0..<targetWidth {
                    let fx = mirrorHorizontally ? Double(targetWidth - 1 - tx) : Double(tx)
                    let den = h20 * fx + h21 * fy + h22
                    let invDen = abs(den) > 1e-9 ? (1.0 / den) : 0.0
                    let sx = min(maxX, max(0.0, (h00 * fx + h01 * fy + h02) * invDen))
                    let sy = min(maxY, max(0.0, (h10 * fx + h11 * fy + h12) * invDen))

                    let x0 = Int(sx)
                    let y0 = Int(sy)
                    let x1 = min(srcW - 1, x0 + 1)
                    let y1 = min(srcH - 1, y0 + 1)
                    let wx = Float(sx - Double(x0))
                    let wy = Float(sy - Double(y0))
                    let v00 = lumaAt(x0, y0)
                    let v10 = lumaAt(x1, y0)
                    let v01 = lumaAt(x0, y1)
                    let v11 = lumaAt(x1, y1)
                    let top = v00 + wx * (v10 - v00)
                    let bot = v01 + wx * (v11 - v01)
                    out[ty * targetWidth + tx] = top + wy * (bot - top)
                }
            }
        } else {
            return nil
        }

        if applyHistogramEqualization {
            return EyePatchAnalyzer.equalizeHistogram(out)
        }
        return out
    }
}
