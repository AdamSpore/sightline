import Foundation
import CoreGraphics
import CoreVideo

/// Pure-Swift sub-pixel binocular eye analyzer implementing:
/// 1. Timm & Barth (2011) gradient-vector dot-product iris/pupil localization
///    with 3x3 quadratic sub-pixel peak refinement.
/// 2. HiFiGaze-inspired corneal specular reflection centroid relative to iris center.
/// 3. Eye Aspect Ratio (EAR) blink & eyelid-occlusion measurement.
public enum EyePatchAnalyzer {

    public struct IrisLocalizationResult: Sendable {
        /// Sub-pixel center in patch coordinates [0, width) x [0, height).
        public let irisCenter: CGPoint
        /// Offset normalized relative to patch center in [-0.5, 0.5].
        public let normalizedOffset: CGPoint
        /// Corneal specular highlight offset relative to iris center, normalized by patch size.
        public let cornealOffset: CGPoint
        /// Peak-to-mean contrast score in [0, 1].
        public let confidence: Double
    }

    /// Runs Timm & Barth sub-pixel iris localization on a grayscale patch [height x width] in [0, 1].
    public static func localizeIris(
        grayscale: [Float],
        width: Int,
        height: Int
    ) -> IrisLocalizationResult {
        guard width >= 9, height >= 7, grayscale.count == width * height else {
            return IrisLocalizationResult(
                irisCenter: CGPoint(x: Double(width) * 0.5, y: Double(height) * 0.5),
                normalizedOffset: .zero,
                cornealOffset: .zero,
                confidence: 0
            )
        }

        // 1. Lightweight 3x3 Gaussian blur to suppress sensor shot noise before gradients.
        var smooth = [Float](repeating: 0, count: width * height)
        for y in 0..<height {
            let ym = max(0, y - 1)
            let yp = min(height - 1, y + 1)
            for x in 0..<width {
                let xm = max(0, x - 1)
                let xp = min(width - 1, x + 1)
                let sum =
                    grayscale[ym * width + xm] + 2 * grayscale[ym * width + x] + grayscale[ym * width + xp] +
                    2 * grayscale[y * width + xm] + 4 * grayscale[y * width + x] + 2 * grayscale[y * width + xp] +
                    grayscale[yp * width + xm] + 2 * grayscale[yp * width + x] + grayscale[yp * width + xp]
                smooth[y * width + x] = sum * (1.0 / 16.0)
            }
        }

        // 2. Compute normalized image gradients above dynamic magnitude threshold.
        struct GradSample {
            let x: Float
            let y: Float
            let gx: Float
            let gy: Float
            let weight: Float
        }

        var mags = [Float](repeating: 0, count: width * height)
        var gxArr = [Float](repeating: 0, count: width * height)
        var gyArr = [Float](repeating: 0, count: width * height)
        var magSum: Float = 0
        var magSqSum: Float = 0
        var interiorCount = 0

        for y in 1..<(height - 1) {
            for x in 1..<(width - 1) {
                let idx = y * width + x
                let gx = 0.5 * (smooth[idx + 1] - smooth[idx - 1])
                let gy = 0.5 * (smooth[idx + width] - smooth[idx - width])
                let m = hypot(gx, gy)
                gxArr[idx] = gx
                gyArr[idx] = gy
                mags[idx] = m
                magSum += m
                magSqSum += m * m
                interiorCount += 1
            }
        }

        let meanMag = magSum / max(1, Float(interiorCount))
        let stdMag = sqrt(max(0, magSqSum / max(1, Float(interiorCount)) - meanMag * meanMag))
        let thresh = meanMag + 0.3 * stdMag

        var grads: [GradSample] = []
        grads.reserveCapacity(interiorCount / 2)
        let upperLidBandY = Float(height) * 0.25
        for y in 1..<(height - 1) {
            let fy = Float(y)
            for x in 1..<(width - 1) {
                let idx = y * width + x
                let m = mags[idx]
                if m > thresh && m > 1e-4 {
                    let ngx = gxArr[idx] / m
                    let ngy = gyArr[idx] / m
                    // Downweight horizontal upper-eyelid / eyelash crease gradients at the top edge
                    // of the patch without introducing candidate-dependent vertical center bias.
                    let isUpperLidCrease = (fy < upperLidBandY) && (abs(ngy) > 2.0 * abs(ngx))
                    let w: Float = isUpperLidCrease ? 0.55 : 1.0
                    grads.append(GradSample(x: Float(x), y: fy, gx: ngx, gy: ngy, weight: w))
                }
            }
        }

        guard !grads.isEmpty else {
            return IrisLocalizationResult(
                irisCenter: CGPoint(x: Double(width) * 0.5, y: Double(height) * 0.5),
                normalizedOffset: .zero,
                cornealOffset: .zero,
                confidence: 0
            )
        }

        // 3. Evaluate Timm-Barth objective over valid interior search region
        // (avoids eye-corner shadows & upper brow/eyelid crease borders).
        let xStart = max(2, width / 6)
        let xEnd = min(width - 3, width - width / 6)
        let yStart = max(3, height / 5)
        let yEnd = min(height - 4, height - height / 5)
        // Cap gradient voting radius to physical limbus scale so distant eyebrow/corner
        // edges never pull the iris center vertically or horizontally.
        let maxLimbusR = max(6.5, Float(min(width, height)) * 0.48)

        var scores = [Float](repeating: 0, count: width * height)
        var bestScore: Float = -1
        var bestX = width / 2
        var bestY = height / 2
        var scoreSum: Float = 0
        var evalCount = 0

        let invGradCount = 1.0 / Float(grads.count)
        for cy in yStart...yEnd {
            let fcy = Float(cy)
            for cx in xStart...xEnd {
                let fcx = Float(cx)
                // Dark-center weighting: pupils/irises are darker than sclera.
                let darkWeight = max(0.05, 1.0 - smooth[cy * width + cx])
                var accum: Float = 0
                for g in grads {
                    let dx = g.x - fcx
                    let dy = g.y - fcy
                    let dist = hypot(dx, dy)
                    if dist < 1.5 || dist > maxLimbusR { continue }
                    let dot = (dx * g.gx + dy * g.gy) / dist
                    if dot > 0 {
                        accum += g.weight * dot * dot
                    }
                }
                let score = darkWeight * accum * invGradCount
                scores[cy * width + cx] = score
                scoreSum += score
                evalCount += 1
                if score > bestScore {
                    bestScore = score
                    bestX = cx
                    bestY = cy
                }
            }
        }

        // 4. Sub-pixel quadratic parabolic peak interpolation around (bestX, bestY).
        var subX = Double(bestX)
        var subY = Double(bestY)
        if bestX > xStart && bestX < xEnd {
            let sL = Double(scores[bestY * width + (bestX - 1)])
            let sC = Double(scores[bestY * width + bestX])
            let sR = Double(scores[bestY * width + (bestX + 1)])
            let denom = sL - 2 * sC + sR
            if abs(denom) > 1e-7 {
                let delta = max(-0.5, min(0.5, 0.5 * (sL - sR) / denom))
                subX += delta
            }
        }
        if bestY > yStart && bestY < yEnd {
            let sU = Double(scores[(bestY - 1) * width + bestX])
            let sC = Double(scores[bestY * width + bestX])
            let sD = Double(scores[(bestY + 1) * width + bestX])
            let denom = sU - 2 * sC + sD
            if abs(denom) > 1e-7 {
                let delta = max(-0.5, min(0.5, 0.5 * (sU - sD) / denom))
                subY += delta
            }
        }

        let meanScore = scoreSum / max(1, Float(evalCount))
        let ratio = meanScore > 1e-6 ? Double(bestScore / meanScore) : 1.0
        let confidence = max(0.0, min(1.0, (ratio - 1.05) / 1.5))

        // 5. HiFiGaze-inspired corneal specular reflection centroid strictly inside the dark iris disc
        // (avoids mistaking surrounding bright white sclera for a corneal reflection).
        let irisSearchR = max(2.8, Double(min(width, height)) * 0.20)
        let rInt = Int(ceil(irisSearchR))
        let gx0 = max(1, bestX - rInt)
        let gx1 = min(width - 2, bestX + rInt)
        let gy0 = max(1, bestY - rInt)
        let gy1 = min(height - 2, bestY + rInt)

        var maxLuma: Float = 0
        var meanLuma: Float = 0
        var lumaCount = 0
        for y in gy0...gy1 {
            for x in gx0...gx1 {
                guard hypot(Double(x) - subX, Double(y) - subY) <= irisSearchR else { continue }
                let v = grayscale[y * width + x]
                if v > maxLuma { maxLuma = v }
                meanLuma += v
                lumaCount += 1
            }
        }
        meanLuma /= max(1, Float(lumaCount))
        var cornealOffset = CGPoint.zero
        if lumaCount > 4 && maxLuma > meanLuma + 0.14 {
            let glintThresh = meanLuma + 0.70 * (maxLuma - meanLuma)
            var wx: Double = 0
            var wy: Double = 0
            var wsum: Double = 0
            for y in gy0...gy1 {
                for x in gx0...gx1 {
                    guard hypot(Double(x) - subX, Double(y) - subY) <= irisSearchR else { continue }
                    let v = grayscale[y * width + x]
                    if v >= glintThresh {
                        let w = Double(v - glintThresh + 0.01)
                        wx += w * Double(x)
                        wy += w * Double(y)
                        wsum += w
                    }
                }
            }
            if wsum > 0 {
                let glintX = wx / wsum
                let glintY = wy / wsum
                cornealOffset = CGPoint(
                    x: (glintX - subX) / Double(width),
                    y: (glintY - subY) / Double(height)
                )
            }
        }

        let normOffset = CGPoint(
            x: ((subX + 0.5) / Double(width)) - 0.5,
            y: ((subY + 0.5) / Double(height)) - 0.5
        )
        return IrisLocalizationResult(
            irisCenter: CGPoint(x: subX, y: subY),
            normalizedOffset: normOffset,
            cornealOffset: cornealOffset,
            confidence: confidence
        )
    }

    /// Extracts a grayscale patch from a CVPixelBuffer (BGRA or BiPlanar YCbCr) given a top-left pixel rect.
    public static func extractGrayscalePatch(
        from pixelBuffer: CVPixelBuffer,
        pixelRect: CGRect,
        targetWidth: Int = 40,
        targetHeight: Int = 24
    ) -> [Float]? {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let imgW = CVPixelBufferGetWidth(pixelBuffer)
        let imgH = CVPixelBufferGetHeight(pixelBuffer)
        guard imgW > 16, imgH > 16, targetWidth > 0, targetHeight > 0,
              !pixelRect.isNull, !pixelRect.isInfinite,
              pixelRect.origin.x.isFinite, pixelRect.origin.y.isFinite,
              pixelRect.size.width.isFinite, pixelRect.size.height.isFinite else { return nil }

        let clamped = pixelRect.intersection(CGRect(x: 0, y: 0, width: imgW, height: imgH))
        guard clamped.width >= 6, clamped.height >= 4 else { return nil }

        let format = CVPixelBufferGetPixelFormatType(pixelBuffer)
        var patch = [Float](repeating: 0, count: targetWidth * targetHeight)

        if format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange ||
            format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange {
            guard let base = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) else { return nil }
            let stride = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            sampleBilinearLuma(
                ptr: ptr, stride: stride, imgW: imgW, imgH: imgH,
                rect: clamped, targetWidth: targetWidth, targetHeight: targetHeight, out: &patch
            )
            return patch
        } else if format == kCVPixelFormatType_32BGRA {
            guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
            let stride = CVPixelBufferGetBytesPerRow(pixelBuffer)
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            let inv255: Float = 1.0 / 255.0
            for ty in 0..<targetHeight {
                let fy = Double(clamped.minY) + (Double(ty) + 0.5) / Double(targetHeight) * Double(clamped.height)
                let y0 = max(0, min(imgH - 2, Int(floor(fy))))
                let wy = Float(max(0.0, min(1.0, fy - Double(y0))))
                let row0 = y0 * stride
                let row1 = (y0 + 1) * stride
                for tx in 0..<targetWidth {
                    let fx = Double(clamped.minX) + (Double(tx) + 0.5) / Double(targetWidth) * Double(clamped.width)
                    let x0 = max(0, min(imgW - 2, Int(floor(fx))))
                    let wx = Float(max(0.0, min(1.0, fx - Double(x0))))
                    let p00 = row0 + x0 * 4
                    let p10 = row0 + (x0 + 1) * 4
                    let p01 = row1 + x0 * 4
                    let p11 = row1 + (x0 + 1) * 4
                    let l00 = 0.299 * Float(ptr[p00 + 2]) + 0.587 * Float(ptr[p00 + 1]) + 0.114 * Float(ptr[p00])
                    let l10 = 0.299 * Float(ptr[p10 + 2]) + 0.587 * Float(ptr[p10 + 1]) + 0.114 * Float(ptr[p10])
                    let l01 = 0.299 * Float(ptr[p01 + 2]) + 0.587 * Float(ptr[p01 + 1]) + 0.114 * Float(ptr[p01])
                    let l11 = 0.299 * Float(ptr[p11 + 2]) + 0.587 * Float(ptr[p11 + 1]) + 0.114 * Float(ptr[p11])
                    let top = l00 + wx * (l10 - l00)
                    let bot = l01 + wx * (l11 - l01)
                    patch[ty * targetWidth + tx] = (top + wy * (bot - top)) * inv255
                }
            }
            return patch
        }
        return nil
    }

    private static func sampleBilinearLuma(
        ptr: UnsafePointer<UInt8>,
        stride: Int,
        imgW: Int,
        imgH: Int,
        rect: CGRect,
        targetWidth: Int,
        targetHeight: Int,
        out: inout [Float]
    ) {
        let inv255: Float = 1.0 / 255.0
        for ty in 0..<targetHeight {
            let fy = Double(rect.minY) + (Double(ty) + 0.5) / Double(targetHeight) * Double(rect.height)
            let y0 = max(0, min(imgH - 2, Int(floor(fy))))
            let wy = Float(max(0.0, min(1.0, fy - Double(y0))))
            let row0 = y0 * stride
            let row1 = (y0 + 1) * stride
            for tx in 0..<targetWidth {
                let fx = Double(rect.minX) + (Double(tx) + 0.5) / Double(targetWidth) * Double(rect.width)
                let x0 = max(0, min(imgW - 2, Int(floor(fx))))
                let wx = Float(max(0.0, min(1.0, fx - Double(x0))))
                let v00 = Float(ptr[row0 + x0])
                let v10 = Float(ptr[row0 + x0 + 1])
                let v01 = Float(ptr[row1 + x0])
                let v11 = Float(ptr[row1 + x0 + 1])
                let top = v00 + wx * (v10 - v00)
                let bot = v01 + wx * (v11 - v01)
                out[ty * targetWidth + tx] = (top + wy * (bot - top)) * inv255
            }
        }
    }

    /// Extracts a roll-aligned grayscale patch (e.g. 60x36 for MPIIGaze binocular eye CNN)
    /// centered at `center` along rigid eye axes (`uAxis` horizontal, `vAxis` vertical),
    /// with optional horizontal mirroring (so right eye matches left-eye canonical orientation).
    public static func extractRotatedGrayscalePatch(
        from pixelBuffer: CVPixelBuffer,
        center: CGPoint,
        widthPx: CGFloat,
        heightPx: CGFloat,
        uAxis: CGPoint,
        vAxis: CGPoint,
        targetWidth: Int = 60,
        targetHeight: Int = 36,
        mirrorHorizontally: Bool = false,
        applyHistogramEqualization: Bool = false
    ) -> [Float]? {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let imgW = CVPixelBufferGetWidth(pixelBuffer)
        let imgH = CVPixelBufferGetHeight(pixelBuffer)
        guard imgW > 16, imgH > 16,
              center.x.isFinite, center.y.isFinite,
              widthPx.isFinite, heightPx.isFinite,
              uAxis.x.isFinite, uAxis.y.isFinite,
              vAxis.x.isFinite, vAxis.y.isFinite,
              widthPx >= 6, heightPx >= 4, targetWidth > 0, targetHeight > 0 else { return nil }

        let format = CVPixelBufferGetPixelFormatType(pixelBuffer)
        let isBiPlanar = format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange ||
            format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        guard isBiPlanar || format == kCVPixelFormatType_32BGRA else { return nil }

        let basePtr: UnsafePointer<UInt8>
        let stride: Int
        if isBiPlanar {
            guard let base = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0) else { return nil }
            basePtr = UnsafePointer(base.assumingMemoryBound(to: UInt8.self))
            stride = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
        } else {
            guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
            basePtr = UnsafePointer(base.assumingMemoryBound(to: UInt8.self))
            stride = CVPixelBufferGetBytesPerRow(pixelBuffer)
        }

        var out = [Float](repeating: 0, count: targetWidth * targetHeight)
        let inv255: Float = 1.0 / 255.0
        let cx = Double(center.x)
        let cy = Double(center.y)
        let ux = Double(uAxis.x)
        let uy = Double(uAxis.y)
        let vx = Double(vAxis.x)
        let vy = Double(vAxis.y)
        let w = Double(widthPx)
        let h = Double(heightPx)

        for ty in 0..<targetHeight {
            let ny = ((Double(ty) + 0.5) / Double(targetHeight) - 0.5) * h
            for tx in 0..<targetWidth {
                let rawFrac = (Double(tx) + 0.5) / Double(targetWidth) - 0.5
                let nx = (mirrorHorizontally ? -rawFrac : rawFrac) * w
                let sx = cx + nx * ux + ny * vx
                let sy = cy + nx * uy + ny * vy
                let maxX = Double(imgW - 2)
                let maxY = Double(imgH - 2)
                let x0 = sx.isFinite ? Int(max(0.0, min(maxX, floor(sx)))) : 0
                let y0 = sy.isFinite ? Int(max(0.0, min(maxY, floor(sy)))) : 0
                let wx = sx.isFinite ? Float(max(0.0, min(1.0, sx - Double(x0)))) : 0
                let wy = sy.isFinite ? Float(max(0.0, min(1.0, sy - Double(y0)))) : 0

                if isBiPlanar {
                    let row0 = y0 * stride
                    let row1 = (y0 + 1) * stride
                    let v00 = Float(basePtr[row0 + x0])
                    let v10 = Float(basePtr[row0 + x0 + 1])
                    let v01 = Float(basePtr[row1 + x0])
                    let v11 = Float(basePtr[row1 + x0 + 1])
                    let top = v00 + wx * (v10 - v00)
                    let bot = v01 + wx * (v11 - v01)
                    out[ty * targetWidth + tx] = (top + wy * (bot - top)) * inv255
                } else {
                    let row0 = y0 * stride
                    let row1 = (y0 + 1) * stride
                    let p00 = row0 + x0 * 4
                    let p10 = row0 + (x0 + 1) * 4
                    let p01 = row1 + x0 * 4
                    let p11 = row1 + (x0 + 1) * 4
                    let l00 = 0.299 * Float(basePtr[p00 + 2]) + 0.587 * Float(basePtr[p00 + 1]) + 0.114 * Float(basePtr[p00])
                    let l10 = 0.299 * Float(basePtr[p10 + 2]) + 0.587 * Float(basePtr[p10 + 1]) + 0.114 * Float(basePtr[p10])
                    let l01 = 0.299 * Float(basePtr[p01 + 2]) + 0.587 * Float(basePtr[p01 + 1]) + 0.114 * Float(basePtr[p01])
                    let l11 = 0.299 * Float(basePtr[p11 + 2]) + 0.587 * Float(basePtr[p11 + 1]) + 0.114 * Float(basePtr[p11])
                    let top = l00 + wx * (l10 - l00)
                    let bot = l01 + wx * (l11 - l01)
                    out[ty * targetWidth + tx] = (top + wy * (bot - top)) * inv255
                }
            }
        }
        return applyHistogramEqualization ? equalizeHistogram(out) : out
    }

    /// Exact 256-bin histogram equalization (`cv2.equalizeHist` equivalent, ~0.02 ms on 60x36 patches)
    /// matching MPIIGaze's exact training preprocessing for lighting-invariant iris/sclera contrast.
    public static func equalizeHistogram(_ patch: [Float]) -> [Float] {
        let count = patch.count
        guard count > 0 else { return patch }
        var hist = [Int](repeating: 0, count: 256)
        var bins = [Int](repeating: 0, count: count)
        for i in 0..<count {
            let v = patch[i].isFinite ? max(0.0, min(1.0, patch[i])) : 0.0
            let b = max(0, min(255, Int(round(v * 255.0))))
            bins[i] = b
            hist[b] += 1
        }
        var cdf = [Int](repeating: 0, count: 256)
        var acc = 0
        var firstNonZero = 0
        var found = false
        for b in 0..<256 {
            acc += hist[b]
            cdf[b] = acc
            if !found && acc > 0 {
                firstNonZero = acc
                found = true
            }
        }
        let denom = count - firstNonZero
        guard denom > 0 else { return patch }
        let scale = 1.0 / Float(denom)
        var lut = [Float](repeating: 0, count: 256)
        for b in 0..<256 {
            let v = max(0, cdf[b] - firstNonZero)
            lut[b] = min(1.0, max(0.0, Float(v) * scale))
        }
        var eq = [Float](repeating: 0, count: count)
        for i in 0..<count {
            eq[i] = lut[bins[i]]
        }
        return eq
    }

    /// Computes Eye Aspect Ratio (height / width) from Vision eye-contour points.
    public static func computeEAR(contourPoints: [CGPoint]) -> Double {
        guard contourPoints.count >= 4 else { return 0.28 }
        var minX = CGFloat.greatestFiniteMagnitude
        var maxX = -CGFloat.greatestFiniteMagnitude
        var minY = CGFloat.greatestFiniteMagnitude
        var maxY = -CGFloat.greatestFiniteMagnitude
        for p in contourPoints {
            minX = min(minX, p.x)
            maxX = max(maxX, p.x)
            minY = min(minY, p.y)
            maxY = max(maxY, p.y)
        }
        let w = Double(maxX - minX)
        let h = Double(maxY - minY)
        guard w > 1e-5 else { return 0.28 }
        return h / w
    }
}
