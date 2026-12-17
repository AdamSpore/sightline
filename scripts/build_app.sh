#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP_NAME="Sightline"
BUNDLE_DIR="$ROOT/${APP_NAME}.app"
INSTALL_DIR="/Applications/${APP_NAME}.app"

echo "==> Building release binary via SwiftPM..."
cd "$ROOT"
swift build -c release

BIN_PATH="$(swift build -c release --show-bin-path)/${APP_NAME}"
if [[ ! -x "$BIN_PATH" ]]; then
  echo "Error: release binary not found at $BIN_PATH" >&2
  exit 1
fi

echo "==> Generating macOS app icon (.icns) from Resources/AppIconSource.png..."
ICONSET_DIR="$ROOT/.build/AppIcon.iconset"
ICON_SRC="$ROOT/Resources/AppIconSource.png"
if [[ ! -f "$ICON_SRC" ]]; then
  echo "Error: AppIconSource.png not found at $ICON_SRC" >&2
  exit 1
fi
rm -rf "$ICONSET_DIR" "$BUNDLE_DIR"
mkdir -p "$ICONSET_DIR" "$BUNDLE_DIR/Contents/MacOS" "$BUNDLE_DIR/Contents/Resources"

swift - "$ICON_SRC" "$ICONSET_DIR" <<'SWIFT'
import AppKit
import CoreGraphics
import QuartzCore

let srcPath = CommandLine.arguments[1]
let outDir = CommandLine.arguments[2]

guard let srcImage = NSImage(contentsOfFile: srcPath),
      let srcCG = srcImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    fputs("Error: Could not load source icon image at \(srcPath)\n", stderr)
    exit(1)
}

/// Renders a symmetric Apple macOS continuous-squircle alpha mask (fill or border) using
/// CoreAnimation's native `.continuous` corner curve, then composites the artwork via
/// CoreGraphics so orientation is guaranteed right-side-up with zero headless AppKit quirks.
func renderSquircleMask(canvasPx px: Int, bodyRect: CGRect, cornerRadius: CGFloat, borderWidth: CGFloat?) -> CGImage {
    let cg = CGContext(
        data: nil,
        width: px,
        height: px,
        bitsPerComponent: 8,
        bytesPerRow: 0,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )!
    let root = CALayer()
    root.frame = CGRect(x: 0, y: 0, width: px, height: px)
    root.backgroundColor = NSColor.clear.cgColor

    let shape = CALayer()
    shape.frame = bodyRect
    shape.cornerRadius = cornerRadius
    shape.cornerCurve = .continuous
    if let bw = borderWidth {
        shape.backgroundColor = NSColor.clear.cgColor
        shape.borderWidth = bw
        shape.borderColor = NSColor.white.cgColor
    } else {
        shape.backgroundColor = NSColor.white.cgColor
    }
    root.addSublayer(shape)
    root.render(in: cg)
    return cg.makeImage()!
}

func renderMasterIcon(size px: Int) -> CGImage {
    let s = CGFloat(px)
    let fullRect = CGRect(x: 0, y: 0, width: s, height: s)
    let inset = s * (100.0 / 1024.0)
    let bodySize = s - 2.0 * inset
    let cornerRadius = bodySize * 0.2237
    let bodyRect = CGRect(x: inset, y: inset, width: bodySize, height: bodySize)

    let fillMask = renderSquircleMask(canvasPx: px, bodyRect: bodyRect, cornerRadius: cornerRadius, borderWidth: nil)
    let rimMask = renderSquircleMask(canvasPx: px, bodyRect: bodyRect, cornerRadius: cornerRadius, borderWidth: max(2.0, s * 0.0038))

    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let cg = CGContext(
        data: nil,
        width: px,
        height: px,
        bitsPerComponent: 8,
        bytesPerRow: 0,
        space: colorSpace,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )!
    cg.interpolationQuality = .high
    cg.setAllowsAntialiasing(true)
    cg.setShouldAntialias(true)

    // 1. Authentic macOS Dock drop shadow cast by the exact continuous squircle silhouette
    cg.saveGState()
    cg.setShadow(
        offset: CGSize(width: 0, height: -s * 0.012),
        blur: s * 0.036,
        color: NSColor.black.withAlphaComponent(0.34).cgColor
    )
    cg.beginTransparencyLayer(auxiliaryInfo: nil)
    cg.clip(to: fullRect, mask: fillMask)
    cg.setFillColor(NSColor(calibratedRed: 0.09, green: 0.22, blue: 0.70, alpha: 1.0).cgColor)
    cg.fill(bodyRect)
    cg.endTransparencyLayer()
    cg.restoreGState()

    // 2. Crisp right-side-up artwork clipped to the continuous squircle
    cg.saveGState()
    cg.clip(to: fullRect, mask: fillMask)
    cg.draw(srcCG, in: bodyRect)
    cg.restoreGState()

    // 3. Subtle top-lit specular glass inner rim highlight matching native macOS icons
    cg.saveGState()
    cg.clip(to: fullRect, mask: rimMask)
    let rimColors = [
        NSColor.white.withAlphaComponent(0.24).cgColor,
        NSColor.white.withAlphaComponent(0.06).cgColor,
        NSColor.white.withAlphaComponent(0.015).cgColor
    ] as CFArray
    let rimGrad = CGGradient(colorsSpace: colorSpace, colors: rimColors, locations: [0.0, 0.45, 1.0])!
    cg.drawLinearGradient(
        rimGrad,
        start: CGPoint(x: s * 0.5, y: bodyRect.maxY),
        end: CGPoint(x: s * 0.5, y: bodyRect.minY),
        options: []
    )
    cg.restoreGState()

    return cg.makeImage()!
}

let masterCG = renderMasterIcon(size: 1024)

let sizes: [(Int, String)] = [
    (16, "icon_16x16.png"),
    (32, "icon_16x16@2x.png"),
    (32, "icon_32x32.png"),
    (64, "icon_32x32@2x.png"),
    (128, "icon_128x128.png"),
    (256, "icon_128x128@2x.png"),
    (256, "icon_256x256.png"),
    (512, "icon_256x256@2x.png"),
    (512, "icon_512x512.png"),
    (1024, "icon_512x512@2x.png")
]

for (px, name) in sizes {
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: px, pixelsHigh: px,
        bitsPerSample: 8, samplesPerPixel: 4,
        hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB,
        bytesPerRow: 0, bitsPerPixel: 0
    )!
    NSGraphicsContext.saveGraphicsState()
    let ctx = NSGraphicsContext(bitmapImageRep: rep)!
    ctx.imageInterpolation = .high
    NSGraphicsContext.current = ctx
    let cg = ctx.cgContext
    cg.interpolationQuality = .high
    cg.draw(masterCG, in: CGRect(x: 0, y: 0, width: px, height: px))
    NSGraphicsContext.restoreGraphicsState()

    let data = rep.representation(using: .png, properties: [:])!
    try! data.write(to: URL(fileURLWithPath: "\(outDir)/\(name)"))
}
SWIFT

iconutil -c icns "$ICONSET_DIR" -o "$BUNDLE_DIR/Contents/Resources/AppIcon.icns"
for ICON_ASSET in AppIconSource.png AppIconAIShare.png ModeHandsFreeIcon.png ModeAIShareIcon.png CalQuickIcon.png CalPrecisionIcon.png; do
  if [[ -f "$ROOT/Resources/$ICON_ASSET" ]]; then
    cp "$ROOT/Resources/$ICON_ASSET" "$BUNDLE_DIR/Contents/Resources/$ICON_ASSET"
  fi
done
rm -rf "$ICONSET_DIR"

echo "==> Assembling Sightline.app bundle..."
cp "$BIN_PATH" "$BUNDLE_DIR/Contents/MacOS/${APP_NAME}"
for MODEL in SightlineGazeTR.mlmodelc SightlineLaptopGaze.mlmodelc SightlineEyeGaze.mlmodelc SightlineGaze.mlmodelc; do
  if [[ -d "$ROOT/Resources/$MODEL" ]]; then
    cp -R "$ROOT/Resources/$MODEL" "$BUNDLE_DIR/Contents/Resources/$MODEL"
  fi
done

cat > "$BUNDLE_DIR/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>Sightline</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>com.adamcohen.sightline</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Sightline</string>
    <key>CFBundleDisplayName</key>
    <string>Sightline</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>0.1.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSCameraUsageDescription</key>
    <string>Sightline uses your built-in laptop webcam locally on-device to estimate where you are looking on screen. No video ever leaves your Mac.</string>
    <key>NSScreenCaptureUsageDescription</key>
    <string>Sightline analyzes a downscaled local screen preview to detect visual saliency, motion transients, and screen brightness for higher-precision eye tracking.</string>
    <key>NSAppleEventsUsageDescription</key>
    <string>Sightline inspects accessible UI element positions to snap gaze estimates to buttons, links, and text lines.</string>
</dict>
</plist>
PLIST

SIGN_IDENTITY="$((security find-identity -v -p codesigning 2>/dev/null || true) | awk '/Apple Development/ {print $2; exit}')"
if [[ -n "$SIGN_IDENTITY" ]]; then
  echo "==> Code signing Sightline.app with SHA-1 '$SIGN_IDENTITY' (stable TCC permissions across rebuilds)..."
  codesign --force --deep --sign "$SIGN_IDENTITY" "$BUNDLE_DIR"
else
  echo "==> Ad-hoc code signing Sightline.app..."
  codesign --force --deep --sign - "$BUNDLE_DIR"
fi
codesign --verify --deep --strict "$BUNDLE_DIR"

echo "==> Installing to $INSTALL_DIR..."
rm -rf "$INSTALL_DIR"
cp -R "$BUNDLE_DIR" "$INSTALL_DIR"

du -sh "$INSTALL_DIR"
echo "✅ Built and installed $INSTALL_DIR"
