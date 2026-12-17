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

echo "==> Generating macOS app icon (.icns)..."
ICONSET_DIR="$ROOT/.build/AppIcon.iconset"
rm -rf "$ICONSET_DIR" "$BUNDLE_DIR"
mkdir -p "$ICONSET_DIR" "$BUNDLE_DIR/Contents/MacOS" "$BUNDLE_DIR/Contents/Resources"

swift - "$ICONSET_DIR" <<'SWIFT'
import AppKit
import CoreGraphics

let outDir = CommandLine.arguments[1]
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
    NSGraphicsContext.current = ctx
    let cg = ctx.cgContext
    let s = CGFloat(px)

    // Rounded dark slate squircle background
    let inset = s * 0.06
    let bgRect = CGRect(x: inset, y: inset, width: s - 2 * inset, height: s - 2 * inset)
    let bgPath = CGPath(roundedRect: bgRect, cornerWidth: s * 0.22, cornerHeight: s * 0.22, transform: nil)
    cg.addPath(bgPath)
    cg.clip()

    let gradColors = [
        NSColor(calibratedRed: 0.05, green: 0.08, blue: 0.14, alpha: 1.0).cgColor,
        NSColor(calibratedRed: 0.09, green: 0.16, blue: 0.24, alpha: 1.0).cgColor
    ] as CFArray
    let grad = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: gradColors, locations: [0, 1])!
    cg.drawLinearGradient(grad, start: CGPoint(x: 0, y: s), end: CGPoint(x: s, y: 0), options: [])

    // Outer eye contour arcs
    let cx = s * 0.5
    let cy = s * 0.5
    let eyeW = s * 0.36
    let eyeH = s * 0.22
    let eyePath = CGMutablePath()
    eyePath.move(to: CGPoint(x: cx - eyeW, y: cy))
    eyePath.addQuadCurve(to: CGPoint(x: cx + eyeW, y: cy), control: CGPoint(x: cx, y: cy + eyeH * 1.65))
    eyePath.addQuadCurve(to: CGPoint(x: cx - eyeW, y: cy), control: CGPoint(x: cx, y: cy - eyeH * 1.65))
    cg.addPath(eyePath)
    cg.setStrokeColor(NSColor(calibratedRed: 0.25, green: 0.88, blue: 0.96, alpha: 0.92).cgColor)
    cg.setLineWidth(max(1.5, s * 0.036))
    cg.strokePath()

    // Glowing iris ring
    let irisR = s * 0.16
    cg.setFillColor(NSColor(calibratedRed: 0.14, green: 0.84, blue: 0.78, alpha: 0.26).cgColor)
    cg.fillEllipse(in: CGRect(x: cx - irisR, y: cy - irisR, width: irisR * 2, height: irisR * 2))
    cg.setStrokeColor(NSColor(calibratedRed: 0.28, green: 0.96, blue: 0.82, alpha: 0.95).cgColor)
    cg.setLineWidth(max(1.2, s * 0.028))
    cg.strokeEllipse(in: CGRect(x: cx - irisR, y: cy - irisR, width: irisR * 2, height: irisR * 2))

    // Pupil + corneal glint dot
    let pupilR = s * 0.068
    cg.setFillColor(NSColor.white.cgColor)
    cg.fillEllipse(in: CGRect(x: cx - pupilR, y: cy - pupilR, width: pupilR * 2, height: pupilR * 2))

    let glintR = s * 0.026
    cg.setFillColor(NSColor(calibratedRed: 0.45, green: 0.98, blue: 1.0, alpha: 1.0).cgColor)
    cg.fillEllipse(in: CGRect(x: cx + irisR * 0.45 - glintR, y: cy + irisR * 0.45 - glintR, width: glintR * 2, height: glintR * 2))

    NSGraphicsContext.restoreGraphicsState()
    let data = rep.representation(using: .png, properties: [:])!
    try! data.write(to: URL(fileURLWithPath: "\(outDir)/\(name)"))
}
SWIFT

iconutil -c icns "$ICONSET_DIR" -o "$BUNDLE_DIR/Contents/Resources/AppIcon.icns"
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
