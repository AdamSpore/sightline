// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "Sightline",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(name: "SightlineCore", targets: ["SightlineCore"]),
        .executable(name: "Sightline", targets: ["SightlineApp"])
    ],
    targets: [
        .target(
            name: "SightlineCore",
            path: "Sources/SightlineCore",
            linkerSettings: [
                .linkedFramework("AVFoundation"),
                .linkedFramework("Vision"),
                .linkedFramework("CoreML"),
                .linkedFramework("CoreImage"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("AppKit"),
                .linkedFramework("Accelerate"),
                .linkedFramework("ScreenCaptureKit"),
                .linkedFramework("ApplicationServices"),
                .linkedFramework("Network")
            ]
        ),
        .executableTarget(
            name: "SightlineApp",
            dependencies: ["SightlineCore"],
            path: "Sources/SightlineApp",
            linkerSettings: [
                .linkedFramework("SwiftUI"),
                .linkedFramework("AppKit"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("ScreenCaptureKit")
            ]
        ),
        .testTarget(
            name: "SightlineCoreTests",
            dependencies: ["SightlineCore"],
            path: "Tests/SightlineCoreTests"
        )
    ]
)
