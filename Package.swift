// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "VibeCam",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(name: "VibeCam", targets: ["VibeCam"])
    ],
    targets: [
        .target(
            name: "CSyphonBridge",
            path: "Sources/CSyphonBridge",
            publicHeadersPath: "include",
            linkerSettings: [
                .linkedFramework("Foundation"),
                .linkedFramework("Metal")
            ]
        ),
        .executableTarget(
            name: "VibeCam",
            dependencies: ["CSyphonBridge"],
            path: "Sources/VibeCam",
            exclude: ["Shaders"],
            linkerSettings: [
                .linkedFramework("AVFoundation"),
                .linkedFramework("CoreImage"),
                .linkedFramework("CoreMedia"),
                .linkedFramework("CoreML"),
                .linkedFramework("CoreVideo"),
                .linkedFramework("VideoToolbox"),
                .linkedFramework("Metal"),
                .linkedFramework("MetalKit"),
                .linkedFramework("Vision"),
                .linkedFramework("AppKit"),
                .linkedFramework("SwiftUI")
            ]
        )
    ]
)
