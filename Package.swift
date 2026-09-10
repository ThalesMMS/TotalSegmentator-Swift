// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "TotalSegmentatorSwift",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "TotalSegmentatorCore", targets: ["TotalSegmentatorCore"]),
        .executable(name: "ts-swift", targets: ["TotalSegmentatorRPC"])
    ],
    targets: [
        .systemLibrary(name: "CZlib", pkgConfig: "zlib", providers: [.apt(["zlib1g-dev"]), .brew(["zlib"])]),
        .target(name: "TotalSegmentatorCore", dependencies: ["CZlib"], resources: [.process("Resources")]),
        .executableTarget(name: "TotalSegmentatorRPC", dependencies: ["TotalSegmentatorCore"])
    ],
    swiftLanguageVersions: [.v5]
)
