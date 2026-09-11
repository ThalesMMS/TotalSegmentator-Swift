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
        .systemLibrary(name: "CBLAS", pkgConfig: "blas", providers: [.apt(["libblas-dev"])]),
        .target(name: "TotalSegmentatorCore", dependencies: ["CZlib", .target(name: "CBLAS", condition: .when(platforms: [.linux]))],
                resources: [.process("Resources")], linkerSettings: [.linkedFramework("Accelerate", .when(platforms: [.macOS]))]),
        .executableTarget(name: "TotalSegmentatorRPC", dependencies: ["TotalSegmentatorCore"])
    ],
    swiftLanguageVersions: [.v5]
)
