// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "TotalSegmentatorSwift",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "TotalSegmentatorCore", targets: ["TotalSegmentatorCore"]),
        .executable(name: "ts-swift", targets: ["TotalSegmentatorRPC"])
    ],
    targets: [
        .systemLibrary(name: "CZlib", pkgConfig: "zlib", providers: [.apt(["zlib1g-dev"]), .brew(["zlib"])]),
        .systemLibrary(name: "CBLAS", pkgConfig: "blas", providers: [.apt(["libblas-dev"])]),
        .target(name: "TotalSegmentatorCore", dependencies: [.target(name: "CZlib", condition: .when(platforms: [.linux])), .target(name: "CBLAS", condition: .when(platforms: [.linux]))],
                resources: [.process("Resources")], linkerSettings: [.linkedFramework("Accelerate", .when(platforms: [.macOS, .iOS]))]),
        .executableTarget(name: "TotalSegmentatorRPC", dependencies: ["TotalSegmentatorCore"]),
        .testTarget(name: "CompactPipelineTests", dependencies: ["TotalSegmentatorCore"])
    ],
    swiftLanguageVersions: [.v5]
)
