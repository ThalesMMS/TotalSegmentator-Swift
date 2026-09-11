// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "TotalSegmentatorMLX",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "TotalSegmentatorMLX", targets: ["TotalSegmentatorMLX"]),
        .library(name: "TotalSegmentatorMLXPipeline", targets: ["TotalSegmentatorMLXPipeline"]),
        .executable(name: "ts-mlx-validate", targets: ["TSMLXValidate"]),
        .executable(name: "ts-mlx-volume-validate", targets: ["TSMLXVolumeValidate"])
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift.git", revision: "ab924c82ead3b970caaa1c0ac11171de23f0305a"),
        .package(path: "..")
    ],
    targets: [
        .target(name: "TotalSegmentatorMLX", dependencies: [.product(name: "MLX", package: "mlx-swift")]),
        .target(name: "TotalSegmentatorMLXPipeline", dependencies: ["TotalSegmentatorMLX", .product(name: "TotalSegmentatorCore", package: "TotalSegmentator-Swift")]),
        .executableTarget(name: "TSMLXValidate", dependencies: ["TotalSegmentatorMLX"]),
        .executableTarget(name: "TSMLXVolumeValidate", dependencies: ["TotalSegmentatorMLXPipeline", .product(name: "TotalSegmentatorCore", package: "TotalSegmentator-Swift")]),
        .testTarget(name: "TotalSegmentatorMLXTests", dependencies: ["TotalSegmentatorMLX"]),
        .testTarget(name: "TotalSegmentatorMLXPipelineTests", dependencies: ["TotalSegmentatorMLXPipeline", "TotalSegmentatorMLX", .product(name: "TotalSegmentatorCore", package: "TotalSegmentator-Swift")])
    ],
    swiftLanguageModes: [.v6]
)
