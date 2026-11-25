// swift-tools-version: 6.0

//
//  Package.swift
//  TotalSegmentatorMLX
//
//  Declares the TotalSegmentatorMLX package products, dependencies, and build targets.
//
//  Thales Matheus Mendonça Santos — September 2026
//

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
        .package(url: "https://github.com/ml-explore/mlx-swift.git", exact: "0.32.3"),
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
