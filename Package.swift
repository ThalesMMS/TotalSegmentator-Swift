// swift-tools-version: 5.9

//
//  Package.swift
//  TotalSegmentator
//
//  Declares the TotalSegmentator package products, dependencies, and build targets.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import PackageDescription

let package = Package(
    name: "TotalSegmentatorSwift",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "TotalSegmentatorCore", targets: ["TotalSegmentatorCore"])
    ],
    targets: [
        .systemLibrary(name: "CZlib", pkgConfig: "zlib", providers: [.apt(["zlib1g-dev"]), .brew(["zlib"])]),
        .target(name: "TotalSegmentatorCore", dependencies: [.target(name: "CZlib", condition: .when(platforms: [.linux]))],
                resources: [.process("Resources")]),
        .testTarget(name: "CompactPipelineTests", dependencies: ["TotalSegmentatorCore"])
    ],
    swiftLanguageVersions: [.v5]
)
