//
//  MLXAdmissionEstimateTests.swift
//  TotalSegmentatorMLXPipelineTests
//
//  The panel warns before a run that may not fit this process's memory (IsiX issues #2506, #2761).
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import TotalSegmentatorCore
@testable import TotalSegmentatorMLXPipeline
import XCTest

/// The panel warns before a run that may not fit this process's memory (Isis issues #2506, #2761).
final class MLXAdmissionEstimateTests: XCTestCase {
    /// The Dataset297 bundle included with Isis, or `TS_MLX_BUNDLE`.
    private func bundle() throws -> URL {
        let url = ProcessInfo.processInfo.environment["TS_MLX_BUNDLE"].map { URL(fileURLWithPath: $0) }
            ?? URL(fileURLWithPath: #filePath).deletingLastPathComponent()
                .appendingPathComponent("../../../../Packages/Binaries/TotalSegmentator/total-fast-fp16").standardizedFileURL
        guard FileManager.default.fileExists(atPath: url.appendingPathComponent("mlx-manifest.json").path) else {
            throw XCTSkip("Set TS_MLX_BUNDLE to a v2 Dataset297 bundle")
        }
        return url
    }

    /// Converted FP16 bundles outside Git, as `<dataset>-float16`.
    private func bundlesRoot() throws -> URL {
        guard let root = ProcessInfo.processInfo.environment["TS_MLX_BUNDLES_ROOT"] else {
            throw XCTSkip("Set TS_MLX_BUNDLES_ROOT to the converted v2 bundles")
        }
        return URL(fileURLWithPath: root, isDirectory: true)
    }

    private func estimate(_ dimensions: [Int], _ spacing: [Double], task: String = "total",
                          profile: TaskCatalog.ProfileName = .fast, root: URL? = nil,
                          reusedRegionDataset: Int? = nil, smallBlobs: Double? = nil,
                          options: MLXInferenceOptions = .init()) throws -> Int {
        let included = try bundle()
        return try MLXPresetPipeline.estimatedAdmissionBytes(
            dimensionsXYZ: dimensions, spacingXYZ: spacing, task: task, profile: profile,
            catalog: TaskCatalog.bundled(), bundle: { dataset in
                if dataset == 297 { return included }
                guard let root else { throw TSError.invalid("No bundle for dataset \(dataset)") }
                return root.appendingPathComponent("\(dataset)-float16", isDirectory: true)
            }, reusedRegionDataset: reusedRegionDataset, smallBlobCubicMillimeters: smallBlobs, options: options)
    }

    func test_estimate_growsWithTheVolumeAndIncludesTheReserve() throws {
        let head = try estimate([512, 512, 234], [0.5, 0.5, 1])
        let wholeBody = try estimate([512, 512, 1203], [0.98, 0.98, 1.5])
        let smallBlock = try estimate([512, 512, 1203], [0.98, 0.98, 1.5],
                                      options: MLXInferenceOptions(patchSize: [80, 80, 80]))
        XCTAssertGreaterThan(head, MLXVolumePipeline.reserveBytes)
        XCTAssertGreaterThan(wholeBody, head)
        XCTAssertLessThan(smallBlock, wholeBody, "a smaller 3D block needs less memory")
        XCTAssertLessThan(wholeBody, 6 * 1_073_741_824, "a whole-body CT fits the phone's increased memory limit")
    }

    func test_estimate_rejectsIncompleteGeometry() throws {
        XCTAssertThrowsError(try estimate([512, 512], [1, 1]))
        XCTAssertThrowsError(try estimate([512, 512, 10], [1, 0, 1]))
    }

    /// Issues #2767, #2768: a profile that failed the equivalence against upstream is refused with its reason.
    func test_profileThatFailedTheEquivalence_isRefusedWithItsReason() throws {
        // Without the bundle the estimate skips; that skip must not count as the refusal.
        _ = try bundle()
        XCTAssertThrowsError(try estimate([512, 512, 234], [0.5, 0.5, 1], profile: .fastest)) { error in
            XCTAssertTrue("\(error)".contains("not equivalent to upstream"), "\(error)")
        }
    }

    /// Issue #2761: the network's part follows the encoder's width per block voxel, so a first stride that keeps
    /// the depth, as in the anisotropic networks, costs more for the same block.
    func test_budget_followsTheArchitecture() throws {
        let geometry = try CompactWindowGeometry(input: VolumeDimensions([128, 128, 128]), patchDHW: [64, 64, 64],
                                                 stepFraction: 0.5)
        func budget(_ channels: Double, float16: Bool = true) throws -> MLXMemoryBudget {
            MLXMemoryBudget(geometry: geometry, input: try VolumeDimensions([128, 128, 128]),
                            originalVoxelCount: 1 << 21, workingVoxelCount: 1 << 21, weightsBytes: 0,
                            encoderChannelsPerVoxel: channels, channels: 2, channelsPerGroup: 2,
                            float16Network: float16, float16Scores: true)
        }
        let isotropic = try budget(42.578125), anisotropic = try budget(53.2)
        let blockVoxels = 64 * 64 * 64
        XCTAssertEqual(isotropic.patchBytes - (try budget(0)).patchBytes, blockVoxels * 301,
                       "about 300 B per block voxel for the Dataset297 network")
        XCTAssertGreaterThan(anisotropic.patchBytes, isotropic.patchBytes)
        XCTAssertGreaterThan(try budget(42.578125, float16: false).patchBytes, isotropic.patchBytes)
    }

    /// Converted 775 (anisotropic outer spacing) and 315 (`resample: null`) bundles, outside Git.
    func test_estimate_coversAnisotropicAndPlanResampledBundles() throws {
        let root = try bundlesRoot()
        let axial = try estimate([512, 512, 120], [0.5, 0.5, 2], task: "head_glands_cavities", profile: .standard,
                                 root: root)
        let sagittal = try estimate([120, 512, 512], [2, 0.5, 0.5], task: "head_glands_cavities", profile: .standard,
                                    root: root)
        XCTAssertEqual(axial, sagittal, "the acquisition plane of the series is unknown before preparation")
        let native = try estimate([512, 512, 300], [0.7, 0.7, 1], task: "pleural_pericard_effusion",
                                  profile: .standard, root: root)
        let coarse = try estimate([512, 512, 300], [0.7, 0.7, 1.5], task: "pleural_pericard_effusion",
                                  profile: .standard, root: root)
        XCTAssertGreaterThan(native, MLXVolumePipeline.reserveBytes)
        XCTAssertGreaterThan(coarse, native, "a longer extent resamples to a larger plan grid")
    }

    /// Issue #2761: a preset holds the region's labels while its model runs, the combined parts while the next
    /// part runs, and the restored labels while the refinement model runs; a saved region skips its model.
    func test_presetEstimate_addsWhatTheRunHoldsBetweenModels() throws {
        let root = try bundlesRoot()
        let dimensions = [512, 512, 600], spacing = [0.8, 0.8, 1.5]
        let labels = 2 * dimensions.reduce(1, *)
        let crop = try estimate(dimensions, spacing)
        let cropping = try estimate(dimensions, spacing, task: "kidney_cysts", profile: .standard, root: root)
        let own = try MLXVolumePipeline.estimate(dimensionsXYZ: dimensions, spacingXYZ: spacing,
                                                 bundleURL: root.appendingPathComponent("789-float16"),
                                                 options: .init())
        XCTAssertEqual(cropping, max(crop, own.peakBytes + labels + MLXVolumePipeline.reserveBytes,
                                     16 * own.workingVoxelCount + labels + MLXVolumePipeline.reserveBytes))
        let reused = try estimate(dimensions, spacing, task: "kidney_cysts", profile: .standard, root: root,
                                  reusedRegionDataset: 297)
        XCTAssertLessThanOrEqual(reused, cropping)

        let parts = try estimate(dimensions, spacing, task: "total", profile: .standard, root: root)
        let firstPart = try MLXVolumePipeline.estimate(dimensionsXYZ: dimensions, spacingXYZ: spacing,
                                                       bundleURL: root.appendingPathComponent("291-float16"),
                                                       options: .init())
        XCTAssertGreaterThanOrEqual(parts, firstPart.peakBytes + 2 * firstPart.workingVoxelCount
                                    + MLXVolumePipeline.reserveBytes)
        let blobs = try estimate(dimensions, spacing, task: "total", profile: .standard, root: root, smallBlobs: 200)
        XCTAssertGreaterThanOrEqual(blobs, 16 * firstPart.workingVoxelCount + MLXVolumePipeline.reserveBytes)

        let refined = try estimate(dimensions, spacing, task: "vertebrae_pp_refined", profile: .standard, root: root)
        let bodies = try MLXVolumePipeline.estimate(dimensionsXYZ: dimensions, spacingXYZ: spacing,
                                                    bundleURL: root.appendingPathComponent("305-float16"),
                                                    options: .init())
        XCTAssertGreaterThanOrEqual(refined, labels + bodies.peakBytes + MLXVolumePipeline.reserveBytes)
    }

    /// Issue #2761: the estimate bounds every peak of the Mac measurement table
    /// (`validation/mlx/memory/2761-mac.json`); the device table is checked in the same way by hand.
    func test_estimate_boundsEveryMeasuredPeak() throws {
        let root = try bundlesRoot()
        let table = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("../../../validation/mlx/memory/2761-mac.json").standardizedFileURL
        let runs = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: table)) as? [String: Any])["runs"]
            as? [[String: Any]]
        for run in try XCTUnwrap(runs) {
            let name = try XCTUnwrap(run["run"] as? String)
            let ensemble = name.hasPrefix("ensemble")
            let estimate = try MLXPresetPipeline.estimatedAdmissionBytes(
                dimensionsXYZ: try XCTUnwrap(run["shapeXYZ"] as? [Int]),
                spacingXYZ: try XCTUnwrap(run["spacingXYZ"] as? [Double]),
                task: try XCTUnwrap(run["task"] as? String),
                profile: try XCTUnwrap(TaskCatalog.ProfileName(rawValue: try XCTUnwrap(run["profile"] as? String))),
                catalog: TaskCatalog.bundled(), bundle: { dataset in
                    root.appendingPathComponent(ensemble ? "\(dataset)-ensemble" : "\(dataset)-float16")
                })
            let measured = try XCTUnwrap(run["measuredPeakAboveBaselineMiB"] as? Int)
            XCTAssertGreaterThanOrEqual(estimate - MLXVolumePipeline.reserveBytes, measured * 1_048_576, name)
        }
    }
}
