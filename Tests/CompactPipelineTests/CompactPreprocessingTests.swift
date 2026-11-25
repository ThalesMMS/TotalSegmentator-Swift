//
//  CompactPreprocessingTests.swift
//  CompactPipelineTests
//
//  Tests Compact Preprocessing behavior. Covers prepare uses crop ct normalization and preserves
//  geometry, pairwise sum matches numpy float32, reduction runs follow numpy buffered rows.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import XCTest
@testable import TotalSegmentatorCore

final class CompactPreprocessingTests: XCTestCase {
    func testPrepareUsesCropCTNormalizationAndPreservesGeometry() throws {
        let planJSON = """
        {"spacing":[3,3,3],"transpose_forward":[0,1,2],"patch_size":[16,16,16],
        "normalizations":[{"scheme":"CTNormalization","use_mask":false,"mean":0,"std":10,"lower":-100,"upper":100}],
        "data_resampling":{"order":3,"order_z":0,"separate_z":"auto","anisotropy_threshold":3},
        "logits_resampling":{"order":1,"order_z":0,"separate_z":"auto","anisotropy_threshold":3},
        "mirror_axes":[],"step_fraction":0.5,"gaussian":true}
        """
        let plan = try JSONDecoder().decode(PreprocessingPlan.self, from: Data(planJSON.utf8))
        let affine = try Affine([3,0,0,10, 0,3,0,20, 0,0,3,30, 0,0,0,1])
        let image = try FloatVolume(dimensions: VolumeDimensions([3,1,1]), affine: affine, samples: [0,50,0])
        let prepared = try CompactPreprocessing.prepare(image.view, plan: plan, outerSpacing: [3,3,3])
        XCTAssertEqual(prepared.image.samples, [5])
        XCTAssertEqual(prepared.cropOriginXYZ, [1,0,0])
        XCTAssertEqual(prepared.image.affine.transform([0,0,0]), [13,20,30])
        XCTAssertEqual(prepared.originalDimensions.xyz, [3,1,1])
        XCTAssertNil(prepared.scoreResampling)
    }

    private func plan(_ normalization: String, spacing: [Double] = [3, 3, 3], transpose: [Int] = [0, 1, 2]) throws
        -> PreprocessingPlan {
        let json = """
        {"spacing":\(spacing),"transpose_forward":\(transpose),"patch_size":[16,16,16],
        "normalizations":[\(normalization)],
        "data_resampling":{"order":3,"order_z":0,"separate_z":"auto","anisotropy_threshold":3},
        "logits_resampling":{"order":1,"order_z":0,"separate_z":"auto","anisotropy_threshold":3},
        "mirror_axes":[],"step_fraction":0.5,"gaussian":true}
        """
        return try JSONDecoder().decode(PreprocessingPlan.self, from: Data(json.utf8))
    }

    func test_pairwiseSum_matchesNumpyFloat32() {
        // numpy 2.4: (np.arange(1000, dtype=np.float32) * np.float32(0.37)).sum()
        let values = (0..<1000).map { Float($0) * Float(0.37) }
        XCTAssertEqual(values.withUnsafeBufferPointer { CompactNormalization.pairwiseSum($0.baseAddress!, 1000) },
                       Float(bitPattern: 0x4834_7BC1))
    }

    func test_reductionRuns_followNumpyBufferedRows() throws {
        let parent = try VolumeDimensions([211, 200, 30])
        let rows = CompactNormalization.reductionRuns(crop: try VolumeDimensions([207, 194, 28]), parent: parent)
        XCTAssertEqual(Array(rows.prefix(5)), [39, 39, 39, 39, 38].map { $0 * 207 })
        XCTAssertEqual(rows.count, 5 * 28)
        XCTAssertEqual(CompactNormalization.reductionRuns(crop: try VolumeDimensions([211, 194, 28]), parent: parent),
                       [Int](repeating: 211 * 194, count: 28))
        XCTAssertEqual(CompactNormalization.reductionRuns(crop: try VolumeDimensions([211, 200, 5]), parent: parent),
                       [211 * 200 * 5])
    }

    func test_zScoreWithoutMask_matchesNumpyStatisticsOfTheCropView() throws {
        // numpy 2.4: v = np.zeros((3, 4, 300), np.float32); v[:] = np.arange(300, dtype=np.float32) * np.float32(1.1)
        // c = v[:, 1:3, 5:290]; c.mean() and c.std().
        let parent = try VolumeDimensions([300, 4, 3]), crop = try VolumeDimensions([285, 2, 3])
        var values = (0..<crop.count).map { Float($0 % 285 + 5) * Float(1.1) }
        let settings = try plan(#"{"scheme":"ZScoreNormalization","use_mask":false}"#).normalizations[0]
        try CompactNormalization.normalize(&values, crop: crop, parent: parent, settings: settings, cancellation: nil)
        let mean = Float(bitPattern: 0x4321_B333), std = Float(bitPattern: 0x42B4_FF8A)
        XCTAssertEqual(values[0], (Float(5) * Float(1.1) - mean) / std)
        XCTAssertEqual(values[crop.count - 1], (Float(289) * Float(1.1) - mean) / std)
    }

    func test_zScoreWithMask_normalizesFilledHolesAndLeavesTheBackground() throws {
        // A 3×3×3 shell of ones around a zero hole, inside a zero border.
        let dimensions = try VolumeDimensions([5, 5, 5])
        var samples = [Float](repeating: 0, count: dimensions.count)
        for z in 1...3 { for y in 1...3 { for x in 1...3 where !(x == 2 && y == 2 && z == 2) {
            samples[dimensions.index(x: x, y: y, z: z)] = 1
        } } }
        let image = try FloatVolume(dimensions: dimensions, affine: .identity, samples: samples)
        let masked = try CompactPreprocessing.prepare(
            image.view, plan: plan(#"{"scheme":"ZScoreNormalization","use_mask":true}"#, spacing: [1, 1, 1]),
            outerSpacing: nil)
        // The crop is the shell; the hole joins the mask: 26 ones and one zero.
        XCTAssertEqual(masked.cropDimensions.xyz, [3, 3, 3])
        let mean = Float(26) / 27, std = ((Float(26) * (1 - mean) * (1 - mean) + mean * mean) / 27).squareRoot()
        XCTAssertEqual(masked.image.samples[13], -mean / std, accuracy: 1e-6)
        XCTAssertEqual(masked.image.samples[0], (1 - mean) / std, accuracy: 1e-6)
    }

    func test_nullResamplingPlan_resamplesTheCropAndKeepsItsScoreGeometry() throws {
        // A 2 mm crop of 4×2×2 voxels becomes 8×4×4 on a 1 mm plan; nothing resamples outside nnU-Net.
        let affine = try Affine([2,0,0,10, 0,2,0,20, 0,0,2,30, 0,0,0,1])
        let image = try FloatVolume(dimensions: VolumeDimensions([4, 2, 2]), affine: affine,
                                    samples: (0..<16).map { Float($0 + 1) })
        let prepared = try CompactPreprocessing.prepare(
            image.view, plan: plan(#"{"scheme":"ZScoreNormalization","use_mask":false}"#, spacing: [1, 1, 1]),
            outerSpacing: nil)
        XCTAssertEqual(prepared.workingDimensions.xyz, [4, 2, 2])
        XCTAssertEqual(prepared.cropDimensions.xyz, [4, 2, 2])
        XCTAssertEqual(prepared.image.dimensions.xyz, [8, 4, 4])
        XCTAssertEqual(prepared.scoreResampling?.planShape, [4, 4, 8])
        XCTAssertNil(prepared.scoreResampling?.separateAxis)
        // The first plan voxel is centered a quarter of a crop voxel before the first crop voxel.
        XCTAssertEqual(prepared.image.affine.transform([0, 0, 0]), [9.5, 19.5, 29.5])
        XCTAssertEqual(prepared.image.affine.spacing, [1, 1, 1])
    }

    func test_planTranspose_storesTheNetworkInputInThePlanOrder() throws {
        let image = try FloatVolume(dimensions: VolumeDimensions([4, 3, 2]), affine: .identity,
                                    samples: (0..<24).map { Float($0 + 1) })
        let normalization = #"{"scheme":"CTNormalization","use_mask":false,"mean":0,"std":1,"lower":-100,"upper":100}"#
        let prepared = try CompactPreprocessing.prepare(image.view, plan: plan(normalization, spacing: [1, 1, 1],
                                                                                transpose: [2, 0, 1]),
                                                        outerSpacing: nil)
        // Network D, H, W are canonical X, Z, Y.
        XCTAssertEqual(prepared.image.dimensions.dhw, [4, 2, 3])
        XCTAssertEqual(prepared.transposeForward, [2, 0, 1])
        let network = prepared.image.dimensions
        for x in 0..<4 { for y in 0..<3 { for z in 0..<2 {
            XCTAssertEqual(prepared.image.samples[network.index(x: y, y: z, z: x)], Float(z * 12 + y * 4 + x + 1))
        } } }
        XCTAssertEqual(prepared.image.affine.transform([1, 0, 0]), [0, 1, 0])
    }
}
