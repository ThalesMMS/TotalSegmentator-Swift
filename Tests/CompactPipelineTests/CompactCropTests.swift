//
//  CompactCropTests.swift
//  CompactPipelineTests
//
//  TotalSegmentator's crop to the crop model's region and its undo (IsiX issue #2757).
//
//  Thales Matheus Mendonça Santos — September 2026
//

import XCTest
@testable import TotalSegmentatorCore

/// TotalSegmentator's crop to the crop model's region and its undo (Isis issue #2757).
final class CompactCropTests: XCTestCase {
    private func mask(_ dimensions: VolumeDimensions, affine: Affine, voxels: [[Int]: UInt8]) throws -> LabelVolume {
        var values = [UInt8](repeating: 0, count: dimensions.count)
        for (voxel, label) in voxels { values[dimensions.index(x: voxel[0], y: voxel[1], z: voxel[2])] = label }
        return try LabelVolume(dimensions: dimensions, affine: affine, labels: [1: "a", 2: "b", 3: "c"],
                               storage: .uint8(values))
    }

    func test_box_growsTheSelectedLabelsByTheMarginInVoxelsAndStopsAtTheImage() throws {
        // Spacing 0.7 × 2 × 5 mm: 20 mm is int(28.57) = 28, 10 and 4 voxels.
        let dimensions = try VolumeDimensions([100, 30, 20])
        let affine = try Affine([-0.7, 0, 0, 10, 0, -2, 0, 20, 0, 0, 5, 30, 0, 0, 0, 1])
        let labels = try mask(dimensions, affine: affine, voxels: [[50, 12, 6]: 1, [60, 14, 9]: 2, [0, 0, 0]: 3])
        let box = try XCTUnwrap(CompactCrop.around(labels, labels: [1, 2], marginMillimeters: [20, 20, 20]))
        XCTAssertEqual(box.lower, [22, 2, 2])
        XCTAssertEqual(box.upper, [89, 25, 14])
        let wide = try XCTUnwrap(CompactCrop.around(labels, labels: [1], marginMillimeters: [100, 100, 100]))
        XCTAssertEqual(wide.lower, [0, 0, 0])
        XCTAssertEqual(wide.upper, [100, 30, 20])
        XCTAssertNil(try CompactCrop.around(labels, labels: [], marginMillimeters: [20, 20, 20]))
        let absent = try mask(dimensions, affine: affine, voxels: [[5, 5, 5]: 3])
        XCTAssertNil(try CompactCrop.around(absent, labels: [1, 2], marginMillimeters: [20, 20, 20]))
    }

    func test_croppedView_castsToInt32AndMovesTheOrigin() throws {
        let dimensions = try VolumeDimensions([4, 3, 2])
        let affine = try Affine([2, 0, 0, 10, 0, 3, 0, 20, 0, 0, 4, 30, 0, 0, 0, 1])
        // Stored Int16 with a fractional slope per plane.
        let stored = (0..<24).map { Int16($0 * 10 - 100) }
        let samples = ScalarSampleBuffer(data: stored.withUnsafeBytes { Data($0) }, format: .int16,
                                         slopes: [1.25, 1.25], intercepts: [-0.5, 0.3])
        let direct = try ScalarVolumeView(dimensions: dimensions, affine: affine, samples: samples)
        let closure = try ScalarVolumeView(dimensions: dimensions, affine: affine) { x, y, z in
            samples.value(offset: dimensions.index(x: x, y: y, z: z), plane: z)
        }
        let crop = try CompactCrop(lower: [1, 1, 1], upper: [4, 3, 2])
        for view in [try direct.cropped(crop), try closure.cropped(crop)] {
            XCTAssertEqual(view.dimensions.xyz, [3, 2, 1])
            XCTAssertEqual(view.affine.transform([0, 0, 0]), [12, 23, 34])
            // Stored 70 at (1, 1, 1): 70 × 1.25 + 0.3 = 87.8 → 87.
            XCTAssertEqual(view[0, 0, 0], 87)
            XCTAssertEqual(view[2, 1, 0], Double(Int((Double(stored[23]) * 1.25 + 0.3))))
        }
        // The direct tables keep the cast through reorientation and resampling.
        let target = try VolumeDimensions([5, 3, 2])
        XCTAssertEqual(try CompactPreprocessing.linearResample(direct.cropped(crop).canonical(), dimensions: target),
                       try CompactPreprocessing.linearResample(closure.cropped(crop).canonical(), dimensions: target))
        XCTAssertEqual(ScalarVolumeView.int32(-12.9), -12)
        XCTAssertTrue(ScalarVolumeView.int32(3e9).isNaN)
    }

    func test_uncropped_pastesTheLabelsIntoTheOriginalGrid() throws {
        let original = try VolumeDimensions([4, 3, 2])
        let crop = try CompactCrop(lower: [1, 1, 1], upper: [3, 3, 2])
        let affine = try Affine([2, 0, 0, 10, 0, 3, 0, 20, 0, 0, 4, 30, 0, 0, 0, 1])
        let labels = try LabelVolume(dimensions: crop.dimensions, affine: affine.shifted(voxels: crop.lower),
                                     labels: [1: "a"], storage: .uint16([1, 0, 0, 1]))
        let result = try labels.uncropped(crop, into: original, affine: affine)
        XCTAssertEqual(result.affine.values, affine.values)
        let expected = (0..<original.count).map { index -> Int in
            [original.index(x: 1, y: 1, z: 1), original.index(x: 2, y: 2, z: 1)].contains(index) ? 1 : 0
        }
        XCTAssertEqual((0..<original.count).map(result.label(at:)), expected)
        XCTAssertThrowsError(try labels.uncropped(try CompactCrop(lower: [3, 2, 1], upper: [5, 4, 2]),
                                                  into: original, affine: affine))
    }
}
