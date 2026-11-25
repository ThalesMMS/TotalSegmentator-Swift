//
//  CompactPartCombinationTests.swift
//  CompactPipelineTests
//
//  Parts of a task combine as upstream's lookup table and `np.copyto(..., where=mapped != 0)` (IsiX
//  issue #2759).
//
//  Thales Matheus Mendonça Santos — September 2026
//

import XCTest
@testable import TotalSegmentatorCore

/// Parts of a task combine as upstream's lookup table and `np.copyto(..., where=mapped != 0)` (Isis issue #2759).
final class CompactPartCombinationTests: XCTestCase {
    private let dimensions = try! VolumeDimensions([4, 1, 1])

    private func part(_ values: [UInt8]) throws -> LabelVolume {
        try LabelVolume(dimensions: dimensions, affine: .identity, labels: [1: "a", 2: "b", 3: "c"],
                        storage: .uint8(values))
    }

    func test_laterPartsOverwriteOnlyWhereTheyPredict_andUnmappedLabelsAreDropped() throws {
        var combination = CompactPartCombination(dimensions: dimensions, affine: .identity, largestLabel: 30)
        try combination.add(try part([1, 2, 0, 3]), finalLabels: [1: 10, 2: 11])
        // The second part predicts nothing on voxel 0, a mapped label on voxel 1 and an unmapped one on voxel 3.
        try combination.add(try part([0, 1, 2, 3]), finalLabels: [1: 20, 2: 21])
        let result = try combination.volume(labels: [10: "x", 11: "y", 20: "z", 21: "w"])
        XCTAssertEqual((0..<4).map(result.label(at:)), [10, 20, 21, 0])
    }

    func test_largeFinalLabelsUseSixteenBits() throws {
        var combination = CompactPartCombination(dimensions: dimensions, affine: .identity, largestLabel: 300)
        try combination.add(try part([1, 0, 0, 0]), finalLabels: [1: 300])
        let result = try combination.volume(labels: [300: "x"])
        XCTAssertEqual(result.label(at: 0), 300)
        XCTAssertEqual(result.payloadByteCount, 8)
        var small = CompactPartCombination(dimensions: dimensions, affine: .identity, largestLabel: 255)
        XCTAssertThrowsError(try small.add(try part([1, 0, 0, 0]), finalLabels: [1: 300]))
        XCTAssertThrowsError(try small.add(try LabelVolume(dimensions: VolumeDimensions([2, 1, 1]), affine: .identity,
                                                            labels: [1: "a"], storage: .uint8([1, 0])),
                                           finalLabels: [1: 1]))
    }

    func test_keeping_setsStructuresOutsideTheSubsetToBackground() throws {
        // `--roi_subset` keeps only the requested structures of the combined result (TotalSegmentator-Swift #18).
        let dimensions = try VolumeDimensions([4, 1, 1])
        let volume = try LabelVolume(dimensions: dimensions, affine: Affine.identity,
                                     labels: [1: "spleen", 5: "liver", 300: "sacrum"],
                                     storage: .uint16([1, 5, 300, 0]))
        let kept = try volume.keeping(names: ["spleen", "sacrum"])
        XCTAssertEqual(kept.labels, [1: "spleen", 300: "sacrum"])
        XCTAssertEqual((0..<4).map(kept.label(at:)), [1, 0, 300, 0])
    }
}
