//
//  CompactSlidingWindowTests.swift
//  CompactPipelineTests
//
//  Tests patch overlap, channel-chunk validation, Gaussian weights, and temporary-file cleanup.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import XCTest
@testable import TotalSegmentatorCore

final class CompactSlidingWindowTests: XCTestCase {
    func testChunksAndOverlapsPreserveLabelsAndRemoveScratch() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let dimensions = try VolumeDimensions([7, 6, 3])
        let values = (0..<dimensions.count).map { Float($0 % 3 - 1) }
        let input = try FloatVolume(dimensions: dimensions, affine: .identity, samples: values)
        let result = try await CompactSlidingWindow.predict(input, patchDHW: [4, 4, 4], stepFraction: 0.5,
                                                            channelLabels: [0, 11, 14], scratchDirectory: directory) {
            input, _, consume in
            try await consume(0..<2, input.flatMap { [Float(0), $0] })
            try await consume(2..<3, input.map { -$0 })
        }
        XCTAssertEqual(result, values.map { $0 == 0 ? UInt16(0) : ($0 > 0 ? 11 : 14) })
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: directory.path), [])
    }

    func testRejectsMissingAndDuplicateChannelChunks() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let dimensions = try VolumeDimensions([2, 2, 2])
        let scores = try DiskScoreAccumulator(directory: directory, dimensions: dimensions,
                                              patchDimensions: dimensions, channelCount: 2,
                                              importance: [Float](repeating: 1, count: 8), scratchBytes: 16)
        try await scores.beginPatch(originXYZ: [0, 0, 0])
        try await scores.add(channels: 0..<1, values: [Float](repeating: 1, count: 8))
        do { try await scores.endPatch(); XCTFail("Missing channels were accepted") } catch {}
        do {
            try await scores.add(channels: 0..<1, values: [Float](repeating: 1, count: 8))
            XCTFail("Duplicate channels were accepted")
        } catch {}
        try await scores.add(channels: 1..<2, values: [Float](repeating: 1, count: 8))
        try await scores.endPatch()
        let labels = try await scores.labels(cropOriginXYZ: [0, 0, 0], cropDimensions: dimensions, channelLabels: [0, 1])
        XCTAssertEqual(labels, [UInt16](repeating: 0, count: 8), "First channel must win ties")
    }

    func testGaussianIsPositiveSymmetricAroundIntegerCenter() throws {
        let shape = try VolumeDimensions([16, 16, 16])
        let map = CompactSlidingWindow.gaussian(shape)
        XCTAssertEqual(map.max(), 10)
        XCTAssertTrue(map.allSatisfy { $0 > 0 && $0.isFinite })
        XCTAssertEqual(map[shape.index(x: 7, y: 8, z: 8)], map[shape.index(x: 9, y: 8, z: 8)])
    }
}
