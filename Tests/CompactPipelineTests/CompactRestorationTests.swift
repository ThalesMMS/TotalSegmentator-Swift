//
//  CompactRestorationTests.swift
//  CompactPipelineTests
//
//  Tests label restoration across cropping, LPS orientation, nearest-neighbor resampling, and
//  UInt16 output.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import XCTest
@testable import TotalSegmentatorCore

final class CompactRestorationTests: XCTestCase {
    func testCropAndLPSOrientationRestoreOnlyOriginalVoxels() throws {
        let original = try VolumeDimensions([4, 3, 2])
        let crop = try VolumeDimensions([2, 2, 1])
        let affine = try Affine([-3, 0, 0, 9, 0, -3, 0, 6, 0, 0, 3, 0, 0, 0, 0, 1])
        let image = try FloatVolume(dimensions: crop, affine: .identity, samples: [1, 1, 1, 1])
        let prepared = CompactPreparedVolume(image: image, originalDimensions: original, originalAffine: affine,
            canonicalDimensions: original, workingDimensions: original, workingAffine: .identity, cropOriginXYZ: [1, 1, 1])
        let result = try CompactLabelRestoration.restore([1, 2, 3, 4], prepared: prepared,
                                                        labels: [1: "a", 2: "b", 3: "c", 4: "d"])
        var expected = [Int](repeating: 0, count: original.count)
        expected[original.index(x: 2, y: 1, z: 1)] = 1
        expected[original.index(x: 1, y: 1, z: 1)] = 2
        expected[original.index(x: 2, y: 0, z: 1)] = 3
        expected[original.index(x: 1, y: 0, z: 1)] = 4
        XCTAssertEqual((0..<original.count).map(result.label(at:)), expected)
        XCTAssertEqual(result.affine.values, affine.values)
        XCTAssertEqual(result.payloadByteCount, original.count)
    }

    /// Isis issue #2760: the working grid holds the crop at its origin, and restoring it equals restoring the crop.
    func test_workingLabels_holdTheCropOnTheWholeWorkingGrid() throws {
        let original = try VolumeDimensions([4, 3, 2])
        let crop = try VolumeDimensions([2, 2, 1])
        let affine = try Affine([-3, 0, 0, 9, 0, -3, 0, 6, 0, 0, 3, 0, 0, 0, 0, 1])
        let workingAffine = try Affine([3, 0, 0, 0, 0, 3, 0, 0, 0, 0, 3, 0, 0, 0, 0, 1])
        let image = try FloatVolume(dimensions: crop, affine: .identity, samples: [1, 1, 1, 1])
        let prepared = CompactPreparedVolume(image: image, originalDimensions: original, originalAffine: affine,
            canonicalDimensions: original, workingDimensions: original, workingAffine: workingAffine,
            cropOriginXYZ: [1, 1, 1])
        let names = [1: "a", 2: "b", 3: "c", 4: "d"]
        let working = try CompactLabelRestoration.working([1, 2, 3, 4], prepared: prepared, labels: names)
        XCTAssertEqual(working.labels.dimensions, original)
        XCTAssertEqual(working.labels.affine.values, workingAffine.values)
        var expected = [Int](repeating: 0, count: original.count)
        expected[original.index(x: 1, y: 1, z: 1)] = 1
        expected[original.index(x: 2, y: 1, z: 1)] = 2
        expected[original.index(x: 1, y: 2, z: 1)] = 3
        expected[original.index(x: 2, y: 2, z: 1)] = 4
        XCTAssertEqual((0..<original.count).map(working.labels.label(at:)), expected)
        let direct = try CompactLabelRestoration.restore([1, 2, 3, 4], prepared: prepared, labels: names)
        let restored = try working.restored()
        XCTAssertEqual((0..<original.count).map(restored.label(at:)), (0..<original.count).map(direct.label(at:)))
    }

    func testNearestEndpointZoomAndUInt16Restoration() throws {
        let original = try VolumeDimensions([5, 1, 1]), working = try VolumeDimensions([3, 1, 1])
        let image = try FloatVolume(dimensions: working, affine: .identity, samples: [1, 1, 1])
        let prepared = CompactPreparedVolume(image: image, originalDimensions: original, originalAffine: .identity,
            canonicalDimensions: original, workingDimensions: working, workingAffine: .identity, cropOriginXYZ: [0, 0, 0])
        let result = try CompactLabelRestoration.restore([117, 256, 65535], prepared: prepared,
                                                        labels: [117: "a", 256: "b", 65535: "c"])
        XCTAssertEqual((0..<5).map(result.label(at:)), [117, 256, 256, 65535, 65535])
        XCTAssertEqual(result.payloadByteCount, 10)
    }

    func testFailedPredictionRemovesPrivateScoreFile() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let volume = try FloatVolume(dimensions: VolumeDimensions([2, 2, 2]), affine: .identity,
                                     samples: Array(repeating: 1, count: 8))
        do {
            _ = try await CompactSlidingWindow.predict(volume, patchDHW: [2, 2, 2], stepFraction: 0.5,
                channelLabels: [0, 1], scratchDirectory: directory, predict: { _, _, consume in
                    try await consume(0..<1, Array(repeating: 1, count: 8))
                    throw CancellationError()
                })
            XCTFail("Cancelled prediction must not produce labels")
        } catch is CancellationError {} catch { XCTFail("Unexpected error: \(error)") }
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: directory.path), [])
    }

    func testReferenceHalfAccumulatorPreservesOfficialRoundedTies() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let dimensions = try VolumeDimensions([1, 1, 1])
        for (precision, expected) in [(ScoreAccumulationPrecision.referenceFloat16, 0), (.float32, 1)] {
            let accumulator = try DiskScoreAccumulator(directory: directory, dimensions: dimensions,
                patchDimensions: dimensions, channelCount: 2, importance: [10], precision: precision)
            try await accumulator.beginPatch(originXYZ: [0, 0, 0])
            try await accumulator.add(channels: 0..<2, values: [1.0001, 1.0002])
            try await accumulator.endPatch()
            let labels = try await accumulator.labels(cropOriginXYZ: [0, 0, 0], cropDimensions: dimensions,
                                                      channelLabels: [0, 1])
            XCTAssertEqual(labels, [UInt16(expected)])
        }
    }

    func testExternalCancellationBeforeDiskArgmaxDoesNotReturnLabels() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let token = CancellationToken()
        let volume = try FloatVolume(dimensions: VolumeDimensions([2, 2, 2]), affine: .identity,
                                     samples: Array(repeating: 1, count: 8))
        do {
            _ = try await CompactSlidingWindow.predict(volume, patchDHW: [2, 2, 2], stepFraction: 0.5,
                channelLabels: [0, 1], scratchDirectory: directory, cancellation: token,
                predict: { _, _, consume in try await consume(0..<2, Array(repeating: 1, count: 16)) },
                progress: { _, _ in token.cancel() })
            XCTFail("External cancellation must interrupt disk argmax")
        } catch TSError.cancelled {} catch { XCTFail("Unexpected error: \(error)") }
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: directory.path), [])
    }
}

final class CompactChannelRestorationTests: XCTestCase {
    func test_channelIndices_restoreLikeLabelValues() throws {
        let original = try VolumeDimensions([6, 5, 4]), working = try VolumeDimensions([4, 3, 3])
        let crop = try VolumeDimensions([3, 3, 2])
        let affine = try Affine([-2, 0, 0, 9, 0, 0, 3, 6, 0, -1.5, 0, 0, 0, 0, 0, 1])
        let image = try FloatVolume(dimensions: crop, affine: .identity, samples: [Float](repeating: 1, count: crop.count))
        let prepared = CompactPreparedVolume(image: image, originalDimensions: original, originalAffine: affine,
            canonicalDimensions: try VolumeDimensions([6, 4, 5]), workingDimensions: working,
            workingAffine: .identity, cropOriginXYZ: [1, 0, 1])
        let channels = (0..<crop.count).map { UInt8($0 % 4) }
        let names = [1: "a", 2: "b", 3: "c"]
        let fromChannels = try CompactLabelRestoration.restore(channels: channels, prepared: prepared, labels: names)
        let fromLabels = try CompactLabelRestoration.restore(channels.map(UInt16.init), prepared: prepared, labels: names)
        XCTAssertEqual((0..<original.count).map(fromChannels.label(at:)), (0..<original.count).map(fromLabels.label(at:)))
        XCTAssertTrue((0..<original.count).contains { fromChannels.label(at: $0) != 0 })
    }

    func test_transposedNetworkLabels_returnToTheirCanonicalVoxels() throws {
        let dimensions = try VolumeDimensions([4, 3, 2])
        // Network D, H, W are canonical X, Z, Y; each label encodes its canonical voxel.
        let network = try VolumeDimensions([3, 2, 4])
        var labels = [UInt8](repeating: 0, count: 24)
        for x in 0..<4 { for y in 0..<3 { for z in 0..<2 {
            labels[network.index(x: y, y: z, z: x)] = UInt8(dimensions.index(x: x, y: y, z: z) + 1)
        } } }
        let image = try FloatVolume(dimensions: network, affine: .identity, samples: [Float](repeating: 0, count: 24))
        let prepared = CompactPreparedVolume(image: image, originalDimensions: dimensions, originalAffine: .identity,
            canonicalDimensions: dimensions, workingDimensions: dimensions, workingAffine: .identity,
            cropOriginXYZ: [0, 0, 0], cropDimensions: dimensions, transposeForward: [2, 0, 1])
        let names = Dictionary(uniqueKeysWithValues: (1...24).map { ($0, "\($0)") })
        let result = try CompactLabelRestoration.restore(channels: labels, prepared: prepared, labels: names)
        XCTAssertEqual((0..<24).map(result.label(at:)), Array(1...24))
    }

    func test_scores_resampleLinearlyToTheCropBeforeTheArgmax() throws {
        // Two plan voxels along X become four crop voxels at half-voxel coordinates -0.25, 0.25, 0.75, 1.25.
        let crop = try VolumeDimensions([4, 1, 1])
        let image = try FloatVolume(dimensions: VolumeDimensions([2, 1, 1]), affine: .identity, samples: [0, 0])
        let prepared = CompactPreparedVolume(image: image, originalDimensions: crop, originalAffine: .identity,
            canonicalDimensions: crop, workingDimensions: crop, workingAffine: .identity, cropOriginXYZ: [0, 0, 0],
            cropDimensions: crop,
            scoreResampling: CompactScoreResampling(planShape: [1, 1, 2], separateAxis: nil, order: 1, orderZ: 0))
        // Channels fastest: voxel 0 favors channel 0, voxel 1 channel 1; ties keep the first channel.
        let result = try CompactLabelRestoration.restore(scores: [1, 0, 0, 1], channels: 2, prepared: prepared,
                                                         labels: [1: "a"], roundsToFloat16: true)
        XCTAssertEqual((0..<4).map(result.label(at:)), [0, 0, 1, 1])
        let tie = try CompactLabelRestoration.restore(scores: [1, 1, 0, 2], channels: 2, prepared: prepared,
                                                      labels: [1: "a"], roundsToFloat16: true)
        XCTAssertEqual((0..<4).map(tie.label(at:)), [0, 1, 1, 1])
        XCTAssertThrowsError(try CompactLabelRestoration.restore(channels: [0, 1], prepared: prepared, labels: [1: "a"]))
    }
}
