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
