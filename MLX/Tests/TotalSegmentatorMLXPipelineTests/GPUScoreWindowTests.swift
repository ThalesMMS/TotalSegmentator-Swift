//
//  GPUScoreWindowTests.swift
//  TotalSegmentatorMLXPipelineTests
//
//  The GPU window must reproduce the disk accumulator's Float16 rounding and first-maximum argmax
//  exactly, including padding and circular Z slots.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import TotalSegmentatorCore
import TotalSegmentatorMLX
import XCTest

/// The GPU window must reproduce the disk accumulator's Float16 rounding and
/// first-maximum argmax exactly, including padding and circular Z slots.
final class GPUScoreWindowTests: XCTestCase {
    func test_gpuWindow_matchesDiskAccumulatorLabels() async throws {
        guard let path = ProcessInfo.processInfo.environment["TS_MLX_BUNDLE"] else {
            throw XCTSkip("Set TS_MLX_BUNDLE to the bundled FP16 model on a physical Apple GPU")
        }
        let session = MLXSegmentationSession.shared
        _ = try await session.load(bundleURL: URL(fileURLWithPath: path),
                                   configuration: .init(precision: .mixedFloat16))
        do {
            // Y is shorter than the patch (padding); Z needs two origins, so the
            // second patch wraps around the circular window.
            let dimensions = try VolumeDimensions([70, 20, 45])
            let samples = (0..<dimensions.count).map { index -> Float in
                let x = index % 70, y = (index / 70) % 20, z = index / 1400
                return Float(sin(Double(x) * 0.21) + cos(Double(y) * 0.37) * 0.8 + sin(Double(z) * 0.13) * 1.3)
            }
            let volume = try FloatVolume(dimensions: dimensions, affine: .identity, samples: samples)
            let patch = [32, 32, 32]
            let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("gpu-window-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: scratch) }
            let expected = try await CompactSlidingWindow.predict(volume, patchDHW: patch, stepFraction: 0.5,
                channelLabels: Array(0..<118), scratchDirectory: scratch, accumulation: .referenceFloat16,
                predict: { input, shape, consume in
                    try await session.predictChunks(input: input, shapeDHW: shape, channelsPerChunk: 4) { range, values in
                        try await consume(range, values)
                    }
                })
            let geometry = try CompactWindowGeometry(input: dimensions, patchDHW: patch, stepFraction: 0.5)
            XCTAssertEqual(geometry.padded.xyz, [70, 32, 45])
            XCTAssertEqual(geometry.startsDHW[0], [0, 13])
            let plan = try MLXSlidingWindowPlan(inputXYZ: dimensions.xyz, paddedXYZ: geometry.padded.xyz,
                                                beforeXYZ: geometry.beforeXYZ, patchDHW: patch,
                                                startsDHW: geometry.startsDHW,
                                                importance: CompactSlidingWindow.gaussian(geometry.patch),
                                                roundsToFloat16: true)
            for channelsPerChunk in [5, 16] {
                let actual = try await session.segment(volume: samples, plan: plan, channelsPerChunk: channelsPerChunk)
                XCTAssertEqual(actual.map(UInt16.init), expected, "Channels per chunk: \(channelsPerChunk)")
            }
            // The scores a host resamples are the window's rounded normalized scores (Isis issue #2756).
            let scores = try await session.segmentScores(volume: samples, plan: plan, channelsPerChunk: 16)
            XCTAssertEqual(scores.count, dimensions.count * 118)
            XCTAssertTrue(scores.allSatisfy { Float(Float16($0)) == $0 })
            let firstMaxima = (0..<dimensions.count).map { voxel -> UInt16 in
                let values = scores[voxel * 118 ..< (voxel + 1) * 118]
                return UInt16(values.firstIndex(of: values.max()!)! - voxel * 118)
            }
            XCTAssertEqual(firstMaxima, expected)
            try await session.unload()
            let released = await session.memoryMetrics()
            XCTAssertEqual(released.activeBytes, 0)
        } catch {
            try? await session.unload()
            throw error
        }
    }

    func test_plan_rejectsGapsBetweenOrigins() throws {
        XCTAssertThrowsError(try MLXSlidingWindowPlan(inputXYZ: [64, 32, 32], paddedXYZ: [64, 32, 32],
            beforeXYZ: [0, 0, 0], patchDHW: [32, 32, 16], startsDHW: [[0], [0], [0, 48]],
            importance: [Float](repeating: 1, count: 32 * 32 * 16), roundsToFloat16: true))
    }
}
