//
//  ChunkedInferenceTests.swift
//  TotalSegmentatorMLXTests
//
//  Tests Chunked Inference behavior. Covers channel groups match full output and cancellation
//  releases the session.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import TotalSegmentatorMLX
import XCTest

@MainActor
final class ChunkedInferenceTests: XCTestCase {
    private actor Comparison {
        let reference: [Float]
        let outputChannels: Int
        var channels = 0
        var maximumError: Float = 0

        init(reference: [Float], outputChannels: Int) {
            self.reference = reference
            self.outputChannels = outputChannels
        }

        func consume(_ range: Range<Int>, values: [Float]) throws {
            let voxels = reference.count / outputChannels
            guard range.lowerBound == channels, values.count == voxels * range.count else {
                throw MLXSegmentationError.invalidInput("Unexpected channel order or chunk size")
            }
            for voxel in 0..<voxels {
                for (offset, channel) in range.enumerated() {
                    maximumError = max(maximumError, abs(values[voxel * range.count + offset]
                        - reference[voxel * outputChannels + channel]))
                }
            }
            channels = range.upperBound
        }

        func result() -> (channels: Int, error: Float) { (channels, maximumError) }
    }

    func test_channelGroups_matchFullOutputAndCancellationReleasesTheSession() async throws {
        guard let path = ProcessInfo.processInfo.environment["TS_MLX_BUNDLE"] else {
            throw XCTSkip("Set TS_MLX_BUNDLE to the bundled FP16 model on a physical Apple GPU")
        }
        let session = MLXSegmentationSession.shared
        let outputChannels = try MLXModelManifest.read(from: URL(fileURLWithPath: path)).outputChannels
        _ = try await session.load(bundleURL: URL(fileURLWithPath: path),
                                   configuration: .init(precision: .mixedFloat16))
        do {
            let input = (0..<(32 * 32 * 32)).map { sin(Float($0) * 0.013) }
            let reference = try await session.predict(input: input, shape: [1, 32, 32, 32, 1])
            for count in [1, 2, 4, 8, 16] {
                let comparison = Comparison(reference: reference.logits, outputChannels: outputChannels)
                try await session.predictChunks(input: input, shapeDHW: [32, 32, 32],
                                                channelsPerChunk: count) { range, values in
                    try await comparison.consume(range, values: values)
                }
                let result = await comparison.result()
                XCTAssertEqual(result.channels, outputChannels)
                XCTAssertEqual(result.error, 0, "Channel group size: \(count)")
            }
            do {
                try await session.predictChunks(input: input, shapeDHW: [32, 32, 32]) { _, _ in
                    throw CancellationError()
                }
                XCTFail("Cancellation must propagate")
            } catch is CancellationError { }
            let afterCancellation = try await session.predict(input: input, shape: [1, 32, 32, 32, 1])
            XCTAssertEqual(afterCancellation.logits, reference.logits)
            try await session.unload()
            let released = await session.memoryMetrics()
            XCTAssertEqual(released.activeBytes, 0)
            XCTAssertEqual(released.cacheBytes, 0)
        } catch {
            try? await session.unload()
            throw error
        }
    }
}
