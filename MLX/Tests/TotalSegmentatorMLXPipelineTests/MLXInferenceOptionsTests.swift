//
//  MLXInferenceOptionsTests.swift
//  TotalSegmentatorMLXPipelineTests
//
//  Tests MLX Inference Options behavior. Covers original and smaller blocks preserve the trained
//  dimensions, invalid dimensions or channels are rejected before inference, scaled blocks fit
//  every network.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import TotalSegmentatorMLXPipeline
import XCTest

final class MLXInferenceOptionsTests: XCTestCase {
    func test_originalAndSmallerBlocks_preserveTheTrainedDimensions() throws {
        let trained = [112, 112, 128]
        XCTAssertEqual(try MLXInferenceOptions().resolvedPatchSize(trainedPatchSize: trained, downsampling: [16, 16, 16]), trained)
        for side in [80, 96] {
            let shape = [side, side, side]
            for channels in [1, 2, 4, 8, 16] {
                XCTAssertEqual(try MLXInferenceOptions(patchSize: shape, channelsPerGroup: channels)
                    .resolvedPatchSize(trainedPatchSize: trained, downsampling: [16, 16, 16]), shape)
            }
        }
    }

    func test_invalidDimensionsOrChannels_areRejectedBeforeInference() {
        for shape in [[], [96, 96], [0, 96, 96], [-16, 96, 96], [95, 96, 96], [128, 128, 128]] {
            XCTAssertThrowsError(try MLXInferenceOptions(patchSize: shape)
                .resolvedPatchSize(trainedPatchSize: [112, 112, 128], downsampling: [16, 16, 16]))
        }
        for channels in [0, -1, 17] {
            XCTAssertThrowsError(try MLXInferenceOptions(channelsPerGroup: channels)
                .resolvedPatchSize(trainedPatchSize: [112, 112, 128], downsampling: [16, 16, 16]))
        }
    }

    /// Issue #2790: a smaller block is a share of each network's own block. A fixed 80-voxel cube fits neither
    /// the cerebral_bleed network's 24 × 256 × 256 block nor its multiples of 4 × 64 × 64.
    func test_scaledBlocks_fitEveryNetwork() throws {
        let trained = [24, 256, 256], downsampling = [4, 64, 64]
        XCTAssertThrowsError(try MLXInferenceOptions(patchSize: [80, 80, 80])
            .resolvedPatchSize(trainedPatchSize: trained, downsampling: downsampling))
        XCTAssertEqual(try MLXInferenceOptions(patchScale: 0.75)
            .resolvedPatchSize(trainedPatchSize: trained, downsampling: downsampling), [16, 192, 192])
        XCTAssertEqual(try MLXInferenceOptions(patchScale: 0.625)
            .resolvedPatchSize(trainedPatchSize: trained, downsampling: downsampling), [12, 128, 128])
        XCTAssertEqual(try MLXInferenceOptions(patchScale: 0.625)
            .resolvedPatchSize(trainedPatchSize: [112, 112, 128], downsampling: [16, 16, 16]), [64, 64, 80])
        // Never below one multiple of the network.
        XCTAssertEqual(try MLXInferenceOptions(patchScale: 0.01)
            .resolvedPatchSize(trainedPatchSize: trained, downsampling: downsampling), [4, 64, 64])
    }

    func test_blocks_followTheNetworksOwnDownsampling() throws {
        // Dataset552 halves depth once less than height and width, so its blocks are multiples of 16 × 32 × 32.
        let trained = [64, 192, 160]
        XCTAssertEqual(try MLXInferenceOptions(patchSize: [48, 160, 128])
            .resolvedPatchSize(trainedPatchSize: trained, downsampling: [16, 32, 32]), [48, 160, 128])
        XCTAssertThrowsError(try MLXInferenceOptions(patchSize: [48, 144, 128])
            .resolvedPatchSize(trainedPatchSize: trained, downsampling: [16, 32, 32]))
    }
}
