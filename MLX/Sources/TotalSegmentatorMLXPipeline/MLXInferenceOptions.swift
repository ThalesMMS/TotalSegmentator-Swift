//
//  MLXInferenceOptions.swift
//  TotalSegmentatorMLXPipeline
//
//  Configures inference patch sizing, channel grouping, and validation of model-compatible
//  dimensions.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import TotalSegmentatorCore

public struct MLXInferenceOptions: Equatable, Sendable {
    public let patchSize: [Int]?
    /// Each side of every model's trained block times this, when no `patchSize` is given (Isis issue #2790).
    public let patchScale: Double?
    public let channelsPerGroup: Int
    public let managesSharedAllocator: Bool

    public init(patchSize: [Int]? = nil, patchScale: Double? = nil, channelsPerGroup: Int = 4, managesSharedAllocator: Bool = true) {
        self.patchSize = patchSize
        self.patchScale = patchScale
        self.channelsPerGroup = channelsPerGroup
        self.managesSharedAllocator = managesSharedAllocator
    }

    /// The block a run uses: the chosen one, or the trained one. It must be a multiple of the network's
    /// `downsampling` on each axis and no larger than the trained block.
    public func resolvedPatchSize(trainedPatchSize: [Int], downsampling: [Int]) throws -> [Int] {
        let dimensions = patchSize ?? patchScale.map {
            CompactTaskConfiguration.scaledPatchSize(trainedPatchSize, downsampling: downsampling, scale: $0)
        } ?? trainedPatchSize
        guard trainedPatchSize.count == 3, dimensions.count == 3, downsampling.count == 3,
              zip(dimensions, trainedPatchSize).allSatisfy({ $0 > 0 && $0 <= $1 }),
              zip(dimensions, downsampling).allSatisfy({ $1 > 0 && $0 % $1 == 0 }),
              (1...16).contains(channelsPerGroup) else {
            throw TSError.invalid("Expected a 3D block that is a multiple of \(downsampling), no larger than the "
                + "trained block, and 1...16 output channels per group.")
        }
        return dimensions
    }
}
