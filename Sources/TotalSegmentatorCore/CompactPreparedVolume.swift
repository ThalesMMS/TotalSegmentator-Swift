//
//  CompactPreparedVolume.swift
//  TotalSegmentatorCore
//
//  Carries preprocessed volume samples and the geometry needed to restore model outputs.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation

public struct CompactPreparedVolume: Sendable {
    /// The network input: the plan's grid in the plan's axis order.
    public let image: FloatVolume
    public let originalDimensions: VolumeDimensions
    public let originalAffine: Affine
    public let canonicalDimensions: VolumeDimensions
    public let workingDimensions: VolumeDimensions
    public let workingAffine: Affine
    public let cropOriginXYZ: [Int]
    /// The nonzero crop of the working grid, canonical XYZ.
    public let cropDimensions: VolumeDimensions
    /// The plan's `transpose_forward` over canonical D, H, W.
    public let transposeForward: [Int]
    /// Nil when the plan's grid is the crop itself.
    public let scoreResampling: CompactScoreResampling?

    public init(image: FloatVolume, originalDimensions: VolumeDimensions, originalAffine: Affine,
                canonicalDimensions: VolumeDimensions, workingDimensions: VolumeDimensions, workingAffine: Affine,
                cropOriginXYZ: [Int], cropDimensions: VolumeDimensions? = nil, transposeForward: [Int] = [0, 1, 2],
                scoreResampling: CompactScoreResampling? = nil) {
        self.image = image
        self.originalDimensions = originalDimensions
        self.originalAffine = originalAffine
        self.canonicalDimensions = canonicalDimensions
        self.workingDimensions = workingDimensions
        self.workingAffine = workingAffine
        self.cropOriginXYZ = cropOriginXYZ
        self.cropDimensions = cropDimensions ?? image.dimensions
        self.transposeForward = transposeForward
        self.scoreResampling = scoreResampling
    }

    /// Element strides of the canonical D, H, W axes of a `shape` (canonical D, H, W) stored in the plan's order.
    func networkStrides(of shape: [Int]) -> [Int] {
        let network = transposeForward.map { shape[$0] }
        return (0..<3).map { axis in network[(transposeForward.firstIndex(of: axis)! + 1)...].reduce(1, *) }
    }
}
