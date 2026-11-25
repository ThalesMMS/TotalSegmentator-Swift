//
//  CompactWorkingLabels.swift
//  TotalSegmentatorCore
//
//  A model's labels on its working grid (IsiX issue #2760): the canonical grid resampled to the
//  profile's spacing, where upstream combines parts and postprocesses, before restoring them to the
//  original grid.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation

/// A model's labels on its working grid (Isis issue #2760): the canonical grid resampled to the profile's
/// spacing, where upstream combines parts and postprocesses, before restoring them to the original grid.
public struct CompactWorkingLabels: Sendable {
    /// On the working grid, with its affine.
    public var labels: LabelVolume
    public let originalDimensions: VolumeDimensions
    public let originalAffine: Affine
    public let canonicalDimensions: VolumeDimensions

    public init(labels: LabelVolume, originalDimensions: VolumeDimensions, originalAffine: Affine,
                canonicalDimensions: VolumeDimensions) {
        self.labels = labels
        self.originalDimensions = originalDimensions
        self.originalAffine = originalAffine
        self.canonicalDimensions = canonicalDimensions
    }

    /// The labels on the original grid: upstream's nearest-neighbor resampling and `undo_canonical`.
    public func restored(cancellation: CancellationToken? = nil) throws -> LabelVolume {
        try CompactLabelRestoration.restore(self, cancellation: cancellation)
    }
}
