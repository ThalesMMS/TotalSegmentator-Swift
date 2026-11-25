//
//  MLXReusedRegion.swift
//  TotalSegmentatorMLXPipeline
//
//  A saved result of a preset's crop model on the same volume (IsiX issue #2758): its labels on the
//  source grid replace a run of the crop model.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import TotalSegmentatorCore

/// A saved result of a preset's crop model on the same volume (Isis issue #2758): its labels on the source
/// grid replace a run of the crop model.
public struct MLXReusedRegion: Sendable {
    /// The crop model's dataset.
    public let dataset: Int
    public let labels: LabelVolume
    /// Where the labels come from, for the run's record, such as "SEG 1.2.3".
    public let source: String

    public init(dataset: Int, labels: LabelVolume, source: String) {
        self.dataset = dataset; self.labels = labels; self.source = source
    }
}
