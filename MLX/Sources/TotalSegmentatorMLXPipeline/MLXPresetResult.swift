//
//  MLXPresetResult.swift
//  TotalSegmentatorMLXPipeline
//
//  Records the result and completion status of a TotalSegmentator preset run.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import TotalSegmentatorCore

/// How a preset ended (Isis issue #2757).
public enum MLXPresetResult: Sendable {
    /// The task's labels on the original grid, and the box its model ran on when the task crops.
    case segmented(LabelVolume, crop: CompactCrop?)
    /// The crop model found none of `regionLabels`, so the task's model did not run.
    case regionNotFound(regionLabels: [String])
}
