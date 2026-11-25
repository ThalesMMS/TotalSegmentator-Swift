//
//  MLXPresetStep.swift
//  TotalSegmentatorMLXPipeline
//
//  The model of a preset that is running (IsiX issue #2757): the crop model locating the task's
//  region, then the task's own model, then the model that refines its result (IsiX issue #2760).
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation

/// The model of a preset that is running (Isis issue #2757): the crop model locating the task's region,
/// then the task's own model, then the model that refines its result (Isis issue #2760).
public struct MLXPresetStep: Equatable, Sendable {
    public enum Purpose: Equatable, Sendable {
        case locatingRegion
        case segmenting
        case refining
    }

    /// Zero-based, out of `count` models.
    public let index: Int
    public let count: Int
    public let purpose: Purpose
    /// The task whose model runs: the crop model's task while locating the region, the refining model's while
    /// refining.
    public let task: String
    /// Where the region came from when a saved result replaced the crop model (Isis issue #2758).
    public var reusedRegionSource: String?
}
