//
//  CompactScoreResampling.swift
//  TotalSegmentatorCore
//
//  How the network's scores return from the plan's grid to the nonzero crop when nnU-Net resampled
//  the input (IsiX issue #2756): its logits resampling, with the separate axis the plan and crop
//  spacings decide.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation

/// How the network's scores return from the plan's grid to the nonzero crop when nnU-Net resampled the input
/// (Isis issue #2756): its logits resampling, with the separate axis the plan and crop spacings decide.
public struct CompactScoreResampling: Sendable {
    /// The plan's grid, D, H, W in canonical order.
    public let planShape: [Int]
    /// The canonical D, H, W axis resampled apart, when the spacing is anisotropic enough.
    public let separateAxis: Int?
    public let order: Int
    public let orderZ: Int
}
