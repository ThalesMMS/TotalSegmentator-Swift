//
//  PreprocessingPlan.swift
//  TotalSegmentatorCore
//
//  Models the preprocessing parameters required by supported nnU-Net plans.
//
//  Thales Matheus Mendonça Santos — September 2026
//

// The nnU-Net preprocessing plan of a task; semantic references listed in docs/SOURCES.md.
import Foundation

public struct ChannelNormalization: Codable, Sendable {
    public var scheme: String
    public var use_mask: Bool
    public var mean: Double?
    public var std: Double?
    public var lower: Double?
    public var upper: Double?

    public func validate() throws {
        guard ["CTNormalization","ZScoreNormalization","NoNormalization","RescaleTo01Normalization","RGBTo01Normalization"].contains(scheme) else {
            throw TSError.unsupported("Normalization scheme \(scheme)")
        }
        if scheme == "CTNormalization" {
            guard let mean, let std, let lower, let upper, [mean,std,lower,upper].allSatisfy(\.isFinite),
                  std >= 0, lower <= upper else { throw TSError.invalid("CT normalization needs training mean/std/clip percentiles") }
        }
    }
}

public struct PreprocessingPlan: Codable, Sendable {
    public var spacing: [Double]
    public var transpose_forward: [Int]
    public var patch_size: [Int]
    public var normalizations: [ChannelNormalization]
    public var data_resampling: NNUNetResampling
    public var logits_resampling: NNUNetResampling
    public var mirror_axes: [Int]
    public var step_fraction: Double
    public var gaussian: Bool

    public func validate() throws {
        try NNUNetResampling.validateSpacing(spacing)
        guard transpose_forward.sorted() == [0,1,2], patch_size.count == 3, !normalizations.isEmpty else {
            throw TSError.invalid("Invalid 3D nnU-Net plan")
        }
        _ = try checkedCount(patch_size)
        for settings in normalizations { try settings.validate() }
        try data_resampling.validate(); try logits_resampling.validate()
        _ = try SlidingWindow(patchSize:patch_size,stepFraction:step_fraction,mirrorAxes:mirror_axes,gaussian:gaussian)
    }
    public var transposeBackward: [Int] { (0..<3).map { transpose_forward.firstIndex(of:$0)! } }
}
