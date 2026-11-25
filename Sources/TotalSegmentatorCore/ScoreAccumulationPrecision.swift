//
//  ScoreAccumulationPrecision.swift
//  TotalSegmentatorCore
//
//  The official nnU-Net predictor rounds its accumulator and normalization map to Float16 after
//  each update. Float32 is available for explicit experiments.
//
//  Thales Matheus Mendonça Santos — September 2026
//

/// The official nnU-Net predictor rounds its accumulator and normalization map
/// to Float16 after each update. Float32 is available for explicit experiments.
public enum ScoreAccumulationPrecision: String, Codable, Sendable {
    case referenceFloat16
    case float32

    var scalarBytes: Int { self == .referenceFloat16 ? 2 : 4 }
    func rounded(_ value: Float) -> Float {
        self == .referenceFloat16 ? HalfPrecision.value(HalfPrecision.bits(Double(value))) : value
    }
}
