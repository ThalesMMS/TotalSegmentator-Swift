//
//  NNUNetResampling.swift
//  TotalSegmentatorCore
//
//  Resamples tensors using the interpolation and axis conventions required by nnU-Net.
//
//  Thales Matheus Mendonça Santos — September 2026
//

// Native adaptation of the nnU-Net resampling contract (see NOTICE and docs/SOURCES.md).
import Foundation

public struct NNUNetResampling: Codable, Sendable {
    public var backend: String?
    public var mode: String?
    public var aniso_axis_mode: String?
    public var memefficient_seg_resampling: Bool?
    public var order: Int
    public var order_z: Int
    public var separate_z: String
    public var anisotropy_threshold: Double

    public init(order: Int = 3, orderZ: Int = 0, separateZ: String = "auto", threshold: Double = 3) {
        self.order = order; order_z = orderZ; separate_z = separateZ; anisotropy_threshold = threshold
    }
    public func validate() throws {
        guard backend == nil || backend == "spline" || backend == "torch" else { throw TSError.unsupported("Unknown resampling backend") }
        if backend == "torch" {
            guard ["linear","nearest","nearest-exact"].contains(mode ?? "linear"),
                  ["linear","nearest","nearest-exact"].contains(aniso_axis_mode ?? "nearest-exact") else {
                throw TSError.unsupported("Unsupported torch resampling mode")
            }
        }
        guard (0...5).contains(order), (0...5).contains(order_z),
              ["auto","always","never"].contains(separate_z), anisotropy_threshold > 0,
              anisotropy_threshold.isFinite else { throw TSError.invalid("Invalid nnU-Net resampling settings") }
    }
    public func separateAxis(current: [Double], target: [Double]) throws -> Int? {
        try validate(); try Self.validateSpacing(current); try Self.validateSpacing(target)
        if separate_z == "never" { return nil }
        let spacing: [Double]
        if separate_z == "always" || current.max()! / current.min()! > anisotropy_threshold { spacing = current }
        else if target.max()! / target.min()! > anisotropy_threshold { spacing = target }
        else { return nil }
        let axes = (0..<3).filter { spacing[$0] == spacing.max()! }
        return axes.count == 1 ? axes[0] : nil
    }
    public static func validateSpacing(_ spacing: [Double]) throws {
        guard spacing.count == 3, spacing.allSatisfy({ $0 > 0 && $0.isFinite }) else {
            throw TSError.invalid("Expected three finite positive voxel spacings")
        }
    }
    public static func shape(_ old: [Int], current: [Double], target: [Double]) throws -> [Int] {
        try validateSpacing(current); try validateSpacing(target)
        guard old.count == 3 else { throw TSError.invalid("Expected three spatial dimensions") }
        let shape = try (0..<3).map { axis -> Int in
            let value = (Double(old[axis]) * current[axis] / target[axis]).rounded(.toNearestOrEven)
            guard value >= 1, value < Double(Int.max) else { throw TSError.invalid("Resampling produces an empty or oversized axis") }
            return Int(value)
        }
        _ = try checkedCount(shape); return shape
    }
}
