//
//  CompactCrop.swift
//  TotalSegmentatorCore
//
//  The box a task runs on (`cropping.py`, IsiX issue #2757): voxel indices of the original grid,
//  before the canonical reorientation, with exclusive upper bounds.
//
//  Thales Matheus Mendonça Santos — September 2026
//

// Native adaptation of TotalSegmentator's crop to a mask (see NOTICE and docs/SOURCES.md).
import Foundation

/// The box a task runs on (`cropping.py`, Isis issue #2757): voxel indices of the original grid, before the
/// canonical reorientation, with exclusive upper bounds.
public struct CompactCrop: Equatable, Sendable {
    public let lower: [Int]
    public let upper: [Int]

    public init(lower: [Int], upper: [Int]) throws {
        guard lower.count == 3, upper.count == 3, zip(lower, upper).allSatisfy({ $0 >= 0 && $1 > $0 }) else {
            throw TSError.invalid("Invalid crop box")
        }
        self.lower = lower; self.upper = upper
    }

    public var dimensions: VolumeDimensions {
        // The initializer admits only nonempty boxes.
        try! VolumeDimensions(zip(lower, upper).map { $1 - $0 })
    }

    /// `get_bbox_from_mask` of the voxels of `mask` whose label is in `labels`, grown by `marginMillimeters`
    /// per axis and limited to the image. The margin in voxels is `int(mm / spacing)`, with the spacing
    /// nibabel stores for the mask's affine (Float32). Nil when no voxel has one of the labels.
    public static func around(_ mask: LabelVolume, labels: Set<Int>, marginMillimeters: [Double],
                              cancellation: CancellationToken? = nil) throws -> CompactCrop? {
        guard marginMillimeters.count == 3, marginMillimeters.allSatisfy({ $0 >= 0 && $0.isFinite }) else {
            throw TSError.invalid("Expected three nonnegative margins")
        }
        var selected = [Bool](repeating: false, count: 65536)
        for label in labels where (1...65535).contains(label) { selected[label] = true }
        let dimensions = mask.dimensions
        var low = dimensions.xyz, high = [-1, -1, -1]
        for z in 0..<dimensions.depth {
            try cancellation?.check()
            for y in 0..<dimensions.height {
                let row = dimensions.index(x: 0, y: y, z: z)
                for x in 0..<dimensions.width where selected[mask.label(at: row + x)] {
                    low[0] = min(low[0], x); low[1] = min(low[1], y); low[2] = min(low[2], z)
                    high[0] = max(high[0], x); high[1] = max(high[1], y); high[2] = max(high[2], z)
                }
            }
        }
        guard high[0] >= 0 else { return nil }
        let spacing = mask.affine.spacing.map { Double(Float($0)) }
        let margin = (0..<3).map { Int(marginMillimeters[$0] / spacing[$0]) }
        return try CompactCrop(lower: (0..<3).map { max(0, low[$0] - margin[$0]) },
                               upper: (0..<3).map { min(dimensions.xyz[$0], high[$0] + 1 + margin[$0]) })
    }
}
