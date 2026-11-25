//
//  CompactPartCombination.swift
//  TotalSegmentatorCore
//
//  The labels of a task predicted in parts (`nnunet.py`, IsiX issue #2759): each part's local
//  labels map to the task's final ones, and a later part's nonzero voxels overwrite earlier parts.
//  A local label without a final one is dropped. Parts are added one at a time, so only the
//  combined volume stays in memory.
//
//  Thales Matheus Mendonça Santos — September 2026
//

// Native adaptation of TotalSegmentator's combination of model parts (see NOTICE and docs/SOURCES.md).
import Foundation

/// The labels of a task predicted in parts (`nnunet.py`, Isis issue #2759): each part's local labels map to the
/// task's final ones, and a later part's nonzero voxels overwrite earlier parts. A local label without a final
/// one is dropped. Parts are added one at a time, so only the combined volume stays in memory.
public struct CompactPartCombination: Sendable {
    public let dimensions: VolumeDimensions
    public let affine: Affine
    private var storage: LabelVolume.Storage

    /// `largestLabel` sizes the storage: one byte per voxel up to 255.
    public init(dimensions: VolumeDimensions, affine: Affine, largestLabel: Int) {
        self.dimensions = dimensions; self.affine = affine
        storage = largestLabel <= 255 ? .uint8([UInt8](repeating: 0, count: dimensions.count))
            : .uint16([UInt16](repeating: 0, count: dimensions.count))
    }

    /// Overwrites with `part`, whose local label `key` becomes the final label `finalLabels[key]`.
    public mutating func add(_ part: LabelVolume, finalLabels: [Int: Int]) throws {
        guard part.dimensions == dimensions else { throw TSError.invalid("A part has another grid") }
        var table = [Int](repeating: 0, count: 65536)
        for (local, value) in finalLabels where (1...65535).contains(local) { table[local] = value }
        func merge<Output: FixedWidthInteger & UnsignedInteger>(_ output: inout [Output]) throws {
            guard table.allSatisfy({ $0 >= 0 && $0 <= Int(Output.max) }) else {
                throw TSError.invalid("A final label exceeds the combined storage")
            }
            for index in 0..<dimensions.count {
                let value = table[part.label(at: index)]
                if value != 0 { output[index] = Output(value) }
            }
        }
        switch storage {
        case .uint8(var values):
            storage = .uint8([])
            try merge(&values)
            storage = .uint8(values)
        case .uint16(var values):
            storage = .uint16([])
            try merge(&values)
            storage = .uint16(values)
        }
    }

    /// The combined labels, named as the task names its final labels.
    public func volume(labels: [Int: String]) throws -> LabelVolume {
        try LabelVolume(dimensions: dimensions, affine: affine, labels: labels, storage: storage)
    }
}
