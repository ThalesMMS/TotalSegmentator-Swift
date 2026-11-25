//
//  CompactLabelRestoration.swift
//  TotalSegmentatorCore
//
//  Restores predicted labels from preprocessed model coordinates to the original volume grid.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation

public enum CompactLabelRestoration {
    /// Undo crop and outer nearest-neighbor zoom directly into the original DICOM
    /// grid, avoiding full-resolution canonical and per-organ copies.
    public static func restore(_ cropped: [UInt16], prepared: CompactPreparedVolume, labels: [Int: String],
                               cancellation: CancellationToken? = nil) throws -> LabelVolume {
        try restore(working(cropped, prepared: prepared, labels: labels, cancellation: cancellation),
                    cancellation: cancellation)
    }

    /// Output channels whose indices are the label values, as the GPU window returns them.
    public static func restore(channels cropped: [UInt8], prepared: CompactPreparedVolume, labels: [Int: String],
                               cancellation: CancellationToken? = nil) throws -> LabelVolume {
        try restore(working(channels: cropped, prepared: prepared, labels: labels, cancellation: cancellation),
                    cancellation: cancellation)
    }

    /// Normalized scores of the plan's grid, `channels` per voxel in the network's order, whose channel indices
    /// are the label values: nnU-Net resamples them to the crop before the argmax (Isis issue #2756).
    public static func restore(scores: [Float], channels: Int, prepared: CompactPreparedVolume,
                               labels: [Int: String], roundsToFloat16: Bool,
                               cancellation: CancellationToken? = nil) throws -> LabelVolume {
        try restore(working(scores: scores, channels: channels, prepared: prepared, labels: labels,
                            roundsToFloat16: roundsToFloat16, cancellation: cancellation),
                    cancellation: cancellation)
    }

    /// The network's labels of the crop on the whole working grid, background outside the crop, as nnU-Net
    /// returns them to upstream (Isis issue #2760).
    public static func working(_ cropped: [UInt16], prepared: CompactPreparedVolume, labels: [Int: String],
                               cancellation: CancellationToken? = nil) throws -> CompactWorkingLabels {
        try workingNetworkLabels(cropped, prepared: prepared, labels: labels, cancellation: cancellation)
    }

    public static func working(channels cropped: [UInt8], prepared: CompactPreparedVolume, labels: [Int: String],
                               cancellation: CancellationToken? = nil) throws -> CompactWorkingLabels {
        try workingNetworkLabels(cropped, prepared: prepared, labels: labels, cancellation: cancellation)
    }

    public static func working(scores: [Float], channels: Int, prepared: CompactPreparedVolume,
                               labels: [Int: String], roundsToFloat16: Bool,
                               cancellation: CancellationToken? = nil) throws -> CompactWorkingLabels {
        guard let resampling = prepared.scoreResampling else {
            throw TSError.invalid("Scores are restored only when the plan resamples the crop")
        }
        let cropped = try CompactResampling.labels(
            scores: scores, channels: channels, shape: resampling.planShape,
            strides: prepared.networkStrides(of: resampling.planShape), to: prepared.cropDimensions.dhw,
            separateAxis: resampling.separateAxis, order: resampling.order, orderZ: resampling.orderZ,
            roundsToFloat16: roundsToFloat16, cancellation: cancellation)
        let crop = prepared.cropDimensions
        return try workingLabels(cropped, strides: [1, crop.width, crop.width * crop.height], prepared: prepared,
                                 labels: labels, cancellation: cancellation)
    }

    /// Working labels on the original grid: the outer nearest-neighbor zoom undone and the canonical axes
    /// returned to the original ones.
    public static func restore(_ working: CompactWorkingLabels,
                               cancellation: CancellationToken? = nil) throws -> LabelVolume {
        let grid = working.labels.dimensions
        let orientation = try working.originalAffine.orientation()
        let original = working.originalDimensions
        let canonical = working.canonicalDimensions.xyz, shape = grid.xyz
        let strides = [1, grid.width, grid.width * grid.height]
        var contributions = [[Int]]()
        for axis in 0..<3 {
            let target = orientation[axis].axis
            let length = original.xyz[axis]
            let scale = canonical[target] == 1 ? 0 : Double(shape[target] - 1) / Double(canonical[target] - 1)
            let map = (0..<length).map { index -> Int in
                let oriented = orientation[axis].sign < 0 ? length - 1 - index : index
                let mapped = Int(floor(Double(oriented) * scale + 0.5))
                return mapped >= 0 && mapped < shape[target] ? mapped * strides[target] : -1
            }
            contributions.append(map)
        }
        let storage: LabelVolume.Storage
        switch working.labels.storage {
        case .uint8(let values):
            storage = .uint8(try gather(values, contributions: contributions, dimensions: original,
                                        cancellation: cancellation))
        case .uint16(let values):
            storage = .uint16(try gather(values, contributions: contributions, dimensions: original,
                                         cancellation: cancellation))
        }
        return try LabelVolume(dimensions: original, affine: working.originalAffine, labels: working.labels.labels,
                               storage: storage)
    }

    private static func workingNetworkLabels<Label: FixedWidthInteger & UnsignedInteger>(
        _ cropped: [Label], prepared: CompactPreparedVolume, labels: [Int: String],
        cancellation: CancellationToken?
    ) throws -> CompactWorkingLabels {
        guard prepared.scoreResampling == nil else {
            throw TSError.invalid("Labels of a resampled plan grid need its scores")
        }
        let strides = prepared.networkStrides(of: prepared.cropDimensions.dhw)
        return try workingLabels(cropped, strides: strides.reversed(), prepared: prepared, labels: labels,
                                 cancellation: cancellation)
    }

    /// `strides` are the X, Y, Z element strides of the crop in `cropped`.
    private static func workingLabels<Label: FixedWidthInteger & UnsignedInteger>(
        _ cropped: [Label], strides: [Int], prepared: CompactPreparedVolume, labels: [Int: String],
        cancellation: CancellationToken?
    ) throws -> CompactWorkingLabels {
        guard cropped.count == prepared.cropDimensions.count else { throw TSError.invalid("Restoration shape mismatch") }
        let storage: LabelVolume.Storage
        if labels.keys.max() ?? 0 <= 255 {
            guard cropped.allSatisfy({ $0 <= 255 }) else { throw TSError.invalid("Label exceeds UInt8") }
            storage = .uint8(try paste(cropped, strides: strides, prepared: prepared, cancellation: cancellation))
        } else {
            guard cropped.allSatisfy({ $0 <= UInt16.max }) else { throw TSError.invalid("Label exceeds UInt16") }
            storage = .uint16(try paste(cropped, strides: strides, prepared: prepared, cancellation: cancellation))
        }
        let volume = try LabelVolume(dimensions: prepared.workingDimensions, affine: prepared.workingAffine,
                                     labels: labels, storage: storage)
        return CompactWorkingLabels(labels: volume, originalDimensions: prepared.originalDimensions,
                                    originalAffine: prepared.originalAffine,
                                    canonicalDimensions: prepared.canonicalDimensions)
    }

    /// The crop at its origin in a background working grid, X fastest.
    private static func paste<Label: FixedWidthInteger & UnsignedInteger, Output: FixedWidthInteger & UnsignedInteger>(
        _ cropped: [Label], strides: [Int], prepared: CompactPreparedVolume, cancellation: CancellationToken?
    ) throws -> [Output] {
        let grid = prepared.workingDimensions, crop = prepared.cropDimensions, origin = prepared.cropOriginXYZ
        var output = [Output](repeating: 0, count: grid.count)
        for z in 0..<crop.depth {
            try cancellation?.check()
            for y in 0..<crop.height {
                let row = ((z + origin[2]) * grid.height + y + origin[1]) * grid.width + origin[0]
                let source = y * strides[1] + z * strides[2]
                for x in 0..<crop.width {
                    output[row + x] = Output(truncatingIfNeeded: cropped[source + x * strides[0]])
                }
            }
        }
        return output
    }

    /// Nearest-neighbor gather, parallel over output planes. Pointer loops keep
    /// unoptimized builds usable for volumes with hundreds of millions of voxels.
    private static func gather<Label: FixedWidthInteger & UnsignedInteger, Output: FixedWidthInteger & UnsignedInteger>(
        _ cropped: [Label], contributions: [[Int]], dimensions: VolumeDimensions,
        cancellation: CancellationToken?
    ) throws -> [Output] {
        var output = [Output](repeating: 0, count: dimensions.count)
        let width = dimensions.width, height = dimensions.height, planesPerBatch = 16
        try cropped.withUnsafeBufferPointer { source in
            try contributions[0].withUnsafeBufferPointer { xs in
                try contributions[1].withUnsafeBufferPointer { ys in
                    try output.withUnsafeMutableBufferPointer { destination in
                        let source = source.baseAddress!, xs = xs.baseAddress!, ys = ys.baseAddress!
                        let destination = destination.baseAddress!
                        for firstZ in stride(from: 0, to: dimensions.depth, by: planesPerBatch) {
                            try cancellation?.check()
                            let batch = min(planesPerBatch, dimensions.depth - firstZ)
                            DispatchQueue.concurrentPerform(iterations: batch) { offset in
                                let z = firstZ + offset
                                let c = contributions[2][z]
                                guard c >= 0 else { return }
                                var y = 0
                                while y < height {
                                    let b = ys[y]
                                    if b >= 0 {
                                        let row = destination + (z * height + y) * width
                                        let base = source + b + c
                                        var x = 0
                                        while x < width {
                                            let a = xs[x]
                                            if a >= 0 { row[x] = Output(truncatingIfNeeded: base[a]) }
                                            x += 1
                                        }
                                    }
                                    y += 1
                                }
                            }
                        }
                    }
                }
            }
        }
        return output
    }
}
