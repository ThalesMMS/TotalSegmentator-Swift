//
//  CompactNormalization.swift
//  TotalSegmentatorCore
//
//  nnU-Net's `CTNormalization` and `ZScoreNormalization` on the nonzero crop, in Float32 (IsiX
//  issue #2756). ZScore statistics repeat numpy's Float32 reductions, including their summation
//  order, so the prepared input matches the reference bit for bit.
//
//  Thales Matheus Mendonça Santos — September 2026
//

// Native adaptation of nnU-Net's intensity normalization and nonzero mask (see NOTICE and docs/SOURCES.md).
import Foundation

/// nnU-Net's `CTNormalization` and `ZScoreNormalization` on the nonzero crop, in Float32 (Isis issue #2756).
/// ZScore statistics repeat numpy's Float32 reductions, including their summation order, so the prepared input
/// matches the reference bit for bit.
enum CompactNormalization {
    /// Normalizes `values`, the crop `crop` (X fastest) of a grid `parent`, in place.
    static func normalize(_ values: inout [Float], crop: VolumeDimensions, parent: VolumeDimensions,
                          settings: ChannelNormalization, cancellation: CancellationToken?) throws {
        switch settings.scheme {
        case "CTNormalization":
            // `use_mask_for_norm` does not apply to CT normalization upstream.
            let lower = Float(settings.lower!), upper = Float(settings.upper!), mean = Float(settings.mean!)
            let denominator = Float(max(settings.std!, 1e-8))
            try values.withUnsafeMutableBufferPointer { values in
                for start in stride(from: 0, to: values.count, by: crop.width * crop.height) {
                    try cancellation?.check()
                    for index in start ..< min(values.count, start + crop.width * crop.height) {
                        values[index] = (min(upper, max(lower, values[index])) - mean) / denominator
                    }
                }
            }
        case "ZScoreNormalization" where settings.use_mask:
            let mask = try filledNonzeroMask(values, dimensions: crop, cancellation: cancellation)
            let masked = zip(values, mask).compactMap { $1 ? $0 : nil }
            guard !masked.isEmpty else { throw TSError.invalid("Cannot normalize an empty mask") }
            let (mean, std) = statistics(masked, runs: [masked.count])
            let denominator = std < 1e-8 ? Float(1e-8) : std
            for index in values.indices where mask[index] { values[index] = (values[index] - mean) / denominator }
        case "ZScoreNormalization":
            let (mean, std) = statistics(values, runs: reductionRuns(crop: crop, parent: parent))
            let denominator = std < 1e-8 ? Float(1e-8) : std
            for index in values.indices { values[index] = (values[index] - mean) / denominator }
        default:
            throw TSError.unsupported("Normalization scheme \(settings.scheme)")
        }
    }

    /// `ndarray.mean()` and `ndarray.std()`: Float32 sums whose quotient is taken in Float64. The mean sums
    /// `runs` in turn; the variance sums the squared deviations, a new contiguous array, at once.
    private static func statistics(_ values: [Float], runs: [Int]) -> (mean: Float, std: Float) {
        let count = Double(values.count)
        let mean = values.withUnsafeBufferPointer { buffer -> Float in
            var total: Float = 0, start = 0
            for run in runs {
                total += pairwiseSum(buffer.baseAddress! + start, run)
                start += run
            }
            return Float(Double(total) / count)
        }
        let squares = values.map { value -> Float in
            let deviation = value - mean
            return deviation * deviation
        }
        let variance = squares.withUnsafeBufferPointer { Float(Double(pairwiseSum($0.baseAddress!, $0.count)) / count) }
        return (mean, variance.squareRoot())
    }

    /// numpy's `pairwise_sum` for Float32: eight accumulators per block of at most 128 values.
    static func pairwiseSum(_ values: UnsafePointer<Float>, _ count: Int) -> Float {
        if count < 8 {
            var result: Float = -0.0
            for index in 0..<count { result += values[index] }
            return result
        }
        if count <= 128 {
            var r = (0..<8).map { values[$0] }
            var index = 8
            while index < count - count % 8 {
                for lane in 0..<8 { r[lane] += values[index + lane] }
                index += 8
            }
            var result = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
            while index < count {
                result += values[index]
                index += 1
            }
            return result
        }
        var half = count / 2
        half -= half % 8
        return pairwiseSum(values, half) + pairwiseSum(values + half, count - half)
    }

    /// How numpy's buffered reduction splits a crop view of `parent`: after merging axes that are contiguous
    /// in the parent, it sums groups of whole innermost rows up to 8192 values, never across the next axis.
    /// A contiguous crop is summed at once.
    static func reductionRuns(crop: VolumeDimensions, parent: VolumeDimensions) -> [Int] {
        // D, H, W sizes with their element strides in the parent; size-one axes do not constrain the order.
        let axes = zip(crop.dhw, [parent.width * parent.height, parent.width, 1]).filter { $0.0 > 1 }
        var merged: [(size: Int, stride: Int)] = []
        for axis in axes {
            if let last = merged.last, last.stride == axis.0 * axis.1 {
                merged[merged.count - 1] = (last.size * axis.0, axis.1)
            } else {
                merged.append((axis.0, axis.1))
            }
        }
        guard merged.count > 1 else { return [crop.count] }
        let row = merged[merged.count - 1].size, rows = merged[merged.count - 2].size
        let group = max(1, 8192 / row)
        let outer = crop.count / (row * rows)
        var runs: [Int] = []
        for _ in 0..<outer {
            for first in stride(from: 0, to: rows, by: group) { runs.append(min(group, rows - first) * row) }
        }
        return runs
    }

    /// `binary_fill_holes` of the nonzero voxels, with 6-connected background. Every voxel outside the crop
    /// is background connected to the image border, so background reaching a crop face is not a hole.
    static func filledNonzeroMask(_ values: [Float], dimensions: VolumeDimensions,
                                  cancellation: CancellationToken?) throws -> [Bool] {
        let (width, height, depth) = (dimensions.width, dimensions.height, dimensions.depth)
        var outside = [Bool](repeating: false, count: values.count)
        var stack: [Int32] = []
        func visit(_ index: Int) {
            if values[index] == 0 && !outside[index] {
                outside[index] = true
                stack.append(Int32(index))
            }
        }
        for z in 0..<depth {
            for y in 0..<height {
                for x in 0..<width where x == 0 || y == 0 || z == 0 || x == width - 1 || y == height - 1
                    || z == depth - 1 {
                    visit(dimensions.index(x: x, y: y, z: z))
                }
            }
        }
        var visited = 0
        while let last = stack.popLast() {
            let index = Int(last)
            let x = index % width, y = (index / width) % height, z = index / (width * height)
            if x > 0 { visit(index - 1) }
            if x < width - 1 { visit(index + 1) }
            if y > 0 { visit(index - width) }
            if y < height - 1 { visit(index + width) }
            if z > 0 { visit(index - width * height) }
            if z < depth - 1 { visit(index + width * height) }
            visited += 1
            if visited % 1_048_576 == 0 { try cancellation?.check() }
        }
        return outside.map { !$0 }
    }
}
