//
//  CompactResampling.swift
//  TotalSegmentatorCore
//
//  nnU-Net's `resample_data_or_seg` on channel-major `[C][D][H][W]` volumes, X fastest (IsiX issue
//  #2756): skimage `resize` (`scipy.ndimage.zoom` with `grid_mode=True`, edge extension, output
//  clipped to the input range), and, when one axis is much coarser, in-plane resizing per slice
//  followed by `map_coordinates` along that axis. Samples are interpolated in Double, as upstream
//  converts them to float64.
//
//  Thales Matheus Mendonça Santos — September 2026
//

// Native adaptation of nnU-Net's data and probability resampling (see NOTICE and docs/SOURCES.md).
import Foundation

/// nnU-Net's `resample_data_or_seg` on channel-major `[C][D][H][W]` volumes, X fastest (Isis issue #2756):
/// skimage `resize` (`scipy.ndimage.zoom` with `grid_mode=True`, edge extension, output clipped to the input
/// range), and, when one axis is much coarser, in-plane resizing per slice followed by `map_coordinates` along
/// that axis. Samples are interpolated in Double, as upstream converts them to float64.
public enum CompactResampling {
    /// Resizes each channel from `shape` to `newShape` (both D, H, W) with `settings`, given the spacings the
    /// data has and will have, which decide the separate axis.
    public static func resample(_ values: [Double], channels: Int, shape: [Int], to newShape: [Int],
                                current: [Double], target: [Double], settings: NNUNetResampling,
                                cancellation: CancellationToken? = nil) throws -> [Double] {
        try settings.validate()
        let count = shape.reduce(1, *), newCount = newShape.reduce(1, *)
        guard shape.count == 3, newShape.count == 3, channels > 0, values.count == channels * count,
              newShape.allSatisfy({ $0 > 0 }), (0...1).contains(settings.order_z) else {
            throw TSError.invalid("Resampling expects [C][D][H][W] values and a z order of 0 or 1")
        }
        if shape == newShape { return values }
        let axis = try settings.separateAxis(current: current, target: target)
        var output = [Double](repeating: 0, count: channels * newCount)
        for channel in 0..<channels {
            try cancellation?.check()
            let input = Array(values[channel * count ..< (channel + 1) * count])
            let result: [Double]
            if let axis {
                // In-plane resize of each slice, clipped to that slice's own range.
                var middleShape = newShape
                middleShape[axis] = shape[axis]
                var middle = [Double](repeating: 0, count: middleShape.reduce(1, *))
                for slice in 0..<shape[axis] {
                    try cancellation?.check()
                    let plane = extract(input, shape: shape, axis: axis, index: slice)
                    let planeShape = (0..<3).filter { $0 != axis }.map { shape[$0] }
                    let targetPlane = (0..<3).filter { $0 != axis }.map { newShape[$0] }
                    let resized = clipped(try resize(plane, shape: planeShape, to: targetPlane, order: settings.order),
                                          to: plane)
                    insert(resized, into: &middle, shape: middleShape, axis: axis, index: slice)
                }
                // The through-plane pass is `map_coordinates`: half-pixel coordinates and no clipping.
                result = try resize(middle, shape: middleShape, to: newShape, order: settings.order_z)
            } else {
                result = clipped(try resize(input, shape: shape, to: newShape, order: settings.order), to: input)
            }
            output.replaceSubrange(channel * newCount ..< (channel + 1) * newCount, with: result)
        }
        return output
    }

    /// nnU-Net's logits resampling (order 0 or 1) followed by the first-maximum argmax, evaluated voxel by voxel
    /// so no resampled channel is stored. `scores` hold `channels` values per voxel of `shape` (D, H, W), at the
    /// voxel `strides` of those axes; the result is `newShape`, X fastest. Values are interpolated in Double as
    /// scipy does, clipped to the input range as skimage does, and stored as Float16 when `roundsToFloat16`.
    public static func labels(scores: [Float], channels: Int, shape: [Int], strides: [Int], to newShape: [Int],
                              separateAxis: Int?, order: Int, orderZ: Int, roundsToFloat16: Bool,
                              cancellation: CancellationToken? = nil) throws -> [UInt8] {
        let count = shape.reduce(1, *)
        guard (1...256).contains(channels), shape.count == 3, newShape.count == 3, strides.count == 3,
              (0...1).contains(order), (0...1).contains(orderZ), separateAxis.map({ (0..<3).contains($0) }) ?? true,
              shape.allSatisfy({ $0 > 0 }), newShape.allSatisfy({ $0 > 0 }), scores.count == channels * count,
              (0..<3).allSatisfy({ strides[$0] >= 0 && (shape[$0] - 1) * strides[$0] < count }) else {
            throw TSError.invalid("Score resampling expects order 0 or 1 and matching score dimensions")
        }
        // Per axis and output index: one or two source indices, clamped at the edges (mode "nearest").
        let taps: [[Tap]] = (0..<3).map { axis in
            let axisOrder = axis == separateAxis ? orderZ : order
            let zoom = Double(shape[axis]) / Double(newShape[axis])
            func tap(_ index: Int, _ weight: Double) -> (index: Int, offset: Int, weight: Double) {
                let index = min(shape[axis] - 1, max(0, index))
                return (index, index * strides[axis] * channels, weight)
            }
            return (0..<newShape[axis]).map { index in
                let coordinate = (Double(index) + 0.5) * zoom - 0.5
                if axisOrder == 0 { return Tap([tap(Int(floor(coordinate + 0.5)), 1)]) }
                let start = floor(coordinate), t = coordinate - start
                return Tap([tap(Int(start), 1 - t), tap(Int(start) + 1, t)])
            }
        }
        // skimage clips each resized image to its own range: the whole channel, or each slice across the
        // separate axis.
        let slices = separateAxis.map { shape[$0] } ?? 1
        var lows = [Double](repeating: .infinity, count: channels * slices)
        var highs = [Double](repeating: -.infinity, count: channels * slices)
        for z in 0..<shape[0] {
            try cancellation?.check()
            for y in 0..<shape[1] {
                for x in 0..<shape[2] {
                    let base = (z * strides[0] + y * strides[1] + x * strides[2]) * channels
                    let range = (separateAxis == 0 ? z : separateAxis == 1 ? y : separateAxis == 2 ? x : 0) * channels
                    for channel in 0..<channels {
                        let value = Double(scores[base + channel])
                        lows[range + channel] = min(lows[range + channel], value)
                        highs[range + channel] = max(highs[range + channel], value)
                    }
                }
            }
        }
        var output = [UInt8](repeating: 0, count: newShape.reduce(1, *))
        let planesPerBatch = 8
        try scores.withUnsafeBufferPointer { scores in
            try output.withUnsafeMutableBufferPointer { output in
                let scores = scores.baseAddress!, output = output.baseAddress!
                for firstZ in stride(from: 0, to: newShape[0], by: planesPerBatch) {
                    try cancellation?.check()
                    DispatchQueue.concurrentPerform(iterations: min(planesPerBatch, newShape[0] - firstZ)) { offset in
                        let z = firstZ + offset
                        var values = [Double](repeating: 0, count: channels)
                        for y in 0..<newShape[1] {
                            for x in 0..<newShape[2] {
                                let point = (taps[0][z], taps[1][y], taps[2][x])
                                if let axis = separateAxis {
                                    // In-plane resize of each source slice, then `map_coordinates` across them.
                                    let (across, first, second) = axis == 0 ? (point.0, point.1, point.2)
                                        : axis == 1 ? (point.1, point.0, point.2) : (point.2, point.0, point.1)
                                    for channel in 0..<channels { values[channel] = 0 }
                                    for s in 0..<across.count {
                                        for channel in 0..<channels {
                                            var value = 0.0
                                            for i in 0..<first.count {
                                                for j in 0..<second.count {
                                                    var coefficient = Double(scores[across.offset(s) + first.offset(i)
                                                        + second.offset(j) + channel])
                                                    coefficient *= first.weight(i); coefficient *= second.weight(j)
                                                    value += coefficient
                                                }
                                            }
                                            let range = across.index(s) * channels + channel
                                            values[channel] += min(highs[range], max(lows[range], value))
                                                * across.weight(s)
                                        }
                                    }
                                } else {
                                    for channel in 0..<channels {
                                        // scipy multiplies the weights in axis order and sums W fastest.
                                        var value = 0.0
                                        for i in 0..<point.0.count {
                                            for j in 0..<point.1.count {
                                                for k in 0..<point.2.count {
                                                    var coefficient = Double(scores[point.0.offset(i)
                                                        + point.1.offset(j) + point.2.offset(k) + channel])
                                                    coefficient *= point.0.weight(i)
                                                    coefficient *= point.1.weight(j)
                                                    coefficient *= point.2.weight(k)
                                                    value += coefficient
                                                }
                                            }
                                        }
                                        values[channel] = min(highs[channel], max(lows[channel], value))
                                    }
                                }
                                var best = 0
                                var bestValue = -Float.infinity
                                for channel in 0..<channels {
                                    let value = roundsToFloat16
                                        ? HalfPrecision.value(HalfPrecision.bits(values[channel])) : Float(values[channel])
                                    if channel == 0 || value > bestValue { best = channel; bestValue = value }
                                }
                                output[(z * newShape[1] + y) * newShape[2] + x] = UInt8(best)
                            }
                        }
                    }
                }
            }
        }
        return output
    }

    /// One or two interpolation taps of an output index along one axis.
    private struct Tap {
        let count: Int
        private let indices: (Int, Int)
        private let offsets: (Int, Int)
        private let weights: (Double, Double)

        init(_ taps: [(index: Int, offset: Int, weight: Double)]) {
            count = taps.count
            indices = (taps[0].index, taps[count - 1].index)
            offsets = (taps[0].offset, taps[count - 1].offset)
            weights = (taps[0].weight, taps[count - 1].weight)
        }

        func index(_ tap: Int) -> Int { tap == 0 ? indices.0 : indices.1 }
        func offset(_ tap: Int) -> Int { tap == 0 ? offsets.0 : offsets.1 }
        func weight(_ tap: Int) -> Double { tap == 0 ? weights.0 : weights.1 }
    }

    /// Separable resize of a 2D or 3D array, one axis at a time, with half-pixel coordinates.
    static func resize(_ input: [Double], shape: [Int], to newShape: [Int], order: Int) throws -> [Double] {
        guard (0...5).contains(order) else { throw TSError.invalid("Spline order must be 0...5") }
        var values = input, current = shape
        for axis in 0..<shape.count where current[axis] != newShape[axis] {
            values = resizeAxis(values, shape: current, axis: axis, length: newShape[axis], order: order)
            current[axis] = newShape[axis]
        }
        return values
    }

    private static func clipped(_ values: [Double], to input: [Double]) -> [Double] {
        guard let low = input.min(), let high = input.max() else { return values }
        return values.map { min(high, max(low, $0)) }
    }

    private static func extract(_ input: [Double], shape: [Int], axis: Int, index: Int) -> [Double] {
        let (d, h, w) = (shape[0], shape[1], shape[2])
        switch axis {
        case 0: return Array(input[index * h * w ..< (index + 1) * h * w])
        case 1: return (0..<d).flatMap { z in input[(z * h + index) * w ..< (z * h + index + 1) * w] }
        default: return (0..<d * h).map { input[$0 * w + index] }
        }
    }

    private static func insert(_ plane: [Double], into output: inout [Double], shape: [Int], axis: Int, index: Int) {
        let (d, h, w) = (shape[0], shape[1], shape[2])
        switch axis {
        case 0: output.replaceSubrange(index * h * w ..< (index + 1) * h * w, with: plane)
        case 1:
            for z in 0..<d { output.replaceSubrange((z * h + index) * w ..< (z * h + index + 1) * w,
                                                     with: plane[z * w ..< (z + 1) * w]) }
        default:
            for row in 0..<d * h { output[row * w + index] = plane[row] }
        }
    }

    private static func basis(_ x: Double, order: Int) -> Double {
        if order == 0 { return abs(x) <= 0.5 ? 1 : 0 }
        if order == 1 { return max(0, 1 - abs(x)) }
        // Centered cardinal B-spline, evaluated by truncated powers.
        let shifted = x + Double(order + 1) / 2
        var result = 0.0
        var choose = 1.0
        for k in 0...(order + 1) {
            let t = shifted - Double(k)
            if t > 0 { result += (k % 2 == 0 ? 1 : -1) * choose * pow(t, Double(order)) }
            choose *= Double(order + 1 - k) / Double(k + 1)
        }
        let factorial = (1...order).reduce(1.0) { $0 * Double($1) }
        return abs(result) < 1e-13 ? 0 : result / factorial
    }

    private static func reflected(_ index: Int, count: Int) -> Int {
        let period = 2 * count
        var i = index % period
        if i < 0 { i += period }
        return i < count ? i : period - 1 - i
    }

    /// Banded LU of the half-sample-symmetric interpolation equations. Padding each line by 12 edge
    /// samples first reproduces SciPy's nearest-mode spline prefilter.
    private struct SplineSolver {
        let count: Int
        let width: Int
        var matrix: [[Double]]

        init(count: Int, order: Int) {
            self.count = count
            width = order / 2
            let w = width
            matrix = [[Double]](repeating: [Double](repeating: 0, count: 2 * w + 1), count: count)
            for row in 0..<count {
                for delta in -w...w {
                    let column = CompactResampling.reflected(row + delta, count: count)
                    matrix[row][column - row + w] += CompactResampling.basis(Double(delta), order: order)
                }
            }
            for pivot in 0..<count where pivot + 1 < count {
                for row in (pivot + 1)...min(count - 1, pivot + w) {
                    let index = pivot - row + w
                    let factor = matrix[row][index] / matrix[pivot][w]
                    matrix[row][index] = factor
                    for column in (pivot + 1)...min(count - 1, pivot + w) {
                        let rowIndex = column - row + w
                        if rowIndex >= 0 && rowIndex < 2 * w + 1 {
                            matrix[row][rowIndex] -= factor * matrix[pivot][column - pivot + w]
                        }
                    }
                }
            }
        }

        func solve(_ line: inout [Double]) {
            for row in 1..<max(count, 1) {
                for column in max(0, row - width)..<row { line[row] -= matrix[row][column - row + width] * line[column] }
            }
            for row in stride(from: count - 1, through: 0, by: -1) {
                if row + 1 < count {
                    for column in (row + 1)...min(count - 1, row + width) {
                        line[row] -= matrix[row][column - row + width] * line[column]
                    }
                }
                line[row] /= matrix[row][width]
            }
        }
    }

    private static func resizeAxis(_ input: [Double], shape: [Int], axis: Int, length: Int, order: Int) -> [Double] {
        let oldLength = shape[axis]
        let inner = shape[(axis + 1)...].reduce(1, *)
        let outer = input.count / (oldLength * inner)
        let pad = order > 1 ? 12 : 0
        let solver = order > 1 ? SplineSolver(count: oldLength + 2 * pad, order: order) : nil
        // For each output index, the source samples of the padded line and their weights.
        let zoom = Double(oldLength) / Double(length)
        let samples: [[(Int, Double)]] = (0..<length).map { index in
            let coordinate = (Double(index) + 0.5) * zoom - 0.5 + Double(pad)
            if order == 0 { return [(max(0, min(oldLength - 1, Int(floor(coordinate + 0.5)))), 1)] }
            let start = (order % 2 == 1 ? Int(floor(coordinate)) : Int(floor(coordinate + 0.5))) - order / 2
            return (0...order).map { k in
                let source = start + k
                return (min(oldLength + 2 * pad - 1, max(0, source)), basis(coordinate - Double(source), order: order))
            }
        }
        var output = [Double](repeating: 0, count: outer * length * inner)
        var line = [Double](repeating: 0, count: oldLength + 2 * pad)
        for block in 0..<outer {
            for lane in 0..<inner {
                let base = block * oldLength * inner + lane
                for index in 0..<oldLength { line[pad + index] = input[base + index * inner] }
                if let solver {
                    for index in 0..<pad {
                        line[index] = line[pad]
                        line[pad + oldLength + index] = line[pad + oldLength - 1]
                    }
                    solver.solve(&line)
                }
                let outputBase = block * length * inner + lane
                for index in 0..<length {
                    var value = 0.0
                    for (source, weight) in samples[index] { value += line[source] * weight }
                    output[outputBase + index * inner] = value
                }
            }
        }
        return output
    }
}
