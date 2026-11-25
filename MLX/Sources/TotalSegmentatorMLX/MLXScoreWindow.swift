//
//  MLXScoreWindow.swift
//  TotalSegmentatorMLX
//
//  Geometry of one Gaussian sliding-window pass. XYZ values have X fastest; the padded volume holds
//  the input at `beforeXYZ`, as in upstream nnU-Net padding.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import MLX

/// Geometry of one Gaussian sliding-window pass. XYZ values have X fastest; the
/// padded volume holds the input at `beforeXYZ`, as in upstream nnU-Net padding.
public struct MLXSlidingWindowPlan: Sendable {
    public let inputXYZ: [Int]
    public let paddedXYZ: [Int]
    public let beforeXYZ: [Int]
    public let patchDHW: [Int]
    public let startsDHW: [[Int]]
    /// Patch importance map with X fastest, already quantized as the accumulator expects.
    public let importance: [Float]
    /// Reproduces the reference Float16 rounding of scores, weights and normalized scores.
    public let roundsToFloat16: Bool

    public init(inputXYZ: [Int], paddedXYZ: [Int], beforeXYZ: [Int], patchDHW: [Int], startsDHW: [[Int]],
                importance: [Float], roundsToFloat16: Bool) throws {
        guard inputXYZ.count == 3, paddedXYZ.count == 3, beforeXYZ.count == 3, patchDHW.count == 3,
              startsDHW.count == 3, patchDHW.allSatisfy({ $0 > 0 }),
              (0..<3).allSatisfy({ axis in
                  inputXYZ[axis] > 0 && beforeXYZ[axis] >= 0
                      && beforeXYZ[axis] + inputXYZ[axis] <= paddedXYZ[axis]
              }),
              (0..<3).allSatisfy({ axis in
                  Self.covers(startsDHW[axis], patch: patchDHW[axis], extent: paddedXYZ[2 - axis])
              }),
              importance.count == patchDHW.reduce(1, *), importance.allSatisfy({ $0.isFinite && $0 > 0 }) else {
            throw MLXSegmentationError.invalidInput("Invalid sliding-window geometry or importance map.")
        }
        self.inputXYZ = inputXYZ; self.paddedXYZ = paddedXYZ; self.beforeXYZ = beforeXYZ
        self.patchDHW = patchDHW; self.startsDHW = startsDHW
        self.importance = importance; self.roundsToFloat16 = roundsToFloat16
    }

    /// Increasing origins that tile the whole extent without gaps. The Z window
    /// relies on this: a plane below the next origin can no longer change.
    private static func covers(_ starts: [Int], patch: Int, extent: Int) -> Bool {
        guard starts.first == 0, let last = starts.last, last + patch == extent else { return false }
        return zip(starts, starts.dropFirst()).allSatisfy { $1 > $0 && $1 - $0 <= patch }
    }
}

/// Gaussian-weighted logit sums for one patch depth of padded planes and every
/// channel. Z slots are circular: a finished plane is reduced to labels and its
/// slot is cleared for a later plane, so resident memory does not grow with the
/// number of slices. All arithmetic mirrors the disk accumulator in the core.
///
/// Updates read a block, evaluate it, then write it back in a second evaluation.
/// MLX retains buffers read by a command buffer until it completes; reading and
/// writing the window in one graph prevents buffer donation and copies the whole
/// window for every block.
final class MLXScoreWindow {
    private let depth: Int
    private let type: DType
    private let gpu: MLX.Stream
    private let stream: StreamOrDevice
    private var scores: MLXArray
    private var weights: MLXArray

    init(depth: Int, height: Int, width: Int, channels: Int, roundsToFloat16: Bool, stream gpu: MLX.Stream) {
        self.depth = depth
        self.gpu = gpu
        stream = .stream(gpu)
        type = roundsToFloat16 ? .float16 : .float32
        scores = MLX.zeros([depth, height, width, channels], dtype: type, stream: stream)
        weights = MLX.zeros([depth, height, width], dtype: type, stream: stream)
        eval(scores, weights)
    }

    /// Circular slot runs for the absolute planes `z..<z+count`, with the offset
    /// of each run inside that plane range.
    private func runs(from z: Int, count: Int) -> [(slots: Range<Int>, offset: Int)] {
        var result: [(slots: Range<Int>, offset: Int)] = []
        var offset = 0
        while offset < count {
            let slot = (z + offset) % depth
            let length = min(count - offset, depth - slot)
            result.append((slot ..< slot + length, offset))
            offset += length
        }
        return result
    }

    /// Adds one patch's importance map, `[D, H, W]` Float32, at the padded origin.
    func addWeights(_ importance: MLXArray, z: Int, y: Int, x: Int) {
        let rows = y ..< y + importance.dim(1), columns = x ..< x + importance.dim(2)
        for run in runs(from: z, count: importance.dim(0)) {
            let part = importance[run.offset ..< run.offset + run.slots.count, stream: stream]
            let current = weights[run.slots, rows, columns, stream: stream].asType(.float32, stream: stream)
            let next = MLX.add(current, part, stream: stream).asType(type, stream: stream)
            completeReads(next)
            weights[run.slots, rows, columns, stream: stream] = next
            eval(weights)
        }
    }

    /// Adds weighted logits, `[D, H, W, C]` Float32, for a contiguous channel range.
    func addScores(_ weighted: MLXArray, z: Int, y: Int, x: Int, channels: Range<Int>) {
        let rows = y ..< y + weighted.dim(1), columns = x ..< x + weighted.dim(2)
        for run in runs(from: z, count: weighted.dim(0)) {
            let part = weighted[run.offset ..< run.offset + run.slots.count, stream: stream]
            let current = scores[run.slots, rows, columns, channels, stream: stream]
                .asType(.float32, stream: stream)
            let next = MLX.add(current, part, stream: stream).asType(type, stream: stream)
            completeReads(next)
            scores[run.slots, rows, columns, channels, stream: stream] = next
            eval(scores)
        }
    }

    private func completeReads(_ block: MLXArray) {
        eval(block)
        gpu.synchronize()
    }

    /// First channel with the highest normalized score for each voxel of the
    /// requested planes and crop, planes in increasing Z and X fastest.
    func labels(z: Int, count: Int, rows: Range<Int>, columns: Range<Int>,
                planesPerStep: Int = 4) throws -> [UInt8] {
        var result: [UInt8] = []
        result.reserveCapacity(count * rows.count * columns.count)
        try normalized(z: z, count: count, rows: rows, columns: columns, planesPerStep: planesPerStep) { block in
            let best = argMax(block, axis: -1, stream: stream).asType(.uint8, stream: stream)
            eval(best)
            result.append(contentsOf: best.asArray(UInt8.self))
        }
        return result
    }

    /// Normalized scores of the requested planes and crop in the accumulator's precision, planes in increasing
    /// Z, then X, then channels fastest (Isis issue #2756).
    func scores(z: Int, count: Int, rows: Range<Int>, columns: Range<Int>,
                planesPerStep: Int = 4) throws -> [Float] {
        var result: [Float] = []
        result.reserveCapacity(count * rows.count * columns.count * scores.dim(3))
        try normalized(z: z, count: count, rows: rows, columns: columns, planesPerStep: planesPerStep) { block in
            let values = block.asType(.float32, stream: stream)
            eval(values)
            result.append(contentsOf: values.asArray(Float.self))
        }
        return result
    }

    /// Hands each step of planes to `consume` as scores divided by their weights, rounded as the accumulator is.
    private func normalized(z: Int, count: Int, rows: Range<Int>, columns: Range<Int>, planesPerStep: Int,
                            consume: (MLXArray) throws -> Void) throws {
        for run in runs(from: z, count: count) {
            for first in stride(from: run.slots.lowerBound, to: run.slots.upperBound, by: planesPerStep) {
                let slots = first ..< min(first + planesPerStep, run.slots.upperBound)
                let sums = scores[slots, rows, columns, stream: stream].asType(.float32, stream: stream)
                let norm = weights[slots, rows, columns, stream: stream].asType(.float32, stream: stream)
                let normalized = divide(sums, expandedDimensions(norm, axis: -1, stream: stream), stream: stream)
                    .asType(type, stream: stream)
                let valid = logicalAnd(all(norm .> 0, stream: stream),
                                       all(isFinite(normalized, stream: stream), stream: stream), stream: stream)
                eval(valid, normalized)
                guard valid.item(Bool.self) else {
                    throw MLXSegmentationError.invalidInput("Uncovered voxel or nonfinite accumulated score.")
                }
                try consume(normalized)
            }
        }
        // The next write to these slots must be able to reuse the window buffer.
        gpu.synchronize()
    }

    /// Clears finished planes so their slots can accumulate later planes.
    func clear(z: Int, count: Int) {
        for run in runs(from: z, count: count) {
            let slots = run.slots
            scores[slots, stream: stream] = MLX.zeros([slots.count] + Array(scores.shape.dropFirst()),
                                                      dtype: type, stream: stream)
            weights[slots, stream: stream] = MLX.zeros([slots.count] + Array(weights.shape.dropFirst()),
                                                       dtype: type, stream: stream)
        }
        eval(scores, weights)
    }
}
