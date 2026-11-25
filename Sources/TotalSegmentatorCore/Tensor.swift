//
//  Tensor.swift
//  TotalSegmentatorCore
//
//  Dense C-order storage. The last axis is contiguous, matching NumPy's default order.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation

/// Dense C-order storage. The last axis is contiguous, matching NumPy's default order.
public struct Tensor: Sendable {
    public let shape: [Int]
    public let strides: [Int]
    public var values: [Double]

    public init(shape: [Int], values: [Double]) throws {
        let count = try checkedCount(shape)
        guard values.count == count else { throw TSError.invalid("Shape/data length mismatch") }
        self.shape = shape
        self.values = values
        var strides = [Int](repeating: 1, count: shape.count)
        if shape.count > 1 {
            for i in stride(from: shape.count - 2, through: 0, by: -1) {
                strides[i] = strides[i + 1] * shape[i + 1]
            }
        }
        self.strides = strides
    }
    public init(shape: [Int], repeating value: Double = 0) throws {
        try self.init(shape: shape, values: [Double](repeating: value, count: checkedCount(shape)))
    }
    public var count: Int { values.count }
    public var rank: Int { shape.count }
    public func offset(_ index: [Int]) throws -> Int {
        guard index.count == rank else { throw TSError.invalid("Index rank mismatch") }
        var offset = 0
        for axis in 0..<rank {
            guard index[axis] >= 0, index[axis] < shape[axis] else { throw TSError.invalid("Index out of bounds") }
            offset += index[axis] * strides[axis]
        }
        return offset
    }
    public func index(_ offset: Int) -> [Int] {
        (0..<rank).map { (offset / strides[$0]) % shape[$0] }
    }
    public func reshaped(_ shape: [Int]) throws -> Tensor {
        try Tensor(shape: shape, values: values)
    }
    public func mapped(_ transform: (Double) -> Double) throws -> Tensor {
        try Tensor(shape: shape, values: values.map(transform))
    }
    public func transposed(_ axes: [Int]) throws -> Tensor {
        guard axes.sorted() == Array(0..<rank) else { throw TSError.invalid("Not an axis permutation") }
        var output = try Tensor(shape: axes.map { shape[$0] })
        for out in 0..<count {
            let coordinates = output.index(out)
            var source = 0
            for axis in 0..<rank { source += coordinates[axis] * strides[axes[axis]] }
            output.values[out] = values[source]
        }
        return output
    }
    public func flipped(axes: [Int]) throws -> Tensor {
        guard Set(axes).count == axes.count, axes.allSatisfy({ (0..<rank).contains($0) }) else {
            throw TSError.invalid("Invalid flip axes")
        }
        var output = self
        for out in 0..<count {
            var source = out
            for axis in axes {
                let coordinate = (out / strides[axis]) % shape[axis]
                source += (shape[axis] - 1 - 2 * coordinate) * strides[axis]
            }
            output.values[out] = values[source]
        }
        return output
    }
    public func cropped(_ bounds: [[Int]]) throws -> Tensor {
        guard bounds.count == rank else { throw TSError.invalid("Bounding-box rank mismatch") }
        for axis in 0..<rank {
            guard bounds[axis].count == 2, bounds[axis][0] >= 0,
                  bounds[axis][1] <= shape[axis], bounds[axis][0] < bounds[axis][1] else {
                throw TSError.invalid("Invalid or empty bounding box")
            }
        }
        var output = try Tensor(shape: bounds.map { $0[1] - $0[0] })
        for out in 0..<output.count {
            let coords = output.index(out)
            var source = 0
            for axis in 0..<rank { source += (coords[axis] + bounds[axis][0]) * strides[axis] }
            output.values[out] = values[source]
        }
        return output
    }
    public mutating func insert(_ source: Tensor, at start: [Int]) throws {
        guard source.rank == rank, start.count == rank,
              (0..<rank).allSatisfy({ start[$0] >= 0 && start[$0] + source.shape[$0] <= shape[$0] }) else {
            throw TSError.invalid("Inserted tensor does not fit destination")
        }
        for src in 0..<source.count {
            let coords = source.index(src)
            var dest = 0
            for axis in 0..<rank { dest += (coords[axis] + start[axis]) * strides[axis] }
            values[dest] = source.values[src]
        }
    }
    public static func concatenate(_ tensors: [Tensor], axis: Int) throws -> Tensor {
        guard let first = tensors.first, (0..<first.rank).contains(axis) else {
            throw TSError.invalid("Invalid concatenation")
        }
        var shape = first.shape
        shape[axis] = 0
        for tensor in tensors {
            guard tensor.rank == first.rank,
                  (0..<first.rank).allSatisfy({ $0 == axis || tensor.shape[$0] == first.shape[$0] }) else {
                throw TSError.invalid("Concatenation shape mismatch")
            }
            shape[axis] += tensor.shape[axis]
        }
        var result = try Tensor(shape: shape)
        var start = [Int](repeating: 0, count: first.rank)
        for tensor in tensors {
            try result.insert(tensor, at: start)
            start[axis] += tensor.shape[axis]
        }
        return result
    }
}
