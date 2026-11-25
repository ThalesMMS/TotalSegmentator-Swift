//
//  Geometry.swift
//  TotalSegmentatorCore
//
//  Models affine volume geometry and computes coordinate transforms, orientation, spacing, and
//  cropped grids.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation

public struct Affine: Sendable {
    public var values: [Double]
    public init(_ values: [Double]) throws {
        guard values.count == 16, values.allSatisfy(\.isFinite),
              abs(values[12]) < 1e-10, abs(values[13]) < 1e-10,
              abs(values[14]) < 1e-10, abs(values[15] - 1) < 1e-10 else {
            throw TSError.invalid("Expected a finite 4x4 affine matrix with last row [0,0,0,1]")
        }
        self.values = values
    }
    public static var identity: Affine {
        // Constant is validated by construction.
        try! Affine([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1])
    }
    public subscript(_ row: Int, _ column: Int) -> Double {
        get { values[row * 4 + column] }
        set { values[row * 4 + column] = newValue }
    }
    public var spacing: [Double] {
        (0..<3).map { column in sqrt((0..<3).reduce(0) { $0 + self[$1,column] * self[$1,column] }) }
    }
    public var determinant: Double {
        self[0,0] * (self[1,1] * self[2,2] - self[1,2] * self[2,1])
        - self[0,1] * (self[1,0] * self[2,2] - self[1,2] * self[2,0])
        + self[0,2] * (self[1,0] * self[2,1] - self[1,1] * self[2,0])
    }
    public func transform(_ point: [Double]) -> [Double] {
        precondition(point.count == 3)
        return (0..<3).map { row in
            self[row,0] * point[0] + self[row,1] * point[1] + self[row,2] * point[2] + self[row,3]
        }
    }
    public func inverse() throws -> Affine {
        var a = (0..<4).map { row in (0..<8).map { col in col < 4 ? self[row,col] : (col - 4 == row ? 1.0 : 0.0) } }
        for col in 0..<4 {
            let pivot = (col..<4).max { abs(a[$0][col]) < abs(a[$1][col]) }!
            guard abs(a[pivot][col]) > 1e-14 else { throw TSError.invalid("Singular affine") }
            a.swapAt(col, pivot)
            let divisor = a[col][col]
            for j in 0..<8 { a[col][j] /= divisor }
            for row in 0..<4 where row != col {
                let factor = a[row][col]
                for j in 0..<8 { a[row][j] -= factor * a[col][j] }
            }
        }
        return try Affine(a.flatMap { Array($0[4..<8]) })
    }
    public func shifted(voxels: [Int]) -> Affine {
        var result = self
        let origin = transform(voxels.map(Double.init))
        for row in 0..<3 { result[row,3] = origin[row] }
        return result
    }
    public func rescaled(zoom: [Double]) throws -> Affine {
        guard zoom.count == 3, zoom.allSatisfy({ $0 > 0 && $0.isFinite }) else { throw TSError.invalid("Invalid zoom") }
        var result = self
        for col in 0..<3 { for row in 0..<3 { result[row,col] /= zoom[col] } }
        return result
    }
    /// Closest orthogonal rotation via Newton polar decomposition (the SVD polar factor).
    public func orientation() throws -> [(axis: Int, sign: Int)] {
        var rotation = Affine.identity
        let scales = spacing
        guard scales.allSatisfy({ $0 > 0 }) else { throw TSError.invalid("Degenerate orientation") }
        for row in 0..<3 { for col in 0..<3 { rotation[row,col] = self[row,col] / scales[col] } }
        for _ in 0..<100 {
            let inverse = try rotation.inverse()
            var next = rotation
            var change = 0.0
            for row in 0..<3 { for col in 0..<3 {
                next[row,col] = 0.5 * (rotation[row,col] + inverse[col,row])
                change = max(change, abs(next[row,col] - rotation[row,col]))
            } }
            rotation = next
            if change < 1e-12 { break }
        }
        var result = [(axis: Int, sign: Int)]()
        var available = Set(0..<3)
        for col in 0..<3 {
            let axis = available.sorted().max { abs(rotation[$0,col]) < abs(rotation[$1,col]) }!
            result.append((axis, rotation[axis,col] < 0 ? -1 : 1))
            available.remove(axis)
        }
        return result
    }
}

public struct Volume: Sendable {
    public var data: Tensor
    public var affine: Affine
    public var labels: [Int:String]
    public init(data: Tensor, affine: Affine = .identity, labels: [Int:String] = [:]) {
        self.data = data; self.affine = affine; self.labels = labels
    }
    public func cropped(_ bounds: [[Int]]) throws -> Volume {
        guard data.rank == 3 else { throw TSError.invalid("Only supports 3D images") }
        return try Volume(data: data.cropped(bounds), affine: affine.shifted(voxels: bounds.map { $0[0] }), labels: labels)
    }
    public func reoriented(target: [Int] = [1,1,1]) throws -> Volume {
        guard data.rank == 3, target.count == 3, target.allSatisfy({ abs($0) == 1 }) else {
            throw TSError.invalid("Reorientation requires a 3D volume and three axis signs")
        }
        let old = try affine.orientation()
        var permutation = [Int](repeating: 0, count: 3)
        for i in 0..<3 { permutation[old[i].axis] = i }
        let flips = (0..<3).filter { old[permutation[$0]].sign != target[$0] }
        let data = try self.data.transposed(permutation).flipped(axes: flips)
        var newAffine = affine
        var oldOrigin = [Int](repeating: 0, count: 3)
        for axis in flips { oldOrigin[permutation[axis]] = self.data.shape[permutation[axis]] - 1 }
        let origin = affine.transform(oldOrigin.map(Double.init))
        for row in 0..<3 {
            newAffine[row,3] = origin[row]
            for col in 0..<3 { newAffine[row,col] = affine[row,permutation[col]] * (flips.contains(col) ? -1 : 1) }
        }
        return Volume(data: data, affine: newAffine, labels: labels)
    }
}
