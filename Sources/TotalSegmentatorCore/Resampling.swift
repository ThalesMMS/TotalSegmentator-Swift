import Foundation

/// Separable cardinal B-spline interpolation with nearest boundary extension.
/// Coordinates match scipy.ndimage.zoom(grid_mode=False), including nearest-even shape rounding.
public enum Resampling {
    public static func zoom(_ input: Tensor, factors: [Double], order: Int = 0) throws -> Tensor {
        guard factors.count == input.rank, factors.allSatisfy({ $0 > 0 && $0.isFinite }), (0...5).contains(order) else {
            throw TSError.invalid("Zoom needs one finite positive factor per axis and spline order 0...5")
        }
        var shape = [Int]()
        for axis in 0..<input.rank {
            let size = (Double(input.shape[axis]) * factors[axis]).rounded(.toNearestOrEven)
            guard size >= 1, size < Double(Int.max) else { throw TSError.invalid("Zoom creates an empty or oversized axis") }
            shape.append(Int(size))
        }
        return try resize(input, shape: shape, order: order)
    }
    public static func resize(_ input: Tensor, shape: [Int], order: Int = 0, gridMode: Bool = false) throws -> Tensor {
        guard input.rank == shape.count, (0...5).contains(order) else { throw TSError.invalid("Invalid resize rank/order") }
        _ = try checkedCount(shape)
        var output = input
        for axis in 0..<input.rank where output.shape[axis] != shape[axis] {
            output = try resizeAxis(output, axis: axis, length: shape[axis], order: order, gridMode: gridMode)
        }
        return output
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
    /// Banded LU solves the exact half-sample-symmetric interpolation equations.
    /// Padding by 12 replicates SciPy's nearest-mode spline prefilter convention.
    private struct SplineSolver {
        let count: Int
        let width: Int
        var matrix: [[Double]]
        init(count: Int, order: Int) {
            self.count = count
            self.width = order / 2
            let w = width
            matrix = [[Double]](repeating: [Double](repeating: 0, count: 2*w+1), count: count)
            for row in 0..<count {
                for delta in -w...w {
                    let col = Resampling.reflected(row + delta, count: count)
                    matrix[row][col - row + w] += Resampling.basis(Double(delta), order: order)
                }
            }
            for pivot in 0..<count {
                if pivot + 1 >= count { continue }
                for row in (pivot+1)...min(count-1,pivot+w) {
                    let index = pivot-row+w
                    let factor = matrix[row][index] / matrix[pivot][w]
                    matrix[row][index] = factor
                    for col in (pivot+1)...min(count-1,pivot+w) {
                        let rowIndex = col-row+w
                        if rowIndex >= 0 && rowIndex < 2*w+1 {
                            matrix[row][rowIndex] -= factor * matrix[pivot][col-pivot+w]
                        }
                    }
                }
            }
        }
        func solve(_ line: [Double]) -> [Double] {
            var result = line
            for row in 0..<count {
                if row > 0 {
                    for col in max(0,row-width)..<row { result[row] -= matrix[row][col-row+width] * result[col] }
                }
            }
            for row in stride(from: count-1, through: 0, by: -1) {
                if row+1 < count {
                    for col in (row+1)...min(count-1,row+width) { result[row] -= matrix[row][col-row+width] * result[col] }
                }
                result[row] /= matrix[row][width]
            }
            return result
        }
    }
    private static func resizeAxis(_ input: Tensor, axis: Int, length: Int, order: Int, gridMode: Bool) throws -> Tensor {
        var shape = input.shape; shape[axis] = length
        var output = try Tensor(shape: shape)
        let oldLength = input.shape[axis]
        let inner = input.strides[axis]
        let outer = input.count / (oldLength * inner)
        let pad = order > 1 ? 12 : 0
        let solver = order > 1 ? SplineSolver(count: oldLength + 2*pad, order: order) : nil
        var samples = [[(Int,Double)]]()
        for i in 0..<length {
            let position = gridMode ? (Double(i) + 0.5) * Double(oldLength) / Double(length) - 0.5
                : (length == 1 ? 0 : Double(i) * Double(oldLength-1) / Double(length-1))
            let coordinate = position + Double(pad)
            if order == 0 { samples.append([(max(0, min(oldLength-1, Int(floor(coordinate+0.5)))),1)]); continue }
            let start = (order % 2 == 1 ? Int(floor(coordinate)) : Int(floor(coordinate+0.5))) - order/2
            samples.append((0...order).map { k in
                let index = start+k
                return (min(oldLength+2*pad-1,max(0,index)), basis(coordinate-Double(index),order:order))
            })
        }
        for block in 0..<outer { for lane in 0..<inner {
            var line = (0..<oldLength).map { input.values[block*oldLength*inner + $0*inner + lane] }
            if let solver {
                line = [Double](repeating: line[0], count: pad) + line + [Double](repeating: line[oldLength-1], count: pad)
                line = solver.solve(line)
            }
            for dest in 0..<length {
                var value = 0.0
                for (source,weight) in samples[dest] { value += line[source] * weight }
                output.values[block*length*inner + dest*inner + lane] = value
            }
        } }
        return output
    }
    public static func changeSpacing(_ volume: Volume, spacing: [Double], targetShape: [Int]? = nil,
                                     order: Int = 0, removeNegative: Bool = false, forceAffine: Affine? = nil) throws -> Volume {
        guard volume.data.rank == 3 || volume.data.rank == 4, spacing.count == 3,
              spacing.allSatisfy({ $0 > 0 && $0.isFinite }) else { throw TSError.invalid("Spacing requires a 3D or 4D volume") }
        let old = volume.affine.spacing
        var zoom = zip(old,spacing).map { $0 / $1 }
        if let targetShape {
            guard targetShape.count == 3 else { throw TSError.invalid("targetShape must contain three spatial dimensions") }
            _ = try checkedCount(targetShape)
            zoom = (0..<3).map { Double(targetShape[$0]) / Double(volume.data.shape[$0]) }
        }
        if zoom.allSatisfy({ $0 == 1 }) { return volume }
        var data = try self.zoom(volume.data, factors: zoom + (volume.data.rank == 4 ? [1] : []), order: order)
        if removeNegative { data = try data.mapped { $0 < 1e-4 ? 0 : $0 } }
        return try Volume(data: data, affine: forceAffine ?? volume.affine.rescaled(zoom: zoom), labels: volume.labels)
    }
}
