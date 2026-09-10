import Foundation

public enum Morphology {
    public static func components(_ input: Tensor, connectivity: Int = 1) throws -> (Tensor, [Int]) {
        guard input.rank >= 1, input.rank <= 3, (1...input.rank).contains(connectivity) else {
            throw TSError.invalid("Components support 1D–3D, connectivity 1...rank")
        }
        let deltas = neighborDeltas(rank: input.rank, connectivity: connectivity)
        var labels = try Tensor(shape: input.shape)
        var sizes = [0]
        var queue = [Int]()
        for seed in 0..<input.count {
            if input.values[seed] == 0 { sizes[0] += 1; continue }
            if labels.values[seed] != 0 { continue }
            let label = sizes.count
            queue.removeAll(keepingCapacity: true)
            queue.append(seed)
            labels.values[seed] = Double(label)
            var head = 0
            while head < queue.count {
                let offset = queue[head]; head += 1
                let coords = input.index(offset)
                for delta in deltas {
                    var next = offset
                    var valid = true
                    for axis in 0..<input.rank {
                        let coordinate = coords[axis] + delta[axis]
                        if coordinate < 0 || coordinate >= input.shape[axis] { valid = false; break }
                        next += delta[axis] * input.strides[axis]
                    }
                    if valid && input.values[next] != 0 && labels.values[next] == 0 {
                        labels.values[next] = Double(label); queue.append(next)
                    }
                }
            }
            sizes.append(queue.count)
        }
        return (labels,sizes)
    }
    private static func neighborDeltas(rank: Int, connectivity: Int) -> [[Int]] {
        var result = [[Int]]()
        func visit(_ prefix: [Int]) {
            if prefix.count == rank {
                let norm = prefix.reduce(0) { $0 + abs($1) }
                if norm > 0 && norm <= connectivity { result.append(prefix) }
                return
            }
            for delta in -1...1 { visit(prefix + [delta]) }
        }
        visit([])
        return result
    }
    public static func largestBlob(_ input: Tensor) throws -> Tensor {
        let (labels,sizes) = try components(input)
        guard sizes.count > 1 else { return input }
        var largest = 1
        for label in 1..<sizes.count where sizes[label] > sizes[largest] { largest = label }
        return try labels.mapped { $0 == Double(largest) ? 1 : 0 }
    }
    /// Compatibility interval is (lower, upper], NOT [lower, upper].
    public static func removeSmallBlobs(_ input: Tensor, lower: Double = 10, upper: Double = 30) throws -> Tensor {
        guard lower <= upper else { throw TSError.invalid("Invalid blob size interval") }
        let (labels,sizes) = try components(input)
        guard sizes.count > 1 else { return input }
        return try labels.mapped { value in
            let label = Int(value)
            return label != 0 && Double(sizes[label]) > lower && Double(sizes[label]) <= upper ? 1 : 0
        }
    }
    public static func filterLabels(_ input: Tensor, labelIDs: [Int], largest: Bool, lower: Double = 10, upper: Double = 30) throws -> Tensor {
        var output = input
        for label in labelIDs {
            let mask = try input.mapped { $0 == Double(label) ? 1 : 0 }
            let clean = try largest ? largestBlob(mask) : removeSmallBlobs(mask, lower: lower, upper: upper)
            for i in 0..<input.count where input.values[i] == Double(label) {
                output.values[i] = clean.values[i] > 0 ? Double(label) : 0
            }
        }
        return output
    }
    public static func binary(_ input: Tensor, operation: String, iterations: Int = 1) throws -> Tensor {
        guard input.rank <= 3, ["dilation","erosion","closing","opening"].contains(operation) else {
            throw TSError.invalid("Invalid morphology operation/rank")
        }
        if operation == "closing" {
            return try binary(binary(input, operation: "dilation", iterations: iterations), operation: "erosion", iterations: iterations)
        }
        if operation == "opening" {
            return try binary(binary(input, operation: "erosion", iterations: iterations), operation: "dilation", iterations: iterations)
        }
        var result = try input.mapped { $0 != 0 ? 1 : 0 }
        let dilate = operation == "dilation"
        let deltas = [[Int](repeating: 0, count: input.rank)] + neighborDeltas(rank: input.rank, connectivity: 1)
        var pass = 0
        while iterations <= 0 || pass < iterations {
            var next = result
            var changed = false
            for i in 0..<input.count {
                let coords = result.index(i)
                var value = !dilate
                for delta in deltas {
                    var valid = true
                    var source = i
                    for axis in 0..<input.rank {
                        let coordinate = coords[axis] + delta[axis]
                        if coordinate < 0 || coordinate >= input.shape[axis] { valid = false; break }
                        source += delta[axis] * input.strides[axis]
                    }
                    let foreground = valid && result.values[source] != 0
                    if dilate && foreground { value = true; break }
                    if !dilate && !foreground { value = false; break }
                }
                next.values[i] = value ? 1 : 0
                changed = changed || next.values[i] != result.values[i]
            }
            result = next; pass += 1
            if !changed { break }
        }
        return result
    }
    public static func outsideMask(_ input: Tensor, mask: Tensor, margin: Int = 1) throws -> Tensor {
        guard input.shape == mask.shape else { throw TSError.invalid("Mask shape mismatch") }
        let expanded = try binary(mask, operation: "dilation", iterations: margin)
        var result = input
        for i in 0..<result.count where expanded.values[i] == 0 { result.values[i] = 0 }
        return result
    }
    public static func skin(ct: Tensor, body: Tensor) throws -> Tensor {
        guard ct.shape == body.shape else { throw TSError.invalid("Body/CT shape mismatch") }
        let outer = try binary(body, operation: "dilation")
        let inner = try binary(outer, operation: "erosion", iterations: 3)
        var result = outer
        for i in 0..<ct.count {
            result.values[i] = ct.values[i] > -200 && ct.values[i] < 250 ? outer.values[i] - inner.values[i] : 0
        }
        return try removeSmallBlobs(result, lower: 5, upper: 1e10)
    }
}
