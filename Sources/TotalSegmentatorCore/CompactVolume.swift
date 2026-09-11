import Foundation

/// XYZ dimensions; samples are contiguous in X (the viewer's native layout).
public struct VolumeDimensions: Equatable, Sendable {
    public let width: Int
    public let height: Int
    public let depth: Int
    public let count: Int

    public init(_ xyz: [Int]) throws {
        guard xyz.count == 3 else { throw TSError.invalid("Expected XYZ dimensions") }
        count = try checkedCount(xyz)
        width = xyz[0]; height = xyz[1]; depth = xyz[2]
    }
    public var xyz: [Int] { [width, height, depth] }
    public var dhw: [Int] { [depth, height, width] }
    public func index(x: Int, y: Int, z: Int) -> Int { (z * height + y) * width + x }
}

/// Read-only access permits reorientation without allocating another full CT volume.
public struct ScalarVolumeView: Sendable {
    public let dimensions: VolumeDimensions
    public let affine: Affine
    private let reader: @Sendable (Int, Int, Int) -> Double

    public init(dimensions: VolumeDimensions, affine: Affine,
                read: @escaping @Sendable (Int, Int, Int) -> Double) throws {
        _ = try affine.inverse()
        self.dimensions = dimensions; self.affine = affine; reader = read
    }
    public subscript(x: Int, y: Int, z: Int) -> Double { reader(x, y, z) }

    public func canonical() throws -> ScalarVolumeView {
        let orientation = try affine.orientation()
        let permutation = (0..<3).map { axis in orientation.firstIndex { $0.axis == axis }! }
        let flips = permutation.map { orientation[$0].sign < 0 }
        let old = dimensions.xyz
        let newDimensions = try VolumeDimensions(permutation.map { old[$0] })
        var matrix = affine
        var origin = [Int](repeating: 0, count: 3)
        for axis in 0..<3 where flips[axis] { origin[permutation[axis]] = old[permutation[axis]] - 1 }
        let translated = affine.transform(origin.map(Double.init))
        for row in 0..<3 {
            matrix[row, 3] = translated[row]
            for axis in 0..<3 { matrix[row, axis] = affine[row, permutation[axis]] * (flips[axis] ? -1 : 1) }
        }
        let axes = orientation.map(\.axis)
        let signs = orientation.map(\.sign)
        return try ScalarVolumeView(dimensions: newDimensions, affine: matrix) { x, y, z in
            func coordinate(_ axis: Int) -> Int { axis == 0 ? x : (axis == 1 ? y : z) }
            let a = coordinate(axes[0]), b = coordinate(axes[1]), c = coordinate(axes[2])
            return self[signs[0] < 0 ? old[0] - 1 - a : a,
                        signs[1] < 0 ? old[1] - 1 - b : b,
                        signs[2] < 0 ? old[2] - 1 - c : c]
        }
    }
}

public struct FloatVolume: Sendable {
    public let dimensions: VolumeDimensions
    public let affine: Affine
    public let samples: [Float]

    public init(dimensions: VolumeDimensions, affine: Affine, samples: [Float]) throws {
        guard samples.count == dimensions.count, samples.allSatisfy(\.isFinite) else {
            throw TSError.invalid("Float volume shape or finite sample validation failed")
        }
        _ = try affine.inverse()
        self.dimensions = dimensions; self.affine = affine; self.samples = samples
    }
    public var view: ScalarVolumeView {
        // All shape/affine invariants were checked by the initializer.
        try! ScalarVolumeView(dimensions: dimensions, affine: affine) { x, y, z in
            Double(samples[dimensions.index(x: x, y: y, z: z)])
        }
    }
}

/// Lossless integer labels. A volume has one label per voxel, not one mask per organ.
public struct LabelVolume: Sendable {
    public enum Storage: Sendable {
        case uint8([UInt8])
        case uint16([UInt16])
    }
    public let dimensions: VolumeDimensions
    public let affine: Affine
    public let labels: [Int: String]
    public let storage: Storage

    public init(dimensions: VolumeDimensions, affine: Affine, labels: [Int: String], storage: Storage) throws {
        guard labels.keys.allSatisfy({ $0 > 0 && $0 <= Int(UInt16.max) }) else {
            throw TSError.invalid("Label IDs must be in 1...65535")
        }
        _ = try affine.inverse()
        var allowed = [Bool](repeating: false, count: 65536)
        allowed[0] = true
        for label in labels.keys { allowed[label] = true }
        switch storage {
        case .uint8(let data):
            guard data.count == dimensions.count, data.allSatisfy({ allowed[Int($0)] }) else {
                throw TSError.invalid("Invalid compact label data")
            }
        case .uint16(let data):
            guard data.count == dimensions.count, data.allSatisfy({ allowed[Int($0)] }) else {
                throw TSError.invalid("Invalid compact label data")
            }
        }
        self.dimensions = dimensions; self.affine = affine; self.labels = labels; self.storage = storage
    }
    public var payloadByteCount: Int {
        switch storage { case .uint8(let data): return data.count; case .uint16(let data): return data.count * 2 }
    }
    public func label(at index: Int) -> Int {
        switch storage { case .uint8(let data): return Int(data[index]); case .uint16(let data): return Int(data[index]) }
    }
    public func mask(slice: Int, label: Int) throws -> Data {
        guard slice >= 0, slice < dimensions.depth, labels[label] != nil else {
            throw TSError.invalid("Unknown slice or label")
        }
        let count = dimensions.width * dimensions.height
        return Data((0..<count).map { self.label(at: slice * count + $0) == label ? 1 : 0 })
    }
}
