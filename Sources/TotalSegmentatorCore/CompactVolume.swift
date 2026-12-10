//
//  CompactVolume.swift
//  TotalSegmentatorCore
//
//  XYZ dimensions; samples are contiguous in X (the viewer's native layout).
//
//  Thales Matheus Mendonça Santos — September 2026
//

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

/// Stored scalars, X fastest, with one linear modality transform per Z plane.
/// A value is `Double(stored) * slope + intercept`, as the viewer computes it.
public struct ScalarSampleBuffer: @unchecked Sendable {
    public enum Format: Sendable { case int16, uint16, float32, float64 }
    public let data: Data
    public let format: Format
    public let slopes: [Double]
    public let intercepts: [Double]

    public init(data: Data, format: Format, slopes: [Double], intercepts: [Double]) {
        self.data = data; self.format = format; self.slopes = slopes; self.intercepts = intercepts
    }

    var bytesPerSample: Int {
        switch format { case .int16, .uint16: 2; case .float32: 4; case .float64: 8 }
    }

    /// NaN for a nonfinite stored or transformed value, as the viewer reports nil.
    func value(offset: Int, plane: Int) -> Double {
        let stored: Double = data.withUnsafeBytes { bytes in
            switch format {
            case .int16: Double(bytes.loadUnaligned(fromByteOffset: offset * 2, as: Int16.self))
            case .uint16: Double(bytes.loadUnaligned(fromByteOffset: offset * 2, as: UInt16.self))
            case .float32: Double(bytes.loadUnaligned(fromByteOffset: offset * 4, as: Float.self))
            case .float64: bytes.loadUnaligned(fromByteOffset: offset * 8, as: Double.self)
            }
        }
        guard stored.isFinite else { return .nan }
        let result = stored * slopes[plane] + intercepts[plane]
        return result.isFinite ? result : .nan
    }
}

/// Read-only access permits reorientation without allocating another full CT volume.
public struct ScalarVolumeView: Sendable {
    /// A direct buffer and the canonical-to-stored index tables, when known.
    struct Direct: Sendable {
        let samples: ScalarSampleBuffer
        /// Per view axis and index: stored linear offset and stored Z plane contributions.
        let offsets: [[Int]]
        let planes: [[Int]]
        /// Values are cast to Int32 after the modality transform, as a cropped image is.
        var truncatesToInt32 = false
    }

    public let dimensions: VolumeDimensions
    public let affine: Affine
    private let reader: @Sendable (Int, Int, Int) -> Double
    let direct: Direct?

    public init(dimensions: VolumeDimensions, affine: Affine,
                read: @escaping @Sendable (Int, Int, Int) -> Double) throws {
        _ = try affine.inverse()
        self.dimensions = dimensions; self.affine = affine; reader = read; direct = nil
    }

    /// Reads a stored buffer without a closure call per sample during resampling.
    public init(dimensions: VolumeDimensions, affine: Affine, samples: ScalarSampleBuffer) throws {
        _ = try affine.inverse()
        guard samples.data.count == dimensions.count * samples.bytesPerSample,
              samples.slopes.count == dimensions.depth, samples.intercepts.count == dimensions.depth,
              zip(samples.slopes, samples.intercepts).allSatisfy({ $0.isFinite && $1.isFinite }) else {
            throw TSError.invalid("Scalar buffer does not match the volume dimensions")
        }
        let width = dimensions.width, plane = dimensions.width * dimensions.height
        self.dimensions = dimensions; self.affine = affine
        direct = Direct(samples: samples,
                        offsets: [Array(0..<dimensions.width), (0..<dimensions.height).map { $0 * width },
                                  (0..<dimensions.depth).map { $0 * plane }],
                        planes: [[Int](repeating: 0, count: dimensions.width),
                                 [Int](repeating: 0, count: dimensions.height), Array(0..<dimensions.depth)])
        reader = { x, y, z in samples.value(offset: (z * dimensions.height + y) * width + x, plane: z) }
    }

    private init(dimensions: VolumeDimensions, affine: Affine, direct: Direct?,
                 read: @escaping @Sendable (Int, Int, Int) -> Double) {
        self.dimensions = dimensions; self.affine = affine; self.direct = direct; reader = read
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
        _ = try matrix.inverse()
        let direct = direct.map { direct in
            // View axis k reads stored axis permutation[k], reversed when flipped.
            func reoriented(_ table: [[Int]]) -> [[Int]] {
                (0..<3).map { k in flips[k] ? Array(table[permutation[k]].reversed()) : table[permutation[k]] }
            }
            return Direct(samples: direct.samples, offsets: reoriented(direct.offsets), planes: reoriented(direct.planes),
                          truncatesToInt32: direct.truncatesToInt32)
        }
        return ScalarVolumeView(dimensions: newDimensions, affine: matrix, direct: direct) { x, y, z in
            func coordinate(_ axis: Int) -> Int { axis == 0 ? x : (axis == 1 ? y : z) }
            let a = coordinate(axes[0]), b = coordinate(axes[1]), c = coordinate(axes[2])
            return self[signs[0] < 0 ? old[0] - 1 - a : a,
                        signs[1] < 0 ? old[1] - 1 - b : b,
                        signs[2] < 0 ? old[2] - 1 - c : c]
        }
    }
}

extension ScalarVolumeView {
    /// A 3D volume as `NIfTI.read` returns it, with Z fastest, copied into a stored buffer with X fastest, so that
    /// preparation resamples it through the parallel direct path, as it does a viewer's volume, instead of one
    /// closure call per corner on one thread. Values are kept exactly: Float32 when every value is one, Float64
    /// otherwise.
    public init(_ volume: Volume) throws {
        guard volume.data.shape.count == 3 else { throw TSError.invalid("Expected a three-dimensional volume") }
        let dimensions = try VolumeDimensions(volume.data.shape)
        let values = volume.data.values
        let float32 = values.allSatisfy { Double(Float($0)) == $0 }
        let width = dimensions.width, height = dimensions.height, depth = dimensions.depth
        var data = Data(count: dimensions.count * (float32 ? 4 : 8))
        values.withUnsafeBufferPointer { values in
            data.withUnsafeMutableBytes { raw in
                let values = values.baseAddress!
                func copy<T>(_ output: UnsafeMutablePointer<T>, _ convert: @escaping (Double) -> T) {
                    DispatchQueue.concurrentPerform(iterations: depth) { z in
                        for y in 0..<height {
                            let row = output + (z * height + y) * width
                            for x in 0..<width { row[x] = convert(values[(x * height + y) * depth + z]) }
                        }
                    }
                }
                if float32 {
                    copy(raw.bindMemory(to: Float.self).baseAddress!) { Float($0) }
                } else {
                    copy(raw.bindMemory(to: Double.self).baseAddress!) { $0 }
                }
            }
        }
        try self.init(dimensions: dimensions, affine: volume.affine,
                      samples: ScalarSampleBuffer(data: data, format: float32 ? .float32 : .float64,
                                                  slopes: [Double](repeating: 1, count: depth),
                                                  intercepts: [Double](repeating: 0, count: depth)))
    }

    /// The voxels of `crop` with the origin moved to its first voxel. Values are cast to Int32, as
    /// TotalSegmentator stores the cropped image (Isis issue #2757); a value beyond Int32 reads as NaN.
    public func cropped(_ crop: CompactCrop) throws -> ScalarVolumeView {
        guard (0..<3).allSatisfy({ crop.upper[$0] <= dimensions.xyz[$0] }) else {
            throw TSError.invalid("The crop box exceeds the volume")
        }
        let lower = crop.lower
        let direct = direct.map { direct in
            Direct(samples: direct.samples, offsets: (0..<3).map { Array(direct.offsets[$0][lower[$0] ..< crop.upper[$0]]) },
                   planes: (0..<3).map { Array(direct.planes[$0][lower[$0] ..< crop.upper[$0]]) }, truncatesToInt32: true)
        }
        return ScalarVolumeView(dimensions: crop.dimensions, affine: affine.shifted(voxels: lower), direct: direct) {
            x, y, z in Self.int32(self[x + lower[0], y + lower[1], z + lower[2]])
        }
    }

    /// numpy's `astype(np.int32)`: truncation toward zero.
    static func int32(_ value: Double) -> Double {
        value.isFinite && value > -2_147_483_649 && value < 2_147_483_648 ? value.rounded(.towardZero) : .nan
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
        let valid: Bool
        switch storage {
        case .uint8(let data): valid = data.count == dimensions.count && Self.contains(only: allowed, data)
        case .uint16(let data): valid = data.count == dimensions.count && Self.contains(only: allowed, data)
        }
        guard valid else { throw TSError.invalid("Invalid compact label data") }
        self.dimensions = dimensions; self.affine = affine; self.labels = labels; self.storage = storage
    }
    /// Pointer loops keep validation of large volumes fast in unoptimized builds.
    private static func contains(only allowed: [Bool], _ data: [UInt8]) -> Bool {
        allowed.withUnsafeBufferPointer { allowed in
            data.withUnsafeBufferPointer { values in
                var index = 0
                while index < values.count {
                    if !allowed[Int(values[index])] { return false }
                    index += 1
                }
                return true
            }
        }
    }

    private static func contains(only allowed: [Bool], _ data: [UInt16]) -> Bool {
        allowed.withUnsafeBufferPointer { allowed in
            data.withUnsafeBufferPointer { values in
                var index = 0
                while index < values.count {
                    if !allowed[Int(values[index])] { return false }
                    index += 1
                }
                return true
            }
        }
    }

    public var payloadByteCount: Int {
        switch storage { case .uint8(let data): return data.count; case .uint16(let data): return data.count * 2 }
    }
    public func label(at index: Int) -> Int {
        switch storage { case .uint8(let data): return Int(data[index]); case .uint16(let data): return Int(data[index]) }
    }
    /// This volume pasted at `crop` into a background volume of the original grid (`undo_crop`).
    public func uncropped(_ crop: CompactCrop, into dimensions: VolumeDimensions, affine: Affine) throws -> LabelVolume {
        guard self.dimensions == crop.dimensions, (0..<3).allSatisfy({ crop.upper[$0] <= dimensions.xyz[$0] }) else {
            throw TSError.invalid("The crop does not fit the original volume")
        }
        func paste<Label: FixedWidthInteger>(_ values: [Label]) -> [Label] {
            var output = [Label](repeating: 0, count: dimensions.count)
            let width = self.dimensions.width
            for z in 0..<self.dimensions.depth {
                for y in 0..<self.dimensions.height {
                    let from = self.dimensions.index(x: 0, y: y, z: z)
                    let to = dimensions.index(x: crop.lower[0], y: y + crop.lower[1], z: z + crop.lower[2])
                    output.replaceSubrange(to ..< to + width, with: values[from ..< from + width])
                }
            }
            return output
        }
        switch storage {
        case .uint8(let values):
            return try LabelVolume(dimensions: dimensions, affine: affine, labels: labels, storage: .uint8(paste(values)))
        case .uint16(let values):
            return try LabelVolume(dimensions: dimensions, affine: affine, labels: labels, storage: .uint16(paste(values)))
        }
    }

    /// The labels named in `names`, every other voxel set to background (`--roi_subset` upstream keeps only the
    /// requested structures of the combined result).
    public func keeping(names: Set<String>) throws -> LabelVolume {
        let kept = labels.filter { names.contains($0.value) }
        var allowed = [Bool](repeating: false, count: 65536)
        for key in kept.keys { allowed[key] = true }
        func filter<Label: FixedWidthInteger>(_ values: [Label]) -> [Label] {
            values.map { allowed[Int($0)] ? $0 : 0 }
        }
        switch storage {
        case .uint8(let values):
            return try LabelVolume(dimensions: dimensions, affine: affine, labels: kept, storage: .uint8(filter(values)))
        case .uint16(let values):
            return try LabelVolume(dimensions: dimensions, affine: affine, labels: kept, storage: .uint16(filter(values)))
        }
    }

    public func mask(slice: Int, label: Int) throws -> Data {
        guard slice >= 0, slice < dimensions.depth, labels[label] != nil else {
            throw TSError.invalid("Unknown slice or label")
        }
        let count = dimensions.width * dimensions.height
        return Data((0..<count).map { self.label(at: slice * count + $0) == label ? 1 : 0 })
    }
}
