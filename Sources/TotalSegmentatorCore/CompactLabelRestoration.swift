import Foundation

public enum CompactLabelRestoration {
    /// Undo crop and outer nearest-neighbor zoom directly into the original DICOM
    /// grid, avoiding full-resolution canonical and per-organ copies.
    public static func restore(_ cropped: [UInt16], prepared: CompactPreparedVolume,
                               labels: [Int: String], cancellation: CancellationToken? = nil) throws -> LabelVolume {
        guard cropped.count == prepared.image.dimensions.count else { throw TSError.invalid("Restoration shape mismatch") }
        let orientation = try prepared.originalAffine.orientation()
        let original = prepared.originalDimensions
        let canonical = prepared.canonicalDimensions.xyz, working = prepared.workingDimensions.xyz
        let croppedShape = prepared.image.dimensions.xyz
        let strides = [1, croppedShape[0], croppedShape[0] * croppedShape[1]]
        var contributions = [[Int]]()
        for axis in 0..<3 {
            let target = orientation[axis].axis
            let length = original.xyz[axis]
            let scale = canonical[target] == 1 ? 0 : Double(working[target] - 1) / Double(canonical[target] - 1)
            let map = (0..<length).map { index -> Int in
                let oriented = orientation[axis].sign < 0 ? length - 1 - index : index
                let mapped = Int(floor(Double(oriented) * scale + 0.5)) - prepared.cropOriginXYZ[target]
                return mapped >= 0 && mapped < croppedShape[target] ? mapped * strides[target] : -1
            }
            contributions.append(map)
        }
        let xs = contributions[0], ys = contributions[1], zs = contributions[2]
        func sample(_ x: Int, _ y: Int, _ z: Int) -> UInt16 {
            let a = xs[x], b = ys[y], c = zs[z]
            return a >= 0 && b >= 0 && c >= 0 ? cropped[a + b + c] : 0
        }
        if labels.keys.max() ?? 0 <= 255 {
            var output = [UInt8](repeating: 0, count: original.count)
            for z in 0..<original.depth {
                try cancellation?.check()
                for y in 0..<original.height { for x in 0..<original.width {
                    guard let value = UInt8(exactly: sample(x, y, z)) else { throw TSError.invalid("Label exceeds UInt8") }
                    output[original.index(x: x, y: y, z: z)] = value
                } }
            }
            return try LabelVolume(dimensions: original, affine: prepared.originalAffine, labels: labels, storage: .uint8(output))
        }
        var output = [UInt16](repeating: 0, count: original.count)
        for z in 0..<original.depth {
            try cancellation?.check()
            for y in 0..<original.height { for x in 0..<original.width { output[original.index(x: x, y: y, z: z)] = sample(x, y, z) } }
        }
        return try LabelVolume(dimensions: original, affine: prepared.originalAffine, labels: labels, storage: .uint16(output))
    }
}
