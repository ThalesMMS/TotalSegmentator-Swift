import Foundation

public enum Cropping {
    public static func boundingBox(_ mask: Tensor, outsideValue: Double = -900, addon: [Int] = [0,0,0]) throws -> [[Int]] {
        guard mask.rank == 3, addon.count == 3, addon.allSatisfy({ $0 >= 0 }) else {
            throw TSError.invalid("Bounding box requires a 3D mask and three nonnegative margins")
        }
        var low = mask.shape
        var high = [Int](repeating: -1, count: 3)
        for offset in 0..<mask.count where mask.values[offset] > outsideValue {
            let index = mask.index(offset)
            for axis in 0..<3 { low[axis] = min(low[axis], index[axis]); high[axis] = max(high[axis], index[axis]) }
        }
        if high[0] < 0 { return mask.shape.map { [0,$0] } }
        return (0..<3).map { [max(0,low[$0] - addon[$0]), min(mask.shape[$0], high[$0] + 1 + addon[$0])] }
    }
    public static func cropToMask(_ volume: Volume, mask: Tensor, marginMM: [Double] = [0,0,0]) throws -> (Volume, [[Int]]) {
        guard mask.shape == volume.data.shape, marginMM.count == 3,
              marginMM.allSatisfy({ $0 >= 0 && $0.isFinite }) else { throw TSError.invalid("Invalid crop mask/margins") }
        let spacing = volume.affine.spacing
        guard spacing.allSatisfy({ $0 > 0 }) else { throw TSError.invalid("Invalid voxel spacing") }
        let addon = (0..<3).map { Int(min(Double(mask.shape[$0]),marginMM[$0] / spacing[$0])) }
        let bounds = try boundingBox(mask, outsideValue: 0, addon: addon)
        return (try volume.cropped(bounds), bounds)
    }
    public static func undo(_ volume: Volume, referenceShape: [Int], referenceAffine: Affine, bounds: [[Int]]) throws -> Volume {
        guard bounds.count == referenceShape.count, bounds.allSatisfy({ $0.count == 2 }),
              bounds.map({ $0[1] - $0[0] }) == volume.data.shape else { throw TSError.invalid("Uncrop shape mismatch") }
        var data = try Tensor(shape: referenceShape)
        try data.insert(volume.data, at: bounds.map { $0[0] })
        return Volume(data: data, affine: referenceAffine, labels: volume.labels)
    }
}
