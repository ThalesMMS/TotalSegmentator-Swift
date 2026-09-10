import Foundation

public enum Statistics {
    public static func touchesBorder(_ mask: Tensor) throws -> Bool {
        guard mask.rank == 3, mask.shape.allSatisfy({ $0 >= 3 }) else {
            throw TSError.invalid("Border test requires at least three voxels along each spatial axis")
        }
        for i in 0..<mask.count where mask.values[i] != 0 {
            let coords = mask.index(i)
            if (0..<3).contains(where: { coords[$0] == 2 || coords[$0] == mask.shape[$0]-3 }) { return true }
        }
        return false
    }
    public static func basic(segmentation: Tensor, image: Volume, mapping: [Int:String],
                             excludeBorder: Bool = true, metric: String = "mean", normalize: Bool = false) throws -> [String:[String:Double]] {
        guard segmentation.shape == image.data.shape, segmentation.rank == 3, ["mean","median"].contains(metric) else {
            throw TSError.invalid("Statistics require matching 3D images and mean/median metric")
        }
        // Upstream intentionally truncates intensities to int16 before summarizing.
        var intensities = try image.data.values.map { value -> Double in
            guard value.isFinite, abs(value) < Double(Int64.max) else { throw TSError.invalid("Nonfinite/out-of-range intensity") }
            return Double(Int16(truncatingIfNeeded: Int64(value.rounded(.towardZero))))
        }
        if normalize {
            let low = intensities.min()!, high = intensities.max()!
            guard high > low else { throw TSError.invalid("Cannot normalize a constant-intensity image") }
            intensities = intensities.map { ($0-low)/(high-low) }
        }
        let voxelVolume = image.affine.spacing.reduce(1,*)
        var result = [String:[String:Double]]()
        for (label,name) in mapping {
            var values = [Double]()
            var touches = false
            for i in 0..<segmentation.count where segmentation.values[i] == Double(label) {
                values.append(intensities[i])
                let coords = segmentation.index(i)
                if (0..<3).contains(where: { coords[$0] == 2 || coords[$0] == segmentation.shape[$0]-3 }) { touches = true }
            }
            if excludeBorder && touches { values.removeAll() }
            let intensity: Double
            if values.isEmpty { intensity = 0 }
            else if metric == "mean" { intensity = values.reduce(0,+)/Double(values.count) }
            else {
                values.sort(); let mid = values.count/2
                intensity = values.count % 2 == 1 ? values[mid] : (values[mid-1]+values[mid])/2
            }
            result[name] = ["volume":Double(values.count)*voxelVolume,"intensity":(intensity*1e5).rounded(.toNearestOrEven)/1e5]
        }
        return result
    }
    public static func dice(_ first: Tensor, _ second: Tensor) throws -> Double {
        guard first.shape == second.shape else { throw TSError.invalid("Dice shape mismatch") }
        var a = 0, b = 0, intersection = 0
        for i in 0..<first.count {
            let x = first.values[i] != 0, y = second.values[i] != 0
            if x { a += 1 }; if y { b += 1 }; if x && y { intersection += 1 }
        }
        return a+b == 0 ? 1 : 2*Double(intersection)/(Double(a+b)+1e-6)
    }
}
