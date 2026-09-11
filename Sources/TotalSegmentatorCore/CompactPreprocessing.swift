import Foundation

public struct CompactPreparedVolume: Sendable {
    public let image: FloatVolume
    public let originalDimensions: VolumeDimensions
    public let originalAffine: Affine
    public let canonicalDimensions: VolumeDimensions
    public let workingDimensions: VolumeDimensions
    public let workingAffine: Affine
    public let cropOriginXYZ: [Int]
}

/// The pinned Dataset297 contract: canonical XYZ, linear outer resampling/int32,
/// CT normalization and an unchanged 3 mm inner grid. Other plans are rejected.
public enum CompactPreprocessing {
    public static func prepare(_ source: ScalarVolumeView, plan: PreprocessingPlan,
                               outerSpacing: [Double], outerOrder: Int, outerInt32: Bool,
                               cancellation: CancellationToken? = nil) throws -> CompactPreparedVolume {
        try plan.validate()
        try NNUNetResampling.validateSpacing(outerSpacing)
        guard outerOrder == 1, outerInt32, plan.transpose_forward == [0, 1, 2],
              plan.normalizations.count == 1, plan.normalizations[0].scheme == "CTNormalization",
              !plan.normalizations[0].use_mask,
              zip(outerSpacing.reversed(), plan.spacing).allSatisfy({ abs($0 - $1) < 1e-6 }) else {
            throw TSError.unsupported("Compact preprocessing requires the reviewed Dataset297 linear/int32 CT plan")
        }
        let canonical = try source.canonical()
        let zoom = zip(canonical.affine.spacing, outerSpacing).map { $0 / $1 }
        let dimensions = try VolumeDimensions(zip(canonical.dimensions.xyz, zoom).map {
            let value = (Double($0) * $1).rounded(.toNearestOrEven)
            guard value >= 1, value < Double(Int.max) else { throw TSError.invalid("Invalid outer shape") }
            return Int(value)
        })
        let workingAffine = try canonical.affine.rescaled(zoom: zoom)
        // Upstream returns the image before casting when spacing is unchanged.
        let changesSpacing = !zoom.allSatisfy { $0 == 1 }
        var values = try linearResample(canonical, dimensions: dimensions,
                                        int32Output: changesSpacing, cancellation: cancellation)
        var low = dimensions.xyz
        var high = [Int](repeating: -1, count: 3)
        for z in 0..<dimensions.depth {
            try cancellation?.check()
            for y in 0..<dimensions.height { for x in 0..<dimensions.width {
                let index = dimensions.index(x: x, y: y, z: z)
                if values[index] != 0 {
                    low[0] = min(low[0], x); low[1] = min(low[1], y); low[2] = min(low[2], z)
                    high[0] = max(high[0], x); high[1] = max(high[1], y); high[2] = max(high[2], z)
                }
            } }
        }
        guard high[0] >= 0 else { throw TSError.invalid("Cannot crop an entirely zero CT") }
        let cropped = try VolumeDimensions((0..<3).map { high[$0] - low[$0] + 1 })
        let normalization = plan.normalizations[0]
        let lower = Float(normalization.lower!), upper = Float(normalization.upper!)
        let mean = Float(normalization.mean!), denominator = max(Float(normalization.std!), 1e-8)
        if cropped == dimensions {
            for index in values.indices { values[index] = (min(upper, max(lower, values[index])) - mean) / denominator }
        } else {
            var result = [Float](repeating: 0, count: cropped.count)
            for z in 0..<cropped.depth {
                try cancellation?.check()
                for y in 0..<cropped.height { for x in 0..<cropped.width {
                    let value = values[dimensions.index(x: x + low[0], y: y + low[1], z: z + low[2])]
                    result[cropped.index(x: x, y: y, z: z)] = (min(upper, max(lower, value)) - mean) / denominator
                } }
            }
            values = result
        }
        let image = try FloatVolume(dimensions: cropped, affine: workingAffine.shifted(voxels: low), samples: values)
        return CompactPreparedVolume(image: image, originalDimensions: source.dimensions,
                                     originalAffine: source.affine, canonicalDimensions: canonical.dimensions,
                                     workingDimensions: dimensions, workingAffine: workingAffine, cropOriginXYZ: low)
    }

    /// scipy.ndimage.zoom order 1, grid_mode=False. Samples are interpolated in
    /// Double and optionally cast to int32 before entering Float32 storage.
    public static func linearResample(_ source: ScalarVolumeView, dimensions: VolumeDimensions,
                                      int32Output: Bool = false,
                                      cancellation: CancellationToken? = nil) throws -> [Float] {
        let old = source.dimensions.xyz, new = dimensions.xyz
        let maps = (0..<3).map { axis in
            let scale = new[axis] == 1 ? 0 : Double(old[axis] - 1) / Double(new[axis] - 1)
            return (0..<new[axis]).map { index -> (Int, Int, Double, Double) in
                let coordinate = Double(index) * scale
                let lower = min(old[axis] - 1, Int(floor(coordinate)))
                let firstWeight = 1 - (coordinate - floor(coordinate))
                return (lower, min(old[axis] - 1, lower + 1), firstWeight, 1 - firstWeight)
            }
        }
        var result = [Float](repeating: 0, count: dimensions.count)
        for z in 0..<dimensions.depth {
            try cancellation?.check()
            let (z0, z1, wz0, wz1) = maps[2][z]
            for y in 0..<dimensions.height {
                let (y0, y1, wy0, wy1) = maps[1][y]
                for x in 0..<dimensions.width {
                    let (x0, x1, wx0, wx1) = maps[0][x]
                    // Match scipy NI_ZoomShift's XYZ coefficient multiplication
                    // and Z-fastest sum. Reassociation can cross an Int32 boundary.
                    var value = 0.0
                    for ix in 0..<2 {
                        for iy in 0..<2 {
                            for iz in 0..<2 {
                                var coefficient = source[ix == 0 ? x0 : x1, iy == 0 ? y0 : y1, iz == 0 ? z0 : z1]
                                coefficient *= ix == 0 ? wx0 : wx1
                                coefficient *= iy == 0 ? wy0 : wy1
                                coefficient *= iz == 0 ? wz0 : wz1
                                value += coefficient
                            }
                        }
                    }
                    guard value.isFinite else { throw TSError.invalid("Nonfinite CT sample") }
                    if int32Output {
                        guard value >= Double(Int32.min), value <= Double(Int32.max) else {
                            throw TSError.invalid("Outer CT sample exceeds int32 range")
                        }
                        result[dimensions.index(x: x, y: y, z: z)] = Float(Int32(value))
                    } else {
                        result[dimensions.index(x: x, y: y, z: z)] = Float(value)
                    }
                }
            }
        }
        return result
    }
}
