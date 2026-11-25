//
//  CompactPreprocessing.swift
//  TotalSegmentatorCore
//
//  TotalSegmentator's outer resampling followed by nnU-Net's preprocessing of any single-channel 3D
//  plan (IsiX issue #2756): transpose, crop to the nonzero region, CT or ZScore normalization, and
//  resampling to the plan's spacing.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation

/// TotalSegmentator's outer resampling followed by nnU-Net's preprocessing of any single-channel 3D plan
/// (Isis issue #2756): transpose, crop to the nonzero region, CT or ZScore normalization, and resampling to
/// the plan's spacing.
public enum CompactPreprocessing {
    /// With `outerSpacing` (canonical XYZ), the input is first resampled linearly and cast to int32, as
    /// TotalSegmentator does; without it, nnU-Net receives the canonical input.
    public static func prepare(_ source: ScalarVolumeView, plan: PreprocessingPlan, outerSpacing: [Double]?,
                               cancellation: CancellationToken? = nil) throws -> CompactPreparedVolume {
        try plan.validate()
        if let outerSpacing { try NNUNetResampling.validateSpacing(outerSpacing) }
        guard plan.normalizations.count == 1,
              [plan.data_resampling, plan.logits_resampling].allSatisfy({ ($0.backend ?? "spline") == "spline" }),
              plan.logits_resampling.order <= 1, plan.logits_resampling.order_z <= 1,
              plan.data_resampling.order_z <= 1 else {
            throw TSError.unsupported("Compact preprocessing supports single-channel plans with spline resampling")
        }
        let canonical = try source.canonical()
        let zoom = outerSpacing.map { zip(canonical.affine.spacing, $0).map { $0 / $1 } } ?? [1, 1, 1]
        let dimensions = try VolumeDimensions(zip(canonical.dimensions.xyz, zoom).map {
            let value = (Double($0) * $1).rounded(.toNearestOrEven)
            guard value >= 1, value < Double(Int.max) else { throw TSError.invalid("Invalid outer shape") }
            return Int(value)
        })
        let workingAffine = try canonical.affine.rescaled(zoom: zoom)
        // Upstream returns the image before casting when spacing is unchanged.
        let changesSpacing = !zoom.allSatisfy { $0 == 1 }
        let values = try linearResample(canonical, dimensions: dimensions,
                                        int32Output: changesSpacing, cancellation: cancellation)
        var low = dimensions.xyz
        var high = [Int](repeating: -1, count: 3)
        try values.withUnsafeBufferPointer { buffer in
            let values = buffer.baseAddress!
            for z in 0..<dimensions.depth {
                try cancellation?.check()
                var y = 0
                while y < dimensions.height {
                    let row = values + dimensions.index(x: 0, y: y, z: z)
                    var x = 0
                    while x < dimensions.width {
                        if row[x] != 0 {
                            low[0] = min(low[0], x); low[1] = min(low[1], y); low[2] = min(low[2], z)
                            high[0] = max(high[0], x); high[1] = max(high[1], y); high[2] = max(high[2], z)
                        }
                        x += 1
                    }
                    y += 1
                }
            }
        }
        guard high[0] >= 0 else { throw TSError.invalid("Cannot crop an entirely zero volume") }
        // The bounding box of the hole-filled nonzero mask is that of the nonzero voxels.
        let cropped = try VolumeDimensions((0..<3).map { high[$0] - low[$0] + 1 })
        var samples = [Float](repeating: 0, count: cropped.count)
        for z in 0..<cropped.depth {
            for y in 0..<cropped.height {
                let from = dimensions.index(x: low[0], y: y + low[1], z: z + low[2])
                samples.replaceSubrange(cropped.index(x: 0, y: y, z: z) ..< cropped.index(x: 0, y: y, z: z) + cropped.width,
                                        with: values[from ..< from + cropped.width])
            }
        }
        try CompactNormalization.normalize(&samples, crop: cropped, parent: dimensions,
                                           settings: plan.normalizations[0], cancellation: cancellation)

        // nnU-Net reads the spacing from the NIfTI header TotalSegmentator writes, which stores Float32.
        let spacing = workingAffine.spacing.reversed().map { Double(Float($0)) }
        let planSpacing = (0..<3).map { plan.spacing[plan.transposeBackward[$0]] }
        let cropShape = cropped.dhw
        let planShape = try (0..<3).map { axis -> Int in
            let value = (spacing[axis] / planSpacing[axis] * Double(cropShape[axis])).rounded(.toNearestOrEven)
            guard value >= 1, value < Double(Int32.max) else { throw TSError.invalid("Invalid plan shape") }
            return Int(value)
        }
        var scoreResampling: CompactScoreResampling?
        if planShape != cropShape {
            samples = try CompactResampling.resample(samples.map(Double.init), channels: 1, shape: cropShape,
                                                     to: planShape, current: spacing, target: planSpacing,
                                                     settings: plan.data_resampling, cancellation: cancellation)
                .map(Float.init)
            scoreResampling = CompactScoreResampling(
                planShape: planShape,
                separateAxis: try plan.logits_resampling.separateAxis(current: planSpacing, target: spacing),
                order: plan.logits_resampling.order, orderZ: plan.logits_resampling.order_z)
        }
        var imageAffine = workingAffine.shifted(voxels: low)
        if planShape != cropShape {
            // Half-voxel grid alignment: plan voxel i is centered on crop coordinate (i + 0.5) * s - 0.5.
            let scale = (0..<3).map { Double(cropShape[2 - $0]) / Double(planShape[2 - $0]) }
            let origin = imageAffine.transform(scale.map { ($0 - 1) / 2 })
            imageAffine = try imageAffine.rescaled(zoom: scale.map { 1 / $0 })
            for row in 0..<3 { imageAffine[row, 3] = origin[row] }
        }
        let forward = plan.transpose_forward
        if forward != [0, 1, 2] {
            samples = transposed(samples, shape: planShape, forward: forward)
            let columns = imageAffine
            // Network X, Y, Z are canonical D, H, W axes forward[2], forward[1], forward[0].
            for column in 0..<3 {
                for row in 0..<3 { imageAffine[row, column] = columns[row, 2 - forward[2 - column]] }
            }
        }
        let image = try FloatVolume(dimensions: VolumeDimensions(forward.map { planShape[$0] }.reversed()),
                                    affine: imageAffine, samples: samples)
        return CompactPreparedVolume(image: image, originalDimensions: source.dimensions,
                                     originalAffine: source.affine, canonicalDimensions: canonical.dimensions,
                                     workingDimensions: dimensions, workingAffine: workingAffine, cropOriginXYZ: low,
                                     cropDimensions: cropped, transposeForward: forward,
                                     scoreResampling: scoreResampling)
    }

    /// `ndarray.transpose(forward)` of a C-order D, H, W array, copied in the new order.
    private static func transposed(_ values: [Float], shape: [Int], forward: [Int]) -> [Float] {
        let strides = [shape[1] * shape[2], shape[2], 1]
        let (a, b, c) = (shape[forward[0]], shape[forward[1]], shape[forward[2]])
        let (sa, sb, sc) = (strides[forward[0]], strides[forward[1]], strides[forward[2]])
        var result = [Float]()
        result.reserveCapacity(values.count)
        for i in 0..<a {
            for j in 0..<b {
                for k in 0..<c { result.append(values[i * sa + j * sb + k * sc]) }
            }
        }
        return result
    }

    /// scipy.ndimage.zoom order 1, grid_mode=False. Samples are interpolated in
    /// Double and optionally cast to int32 before entering Float32 storage.
    public static func linearResample(_ source: ScalarVolumeView, dimensions: VolumeDimensions,
                                      int32Output: Bool = false,
                                      cancellation: CancellationToken? = nil) throws -> [Float] {
        if let direct = source.direct {
            return try linearResample(direct, old: source.dimensions.xyz, dimensions: dimensions,
                                      int32Output: int32Output, cancellation: cancellation)
        }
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

    /// Same arithmetic as the generic path, reading stored samples through
    /// per-axis offset tables and resampling output planes in parallel.
    private static func linearResample(_ direct: ScalarVolumeView.Direct, old: [Int], dimensions: VolumeDimensions,
                                       int32Output: Bool, cancellation: CancellationToken?) throws -> [Float] {
        struct Axis {
            var offsets = [Int](), planes = [Int](), weights = [Double]()
        }
        // Interleaved lower/upper entries: [2 * index] and [2 * index + 1].
        let axes: [Axis] = (0..<3).map { axis in
            let count = dimensions.xyz[axis]
            let scale = count == 1 ? 0 : Double(old[axis] - 1) / Double(count - 1)
            var result = Axis()
            for index in 0..<count {
                let coordinate = Double(index) * scale
                let lower = min(old[axis] - 1, Int(floor(coordinate)))
                let upper = min(old[axis] - 1, lower + 1)
                let firstWeight = 1 - (coordinate - floor(coordinate))
                result.offsets += [direct.offsets[axis][lower], direct.offsets[axis][upper]]
                result.planes += [direct.planes[axis][lower], direct.planes[axis][upper]]
                result.weights += [firstWeight, 1 - firstWeight]
            }
            return result
        }
        let samples = direct.samples
        let width = dimensions.width, height = dimensions.height, plane = width * height
        var result = [Float](repeating: 0, count: dimensions.count)
        let failure = NSLock()
        var failed: TSError?
        try samples.data.withUnsafeBytes { raw in
            try samples.slopes.withUnsafeBufferPointer { slopes in
            try samples.intercepts.withUnsafeBufferPointer { intercepts in
            try result.withUnsafeMutableBufferPointer { output in
                let raw = raw.baseAddress!, slopes = slopes.baseAddress!, intercepts = intercepts.baseAddress!
                let output = output.baseAddress!
                let format = samples.format, truncates = direct.truncatesToInt32
                func sample(_ offset: Int, _ plane: Int) -> Double {
                    let stored: Double
                    switch format {
                    case .int16: stored = Double(raw.loadUnaligned(fromByteOffset: offset * 2, as: Int16.self))
                    case .uint16: stored = Double(raw.loadUnaligned(fromByteOffset: offset * 2, as: UInt16.self))
                    case .float32: stored = Double(raw.loadUnaligned(fromByteOffset: offset * 4, as: Float.self))
                    case .float64: stored = raw.loadUnaligned(fromByteOffset: offset * 8, as: Double.self)
                    }
                    // A nonfinite result fails below, as the generic reader's NaN does.
                    let value = stored * slopes[plane] + intercepts[plane]
                    return truncates ? ScalarVolumeView.int32(value) : value
                }
                let planesPerBatch = 8
                for firstZ in stride(from: 0, to: dimensions.depth, by: planesPerBatch) {
                    try cancellation?.check()
                    DispatchQueue.concurrentPerform(iterations: min(planesPerBatch, dimensions.depth - firstZ)) { batchOffset in
                        let z = firstZ + batchOffset
                        let oz0 = axes[2].offsets[2 * z], oz1 = axes[2].offsets[2 * z + 1]
                        let pz0 = axes[2].planes[2 * z], pz1 = axes[2].planes[2 * z + 1]
                        let wz0 = axes[2].weights[2 * z], wz1 = axes[2].weights[2 * z + 1]
                        axes[0].offsets.withUnsafeBufferPointer { xo in
                        axes[0].planes.withUnsafeBufferPointer { xp in
                        axes[0].weights.withUnsafeBufferPointer { xw in
                            let xo = xo.baseAddress!, xp = xp.baseAddress!, xw = xw.baseAddress!
                            var y = 0
                            while y < height {
                                let oy0 = axes[1].offsets[2 * y], oy1 = axes[1].offsets[2 * y + 1]
                                let py0 = axes[1].planes[2 * y], py1 = axes[1].planes[2 * y + 1]
                                let wy0 = axes[1].weights[2 * y], wy1 = axes[1].weights[2 * y + 1]
                                let row = output + z * plane + y * width
                                var x = 0
                                while x < width {
                                    let ox0 = xo[2 * x], ox1 = xo[2 * x + 1]
                                    let px0 = xp[2 * x], px1 = xp[2 * x + 1]
                                    let wx0 = xw[2 * x], wx1 = xw[2 * x + 1]
                                    // scipy NI_ZoomShift order: X, Y, Z weights, Z-fastest sum.
                                    var value = 0.0, c = 0.0
                                    c = sample(ox0 + oy0 + oz0, px0 + py0 + pz0); c *= wx0; c *= wy0; c *= wz0; value += c
                                    c = sample(ox0 + oy0 + oz1, px0 + py0 + pz1); c *= wx0; c *= wy0; c *= wz1; value += c
                                    c = sample(ox0 + oy1 + oz0, px0 + py1 + pz0); c *= wx0; c *= wy1; c *= wz0; value += c
                                    c = sample(ox0 + oy1 + oz1, px0 + py1 + pz1); c *= wx0; c *= wy1; c *= wz1; value += c
                                    c = sample(ox1 + oy0 + oz0, px1 + py0 + pz0); c *= wx1; c *= wy0; c *= wz0; value += c
                                    c = sample(ox1 + oy0 + oz1, px1 + py0 + pz1); c *= wx1; c *= wy0; c *= wz1; value += c
                                    c = sample(ox1 + oy1 + oz0, px1 + py1 + pz0); c *= wx1; c *= wy1; c *= wz0; value += c
                                    c = sample(ox1 + oy1 + oz1, px1 + py1 + pz1); c *= wx1; c *= wy1; c *= wz1; value += c
                                    if !value.isFinite || (int32Output && (value < Double(Int32.min) || value > Double(Int32.max))) {
                                        failure.lock()
                                        failed = value.isFinite ? .invalid("Outer CT sample exceeds int32 range")
                                            : .invalid("Nonfinite CT sample")
                                        failure.unlock()
                                        return
                                    }
                                    row[x] = int32Output ? Float(Int32(value)) : Float(value)
                                    x += 1
                                }
                                y += 1
                            }
                        } } }
                    }
                    if let failed { throw failed }
                }
            } } }
        }
        return result
    }
}
