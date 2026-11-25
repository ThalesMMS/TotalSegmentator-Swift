//
//  CompactEllipsoid.swift
//  TotalSegmentatorCore
//
//  Upstream's ellipsoid structuring element (`get_ellipsoid_structuring_element`, IsiX issue
//  #2760), in its Float32 arithmetic: per axis, `np.ogrid[-r:r+1]` for the radius `r` in voxels,
//  which starts at `-r` and need not be centered, and the voxels where the sum of `(g / r)²` is at
//  most 1. `binary_dilation` centers the element at `size // 2`, so the offsets are relative to
//  that voxel.
//
//  Thales Matheus Mendonça Santos — September 2026
//

// Native adaptation of TotalSegmentator's postprocessing (see NOTICE and docs/SOURCES.md).
import Foundation

/// Upstream's ellipsoid structuring element (`get_ellipsoid_structuring_element`, Isis issue #2760), in its
/// Float32 arithmetic: per axis, `np.ogrid[-r:r+1]` for the radius `r` in voxels, which starts at `-r` and
/// need not be centered, and the voxels where the sum of `(g / r)²` is at most 1. `binary_dilation` centers
/// the element at `size // 2`, so the offsets are relative to that voxel.
struct CompactEllipsoid: Equatable {
    /// Grid size along X, Y and Z.
    let shape: [Int]
    /// X, Y, Z offsets of the element's voxels, in NumPy's raster order (Z fastest).
    let offsets: [[Int]]

    init(spacing: [Float], radiusMillimeters: Int) {
        guard radiusMillimeters > 0 else {
            shape = [1, 1, 1]
            offsets = [[0, 0, 0]]
            return
        }
        let radii = spacing.map { Float(radiusMillimeters) / $0 }
        let grids = radii.map { radius -> [Float] in
            let start = -radius, stop = radius + 1
            let size = Int((stop - start).rounded(.up))
            return (0..<size).map { Float($0) * 1 + start }
        }
        shape = grids.map(\.count)
        let terms = zip(grids, radii).map { grid, radius in grid.map { $0 * $0 / (radius * radius) } }
        var offsets = [[Int]]()
        for x in 0..<shape[0] {
            for y in 0..<shape[1] {
                for z in 0..<shape[2] where Float(0) + terms[0][x] + terms[1][y] + terms[2][z] <= 1 {
                    offsets.append([x - shape[0] / 2, y - shape[1] / 2, z - shape[2] / 2])
                }
            }
        }
        self.offsets = offsets
    }
}
