//
//  CompactComponents.swift
//  TotalSegmentatorCore
//
//  The 6-connected components of a label volume's nonzero voxels (IsiX issue #2760), numbered as
//  `scipy.ndimage.label` numbers them: by the first voxel of each in the raster order of NumPy's X,
//  Y, Z array, Z fastest. Numbers decide upstream's ties (the first largest blob, equal centroids),
//  so they are kept.
//
//  Thales Matheus Mendonça Santos — September 2026
//

// Native adaptation of TotalSegmentator's postprocessing (see NOTICE and docs/SOURCES.md).
import Foundation

/// The 6-connected components of a label volume's nonzero voxels (Isis issue #2760), numbered as
/// `scipy.ndimage.label` numbers them: by the first voxel of each in the raster order of NumPy's X, Y, Z array,
/// Z fastest. Numbers decide upstream's ties (the first largest blob, equal centroids), so they are kept.
struct CompactComponents {
    /// The component of each voxel, 0 for the background, in the volume's X-fastest order.
    let map: [Int32]
    /// Voxels of each component; `sizes[0]` is the background's and is 0.
    let sizes: [Int]
    /// The label value of each component's voxels, or of its first voxel when labels are merged.
    let values: [UInt16]

    var count: Int { sizes.count - 1 }

    /// `mergesLabels` joins touching voxels of different labels (`ndimage.label(data > 0)`); otherwise each
    /// component holds one label (`ndimage.label(data == label)` for every label at once).
    init(_ data: [UInt16], dimensions: VolumeDimensions, mergesLabels: Bool,
         cancellation: CancellationToken? = nil) throws {
        let width = dimensions.width, height = dimensions.height, depth = dimensions.depth
        let plane = width * height
        var map = [Int32](repeating: 0, count: data.count)
        var sizes = [0], values: [UInt16] = [0], firstKeys = [Int](arrayLiteral: -1)
        var stack = [Int]()
        for start in 0..<data.count where data[start] != 0 && map[start] == 0 {
            if start % plane == 0 { try cancellation?.check() }
            let component = Int32(sizes.count)
            let value = data[start]
            var size = 0, firstKey = Int.max
            map[start] = component
            stack.append(start)
            while let index = stack.popLast() {
                size += 1
                let x = index % width, y = (index / width) % height, z = index / plane
                firstKey = min(firstKey, (x * height + y) * depth + z)
                func visit(_ neighbor: Int) {
                    guard map[neighbor] == 0, data[neighbor] != 0, mergesLabels || data[neighbor] == value else { return }
                    map[neighbor] = component
                    stack.append(neighbor)
                }
                if x > 0 { visit(index - 1) }
                if x + 1 < width { visit(index + 1) }
                if y > 0 { visit(index - width) }
                if y + 1 < height { visit(index + width) }
                if z > 0 { visit(index - plane) }
                if z + 1 < depth { visit(index + plane) }
            }
            sizes.append(size)
            values.append(value)
            firstKeys.append(firstKey)
        }
        // Renumber in scipy's order.
        let order = (1..<sizes.count).sorted { firstKeys[$0] < firstKeys[$1] }
        var renumbered = [Int32](repeating: 0, count: sizes.count)
        for (rank, component) in order.enumerated() { renumbered[component] = Int32(rank + 1) }
        for index in map.indices where map[index] != 0 { map[index] = renumbered[Int(map[index])] }
        self.map = map
        self.sizes = [0] + order.map { sizes[$0] }
        self.values = [0] + order.map { values[$0] }
    }
}
