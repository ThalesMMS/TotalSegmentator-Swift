//
//  CompactPostprocessing.swift
//  TotalSegmentatorCore
//
//  A task's postprocessing rules (`nnunet.py`, `postprocessing.py`, IsiX issue #2760). Upstream
//  applies them on the model's grid, canonical and resampled, in this order: auxiliary labels, the
//  largest blob and the small blobs the catalog names, the vertebrae rules, and the optional
//  removal of small blobs of every label. The refinement of `vertebrae_pp_refined` follows on the
//  original grid.
//
//  Thales Matheus Mendonça Santos — September 2026
//

// Native adaptation of TotalSegmentator's postprocessing (see NOTICE and docs/SOURCES.md).
import Foundation

/// A task's postprocessing rules (`nnunet.py`, `postprocessing.py`, Isis issue #2760). Upstream applies them
/// on the model's grid, canonical and resampled, in this order: auxiliary labels, the largest blob and the
/// small blobs the catalog names, the vertebrae rules, and the optional removal of small blobs of every label.
/// The refinement of `vertebrae_pp_refined` follows on the original grid.
public struct CompactPostprocessing: Sendable {
    let auxiliaryLabels: Set<Int>
    let largestBlobLabels: [String]
    let smallBlobRules: [(labels: [String], cubicMillimeters: Double)]
    let separatesVertebrae: Bool
    let smallBlobCubicMillimeters: Double?
    /// The model whose vertebral bodies bound the dilated vertebrae on the original grid.
    public let vertebraeBodyRefinement: TaskCatalog.ModelReference?

    /// `smallBlobCubicMillimeters` is `--remove_small_blobs`: off when nil, 200 mm³ upstream by default.
    public init(record: TaskCatalog.Record, smallBlobCubicMillimeters: Double? = nil) {
        let rules = record.postprocessing
        auxiliaryLabels = Set(rules?.removeAuxiliaryLabels.map { Array($0.keys) } ?? [])
        largestBlobLabels = rules?.keepLargestBlob ?? []
        smallBlobRules = (rules?.removeSmallBlobs ?? []).map { ($0.labels, $0.minimumCubicMillimeters) }
        separatesVertebrae = rules?.vertebraePostprocessing == true
        self.smallBlobCubicMillimeters = smallBlobCubicMillimeters
        vertebraeBodyRefinement = rules?.vertebraeBodyRefinement
    }

    /// Whether any rule applies on the model's grid.
    public var changesModelGrid: Bool {
        !auxiliaryLabels.isEmpty || !largestBlobLabels.isEmpty || !smallBlobRules.isEmpty || separatesVertebrae
            || smallBlobCubicMillimeters != nil
    }

    /// The rules of the model's grid on `labels`, whose affine gives upstream's zooms.
    public func modelGrid(_ labels: LabelVolume, cancellation: CancellationToken? = nil) throws -> LabelVolume {
        var data = Self.values(labels)
        let dimensions = labels.dimensions
        let spacing = labels.affine.spacing.map { Float($0) }
        let voxelVolume = spacing[0] * spacing[1] * spacing[2]
        var names = labels.labels
        func values(_ labelNames: [String]) throws -> Set<UInt16> {
            try Set(labelNames.map { name in
                guard let value = names.first(where: { $0.value == name })?.key else {
                    throw TSError.invalid("The postprocessing names \(name), which the labels lack")
                }
                return UInt16(value)
            })
        }
        if !auxiliaryLabels.isEmpty {
            for index in data.indices where auxiliaryLabels.contains(Int(data[index])) { data[index] = 0 }
            names = names.filter { !auxiliaryLabels.contains($0.key) }
        }
        if !largestBlobLabels.isEmpty {
            try Self.keepLargestBlob(&data, values: try values(largestBlobLabels), dimensions: dimensions,
                                     cancellation: cancellation)
        }
        for rule in smallBlobRules {
            try Self.removeSmallBlobs(&data, values: try values(rule.labels),
                                      voxels: Float(rule.cubicMillimeters) / voxelVolume, dimensions: dimensions,
                                      cancellation: cancellation)
        }
        if separatesVertebrae {
            data = try Self.separateVertebrae(data, labels: names, dimensions: dimensions, spacing: spacing,
                                              voxelVolume: voxelVolume, cancellation: cancellation)
        }
        if let smallBlobCubicMillimeters {
            try Self.removeSmallBlobs(&data, values: Set(names.keys.map { UInt16($0) }),
                                      voxels: Float(smallBlobCubicMillimeters) / voxelVolume, dimensions: dimensions,
                                      cancellation: cancellation)
        }
        return try Self.volume(data, like: labels, labels: names)
    }

    /// `refine_vertebrae_pp_with_body_mask` on the original grid: each vertebra dilated 2 mm into the background
    /// by the original zooms, then kept only where `bodies` is 1, the vertebral body.
    public static func refined(_ labels: LabelVolume, bodies: LabelVolume,
                               cancellation: CancellationToken? = nil) throws -> LabelVolume {
        guard bodies.dimensions == labels.dimensions else {
            throw TSError.invalid("The vertebral bodies lie on another grid")
        }
        var data = dilated(values(labels), labels: labels.labels.keys.sorted(), dimensions: labels.dimensions,
                           spacing: labels.affine.spacing.map { Float($0) }, millimeters: 2)
        for index in data.indices where bodies.label(at: index) != 1 { data[index] = 0 }
        return try volume(data, like: labels, labels: labels.labels)
    }

    private static func values(_ labels: LabelVolume) -> [UInt16] {
        switch labels.storage {
        case .uint8(let data): data.map(UInt16.init)
        case .uint16(let data): data
        }
    }

    private static func volume(_ data: [UInt16], like labels: LabelVolume, labels names: [Int: String]) throws
        -> LabelVolume {
        let storage: LabelVolume.Storage
        if case .uint8 = labels.storage { storage = .uint8(data.map { UInt8($0) }) } else { storage = .uint16(data) }
        return try LabelVolume(dimensions: labels.dimensions, affine: labels.affine, labels: names, storage: storage)
    }

    /// `keep_largest_blob_multilabel`: of each label, only its largest component, the first one on a tie.
    private static func keepLargestBlob(_ data: inout [UInt16], values: Set<UInt16>, dimensions: VolumeDimensions,
                                        cancellation: CancellationToken?) throws {
        let components = try CompactComponents(data, dimensions: dimensions, mergesLabels: false,
                                               cancellation: cancellation)
        var largest = [UInt16: Int]()
        for component in 1..<components.sizes.count {
            let value = components.values[component]
            guard values.contains(value) else { continue }
            if largest[value].map({ components.sizes[component] > components.sizes[$0] }) ?? true {
                largest[value] = component
            }
        }
        for index in data.indices where values.contains(data[index]) {
            if largest[data[index]] != Int(components.map[index]) { data[index] = 0 }
        }
    }

    /// `remove_small_blobs_multilabel` with the interval `[voxels, 1e10]`: components of at most `voxels`
    /// voxels are removed. Upstream divides in Float32 and compares the counts in Float64.
    private static func removeSmallBlobs(_ data: inout [UInt16], values: Set<UInt16>, voxels: Float,
                                         dimensions: VolumeDimensions, cancellation: CancellationToken?) throws {
        let components = try CompactComponents(data, dimensions: dimensions, mergesLabels: false,
                                               cancellation: cancellation)
        let removed = (0...components.count).map { component in
            component > 0 && values.contains(components.values[component])
                && Double(components.sizes[component]) <= Double(voxels)
        }
        for index in data.indices where removed[Int(components.map[index])] { data[index] = 0 }
    }

    /// `postprocess_vertebrae_pp`: when different labels touch, the bodies of at least 100 mm³ are relabeled by
    /// their centroid along Z, from the bottom, or from the top when C1 is present and L5 is not; every vertebra
    /// is then dilated 3 mm into the background.
    private static func separateVertebrae(_ data: [UInt16], labels: [Int: String], dimensions: VolumeDimensions,
                                          spacing: [Float], voxelVolume: Float,
                                          cancellation: CancellationToken?) throws -> [UInt16] {
        let keys = labels.keys.sorted()
        guard touches(data, dimensions: dimensions) else {
            return dilated(data, labels: keys, dimensions: dimensions, spacing: spacing, millimeters: 3)
        }
        let components = try CompactComponents(data, dimensions: dimensions, mergesLabels: true,
                                               cancellation: cancellation)
        let kept = (0...components.count).map { component in
            component > 0 && Double(components.sizes[component]) * Double(voxelVolume) >= 100
        }
        var present = Set<Int>(), zSums = [Double](repeating: 0, count: components.count + 1)
        let plane = dimensions.width * dimensions.height
        for index in data.indices where kept[Int(components.map[index])] {
            present.insert(Int(data[index]))
            zSums[Int(components.map[index])] += Double(index / plane)
        }
        present.formIntersection(keys)
        guard let top = present.max(), let lowest = keys.first, let highest = keys.last else {
            return [UInt16](repeating: 0, count: data.count)
        }
        guard let c1 = labels.first(where: { $0.value == "vertebrae_C1" })?.key,
              let l5 = labels.first(where: { $0.value == "vertebrae_L5" })?.key else {
            throw TSError.invalid("The vertebrae labels lack C1 or L5")
        }
        let fromTop = !present.contains(l5) && present.contains(c1)
        let centers = (1...components.count).filter { kept[$0] }
            .map { (component: $0, z: zSums[$0] / Double(components.sizes[$0])) }
        let ordered = centers.sorted { lhs, rhs in
            lhs.z != rhs.z ? (fromTop ? lhs.z > rhs.z : lhs.z < rhs.z) : lhs.component < rhs.component
        }
        let assigned = fromTop ? Array(c1...highest) : Array((lowest...top).reversed())
        var labelOf = [UInt16](repeating: 0, count: components.count + 1)
        for (center, label) in zip(ordered, assigned) { labelOf[center.component] = UInt16(label) }
        let relabeled = components.map.map { labelOf[Int($0)] }
        return dilated(relabeled, labels: keys, dimensions: dimensions, spacing: spacing, millimeters: 3)
    }

    /// `_multilabel_labels_touch`: two face neighbors hold different nonzero labels.
    private static func touches(_ data: [UInt16], dimensions: VolumeDimensions) -> Bool {
        let strides = [1, dimensions.width, dimensions.width * dimensions.height]
        let sizes = dimensions.xyz
        for index in data.indices where data[index] != 0 {
            for axis in 0..<3 where (index / strides[axis]) % sizes[axis] + 1 < sizes[axis] {
                let next = data[index + strides[axis]]
                if next != 0, next != data[index] { return true }
            }
        }
        return false
    }

    /// `dilate_vertebrae_labels`: in ascending order of `labels`, each label's voxels of `data` grow by the
    /// ellipsoid into voxels still background in the result, so earlier labels win.
    static func dilated(_ data: [UInt16], labels: [Int], dimensions: VolumeDimensions, spacing: [Float],
                        millimeters: Int) -> [UInt16] {
        let offsets = CompactEllipsoid(spacing: spacing, radiusMillimeters: millimeters).offsets
        var voxels = [UInt16: [Int]]()
        for index in data.indices where data[index] != 0 { voxels[data[index], default: []].append(index) }
        var output = data
        let width = dimensions.width, height = dimensions.height, depth = dimensions.depth
        for label in labels {
            guard let label = UInt16(exactly: label), let indices = voxels[label] else { continue }
            for index in indices {
                let x = index % width, y = (index / width) % height, z = index / (width * height)
                for offset in offsets {
                    let tx = x + offset[0], ty = y + offset[1], tz = z + offset[2]
                    guard tx >= 0, tx < width, ty >= 0, ty < height, tz >= 0, tz < depth else { continue }
                    let target = (tz * height + ty) * width + tx
                    if output[target] == 0 { output[target] = label }
                }
            }
        }
        return output
    }
}
