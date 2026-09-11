import Foundation

/// Each dependency is a separately exported task contained inside this bundle.
/// Its result remains in original image coordinates; no Python process participates.
public struct TaskDependency: Codable, Sendable {
    public var name: String
    public var bundle: String
    public var manifest_sha256: String
    public var labels: [Int]
    public var use: String // crop, mask, or cascade
    public var margin_mm: [Double]?
    public var dilation: Int?

    public func validate() throws {
        try TaskManifest.validateRelativePath(bundle)
        try TaskManifest.validateHash(manifest_sha256)
        guard !name.isEmpty, !name.contains("\0"), ["crop","mask","cascade"].contains(use), !labels.isEmpty,
              Set(labels).count == labels.count, labels.allSatisfy({ (1...65535).contains($0) }) else {
            throw TSError.invalid("Invalid task dependency name/use/labels")
        }
        if let margin_mm {
            guard use == "crop", margin_mm.count == 3, margin_mm.allSatisfy({ $0.isFinite && $0 >= 0 && $0 <= 10000 }) else {
                throw TSError.invalid("Crop dependency margins must be finite millimetres in [0,10000]")
            }
        }
        if let dilation {
            guard use == "mask", (0...1000).contains(dilation) else { throw TSError.invalid("Mask dependency dilation must be in [0,1000]") }
        }
    }
}
public struct CascadeInput: Codable, Sendable {
    public var dependency: String
    public var labels: [Int]
    public var resampling: NNUNetResampling
}

public enum TaskDependencies {
    /// Validate the full dependency graph, including hashes and label references, before inference.
    public static func preflight(_ bundle: TaskBundle, stack: [String] = [], checkLicense: Bool = true) throws {
        guard stack.count < 16, !stack.contains(bundle.root.path) else { throw TSError.invalid("Cyclic or excessively deep task dependencies") }
        let commercial = try LabelCatalog().exports()["commercial_models"] as? [String:Int] ?? [:]
        guard !checkLicense || (!bundle.manifest.requires_license && commercial[bundle.manifest.task] == nil) else {
            throw TSError.unsupported("Licensed-task authorization has not been ported; refusing execution")
        }
        // Check all declared artifacts, including conversion lineage, not only graph/weights.
        // This keeps artifact_hashes_verified meaningful when importers attach provenance files.
        for path in bundle.manifest.artifact_sha256?.keys.sorted() ?? [] {
            _ = try bundle.artifact(path)
        }
        // Legacy unhashed bundles still need readable graph/weight files before inference.
        for model in bundle.manifest.models { for fold in model.folds {
            _ = try bundle.artifact(fold+"/graph.json"); _ = try bundle.artifact(fold+"/weights.safetensors")
        } }
        for dependency in bundle.manifest.dependencies ?? [] {
            let child = try load(dependency,parent:bundle)
            try preflight(child,stack:stack+[bundle.root.path],checkLicense:checkLicense)
        }
    }
    public static func load(_ dependency: TaskDependency, parent: TaskBundle) throws -> TaskBundle {
        let child = try TaskBundle(directory:parent.artifact(dependency.bundle))
        guard child.manifestHash == dependency.manifest_sha256 else { throw TSError.io("Dependency manifest checksum mismatch: \(dependency.name)") }
        guard child.manifest.artifact_sha256 != nil else { throw TSError.invalid("Dependency models require artifact hashes") }
        guard Set(dependency.labels).isSubset(of:Set(child.manifest.labelMap.keys)) else { throw TSError.invalid("Unknown labels in dependency \(dependency.name)") }
        return child
    }
    public static func binaryMask(_ image: Volume, labels: [Int]) throws -> Tensor {
        let selected = Set(labels)
        return try image.data.mapped { selected.contains(Int($0)) ? 1 : 0 }
    }
    public static func appendCascade(_ prepared: PreparedInput, volumes: [String:Volume], model: TaskModel) throws -> Tensor {
        var inputs = [prepared.data]
        for cascade in model.cascade_inputs ?? [] {
            guard let image = volumes[cascade.dependency], image.data.shape == prepared.properties.original_shape else {
                throw TSError.invalid("Missing or incompatible cascade input: \(cascade.dependency)")
            }
            let transposed = try image.data.transposed([2,1,0]).transposed(model.preprocessing.transpose_forward)
            let cropped = try transposed.cropped(prepared.properties.bbox)
            let resized = try cascade.resampling.resample(cropped.reshaped([1]+cropped.shape),shape:prepared.properties.resampled_shape,
                current:prepared.properties.original_spacing,target:model.preprocessing.spacing,isSegmentation:true)
            // One-hot encoding happens after resampling discrete labels, matching the previous-stage contract.
            for label in cascade.labels {
                let channel = try resized.mapped { Int($0) == label ? 1 : 0 }
                inputs.append(try channel.reshaped([1]+channel.shape))
            }
        }
        return try Tensor.concatenate(inputs,axis:1)
    }
}
