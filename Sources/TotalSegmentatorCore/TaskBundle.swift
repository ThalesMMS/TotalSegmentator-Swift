import Foundation

public struct TaskModel: Codable, Sendable {
    public var name: String
    public var folds: [String]
    public var channel_labels: [Int]
    public var preprocessing: PreprocessingPlan
    public var cascade_inputs: [CascadeInput]?
}

/// Versioned, explicit export contract. Unknown nnU-Net behavior is rejected by the exporter.
public struct TaskManifest: Codable, Sendable {
    public var format: String
    public var task: String
    public var profile: String
    public var labels: [String:String]
    public var canonical: Bool
    public var requires_license: Bool
    public var models: [TaskModel]
    public var outer_spacing: [Double]?
    public var outer_int32: Bool?
    public var largest_components: [Int]?
    public var artifact_sha256: [String:String]?
    public var dependencies: [TaskDependency]?

    public func validate() throws {
        guard format == "ts-swift-task-v1", !task.isEmpty, ["standard","fast","fastest"].contains(profile),
              !labels.isEmpty, !models.isEmpty else { throw TSError.invalid("Invalid task bundle format/task/profile") }
        var ids = Set<Int>(), filenames = Set<String>()
        for (key,name) in labels {
            guard let id = Int(key), id > 0, id <= 65535, String(id) == key, !name.isEmpty,
                  ids.insert(id).inserted else { throw TSError.invalid("Labels must have unique canonical uint16 foreground IDs") }
            // Reject ambiguous or unsafe output filenames rather than silently renaming anatomy.
            guard ROIProjection.safePathComponent(name) == name, name != "provenance", name != "statistics",
                  filenames.insert(name.lowercased()).inserted else { throw TSError.invalid("Unsafe/ambiguous label filename: \(name)") }
        }
        var dependencyNames = Set<String>()
        for dependency in dependencies ?? [] {
            try dependency.validate()
            guard dependencyNames.insert(dependency.name).inserted else { throw TSError.invalid("Repeated dependency name") }
        }
        guard (dependencies ?? []).filter({ $0.use == "crop" }).count <= 1 else {
            throw TSError.invalid("Only one crop dependency is allowed; combine masks in a precursor model")
        }
        var names = Set<String>(), covered = Set<Int>()
        for model in models {
            guard !model.name.isEmpty, names.insert(model.name).inserted, !model.folds.isEmpty,
                  Set(model.folds).count == model.folds.count, model.channel_labels.first == 0,
                  Set(model.channel_labels).count == model.channel_labels.count,
                  model.channel_labels.count >= 2,
                  model.channel_labels.allSatisfy({ $0 == 0 || ids.contains($0) }) else {
                throw TSError.invalid("Invalid model name/folds/channel-label mapping")
            }
            for relative in model.folds { try Self.validateRelativePath(relative) }
            try model.preprocessing.validate()
            var cascadeNames = Set<String>()
            for cascade in model.cascade_inputs ?? [] {
                guard let dependency = dependencies?.first(where: { $0.name == cascade.dependency && $0.use == "cascade" }),
                      cascadeNames.insert(cascade.dependency).inserted, !cascade.labels.isEmpty,
                      Set(cascade.labels).count == cascade.labels.count,
                      Set(cascade.labels).isSubset(of:Set(dependency.labels)) else { throw TSError.invalid("Invalid cascade channel mapping") }
                try cascade.resampling.validate()
            }
            covered.formUnion(model.channel_labels.filter { $0 != 0 })
        }
        guard covered == ids else { throw TSError.invalid("Every task label must be produced by at least one model") }
        if let outer_spacing { try NNUNetResampling.validateSpacing(outer_spacing) }
        if let largest_components, !Set(largest_components).isSubset(of:ids) { throw TSError.invalid("Unknown postprocessing label") }
        if let artifact_sha256 {
            for (path,hash) in artifact_sha256 {
                try Self.validateRelativePath(path)
                try Self.validateHash(hash)
            }
            for model in models { for fold in model.folds { for file in ["graph.json","weights.safetensors"] {
                guard artifact_sha256[fold+"/"+file] != nil else { throw TSError.invalid("Missing artifact hash for \(fold)/\(file)") }
            } } }
        }
    }
    public static func validateHash(_ hash: String) throws {
        guard hash.utf8.count == 64, hash.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }) else {
            throw TSError.invalid("Invalid artifact SHA-256")
        }
    }
    public static func validateRelativePath(_ path: String) throws {
        let pieces = path.split(separator:"/",omittingEmptySubsequences:false)
        guard !path.isEmpty, !path.hasPrefix("/"), !path.contains("\\"), !path.contains("\0"),
              !pieces.contains(where: { $0 == ".." || $0 == "." || $0.isEmpty }) else {
            throw TSError.invalid("Bundle paths must be relative and cannot traverse directories")
        }
    }
    public var labelMap: [Int:String] { Dictionary(uniqueKeysWithValues:labels.map { (Int($0.key)!,$0.value) }) }
}

public struct TaskBundle {
    public let root: URL
    public let manifest: TaskManifest
    public let manifestHash: String
    public init(directory: URL) throws {
        root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let path = root.appendingPathComponent("task.json").resolvingSymlinksInPath()
        guard path.path.hasPrefix(root.path+"/") else { throw TSError.invalid("Task manifest symlink escapes bundle root") }
        let data = try Data(contentsOf:path)
        manifest = try JSONDecoder().decode(TaskManifest.self,from:data)
        try manifest.validate()
        manifestHash = SHA256.hex(data)
    }
    public func artifact(_ relative: String) throws -> URL {
        try TaskManifest.validateRelativePath(relative)
        let resolved = root.appendingPathComponent(relative).standardizedFileURL.resolvingSymlinksInPath()
        guard resolved.path.hasPrefix(root.path+"/") else { throw TSError.invalid("Bundle symlink escapes model root") }
        if let expected = manifest.artifact_sha256?[relative] {
            guard SHA256.hex(try Data(contentsOf:resolved)) == expected else { throw TSError.io("Model artifact checksum mismatch: \(relative)") }
        }
        return resolved
    }
    public func predictor(_ model: TaskModel) throws -> EnsemblePredictor {
        var predictors = [PatchPredictor]()
        for fold in model.folds {
            _ = try artifact(fold+"/graph.json"); _ = try artifact(fold+"/weights.safetensors")
            predictors.append(try GraphModel(directory:artifact(fold)))
        }
        return try EnsemblePredictor(models:predictors)
    }
}
