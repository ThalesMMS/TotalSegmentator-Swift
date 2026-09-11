import Foundation

/// An offline, explicit task/profile index. It never downloads or silently substitutes a model.
public struct ModelRegistry {
    public struct Entry: Codable, Sendable {
        public let task: String
        public let profile: String
        public let path: String
        public let manifest_sha256: String
    }
    struct Index: Codable { let format: String; let entries: [Entry] }
    public let root: URL
    public let entries: [Entry]
    public let hash: String

    public init(directory: URL) throws {
        root = directory.standardizedFileURL.resolvingSymlinksInPath()
        let file = root.appendingPathComponent("registry.json").resolvingSymlinksInPath()
        guard file.path.hasPrefix(root.path+"/") else { throw TSError.invalid("Registry symlink escapes model root") }
        let data = try Data(contentsOf:file)
        let index = try JSONDecoder().decode(Index.self,from:data)
        guard index.format == "ts-swift-registry-v1", !index.entries.isEmpty else {
            throw TSError.invalid("Invalid or empty model registry")
        }
        var keys = Set<String>()
        for entry in index.entries {
            guard !entry.task.isEmpty, !entry.task.contains("\0"), ["standard","fast","fastest"].contains(entry.profile),
                  keys.insert(entry.task+"\0"+entry.profile).inserted else {
                throw TSError.invalid("Duplicate/invalid task and profile in model registry")
            }
            try TaskManifest.validateRelativePath(entry.path)
            try TaskManifest.validateHash(entry.manifest_sha256)
        }
        entries = index.entries; hash = SHA256.hex(data)
    }
    public func resolve(task: String, profile: String) throws -> TaskBundle {
        guard let entry = entries.first(where: { $0.task == task && $0.profile == profile }) else {
            throw TSError.invalid("No installed native model for \(task)/\(profile); export and register this exact profile")
        }
        let directory = root.appendingPathComponent(entry.path).resolvingSymlinksInPath()
        guard directory.path.hasPrefix(root.path+"/") else { throw TSError.invalid("Registry model path escapes model root") }
        let bundle = try TaskBundle(directory:directory)
        guard bundle.manifestHash == entry.manifest_sha256, bundle.manifest.task == task, bundle.manifest.profile == profile else {
            throw TSError.invalid("Registry manifest checksum or task/profile mismatch")
        }
        guard bundle.manifest.artifact_sha256 != nil else { throw TSError.invalid("Registered model requires artifact hashes") }
        return bundle
    }
}

extension NativeRPC {
    func registryRequest(_ op: String, _ request: [String:Any]) throws -> Any {
        let registry = try ModelRegistry(directory:URL(fileURLWithPath:string(request,"model_root")))
        if op == "resolve_model" {
            let bundle = try registry.resolve(task:string(request,"task"),profile:request["profile"] as? String ?? "standard")
            return ["path":bundle.root.path,"manifest_sha256":bundle.manifestHash,"registry_sha256":registry.hash]
        }
        return ["registry_sha256":registry.hash,"models":try JSONSerialization.jsonObject(with:JSONEncoder().encode(registry.entries))]
    }
}
