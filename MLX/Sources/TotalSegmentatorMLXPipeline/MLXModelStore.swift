//
//  MLXModelStore.swift
//  TotalSegmentatorMLXPipeline
//
//  Serializes local imports and commits a verified, immutable directory only after every copy
//  succeeds. No GPU allocation or network access occurs here.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import CryptoKit
import Foundation
import TotalSegmentatorCore
import TotalSegmentatorMLX

public struct MLXInstalledModel: Sendable, Identifiable {
    public let id: String
    public let directory: URL
    public let dataset: Int
    /// "total fast", one per task and profile of the catalog that runs the dataset.
    public let tasks: [String]
    public let precision: String
    public let bytes: Int64
    /// The upstream commit of the task catalog the model was converted for.
    public let sourceRevision: String
    /// How the app's catalog trusts the bundle (Isis issue #2764): included, downloaded or imported.
    public let origin: ModelBundleCatalog.Origin
    /// The license of the tasks the model runs.
    public let license: TaskCatalog.License
}

/// Serializes local imports and commits a verified, immutable directory only
/// after every copy succeeds. No GPU allocation or network access occurs here.
///
/// A bundle is trusted only when every file matches an entry of the app's model catalog
/// (`ModelBundleCatalog`), and its manifest agrees with its own `plans.json` and `dataset.json`
/// and with the task catalog (Isis issue #2754). Installations live in `<dataset>-<identity>`.
public actor MLXModelStore {
    public static let shared = MLXModelStore()
    private static let manifestLimit = 2 * 1_048_576
    private var trustedBundles: ModelBundleCatalog?
    private var taskCatalog: TaskCatalog?

    /// `trustedBundles` and `taskCatalog` replace the bundled catalogs, for tests.
    init(trustedBundles: ModelBundleCatalog? = nil, taskCatalog: TaskCatalog? = nil) {
        self.trustedBundles = trustedBundles
        self.taskCatalog = taskCatalog
    }

    private struct Verified {
        let entry: ModelBundleCatalog.Entry
        let configuration: CompactTaskConfiguration
        var identity: String { entry.identity }
        var bytes: Int64 { entry.files.values.reduce(0) { $0 + Int64($1.bytes) } }

        func model(id: String, directory: URL) -> MLXInstalledModel {
            MLXInstalledModel(id: id, directory: directory, dataset: entry.dataset,
                              tasks: configuration.tasks.map { "\($0.task) \($0.profile.rawValue)" },
                              precision: entry.dtype, bytes: bytes,
                              sourceRevision: configuration.catalog.upstreamCommit, origin: entry.origin,
                              license: entry.license)
        }
    }

    /// Validates a model in place without installing it or changing its files.
    /// Its identity is distinct from a managed installation of the same bundle.
    public func bundledModel(at directory: URL) throws -> MLXInstalledModel {
        try Task.checkCancellation()
        guard directory.isFileURL else {
            throw MLXSegmentationError.invalidBundle("A local model folder is required.")
        }
        let verified = try validate(directory)
        return verified.model(id: "bundled-" + verified.identity, directory: directory)
    }

    public func install(from sourceDirectory: URL, to rootDirectory: URL) async throws -> URL {
        try Task.checkCancellation()
        guard sourceDirectory.isFileURL, rootDirectory.isFileURL else {
            throw MLXSegmentationError.invalidBundle("A local model folder is required.")
        }
        let scoped = sourceDirectory.startAccessingSecurityScopedResource()
        defer { if scoped { sourceDirectory.stopAccessingSecurityScopedResource() } }
        try Self.requireDirectory(sourceDirectory)
        let manager = FileManager.default
        try manager.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
        try Self.requireDirectory(rootDirectory)
        let entry = try trustedEntry(of: sourceDirectory)
        let root = rootDirectory.standardizedFileURL.resolvingSymlinksInPath()
        for (name, file) in entry.files {
            _ = try Self.fileSize(sourceDirectory.appendingPathComponent(name), exactly: file.bytes)
        }
        let required = entry.files.values.reduce(Int64(0)) { $0 + Int64($1.bytes) }
        if let available = try root.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
            .volumeAvailableCapacityForImportantUsage, available < required + 8 * 1_048_576 {
            throw MLXSegmentationError.invalidBundle("Insufficient free storage to install the model.")
        }
        let staging = root.appendingPathComponent(".install-" + UUID().uuidString, isDirectory: true)
        try manager.createDirectory(at: staging, withIntermediateDirectories: false)
        defer { try? manager.removeItem(at: staging) }
        for (name, file) in entry.files {
            try Self.copy(sourceDirectory.appendingPathComponent(name), to: staging.appendingPathComponent(name),
                          expectedBytes: file.bytes)
        }
        let validated = try validate(staging)
        let destination = root.appendingPathComponent(Self.directoryName(validated), isDirectory: true)
        try Task.checkCancellation()
        if manager.fileExists(atPath: destination.path) {
            let installed = try validate(destination)
            guard installed.identity == validated.identity else {
                throw MLXSegmentationError.invalidBundle("The existing model directory failed integrity validation.")
            }
            return destination.standardizedFileURL.resolvingSymlinksInPath()
        }
        var resourceValues = URLResourceValues()
        resourceValues.isExcludedFromBackup = true
        var mutableStaging = staging
        try mutableStaging.setResourceValues(resourceValues)
        try manager.moveItem(at: staging, to: destination)
        return destination.standardizedFileURL.resolvingSymlinksInPath()
    }

    public func installedModels(in rootDirectory: URL) throws -> [MLXInstalledModel] {
        guard FileManager.default.fileExists(atPath: rootDirectory.path) else { return [] }
        try Self.requireDirectory(rootDirectory)
        let root = rootDirectory.standardizedFileURL.resolvingSymlinksInPath()
        return try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
            .filter { Self.isInstalledName($0.lastPathComponent) }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
            .map { directory in
                try Task.checkCancellation()
                let verified = try validate(directory)
                guard directory.lastPathComponent == Self.directoryName(verified) else {
                    throw MLXSegmentationError.invalidBundle("Installed model identity does not match its directory.")
                }
                return verified.model(id: verified.identity,
                                      directory: directory.standardizedFileURL.resolvingSymlinksInPath())
            }
    }

    public func remove(_ model: URL, from rootDirectory: URL) throws {
        try Task.checkCancellation()
        let root = rootDirectory.standardizedFileURL.resolvingSymlinksInPath()
        guard model.standardizedFileURL.deletingLastPathComponent().resolvingSymlinksInPath() == root,
              Self.isInstalledName(model.lastPathComponent) else {
            throw MLXSegmentationError.invalidBundle("Only a managed model directory can be removed.")
        }
        try Self.requireDirectory(model)
        try FileManager.default.removeItem(at: model)
    }

    private static func directoryName(_ verified: Verified) -> String {
        "\(verified.entry.dataset)-\(verified.identity)"
    }

    /// `<dataset>-<64 hex digits>`.
    private static func isInstalledName(_ name: String) -> Bool {
        let parts = name.split(separator: "-", maxSplits: 1, omittingEmptySubsequences: false)
        return parts.count == 2 && !parts[0].isEmpty && parts[0].allSatisfy(\.isNumber) && parts[0].first != "0"
            && parts[1].count == 64 && parts[1].allSatisfy(\.isHexDigit)
    }

    private static func requireDirectory(_ url: URL) throws {
        let values = try url.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
        guard values.isDirectory == true, values.isSymbolicLink != true else {
            throw MLXSegmentationError.invalidBundle("Expected a model directory, not a symlink.")
        }
    }

    /// The size of a regular file, which must be `exactly` bytes when given, or at most `limit`.
    private static func fileSize(_ url: URL, exactly expected: Int? = nil, limit: Int = .max) throws -> Int {
        let values = try url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
        guard values.isRegularFile == true, values.isSymbolicLink != true,
              let size = values.fileSize, size > 0, size <= limit, expected.map({ $0 == size }) ?? true else {
            throw MLXSegmentationError.invalidBundle("A model file is missing, has an unexpected size, or is not a regular file.")
        }
        return size
    }

    private static func copy(_ source: URL, to destination: URL, expectedBytes: Int) throws {
        let input = try FileHandle(forReadingFrom: source)
        defer { try? input.close() }
        guard FileManager.default.createFile(atPath: destination.path, contents: nil) else {
            throw MLXSegmentationError.invalidBundle("Cannot create the model staging file.")
        }
        let output = try FileHandle(forWritingTo: destination)
        defer { try? output.close() }
        var count = 0
        // A pool per block: blocks are autoreleased, and this actor's thread has no pool that drains (issue #2761).
        while try autoreleasepool(invoking: {
            guard let block = try input.read(upToCount: 1_048_576), !block.isEmpty else { return false }
            count += block.count
            guard count <= expectedBytes else { throw MLXSegmentationError.invalidBundle("A model file changed during import.") }
            try output.write(contentsOf: block)
            return true
        }) {
            try Task.checkCancellation()
        }
        guard count == expectedBytes else { throw MLXSegmentationError.invalidBundle("A model file was truncated during import.") }
        try output.synchronize()
    }

    private static func digest(_ url: URL, exactly expected: Int? = nil, limit: Int = .max) throws -> (String, Int) {
        let size = try fileSize(url, exactly: expected, limit: limit)
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hash = SHA256()
        var count = 0
        while try autoreleasepool(invoking: {
            guard let block = try handle.read(upToCount: 1_048_576), !block.isEmpty else { return false }
            count += block.count
            guard count <= size else { throw MLXSegmentationError.invalidBundle("A model file changed during validation.") }
            hash.update(data: block)
            return true
        }) {
            try Task.checkCancellation()
        }
        guard count == size else { throw MLXSegmentationError.invalidBundle("A model file changed during validation.") }
        return (hash.finalize().map { String(format: "%02x", $0) }.joined(), count)
    }

    private func catalogs() throws -> (ModelBundleCatalog, TaskCatalog) {
        let bundles = try trustedBundles ?? ModelBundleCatalog.bundled()
        let tasks = try taskCatalog ?? TaskCatalog.bundled()
        trustedBundles = bundles
        taskCatalog = tasks
        return (bundles, tasks)
    }

    /// The catalog entry of the bundle at `directory`, found by its manifest.
    private func trustedEntry(of directory: URL) throws -> ModelBundleCatalog.Entry {
        let (hash, _) = try Self.digest(directory.appendingPathComponent("mlx-manifest.json"), limit: Self.manifestLimit)
        guard let entry = try catalogs().0.entry(manifestSHA256: hash) else {
            throw MLXSegmentationError.invalidBundle("This model is not in the app's catalog of trusted models.")
        }
        return entry
    }

    private func validate(_ directory: URL) throws -> Verified {
        try Self.requireDirectory(directory)
        let entry = try trustedEntry(of: directory)
        for (name, file) in entry.files {
            let (hash, _) = try Self.digest(directory.appendingPathComponent(name), exactly: file.bytes)
            guard hash == file.sha256 else {
                throw MLXSegmentationError.invalidBundle("A model file does not match the app's catalog of trusted models.")
            }
        }
        let manifest = try MLXModelManifest.read(from: directory)
        let configuration = try CompactTaskConfiguration.read(from: directory)
        try configuration.validate(against: catalogs().1)
        guard configuration.dataset == entry.dataset, configuration.dtype == entry.dtype,
              Set(configuration.files.keys).union(["mlx-manifest.json"]) == Set(entry.files.keys),
              configuration.files.allSatisfy({ entry.files[$0.key]?.sha256 == $0.value }) else {
            throw MLXSegmentationError.invalidBundle("The manifest does not describe the files of the trusted model.")
        }
        let plans = try MLXBundlePlans(plans: Data(contentsOf: directory.appendingPathComponent("plans.json")),
                                       configuration: configuration.configuration)
        let dataset = try JSONSerialization.jsonObject(
            with: Data(contentsOf: directory.appendingPathComponent("dataset.json"))) as? [String: Any]
        let labels = dataset?["labels"] as? [String: Int]
        guard plans.matches(manifest), plans.spacing == configuration.preprocessing.spacing,
              let labels, labels.count == configuration.outputChannels,
              labels.allSatisfy({ $0.value == 0 || configuration.labelNames[$0.value] == $0.key }) else {
            throw MLXSegmentationError.invalidBundle("The manifest disagrees with the bundle's plans.json or dataset.json.")
        }
        for fold in configuration.folds {
            try Self.validateTensorHeader(directory.appendingPathComponent(fold.weightsFile), dtype: entry.dtype,
                                          shapes: manifest.expectedTensorShapes())
        }
        return Verified(entry: entry, configuration: configuration)
    }

    private struct TensorMetadata: Decodable {
        let dtype: String
        let shape: [Int]
        let data_offsets: [Int]
    }

    private static func validateTensorHeader(_ url: URL, dtype: String, shapes: [String: [Int]]) throws {
        let fileBytes = try fileSize(url)
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        guard let lengthBytes = try handle.read(upToCount: 8), lengthBytes.count == 8 else {
            throw MLXSegmentationError.invalidBundle("Truncated safetensors header.")
        }
        let length = lengthBytes.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        guard length > 0, length <= UInt64(manifestLimit), length % 8 == 0,
              let bytes = try handle.read(upToCount: Int(length)), bytes.count == Int(length) else {
            throw MLXSegmentationError.invalidBundle("Invalid safetensors header length.")
        }
        let tensors = try JSONDecoder().decode([String: TensorMetadata].self, from: bytes)
        guard Set(tensors.keys) == Set(shapes.keys) else { throw MLXSegmentationError.invalidBundle("Missing or extra inference tensors.") }
        let elementBytes = dtype == "float32" ? 4 : 2
        var spans = [(Int, Int)]()
        for (name, shape) in shapes {
            try Task.checkCancellation()
            let tensor = tensors[name]!
            let count = shape.reduce(1, *)
            guard tensor.dtype == (dtype == "float32" ? "F32" : "F16"), tensor.shape == shape,
                  tensor.data_offsets.count == 2, tensor.data_offsets[0] >= 0,
                  tensor.data_offsets[1] >= tensor.data_offsets[0],
                  tensor.data_offsets[1] - tensor.data_offsets[0] == count * elementBytes else {
                throw MLXSegmentationError.invalidBundle("Invalid tensor dtype, shape, or byte offsets.")
            }
            spans.append((tensor.data_offsets[0], tensor.data_offsets[1]))
        }
        var end = 0
        for span in spans.sorted(by: { $0.0 < $1.0 }) {
            guard span.0 == end else { throw MLXSegmentationError.invalidBundle("Overlapping or discontinuous tensor byte ranges.") }
            end = span.1
        }
        guard end == fileBytes - 8 - Int(length) else { throw MLXSegmentationError.invalidBundle("Truncated or trailing tensor payload.") }
    }
}
