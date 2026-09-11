import CryptoKit
import Foundation
import TotalSegmentatorCore
import TotalSegmentatorMLX

public struct MLXInstalledModel: Sendable, Identifiable {
    public let id: String
    public let directory: URL
    public let precision: String
    public let bytes: Int64
    public let sourceRevision: String
}

/// Serializes local imports and commits a verified, immutable directory only
/// after every copy succeeds. No GPU allocation or network access occurs here.
public actor MLXModelStore {
    public static let shared = MLXModelStore()
    private init() {}

    private static let files = ["mlx-manifest.json", "weights.safetensors", "plans.json",
                                "dataset.json", "LICENSE-TotalSegmentator.txt", "NOTICE.txt"]
    private static let metadataLimit = 2 * 1_048_576
    private static let weightsLimit = 80 * 1_048_576
    private static let prefix = "dataset297-"
    private static let plansHash = "d1cb3c15f53dc36fdb618e0f9082573d1f50b74a9b5fa73094ac8680845839f1"
    private static let datasetHash = "e804e08ad8912e3a6f541741c8c78799d75acbd3f4f3f18ff5f211bbd3da961a"
    private static let licenseHash = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
    private static let upstream = "a0d35d5996a9c096caed4184cededdbf2ede5268"
    private static let weightsHashes = [
        "float32": "036b0def6204266e07d87dfb81a31633f98295313b5700436e3a1c909637f25e",
        "float16": "f883c389fb26b8af06583e8fd40097ecbf0c71c4a046c98f8809005c973dc6e4"
    ]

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
        let root = rootDirectory.standardizedFileURL.resolvingSymlinksInPath()
        var sizes = [String: Int]()
        for name in Self.files {
            sizes[name] = try Self.fileSize(sourceDirectory.appendingPathComponent(name),
                                           limit: name == "weights.safetensors" ? Self.weightsLimit : Self.metadataLimit)
        }
        let required = sizes.values.reduce(Int64(0)) { $0 + Int64($1) }
        if let available = try root.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]).volumeAvailableCapacityForImportantUsage,
           available < required + 8 * 1_048_576 {
            throw MLXSegmentationError.invalidBundle("Insufficient free storage to install the model.")
        }
        let staging = root.appendingPathComponent(".install-" + UUID().uuidString, isDirectory: true)
        try manager.createDirectory(at: staging, withIntermediateDirectories: false)
        defer { try? manager.removeItem(at: staging) }
        for name in Self.files {
            try Self.copy(sourceDirectory.appendingPathComponent(name), to: staging.appendingPathComponent(name),
                          expectedBytes: sizes[name]!)
        }
        let validated = try Self.validate(staging)
        let destination = root.appendingPathComponent(Self.prefix + validated.identity, isDirectory: true)
        try Task.checkCancellation()
        if manager.fileExists(atPath: destination.path) {
            let installed = try Self.validate(destination)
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
                let verified = try Self.validate(directory)
                guard directory.lastPathComponent == Self.prefix + verified.identity else {
                    throw MLXSegmentationError.invalidBundle("Installed model identity does not match its directory.")
                }
                return MLXInstalledModel(id: verified.identity,
                                         directory: directory.standardizedFileURL.resolvingSymlinksInPath(), precision: verified.dtype,
                                         bytes: verified.bytes, sourceRevision: Self.upstream)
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

    private static func isInstalledName(_ name: String) -> Bool {
        name.hasPrefix(prefix) && name.count == prefix.count + 64 && name.dropFirst(prefix.count).allSatisfy(\.isHexDigit)
    }

    private static func requireDirectory(_ url: URL) throws {
        let values = try url.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
        guard values.isDirectory == true, values.isSymbolicLink != true else {
            throw MLXSegmentationError.invalidBundle("Expected a model directory, not a symlink.")
        }
    }

    private static func fileSize(_ url: URL, limit: Int) throws -> Int {
        let values = try url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
        guard values.isRegularFile == true, values.isSymbolicLink != true,
              let size = values.fileSize, size > 0, size <= limit else {
            throw MLXSegmentationError.invalidBundle("A model file is missing, oversized, or not a regular file.")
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
        while let block = try input.read(upToCount: 1_048_576), !block.isEmpty {
            try Task.checkCancellation()
            count += block.count
            guard count <= expectedBytes else { throw MLXSegmentationError.invalidBundle("A model file changed during import.") }
            try output.write(contentsOf: block)
        }
        guard count == expectedBytes else { throw MLXSegmentationError.invalidBundle("A model file was truncated during import.") }
        try output.synchronize()
    }

    private static func digest(_ url: URL, limit: Int) throws -> (String, Int) {
        let size = try fileSize(url, limit: limit)
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hash = SHA256()
        var count = 0
        while let block = try handle.read(upToCount: 1_048_576), !block.isEmpty {
            try Task.checkCancellation()
            count += block.count
            guard count <= size else { throw MLXSegmentationError.invalidBundle("A model file changed during validation.") }
            hash.update(data: block)
        }
        guard count == size else { throw MLXSegmentationError.invalidBundle("A model file changed during validation.") }
        return (hash.finalize().map { String(format: "%02x", $0) }.joined(), count)
    }

    private static func validate(_ directory: URL) throws -> (identity: String, dtype: String, bytes: Int64) {
        try requireDirectory(directory)
        var hashes = [String: String]()
        var byteCount: Int64 = 0
        for name in files {
            let (hash, count) = try digest(directory.appendingPathComponent(name),
                                           limit: name == "weights.safetensors" ? weightsLimit : metadataLimit)
            hashes[name] = hash
            byteCount += Int64(count)
        }
        let manifest = try MLXModelManifest.read(from: directory)
        let config = try CompactTaskConfiguration.read(from: directory)
        try validatePreprocessing(config)
        guard hashes["weights.safetensors"] == manifest.weightsSHA256,
              manifest.weightsSHA256 == weightsHashes[config.dtype],
              hashes["plans.json"] == plansHash, hashes["dataset.json"] == datasetHash,
              hashes["LICENSE-TotalSegmentator.txt"] == licenseHash else {
            throw MLXSegmentationError.invalidBundle("The bundle does not match the prepared official Dataset297 artifacts.")
        }
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("mlx-manifest.json"))) as? [String: Any]
        let provenance = json?["provenance"] as? [String: Any]
        let sourceHashes = provenance?["sourceSHA256"] as? [String: String]
        let dataset = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("dataset.json"))) as? [String: Any]
        let labels = dataset?["labels"] as? [String: Int]
        let manifestLabels = json?["labels"] as? [String: String]
        guard provenance?["upstreamCommit"] as? String == upstream,
              provenance?["trainer"] as? String == "nnUNetTrainer_4000epochs_NoMirroring",
              provenance?["configuration"] as? String == "3d_fullres",
              provenance?["weightsOnlyLoader"] as? Bool == true,
              sourceHashes?["plans.json"] == plansHash, sourceHashes?["dataset.json"] == datasetHash,
              sourceHashes?["fold_0/checkpoint_final.pth"] == "1e38e40356adc2706a662e365405a97f862d62a7da65f6bf81d025aee1b979ac",
              json?["layout"] as? String == "NDHWC", json?["convWeightLayout"] as? String == "ODHWI",
              json?["fold"] as? Int == 0,
              let labels, labels.count == 118, let manifestLabels,
              labels.allSatisfy({ manifestLabels[String($0.value)] == $0.key }) else {
            throw MLXSegmentationError.invalidBundle("Model provenance or the anatomical label map is inconsistent.")
        }
        try validateTensorHeader(directory.appendingPathComponent("weights.safetensors"), dtype: config.dtype)
        var identity = SHA256()
        for name in files.sorted() { identity.update(data: Data((name + "\n" + hashes[name]! + "\n").utf8)) }
        return (identity.finalize().map { String(format: "%02x", $0) }.joined(), config.dtype, byteCount)
    }

    private static func validatePreprocessing(_ config: CompactTaskConfiguration) throws {
        let plan = config.preprocessing
        guard config.outerResampling.spacing == [3, 3, 3], plan.spacing == [3, 3, 3],
              plan.transpose_forward == [0, 1, 2], plan.normalizations.count == 1 else {
            throw MLXSegmentationError.invalidBundle("The model does not use the original Dataset297 grid.")
        }
        let normalization = plan.normalizations[0]
        guard normalization.scheme == "CTNormalization", !normalization.use_mask,
              normalization.mean == -50.38697721419439, normalization.std == 503.39235619144,
              normalization.lower == -1004, normalization.upper == 1588 else {
            throw MLXSegmentationError.invalidBundle("The CT normalization differs from the official training statistics.")
        }
        for (resampling, order) in [(plan.data_resampling, 3), (plan.logits_resampling, 1)] {
            guard resampling.backend == nil, resampling.order == order, resampling.order_z == 0,
                  resampling.separate_z == "auto", resampling.anisotropy_threshold == 3 else {
                throw MLXSegmentationError.invalidBundle("Unsupported Dataset297 interpolation settings.")
            }
        }
    }

    private struct TensorMetadata: Decodable {
        let dtype: String
        let shape: [Int]
        let data_offsets: [Int]
    }

    private static func validateTensorHeader(_ url: URL, dtype: String) throws {
        let fileBytes = try fileSize(url, limit: weightsLimit)
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        guard let lengthBytes = try handle.read(upToCount: 8), lengthBytes.count == 8 else {
            throw MLXSegmentationError.invalidBundle("Truncated safetensors header.")
        }
        let length = lengthBytes.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        guard length > 0, length <= UInt64(metadataLimit), length % 8 == 0,
              let bytes = try handle.read(upToCount: Int(length)), bytes.count == Int(length) else {
            throw MLXSegmentationError.invalidBundle("Invalid safetensors header length.")
        }
        let tensors = try JSONDecoder().decode([String: TensorMetadata].self, from: bytes)
        let shapes = expectedTensorShapes()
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

    private static func expectedTensorShapes() -> [String: [Int]] {
        let features = [32, 64, 128, 256, 320]
        var shapes = [String: [Int]]()
        func block(_ prefix: String, input: Int, output: Int) {
            shapes[prefix + ".conv.weight"] = [output, 3, 3, 3, input]
            for suffix in ["conv.bias", "norm.weight", "norm.bias"] { shapes[prefix + "." + suffix] = [output] }
        }
        var input = 1
        for (stage, output) in features.enumerated() {
            for index in 0..<2 { block("encoder.stages.\(stage).0.convs.\(index)", input: input, output: output); input = output }
        }
        for (stage, output) in features.dropLast().reversed().enumerated() {
            shapes["decoder.transpconvs.\(stage).weight"] = [output, 2, 2, 2, input]
            shapes["decoder.transpconvs.\(stage).bias"] = [output]
            input = output * 2
            for index in 0..<2 { block("decoder.stages.\(stage).convs.\(index)", input: input, output: output); input = output }
        }
        shapes["decoder.seg_layers.3.weight"] = [118, 1, 1, 1, 32]
        shapes["decoder.seg_layers.3.bias"] = [118]
        return shapes
    }
}
