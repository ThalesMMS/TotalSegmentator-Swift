//
//  CompactTaskConfiguration.swift
//  TotalSegmentatorCore
//
//  CPU pipeline contract carried by an MLX bundle (`ts-mlx-bundle-v2`, IsiX issue #2754). Weight
//  validation belongs to the backend; this contract describes what the bundle predicts and how its
//  input is prepared.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation

/// CPU pipeline contract carried by an MLX bundle (`ts-mlx-bundle-v2`, Isis issue #2754). Weight validation
/// belongs to the backend; this contract describes what the bundle predicts and how its input is prepared.
public struct CompactTaskConfiguration: Decodable, Sendable {
    public static let format = "ts-mlx-bundle-v2"

    public struct OuterResampling: Decodable, Sendable {
        public let spacing: [Double]
        public let order: Int
        public let dtype: String
        public let restoreLabelsOrder: Int
    }

    /// A task and profile of the catalog that runs this bundle's dataset.
    public struct TaskUse: Decodable, Sendable, Equatable {
        public let task: String
        public let profile: TaskCatalog.ProfileName

        public init(task: String, profile: TaskCatalog.ProfileName) {
            self.task = task
            self.profile = profile
        }
    }

    public struct Fold: Decodable, Sendable {
        public let fold: Int
        public let weightsFile: String
        public let weightsSHA256: String
    }

    public struct Catalog: Decodable, Sendable {
        public let format: String
        public let upstreamCommit: String
    }

    private struct Architecture: Decodable, Sendable {
        let outputChannels: Int
        let featuresPerStage: [Int]
        let strides: [[Int]]
    }

    public let format: String
    public let dataset: Int
    public let datasetName: String
    public let tasks: [TaskUse]
    public let catalog: Catalog
    public let trainer: String
    public let plans: String
    public let configuration: String
    public let dtype: String
    public let patchSize: [Int]
    public let canonicalOrientation: String
    public let preprocessing: PreprocessingPlan
    /// Nil when the plan alone resamples the input.
    public let outerResampling: OuterResampling?
    public let folds: [Fold]
    /// SHA-256 of every other file of the bundle, by name.
    public let files: [String: String]
    private let architecture: Architecture
    private let labels: [String: String]

    public var outputChannels: Int { architecture.outputChannels }

    /// How much the network shrinks each axis; a block must be a multiple of it.
    public var downsampling: [Int] {
        (0..<3).map { axis in architecture.strides.reduce(1) { $0 * ($1.count == 3 ? $1[axis] : 1) } }
    }

    /// The trained block, or each side of it times `scale` rounded down to the network's multiple (Isis issue
    /// #2790): a smaller block of any network, however its sides and strides differ.
    public func patchSize(scaledBy scale: Double?) -> [Int] {
        scale.map { Self.scaledPatchSize(patchSize, downsampling: downsampling, scale: $0) } ?? patchSize
    }

    public static func scaledPatchSize(_ trained: [Int], downsampling: [Int], scale: Double) -> [Int] {
        zip(trained, downsampling).map { side, step in
            step > 0 ? max(step, Int(Double(side) * scale) / step * step) : side
        }
    }

    /// The encoder's features over every stage, each divided by how much the stage shrinks the block: the
    /// activations a block voxel costs, about 42.6 for the usual 32…320 network (Isis issue #2761).
    public var encoderChannelsPerVoxel: Double {
        var reduction = 1
        return zip(architecture.featuresPerStage, architecture.strides).reduce(0) { total, stage in
            reduction *= stage.1.reduce(1, *)
            return total + Double(stage.0) / Double(reduction)
        }
    }

    public var labelNames: [Int: String] {
        Dictionary(uniqueKeysWithValues: labels.compactMap { key, value in
            guard let id = Int(key), id > 0 else { return nil }
            return (id, value)
        })
    }

    /// Weights of the fold a single-model run uses.
    public var weightsSHA256: String { folds[0].weightsSHA256 }

    public static func read(from directory: URL) throws -> Self {
        let url = directory.appendingPathComponent("mlx-manifest.json")
        let result = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        try result.validate()
        return result
    }

    /// Structural checks, with no constant of a particular dataset.
    public func validate() throws {
        try preprocessing.validate()
        let channels = architecture.outputChannels
        guard format == Self.format, canonicalOrientation == "RAS", ["float32", "float16"].contains(dtype),
              !tasks.isEmpty, channels >= 2,
              labels.count == channels, Set(labels.keys) == Set((0..<channels).map(String.init)),
              patchSize == preprocessing.patch_size, preprocessing.mirror_axes.isEmpty, preprocessing.gaussian,
              !folds.isEmpty, Set(folds.map(\.fold)).count == folds.count,
              folds.allSatisfy({ $0.fold >= 0 && $0.weightsFile == "weights-fold\($0.fold).safetensors"
                  && $0.weightsSHA256.count == 64 && $0.weightsSHA256.allSatisfy(\.isHexDigit)
                  && files[$0.weightsFile] == $0.weightsSHA256 }) else {
            throw TSError.unsupported("The bundle is not a valid \(Self.format) model")
        }
        if let outerResampling {
            try NNUNetResampling.validateSpacing(outerResampling.spacing)
            guard outerResampling.order == 1, outerResampling.dtype == "int32",
                  outerResampling.restoreLabelsOrder == 0 else {
                throw TSError.unsupported("Unsupported outer resampling of the bundle")
            }
        }
    }

    /// Checks that every task and profile the bundle names runs its dataset with its settings in `catalog`.
    public func validate(against catalog: TaskCatalog) throws {
        guard self.catalog.upstreamCommit == catalog.upstream.commit else {
            throw TSError.unsupported("The bundle was converted from another upstream commit than the task catalog")
        }
        for use in tasks {
            let name = "\(use.task) \(use.profile.rawValue)"
            guard let record = catalog.record(use.task), record.availability.status == .supported,
                  let profile = record.profiles[use.profile], profile.datasets.contains(dataset) else {
                throw TSError.unsupported("The task catalog does not run dataset \(dataset) for \(name)")
            }
            // A part predicts its own labels; a single model also predicts the task's auxiliary ones.
            var expectedLabels = Set(profile.parts?.first { $0.dataset == dataset }.map { Array($0.labels.keys) }
                ?? Array(record.labels.keys))
            expectedLabels.formUnion(record.postprocessing?.removeAuxiliaryLabels.map { Array($0.keys) } ?? [])
            guard profile.trainer == trainer, profile.plans == plans, profile.configuration == configuration,
                  profile.step == preprocessing.step_fraction, profile.resample == outerResampling?.spacing,
                  Set(labelNames.keys) == expectedLabels else {
                throw TSError.unsupported("The bundle differs from the task catalog for \(name)")
            }
        }
    }

    public func prepare(_ source: ScalarVolumeView, cancellation: CancellationToken? = nil) throws -> CompactPreparedVolume {
        try CompactPreprocessing.prepare(source, plan: preprocessing, outerSpacing: outerResampling?.spacing,
                                         cancellation: cancellation)
    }
}
