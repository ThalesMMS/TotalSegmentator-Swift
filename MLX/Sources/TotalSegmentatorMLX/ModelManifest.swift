//
//  ModelManifest.swift
//  TotalSegmentatorMLX
//
//  Reads and validates segmentation model manifests, architecture shapes, and weight-file
//  integrity.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import CryptoKit
import Foundation

public enum MLXSegmentationError: Error, LocalizedError, Sendable {
    case unavailable(String)
    case invalidBundle(String)
    case invalidInput(String)
    case notLoaded
    case nonFiniteOutput

    public var errorDescription: String? {
        switch self {
        case .unavailable(let message), .invalidBundle(let message), .invalidInput(let message): message
        case .notLoaded: "Load an anatomical MLX model before predicting."
        case .nonFiniteOutput: "MLX produced a non-finite logit."
        }
    }
}

public struct MLXModelManifest: Codable, Sendable {
    public struct Architecture: Codable, Sendable {
        public let name: String
        public let inputChannels: Int
        public let outputChannels: Int
        public let featuresPerStage: [Int]
        public let convolutionsPerStage: [Int]
        public let convolutionsPerDecoderStage: [Int]
        public let kernels: [[Int]]
        public let strides: [[Int]]
        public let instanceNormEpsilon: Float
        public let negativeSlope: Float
    }

    public struct Fold: Codable, Sendable {
        public let fold: Int
        public let weightsFile: String
        public let weightsSHA256: String
    }

    /// Patches beyond this many voxels are refused before any allocation.
    static let maximumPatchVoxels = 1 << 22

    public let format: String
    public let architecture: Architecture
    public let patchSize: [Int]
    public let folds: [Fold]

    public var inputChannels: Int { architecture.inputChannels }
    public var outputChannels: Int { architecture.outputChannels }
    public var featuresPerStage: [Int] { architecture.featuresPerStage }
    public var convolutionsPerStage: [Int] { architecture.convolutionsPerStage }
    public var convolutionsPerDecoderStage: [Int] { architecture.convolutionsPerDecoderStage }
    public var kernels: [[Int]] { architecture.kernels }
    public var strides: [[Int]] { architecture.strides }
    public var instanceNormEpsilon: Float { architecture.instanceNormEpsilon }
    public var negativeSlope: Float { architecture.negativeSlope }
    /// The first fold, which identifies the weights in reports.
    public var weightsSHA256: String { folds[0].weightsSHA256 }

    public static func read(from directory: URL) throws -> Self {
        let url = directory.appendingPathComponent("mlx-manifest.json")
        let manifest = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        try manifest.validate()
        return manifest
    }

    /// A consistent PlainConvUNet, with no constant of a particular dataset.
    public func validate() throws {
        let a = architecture
        let stages = a.featuresPerStage.count
        func triples(_ values: [[Int]]) -> Bool { values.count == stages && values.allSatisfy { $0.count == 3 && $0.allSatisfy { $0 > 0 } } }
        guard format == "ts-mlx-bundle-v2", a.name == "PlainConvUNet", a.inputChannels == 1, a.outputChannels >= 2,
              (2...12).contains(stages), a.featuresPerStage.allSatisfy({ $0 > 0 }),
              a.convolutionsPerStage.count == stages, a.convolutionsPerStage.allSatisfy({ $0 > 0 }),
              a.convolutionsPerDecoderStage.count == stages - 1, a.convolutionsPerDecoderStage.allSatisfy({ $0 > 0 }),
              triples(a.kernels), triples(a.strides),
              a.instanceNormEpsilon.isFinite, a.instanceNormEpsilon > 0, a.negativeSlope.isFinite, a.negativeSlope >= 0,
              patchSize.count == 3, patchSize.allSatisfy({ $0 > 0 }),
              zip(patchSize, downsampling).allSatisfy({ $0 % $1 == 0 }),
              patchSize.reduce(1, *) <= Self.maximumPatchVoxels else {
            throw MLXSegmentationError.invalidBundle("Unsupported or inconsistent network architecture.")
        }
        guard !folds.isEmpty, Set(folds.map(\.fold)).count == folds.count,
              folds.allSatisfy({ $0.fold >= 0 && $0.weightsFile == "weights-fold\($0.fold).safetensors"
                  && $0.weightsSHA256.count == 64 && $0.weightsSHA256.allSatisfy(\.isHexDigit) }) else {
            throw MLXSegmentationError.invalidBundle("Invalid fold weights filenames or SHA-256.")
        }
    }

    /// The PyTorch-named tensors of the declared architecture, in the bundle's channels-last layout.
    public func expectedTensorShapes() -> [String: [Int]] {
        PlainConvUNet.expectedShapes(self)
    }

    /// How much the encoder shrinks each axis; a patch must be a multiple of it.
    public var downsampling: [Int] {
        (0..<3).map { axis in strides.reduce(1) { $0 * $1[axis] } }
    }

    /// The weights of every fold, each checked against its SHA-256.
    func verifyWeights(in directory: URL) throws -> [URL] {
        try folds.map { fold in
            let url = directory.appendingPathComponent(fold.weightsFile)
            let handle = try FileHandle(forReadingFrom: url)
            defer { try? handle.close() }
            var hash = SHA256()
            // Each block is autoreleased; without a pool per block, the whole file stays allocated until the
            // thread's pool drains, about the weights' size for every model a preset loads (Isis issue #2761).
            while try autoreleasepool(invoking: {
                guard let data = try handle.read(upToCount: 1_048_576), !data.isEmpty else { return false }
                hash.update(data: data)
                return true
            }) {
                try Task.checkCancellation()
            }
            let actual = hash.finalize().map { String(format: "%02x", $0) }.joined()
            guard actual == fold.weightsSHA256.lowercased() else {
                throw MLXSegmentationError.invalidBundle("Weights SHA-256 does not match the bundle manifest.")
            }
            return url
        }
    }
}
