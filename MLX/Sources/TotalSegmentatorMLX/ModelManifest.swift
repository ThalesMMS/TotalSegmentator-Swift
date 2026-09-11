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
    public let format: String
    public let architecture: String
    public let inputChannels: Int
    public let outputChannels: Int
    public let featuresPerStage: [Int]
    public let convolutionsPerStage: [Int]
    public let convolutionsPerDecoderStage: [Int]
    public let kernels: [[Int]]
    public let strides: [[Int]]
    public let patchSize: [Int]
    public let instanceNormEpsilon: Float
    public let negativeSlope: Float
    public let weightsFile: String
    public let weightsSHA256: String

    public static func read(from directory: URL) throws -> Self {
        let manifest = try JSONDecoder().decode(Self.self, from: Data(contentsOf: directory.appendingPathComponent("mlx-manifest.json")))
        try manifest.validate()
        return manifest
    }

    public func validate() throws {
        guard format == "ts-mlx-bundle-v1", architecture == "PlainConvUNet",
              inputChannels == 1, outputChannels == 118,
              featuresPerStage == [32, 64, 128, 256, 320],
              convolutionsPerStage == [2, 2, 2, 2, 2],
              convolutionsPerDecoderStage == [2, 2, 2, 2],
              kernels == Array(repeating: [3, 3, 3], count: 5),
              strides == [[1, 1, 1]] + Array(repeating: [2, 2, 2], count: 4),
              patchSize == [112, 112, 128],
              instanceNormEpsilon == 1e-5, negativeSlope == 0.01 else {
            throw MLXSegmentationError.invalidBundle("Unsupported architecture; this backend accepts the audited Dataset297 PlainConvUNet only.")
        }
        guard weightsFile == "weights.safetensors", weightsSHA256.count == 64,
              weightsSHA256.allSatisfy({ $0.isHexDigit }) else {
            throw MLXSegmentationError.invalidBundle("Invalid weights filename or SHA-256.")
        }
    }

    func verifyWeights(in directory: URL) throws -> URL {
        let url = directory.appendingPathComponent(weightsFile)
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hash = SHA256()
        while let data = try handle.read(upToCount: 1_048_576), !data.isEmpty {
            try Task.checkCancellation()
            hash.update(data: data)
        }
        let actual = hash.finalize().map { String(format: "%02x", $0) }.joined()
        guard actual == weightsSHA256.lowercased() else {
            throw MLXSegmentationError.invalidBundle("Weights SHA-256 does not match the bundle manifest.")
        }
        return url
    }
}
