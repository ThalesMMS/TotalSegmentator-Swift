import CryptoKit
import Foundation
import Testing
@testable import TotalSegmentatorMLX

struct BundleValidationTests {
    private func makeDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    private func writeManifest(to directory: URL, weights: Data, filename: String = "weights.safetensors",
                               patchSize: [Int] = [112, 112, 128]) throws {
        let digest = SHA256.hash(data: weights).map { String(format: "%02x", $0) }.joined()
        let manifest = MLXModelManifest(format: "ts-mlx-bundle-v1", architecture: "PlainConvUNet",
            inputChannels: 1, outputChannels: 118, featuresPerStage: [32, 64, 128, 256, 320],
            convolutionsPerStage: [2, 2, 2, 2, 2], convolutionsPerDecoderStage: [2, 2, 2, 2],
            kernels: Array(repeating: [3, 3, 3], count: 5),
            strides: [[1, 1, 1]] + Array(repeating: [2, 2, 2], count: 4), patchSize: patchSize,
            instanceNormEpsilon: 1e-5, negativeSlope: 0.01, weightsFile: filename, weightsSHA256: digest)
        try JSONEncoder().encode(manifest).write(to: directory.appendingPathComponent("mlx-manifest.json"))
    }

    @Test func changedWeightsAreRejectedBeforeModelLoading() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let original = Data("original bounded fixture".utf8)
        let weightsURL = directory.appendingPathComponent("weights.safetensors")
        try writeManifest(to: directory, weights: original)
        try original.write(to: weightsURL)
        let manifest = try MLXModelManifest.read(from: directory)
        #expect(try manifest.verifyWeights(in: directory) == weightsURL)
        try Data("modified bounded fixture".utf8).write(to: weightsURL)
        #expect(throws: MLXSegmentationError.self) { try manifest.verifyWeights(in: directory) }
    }

    @Test func weightsPathCannotEscapeTheSelectedBundle() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try writeManifest(to: directory, weights: Data(), filename: "../weights.safetensors")
        #expect(throws: MLXSegmentationError.self) { try MLXModelManifest.read(from: directory) }
    }

    @Test func unsupportedPatchSizeIsRejectedByManifest() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try writeManifest(to: directory, weights: Data(), patchSize: [512, 512, 512])
        #expect(throws: MLXSegmentationError.self) { try MLXModelManifest.read(from: directory) }
    }
}
