//
//  BundleValidationTests.swift
//  TotalSegmentatorMLXTests
//
//  Tests model manifest validation, weight integrity, permitted paths, and network-compatible patch
//  shapes.
//
//  Thales Matheus Mendonça Santos — September 2026
//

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

    private func writeManifest(to directory: URL, weights: Data, filename: String = "weights-fold0.safetensors",
                               patchSize: [Int] = [112, 112, 128], strides: [[Int]]? = nil,
                               features: [Int] = [32, 64, 128, 256, 320]) throws {
        let digest = SHA256.hash(data: weights).map { String(format: "%02x", $0) }.joined()
        let stages = features.count
        let architecture = MLXModelManifest.Architecture(
            name: "PlainConvUNet", inputChannels: 1, outputChannels: 118, featuresPerStage: features,
            convolutionsPerStage: Array(repeating: 2, count: stages),
            convolutionsPerDecoderStage: Array(repeating: 2, count: stages - 1),
            kernels: Array(repeating: [3, 3, 3], count: stages),
            strides: strides ?? [[1, 1, 1]] + Array(repeating: [2, 2, 2], count: stages - 1),
            instanceNormEpsilon: 1e-5, negativeSlope: 0.01)
        let manifest = MLXModelManifest(format: "ts-mlx-bundle-v2", architecture: architecture, patchSize: patchSize,
                                        folds: [.init(fold: 0, weightsFile: filename, weightsSHA256: digest)])
        try JSONEncoder().encode(manifest).write(to: directory.appendingPathComponent("mlx-manifest.json"))
    }

    @Test func changedWeightsAreRejectedBeforeModelLoading() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let original = Data("original bounded fixture".utf8)
        let weightsURL = directory.appendingPathComponent("weights-fold0.safetensors")
        try writeManifest(to: directory, weights: original)
        try original.write(to: weightsURL)
        let manifest = try MLXModelManifest.read(from: directory)
        #expect(try manifest.verifyWeights(in: directory) == [weightsURL])
        try Data("modified bounded fixture".utf8).write(to: weightsURL)
        #expect(throws: MLXSegmentationError.self) { try manifest.verifyWeights(in: directory) }
    }

    @Test func weightsPathCannotEscapeTheSelectedBundle() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try writeManifest(to: directory, weights: Data(), filename: "../weights-fold0.safetensors")
        #expect(throws: MLXSegmentationError.self) { try MLXModelManifest.read(from: directory) }
    }

    @Test func unsupportedPatchSizeIsRejectedByManifest() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try writeManifest(to: directory, weights: Data(), patchSize: [512, 512, 512])
        #expect(throws: MLXSegmentationError.self) { try MLXModelManifest.read(from: directory) }
    }

    @Test func anyConsistentPlainConvUNetIsAcceptedWithoutDatasetConstants() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        // Dataset775: six stages, the last one downsampling in-plane only.
        try writeManifest(to: directory, weights: Data(), patchSize: [80, 160, 160],
                          strides: [[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [1, 2, 2]],
                          features: [32, 64, 128, 256, 320, 320])
        let manifest = try MLXModelManifest.read(from: directory)
        #expect(manifest.expectedTensorShapes()["decoder.transpconvs.0.weight"] == [320, 1, 2, 2, 320])
        #expect(manifest.expectedTensorShapes()["decoder.seg_layers.4.weight"] == [118, 1, 1, 1, 32])
    }

    @Test func aPatchTheStridesCannotHalveIsRejected() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try writeManifest(to: directory, weights: Data(), patchSize: [112, 112, 120])
        #expect(throws: MLXSegmentationError.self) { try MLXModelManifest.read(from: directory) }
    }
}
