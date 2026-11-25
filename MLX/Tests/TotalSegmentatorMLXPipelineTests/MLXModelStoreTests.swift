//
//  MLXModelStoreTests.swift
//  TotalSegmentatorMLXPipelineTests
//
//  Tests model bundle integrity checks, trusted manifests, and read-only access to bundled models.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import CryptoKit
import Foundation
import TotalSegmentatorCore
import TotalSegmentatorMLX
import XCTest
@testable import TotalSegmentatorMLXPipeline

@MainActor
final class MLXModelStoreTests: XCTestCase {
    private func temporaryDirectory() throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    /// The Dataset297 bundle included with Isis, or `TS_MLX_BUNDLE`.
    private func bundle() throws -> URL {
        let url = ProcessInfo.processInfo.environment["TS_MLX_BUNDLE"].map { URL(fileURLWithPath: $0) }
            ?? URL(fileURLWithPath: #filePath).deletingLastPathComponent()
                .appendingPathComponent("../../../../Packages/Binaries/TotalSegmentator/total-fast-fp16").standardizedFileURL
        guard FileManager.default.fileExists(atPath: url.appendingPathComponent("mlx-manifest.json").path) else {
            throw XCTSkip("Set TS_MLX_BUNDLE to a v2 Dataset297 bundle")
        }
        return url
    }

    /// A v2 bundle of another dataset converted by `tools/prepare_mlx_model.py`, or `TS_MLX_OTHER_BUNDLE`.
    private func otherBundle() throws -> URL {
        let url = ProcessInfo.processInfo.environment["TS_MLX_OTHER_BUNDLE"].map { URL(fileURLWithPath: $0) }
            ?? URL(fileURLWithPath: #filePath).deletingLastPathComponent()
                .appendingPathComponent("../../../.mlx-models/v2/775-float16").standardizedFileURL
        guard FileManager.default.fileExists(atPath: url.appendingPathComponent("mlx-manifest.json").path) else {
            throw XCTSkip("Set TS_MLX_OTHER_BUNDLE to a converted v2 bundle of another dataset")
        }
        return url
    }

    /// A catalog entry for the bundle at `directory`, as `tools/register_mlx_bundle.py` writes it.
    private func entry(for directory: URL, license: TaskCatalog.License = .open) throws -> ModelBundleCatalog.Entry {
        let manifest = try XCTUnwrap(JSONSerialization.jsonObject(
            with: Data(contentsOf: directory.appendingPathComponent("mlx-manifest.json"))) as? [String: Any])
        let names = ["mlx-manifest.json"] + (try XCTUnwrap(manifest["files"] as? [String: String])).keys
        var files = [String: ModelBundleCatalog.File]()
        for name in names {
            let data = try Data(contentsOf: directory.appendingPathComponent(name))
            files[name] = .init(sha256: SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined(),
                                bytes: data.count)
        }
        return .init(dataset: try XCTUnwrap(manifest["dataset"] as? Int), dtype: try XCTUnwrap(manifest["dtype"] as? String),
                     origin: .imported, license: license,
                     files: files)
    }

    /// Rewrites `name` of the bundle at `directory` and records its new hash in the manifest.
    private func rewrite(_ name: String, in directory: URL, _ change: (inout [String: Any]) throws -> Void) throws {
        let url = directory.appendingPathComponent(name)
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        try change(&object)
        let data = try JSONSerialization.data(withJSONObject: object)
        try data.write(to: url)
        guard name != "mlx-manifest.json" else { return }
        try rewrite("mlx-manifest.json", in: directory) { manifest in
            var files = try XCTUnwrap(manifest["files"] as? [String: String])
            files[name] = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            manifest["files"] = files
        }
    }

    func test_bundledModel_readsReadOnlyDirectoryWithoutInstallingOrChangingFiles() async throws {
        let source = try bundle()
        let root = try temporaryDirectory()
        let embedded = root.appendingPathComponent("TotalFastFP16", isDirectory: true)
        defer {
            try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: embedded.path)
            try? FileManager.default.removeItem(at: root)
        }
        try FileManager.default.copyItem(at: source, to: embedded)
        let files = try FileManager.default.contentsOfDirectory(at: embedded, includingPropertiesForKeys: nil)
        for file in files {
            try FileManager.default.setAttributes([.posixPermissions: 0o444], ofItemAtPath: file.path)
        }
        try FileManager.default.setAttributes([.posixPermissions: 0o555], ofItemAtPath: embedded.path)
        let before = try snapshot(embedded)

        let model = try await MLXModelStore.shared.bundledModel(at: embedded)

        XCTAssertEqual(model.directory, embedded)
        XCTAssertEqual(try snapshot(embedded), before)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: root.path), [embedded.lastPathComponent])
        let installedURL = try await MLXModelStore.shared.install(from: source, to: root)
        let installed = try await MLXModelStore.shared.installedModels(in: root)
        let managed = try XCTUnwrap(installed.first)
        XCTAssertEqual(installed.count, 1)
        XCTAssertEqual(managed.directory, installedURL)
        XCTAssertEqual(model.id, "bundled-" + managed.id)
        XCTAssertEqual(model.precision, managed.precision)
        XCTAssertEqual(model.bytes, managed.bytes)
        XCTAssertEqual(model.sourceRevision, managed.sourceRevision)
        XCTAssertEqual(model.origin, .bundled, "the catalog says how the bundle is trusted (issue #2764)")
        XCTAssertEqual(model.license, .open)
        do {
            try await MLXModelStore.shared.remove(model.directory, from: root)
            XCTFail("A bundled model was removable as an installation")
        } catch MLXSegmentationError.invalidBundle { }
        XCTAssertEqual(try snapshot(embedded), before)
    }

    func test_bundledModel_rejectsCorruptWeightsWithoutMutatingTheDirectory() async throws {
        let source = try bundle()
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let corrupted = root.appendingPathComponent("CorruptedEmbeddedModel")
        try FileManager.default.copyItem(at: source, to: corrupted)
        let handle = try FileHandle(forWritingTo: corrupted.appendingPathComponent("weights-fold0.safetensors"))
        try handle.truncate(atOffset: 100)
        try handle.close()
        let before = try snapshot(corrupted)

        do {
            _ = try await MLXModelStore.shared.bundledModel(at: corrupted)
            XCTFail("Truncated bundled weights were accepted")
        } catch MLXSegmentationError.invalidBundle { }

        XCTAssertEqual(try snapshot(corrupted), before)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: root.path), [corrupted.lastPathComponent])
    }

    func test_bundledModel_requiresATrustedManifestAndEveryFile() async throws {
        let source = try bundle()
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let changed = root.appendingPathComponent("EmbeddedModel")
        try FileManager.default.copyItem(at: source, to: changed)
        let url = changed.appendingPathComponent("mlx-manifest.json")
        let original = try Data(contentsOf: url)
        try rewrite("mlx-manifest.json", in: changed) { manifest in
            var provenance = try XCTUnwrap(manifest["provenance"] as? [String: Any])
            provenance["archiveSHA256"] = String(repeating: "0", count: 64)
            manifest["provenance"] = provenance
        }

        do {
            _ = try await MLXModelStore.shared.bundledModel(at: changed)
            XCTFail("A manifest outside the catalog was accepted")
        } catch MLXSegmentationError.invalidBundle { }

        try original.write(to: url)
        try FileManager.default.removeItem(at: changed.appendingPathComponent("NOTICE.txt"))
        let before = try snapshot(changed)
        do {
            _ = try await MLXModelStore.shared.bundledModel(at: changed)
            XCTFail("A bundle missing its notice was accepted")
        } catch let error as NSError {
            XCTAssertEqual(error.domain, NSCocoaErrorDomain)
            XCTAssertEqual(error.code, NSFileReadNoSuchFileError)
        }
        XCTAssertEqual(try snapshot(changed), before)
    }

    func test_anotherDataset_isAcceptedOnlyWhenTheCatalogTrustsIt() async throws {
        let other = try otherBundle()
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        do {
            // The app's catalog hosts this dataset since issue #2762; an empty catalog trusts nothing.
            _ = try await MLXModelStore(trustedBundles: ModelBundleCatalog(bundles: [])).install(from: other, to: root)
            XCTFail("A bundle outside the catalog was installed")
        } catch MLXSegmentationError.invalidBundle { }

        let trusted = try entry(for: other)
        let store = MLXModelStore(trustedBundles: ModelBundleCatalog(bundles: [trusted]))
        let installed = try await store.install(from: other, to: root)
        XCTAssertEqual(installed.lastPathComponent, "\(trusted.dataset)-\(trusted.identity)")
        let models = try await store.installedModels(in: root)
        XCTAssertEqual(models.map(\.dataset), [trusted.dataset])
        XCTAssertEqual(models.first?.tasks.isEmpty, false)

        let changed = root.appendingPathComponent("changed")
        try FileManager.default.copyItem(at: other, to: changed)
        try Data("changed notice".utf8).write(to: changed.appendingPathComponent("NOTICE.txt"))
        do {
            _ = try await store.bundledModel(at: changed)
            XCTFail("A changed file was accepted")
        } catch MLXSegmentationError.invalidBundle { }
    }

    /// Issue #2764: the validator does not look at the license; the catalog's origin and license reach the model.
    func test_origin_andLicense_comeFromTheCatalogEntry() async throws {
        let source = try bundle()
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = MLXModelStore(trustedBundles: ModelBundleCatalog(bundles: [try entry(for: source, license: .licensed)]))
        _ = try await store.install(from: source, to: root)
        let models = try await store.installedModels(in: root)
        let model = try XCTUnwrap(models.first)
        XCTAssertEqual(model.origin, .imported)
        XCTAssertEqual(model.license, .licensed)
    }

    func test_aDeclaredArchitectureThatTheTensorsDoNotHave_isRejected() async throws {
        let source = try bundle()
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let changed = root.appendingPathComponent("changed")
        try FileManager.default.copyItem(at: source, to: changed)
        // The plans and the manifest agree on a narrower bottleneck; the weights keep 320 channels.
        try rewrite("plans.json", in: changed) { plans in
            var configurations = try XCTUnwrap(plans["configurations"] as? [String: Any])
            var configuration = try XCTUnwrap(configurations["3d_fullres"] as? [String: Any])
            configuration["unet_max_num_features"] = 256
            configurations["3d_fullres"] = configuration
            plans["configurations"] = configurations
        }
        try rewrite("mlx-manifest.json", in: changed) { manifest in
            var architecture = try XCTUnwrap(manifest["architecture"] as? [String: Any])
            architecture["featuresPerStage"] = [32, 64, 128, 256, 256]
            manifest["architecture"] = architecture
        }
        let store = MLXModelStore(trustedBundles: ModelBundleCatalog(bundles: [try entry(for: changed)]))
        do {
            _ = try await store.bundledModel(at: changed)
            XCTFail("Tensors of another architecture were accepted")
        } catch let MLXSegmentationError.invalidBundle(message) {
            XCTAssertTrue(message.contains("tensor"), message)
        }
    }

    func test_aManifestThatDisagreesWithItsPlans_isRejectedEvenWhenTrusted() async throws {
        let source = try bundle()
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let changed = root.appendingPathComponent("changed")
        try FileManager.default.copyItem(at: source, to: changed)
        try rewrite("plans.json", in: changed) { plans in
            var configurations = try XCTUnwrap(plans["configurations"] as? [String: Any])
            var configuration = try XCTUnwrap(configurations["3d_fullres"] as? [String: Any])
            configuration["patch_size"] = [96, 96, 96]
            configurations["3d_fullres"] = configuration
            plans["configurations"] = configurations
        }
        let store = MLXModelStore(trustedBundles: ModelBundleCatalog(bundles: [try entry(for: changed)]))
        do {
            _ = try await store.bundledModel(at: changed)
            XCTFail("A manifest that disagrees with its plans was accepted")
        } catch let MLXSegmentationError.invalidBundle(message) {
            XCTAssertTrue(message.contains("plans.json"), message)
        }
    }

    private func snapshot(_ directory: URL) throws -> [String: [String: String]] {
        let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        var result = [String: [String: String]]()
        for file in [directory] + files {
            let attributes = try FileManager.default.attributesOfItem(atPath: file.path)
            var entry = [String: String]()
            for key in [FileAttributeKey.posixPermissions, .modificationDate, .systemFileNumber, .size] {
                entry[key.rawValue] = String(describing: attributes[key])
            }
            if file != directory {
                entry["sha256"] = SHA256.hash(data: try Data(contentsOf: file))
                    .map { String(format: "%02x", $0) }.joined()
            }
            result[file == directory ? "." : file.lastPathComponent] = entry
        }
        return result
    }

    func testMissingBundleDoesNotPublishAnInstallation() async throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appendingPathComponent("source")
        let models = root.appendingPathComponent("models")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: false)
        do {
            _ = try await MLXModelStore.shared.install(from: source, to: models)
            XCTFail("Incomplete bundle was accepted")
        } catch { }
        let installed = try await MLXModelStore.shared.installedModels(in: models)
        XCTAssertTrue(installed.isEmpty)
        XCTAssertFalse(try FileManager.default.contentsOfDirectory(atPath: models.path).contains { $0.hasPrefix(".install-") })
    }

    func testConcurrentImportsPublishOneVerifiedModelAndAllowRemoval() async throws {
        let source = try bundle()
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        async let first = MLXModelStore.shared.install(from: source, to: root)
        async let second = MLXModelStore.shared.install(from: source, to: root)
        let (a, b) = try await (first, second)
        XCTAssertEqual(a, b)
        let installed = try await MLXModelStore.shared.installedModels(in: root)
        XCTAssertEqual(installed.count, 1)
        XCTAssertGreaterThan(installed[0].bytes, 30_000_000)
        XCTAssertEqual(try a.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup, true)
        XCTAssertFalse(try FileManager.default.contentsOfDirectory(atPath: root.path).contains { $0.hasPrefix(".install-") })
        try await MLXModelStore.shared.remove(a, from: root)
        let remaining = try await MLXModelStore.shared.installedModels(in: root)
        XCTAssertTrue(remaining.isEmpty)
    }

    func testCorruptImportPreservesInstalledModelAndCleansStaging() async throws {
        let source = try bundle()
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let models = root.appendingPathComponent("models")
        let installedURL = try await MLXModelStore.shared.install(from: source, to: models)
        let corrupted = root.appendingPathComponent("corrupted")
        try FileManager.default.copyItem(at: source, to: corrupted)
        let handle = try FileHandle(forWritingTo: corrupted.appendingPathComponent("weights-fold0.safetensors"))
        try handle.truncate(atOffset: 100)
        try handle.close()
        do {
            _ = try await MLXModelStore.shared.install(from: corrupted, to: models)
            XCTFail("Truncated weights were accepted")
        } catch { }
        let installed = try await MLXModelStore.shared.installedModels(in: models)
        XCTAssertEqual(installed.map(\.directory), [installedURL])
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: models.path), [installedURL.lastPathComponent])
    }

    func testChangedNormalizationIsRejectedEvenWhenWeightsAreValid() async throws {
        let source = try bundle()
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let changed = root.appendingPathComponent("changed")
        try FileManager.default.copyItem(at: source, to: changed)
        let url = changed.appendingPathComponent("mlx-manifest.json")
        var manifest = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        var preprocessing = try XCTUnwrap(manifest["preprocessing"] as? [String: Any])
        var normalizations = try XCTUnwrap(preprocessing["normalizations"] as? [[String: Any]])
        normalizations[0]["mean"] = 0
        preprocessing["normalizations"] = normalizations
        manifest["preprocessing"] = preprocessing
        try JSONSerialization.data(withJSONObject: manifest).write(to: url)
        let models = root.appendingPathComponent("models")
        do {
            _ = try await MLXModelStore.shared.install(from: changed, to: models)
            XCTFail("Changed normalization was accepted")
        } catch { }
        XCTAssertTrue(try FileManager.default.contentsOfDirectory(atPath: models.path).isEmpty)
    }

    func testCancelledImportLeavesTheValidInstallationUntouched() async throws {
        let source = try bundle()
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let installedURL = try await MLXModelStore.shared.install(from: source, to: root)
        let task = Task { try await MLXModelStore.shared.install(from: source, to: root) }
        task.cancel()
        do {
            _ = try await task.value
            XCTFail("Cancelled import completed")
        } catch is CancellationError { }
        let installed = try await MLXModelStore.shared.installedModels(in: root)
        XCTAssertEqual(installed.map(\.directory), [installedURL])
    }

    func testSymlinkedInputAndUnmanagedRemovalAreRejected() async throws {
        let source = try bundle()
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let linked = root.appendingPathComponent("linked")
        try FileManager.default.createSymbolicLink(at: linked, withDestinationURL: source)
        do {
            _ = try await MLXModelStore.shared.install(from: linked, to: root.appendingPathComponent("models"))
            XCTFail("A symlinked source was accepted")
        } catch { }
        do {
            try await MLXModelStore.shared.remove(source, from: root)
            XCTFail("An unmanaged directory could be removed")
        } catch { }
        XCTAssertTrue(FileManager.default.fileExists(atPath: source.path))
    }
}
