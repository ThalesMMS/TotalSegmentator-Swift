import Foundation
import XCTest
@testable import TotalSegmentatorMLXPipeline

@MainActor
final class MLXModelStoreTests: XCTestCase {
    private func temporaryDirectory() throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    private func bundle() throws -> URL {
        guard let value = ProcessInfo.processInfo.environment["TS_MLX_BUNDLE"] else {
            throw XCTSkip("Set TS_MLX_BUNDLE to a prepared official Dataset297 bundle")
        }
        return URL(fileURLWithPath: value)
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
        let handle = try FileHandle(forWritingTo: corrupted.appendingPathComponent("weights.safetensors"))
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
