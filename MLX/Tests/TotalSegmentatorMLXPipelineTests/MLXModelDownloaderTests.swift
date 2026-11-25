//
//  MLXModelDownloaderTests.swift
//  TotalSegmentatorMLXPipelineTests
//
//  IsiX issue #2763: the Dataset297 bundle served from a loopback server as a hosted bundle of the
//  catalog.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import CryptoKit
import Foundation
import TotalSegmentatorCore
import XCTest
@testable import TotalSegmentatorMLXPipeline

/// Isis issue #2763: the Dataset297 bundle served from a loopback server as a hosted bundle of the catalog.
final class MLXModelDownloaderTests: XCTestCase {
    private var root: URL!
    private var files: [String: Data] = [:]
    private var entry: ModelBundleCatalog.Entry!
    private var server: LoopbackHTTPServer!

    override func setUpWithError() throws {
        let source = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("../../../../Packages/Binaries/TotalSegmentator/total-fast-fp16").standardizedFileURL
        guard FileManager.default.fileExists(atPath: source.appendingPathComponent("mlx-manifest.json").path) else {
            throw XCTSkip("The included Dataset297 bundle is missing")
        }
        var trusted = [String: ModelBundleCatalog.File]()
        for name in try FileManager.default.contentsOfDirectory(atPath: source.path) {
            let data = try Data(contentsOf: source.appendingPathComponent(name))
            files[name] = data
            trusted[name] = .init(sha256: SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined(),
                                  bytes: data.count)
        }
        entry = .init(dataset: 297, dtype: "float16", origin: .hosted, license: .open, files: trusted)
        server = try LoopbackHTTPServer(files: Dictionary(uniqueKeysWithValues: files.map { ("297-float16-\($0.key)", $0.value) }))
        root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    }

    override func tearDownWithError() throws {
        if let root { try? FileManager.default.removeItem(at: root) }
    }

    private func downloader(chunkBytes: Int = 4 * 1_048_576, available: Int64? = 1 << 40,
                            entries: [ModelBundleCatalog.Entry]? = nil) -> MLXModelDownloader {
        let catalog = ModelBundleCatalog(bundles: entries ?? [entry], download: .init(baseURL: server.baseURL))
        return MLXModelDownloader(store: MLXModelStore(trustedBundles: catalog), catalog: catalog,
                                  chunkBytes: chunkBytes, availableCapacity: { _ in available })
    }

    private func contents() throws -> [String] {
        try FileManager.default.contentsOfDirectory(atPath: root.path).sorted()
    }

    func test_download_verifiesAndInstallsTheBundle() async throws {
        let progress = Locked<[MLXModelDownloader.Progress]>([])
        let installed = try await downloader().download(entry, into: root) { value in progress.mutate { $0.append(value) } }
        XCTAssertEqual(installed.lastPathComponent, "297-\(entry.identity)")
        XCTAssertEqual(try contents(), [installed.lastPathComponent], "no staging directory is left")
        XCTAssertEqual(progress.value.last, .init(completedBytes: entry.bytes, totalBytes: entry.bytes))
        XCTAssertEqual(server.requests.reduce(0) { $0 + $1.bytes }, Int(entry.bytes))
        XCTAssertTrue(server.requests.allSatisfy { $0.rangeStart != nil })
        let models = try await MLXModelStore(trustedBundles: ModelBundleCatalog(bundles: [entry])).installedModels(in: root)
        XCTAssertEqual(models.map(\.dataset), [297])
        XCTAssertEqual(models.map(\.origin), [.hosted])
        XCTAssertEqual(models.map(\.license), [.open])
    }

    func test_serverIgnoringRanges_stillInstalls() async throws {
        server.ignoresRanges = true
        let installed = try await downloader().download(entry, into: root)
        XCTAssertEqual(try contents(), [installed.lastPathComponent])
    }

    func test_emptyPartialResponse_failsWithoutRepeatingTheRange_andCanBeRetried() async throws {
        server.emptiesFirstRange = true
        let downloader = downloader()
        do {
            _ = try await downloader.download(entry, into: root)
            XCTFail("An empty partial response must fail instead of repeating the range")
        } catch {
            XCTAssertEqual(error as? MLXModelDownloader.Failure, .server(status: 206))
        }
        XCTAssertEqual(server.requests.count, 1, "the downloader must not retry a stalled range itself")
        let installed = try await downloader.download(entry, into: root)
        XCTAssertEqual(try contents(), [installed.lastPathComponent])
    }

    func test_emptyFullResponse_failsWithoutRepeatingTheRange_andCanBeRetried() async throws {
        server.ignoresRanges = true
        server.emptiesFirstRange = true
        let downloader = downloader()
        do {
            _ = try await downloader.download(entry, into: root)
            XCTFail("An empty full response must fail instead of repeating the range")
        } catch {
            XCTAssertEqual(error as? MLXModelDownloader.Failure, .server(status: 200))
        }
        XCTAssertEqual(server.requests.count, 1)
        let installed = try await downloader.download(entry, into: root)
        XCTAssertEqual(try contents(), [installed.lastPathComponent])
    }

    func test_concurrentDownloads_shareStandardizedStagingAndProgress() async throws {
        let downloader = downloader()
        let entry = try XCTUnwrap(entry), root = try XCTUnwrap(root)
        let alias = URL(fileURLWithPath: root.path + "/unused/..", isDirectory: true)
        let firstProgress = Locked<[MLXModelDownloader.Progress]>([])
        let secondProgress = Locked<[MLXModelDownloader.Progress]>([])
        let firstJoined = expectation(description: "first caller registered")
        let secondJoined = expectation(description: "second caller registered")
        server.pauseResponses()
        defer { server.resumeResponses() }
        let first = Task {
            try await downloader.download(entry, into: root) { value in
                firstProgress.mutate {
                    if $0.isEmpty { firstJoined.fulfill() }
                    $0.append(value)
                }
            }
        }
        await fulfillment(of: [firstJoined], timeout: 5)
        let second = Task {
            try await downloader.download(entry, into: alias) { value in
                secondProgress.mutate {
                    if $0.isEmpty { secondJoined.fulfill() }
                    $0.append(value)
                }
            }
        }
        await fulfillment(of: [secondJoined], timeout: 5)
        server.resumeResponses()
        let firstInstalled = try await first.value
        let secondInstalled = try await second.value
        XCTAssertEqual(firstInstalled, secondInstalled)
        XCTAssertEqual(firstProgress.value, secondProgress.value)
        XCTAssertEqual(firstProgress.value.last, .init(completedBytes: entry.bytes, totalBytes: entry.bytes))
        XCTAssertEqual(server.requests.reduce(0) { $0 + $1.bytes }, Int(entry.bytes), "one download serves both callers")
        XCTAssertEqual(try contents(), [firstInstalled.lastPathComponent])
    }

    func test_cancelledCaller_leavesSharedDownloadAndOtherProgressRunning() async throws {
        for cancelFirst in [true, false] {
            let downloader = downloader()
            let entry = try XCTUnwrap(entry)
            let root = try XCTUnwrap(root).appendingPathComponent(cancelFirst ? "first" : "second")
            let firstProgress = Locked<[MLXModelDownloader.Progress]>([])
            let secondProgress = Locked<[MLXModelDownloader.Progress]>([])
            let firstJoined = expectation(description: "first caller registered")
            let secondJoined = expectation(description: "second caller registered")
            let bytesBefore = server.requests.reduce(0) { $0 + $1.bytes }
            server.pauseResponses()
            defer { server.resumeResponses() }
            let first = Task {
                try await downloader.download(entry, into: root) { value in
                    firstProgress.mutate {
                        if $0.isEmpty { firstJoined.fulfill() }
                        $0.append(value)
                    }
                }
            }
            await fulfillment(of: [firstJoined], timeout: 5)
            let second = Task {
                try await downloader.download(entry, into: root) { value in
                    secondProgress.mutate {
                        if $0.isEmpty { secondJoined.fulfill() }
                        $0.append(value)
                    }
                }
            }
            await fulfillment(of: [secondJoined], timeout: 5)
            let cancelled = cancelFirst ? first : second
            let remaining = cancelFirst ? second : first
            let cancelledProgress = cancelFirst ? firstProgress : secondProgress
            let remainingProgress = cancelFirst ? secondProgress : firstProgress
            cancelled.cancel()
            do {
                _ = try await cancelled.value
                XCTFail("The cancelled caller received the shared result")
            } catch is CancellationError {}
            let atCancellation = cancelledProgress.value
            server.resumeResponses()
            let installed = try await remaining.value
            XCTAssertEqual(cancelledProgress.value, atCancellation, "cancelled callers no longer receive progress")
            XCTAssertEqual(remainingProgress.value.last, .init(completedBytes: entry.bytes, totalBytes: entry.bytes))
            XCTAssertEqual(server.requests.reduce(0) { $0 + $1.bytes } - bytesBefore, Int(entry.bytes))
            XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: root.path), [installed.lastPathComponent])
        }
    }

    func test_wrongHashOrTruncatedFile_isRefusedWithoutInstalling() async throws {
        var weights = try XCTUnwrap(files["weights-fold0.safetensors"])
        weights[weights.count / 2] ^= 0xFF
        server.replace("297-float16-weights-fold0.safetensors", with: weights)
        do {
            _ = try await downloader().download(entry, into: root)
            XCTFail("A corrupted file was installed")
        } catch let failure as MLXModelDownloader.Failure {
            XCTAssertEqual(failure, .corrupted(file: "weights-fold0.safetensors"))
        }
        XCTAssertEqual(try contents(), [".download-297-\(entry.identity)"], "nothing is installed")
        let staging = root.appendingPathComponent(".download-297-\(entry.identity)")
        XCTAssertFalse(FileManager.default.fileExists(atPath: staging.appendingPathComponent("weights-fold0.safetensors").path),
                       "the corrupted file is deleted")

        server.replace("297-float16-weights-fold0.safetensors", with: weights.prefix(weights.count / 2))
        do {
            _ = try await downloader().download(entry, into: root)
            XCTFail("A truncated file was installed")
        } catch let failure as MLXModelDownloader.Failure {
            XCTAssertEqual(failure, .server(status: 416))
        }
        let models = try await MLXModelStore(trustedBundles: ModelBundleCatalog(bundles: [entry])).installedModels(in: root)
        XCTAssertTrue(models.isEmpty)
    }

    func test_cancelledDownload_resumesWhereItStopped() async throws {
        let downloader = downloader(chunkBytes: 1_048_576)
        let task = Locked<Task<URL, Error>?>(nil)
        let entry = try XCTUnwrap(entry), root = try XCTUnwrap(root)
        let started = Task {
            try await downloader.download(entry, into: root) { value in
                if value.completedBytes >= 5 * 1_048_576 { task.value?.cancel() }
            }
        }
        task.mutate { $0 = started }
        do {
            _ = try await started.value
            XCTFail("The download was not cancelled")
        } catch is CancellationError {}
        let staged = await downloader.stagedBytes(of: entry, in: root)
        XCTAssertGreaterThanOrEqual(staged, 5 * 1_048_576)
        XCTAssertLessThan(staged, entry.bytes)
        XCTAssertEqual(server.requests.reduce(0) { $0 + $1.bytes }, Int(staged), "every byte served was kept")
        let before = server.requests.count
        let installed = try await downloader.download(entry, into: root)
        XCTAssertEqual(server.requests.reduce(0) { $0 + $1.bytes }, Int(entry.bytes), "no byte was downloaded twice")
        XCTAssertTrue(server.requests[before...].contains { ($0.rangeStart ?? 0) > 0 && $0.path.hasSuffix("safetensors") })
        XCTAssertEqual(try contents(), [installed.lastPathComponent])
    }

    func test_fullDisk_refusesBeforeAnyRequest() async throws {
        do {
            _ = try await downloader(available: 10 * 1_048_576).download(entry, into: root)
            XCTFail("The download started without room")
        } catch let failure as MLXModelDownloader.Failure {
            guard case let .insufficientStorage(required, available) = failure else { return XCTFail("\(failure)") }
            XCTAssertEqual(available, 10 * 1_048_576)
            XCTAssertEqual(required, 2 * entry.bytes + MLXModelDownloader.reserveBytes)
        }
        XCTAssertTrue(server.requests.isEmpty)
        XCTAssertEqual(try contents(), [])
    }

    func test_importedBundle_isNotDownloadable() async throws {
        let imported = ModelBundleCatalog.Entry(dataset: 297, dtype: "float16", origin: .imported, license: .open,
                                                files: entry.files)
        do {
            _ = try await downloader(entries: [imported]).download(imported, into: root)
            XCTFail("An imported bundle was downloaded")
        } catch let failure as MLXModelDownloader.Failure {
            XCTAssertEqual(failure, .notHosted(dataset: 297))
        }
        XCTAssertTrue(server.requests.isEmpty)
    }

    /// Issue #2764: a bundle of licensed tasks is never downloaded, even if the catalog hosted it.
    func test_licensedBundle_isNotDownloadable() async throws {
        let licensed = ModelBundleCatalog.Entry(dataset: 297, dtype: "float16", origin: .hosted, license: .licensed,
                                                files: entry.files)
        do {
            _ = try await downloader(entries: [licensed]).download(licensed, into: root)
            XCTFail("A licensed bundle was downloaded")
        } catch let failure as MLXModelDownloader.Failure {
            XCTAssertEqual(failure, .notHosted(dataset: 297))
        }
        XCTAssertTrue(server.requests.isEmpty)
    }
}

/// A value shared with the downloader's progress callback.
private final class Locked<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: Value
    init(_ value: Value) { stored = value }
    var value: Value { lock.withLock { stored } }
    func mutate(_ change: (inout Value) -> Void) { lock.withLock { change(&stored) } }
}
