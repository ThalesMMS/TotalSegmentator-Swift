//
//  MLXModelDownloader.swift
//  TotalSegmentatorMLXPipeline
//
//  Downloads a hosted bundle of the app's catalog and installs it through the model store (IsiX
//  issue #2763).
//
//  Thales Matheus Mendonça Santos — September 2026
//

import CryptoKit
import Foundation
import TotalSegmentatorCore
import os

/// Downloads a hosted bundle of the app's catalog and installs it through the model store (Isis issue #2763).
///
/// Files come one range at a time into `.download-<dataset>-<identity>` beside the installed models, so a
/// cancelled or interrupted download resumes where it stopped. Nothing is installed until every file has the
/// size and SHA-256 of the catalog; a file that does not is deleted and the download fails. The request is a
/// plain GET of the public asset, through an ephemeral session: no cookies, no cache, no exam data. Only open
/// bundles are downloaded; the licensed tasks need a key and a converter the app does not have (issue #2764).
public actor MLXModelDownloader {
    public struct Progress: Sendable, Equatable {
        public let completedBytes: Int64
        public let totalBytes: Int64
    }

    public enum Failure: Error, Equatable, CustomStringConvertible {
        /// The catalog does not host this bundle, or it runs licensed tasks.
        case notHosted(dataset: Int)
        case insufficientStorage(requiredBytes: Int64, availableBytes: Int64)
        /// A downloaded file does not match the catalog; it was deleted.
        case corrupted(file: String)
        case server(status: Int)
        case offline

        public var description: String {
            switch self {
            case let .notHosted(dataset): "The model of dataset \(dataset) cannot be downloaded"
            case let .insufficientStorage(required, available):
                "Not enough free storage to download the model (\(required / 1_048_576) MiB needed, "
                    + "\(available / 1_048_576) MiB free)"
            case let .corrupted(file): "The downloaded \(file) does not match the app's catalog"
            case let .server(status): "The model server answered \(status)"
            case .offline: "No network connection"
            }
        }
    }

    public static let shared = MLXModelDownloader()
    /// Kept free beyond the download and its installed copy.
    static let reserveBytes: Int64 = 64 * 1_048_576

    private let session: URLSession
    private let store: MLXModelStore
    private var catalog: ModelBundleCatalog?
    private let chunkBytes: Int
    private let availableCapacity: @Sendable (URL) -> Int64?
    private var downloads: [URL: Download] = [:]

    private struct Caller {
        let progress: @Sendable (Progress) -> Void
        let continuation: CheckedContinuation<URL, any Error>
        let cancelled: OSAllocatedUnfairLock<Bool>
    }

    private struct Download {
        let task: Task<Void, Never>
        var callers: [UUID: Caller]
        var progress: Progress?
        var isCancelling = false
    }

    /// `catalog` replaces the bundled catalog, and `availableCapacity` the volume's free space, for tests.
    init(session: URLSession? = nil, store: MLXModelStore = .shared, catalog: ModelBundleCatalog? = nil,
         chunkBytes: Int = 8 * 1_048_576,
         availableCapacity: @escaping @Sendable (URL) -> Int64? = MLXModelDownloader.volumeCapacity) {
        self.session = session ?? URLSession(configuration: Self.configuration)
        self.store = store
        self.catalog = catalog
        self.chunkBytes = chunkBytes
        self.availableCapacity = availableCapacity
    }

    private static var configuration: URLSessionConfiguration {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.httpCookieStorage = nil
        configuration.urlCache = nil
        configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
        configuration.timeoutIntervalForRequest = 60
        return configuration
    }

    static func volumeCapacity(_ url: URL) -> Int64? {
        try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
            .volumeAvailableCapacityForImportantUsage
    }

    private func trustedCatalog() throws -> ModelBundleCatalog {
        let catalog = try self.catalog ?? ModelBundleCatalog.bundled()
        self.catalog = catalog
        return catalog
    }

    private static func staging(of entry: ModelBundleCatalog.Entry, in root: URL) -> URL {
        root.appendingPathComponent(".download-\(entry.dataset)-\(entry.identity)", isDirectory: true)
    }

    /// Bytes of `entry` already downloaded into `root` and waiting for the rest.
    public func stagedBytes(of entry: ModelBundleCatalog.Entry, in root: URL) -> Int64 {
        let staging = Self.staging(of: entry, in: root)
        return entry.files.keys.reduce(0) { total, name in
            total + Int64(min(Self.size(of: staging.appendingPathComponent(name)), entry.files[name]!.bytes))
        }
    }

    /// Deletes the partial download of `entry`, if any.
    public func discardPartialDownload(of entry: ModelBundleCatalog.Entry, in root: URL) throws {
        let staging = Self.staging(of: entry, in: root)
        if FileManager.default.fileExists(atPath: staging.path) { try FileManager.default.removeItem(at: staging) }
    }

    /// Downloads what is missing of `entry`, verifies it and installs it into `root`; returns the installed model's
    /// directory. `baseURL` replaces the catalog's release, for a local server in UI tests; the files must still
    /// match the catalog.
    public func download(_ entry: ModelBundleCatalog.Entry, into root: URL, baseURL: URL? = nil,
                         progress: @escaping @Sendable (Progress) -> Void = { _ in }) async throws -> URL {
        let catalog = try trustedCatalog()
        guard entry.origin == .hosted, entry.license == .open, catalog.download != nil else { throw Failure.notHosted(dataset: entry.dataset) }
        let staging = Self.staging(of: entry, in: root).standardizedFileURL
        // A cancelled last caller keeps ownership until its writer has stopped, including installation.
        while let download = downloads[staging], download.isCancelling {
            await download.task.value
            try Task.checkCancellation()
        }
        let callerID = UUID()
        // Cancellation handlers are synchronous and may run inside a progress callback. Record the signal
        // immediately so the writer cannot start another range while the actor's cancel message is queued.
        let cancelled = OSAllocatedUnfairLock(initialState: false)
        return try await withTaskCancellationHandler {
            try Task.checkCancellation()
            let installed = try await withCheckedThrowingContinuation { continuation in
                let caller = Caller(progress: progress, continuation: continuation, cancelled: cancelled)
                if var download = downloads[staging] {
                    download.callers[callerID] = caller
                    downloads[staging] = download
                    if let value = download.progress { progress(value) }
                } else {
                    let task = Task {
                        let result: Result<URL, any Error>
                        do {
                            result = .success(try await performDownload(entry, into: root, staging: staging,
                                                                        catalog: catalog, baseURL: baseURL))
                        } catch {
                            result = .failure(error)
                        }
                        if let download = downloads.removeValue(forKey: staging) {
                            for caller in download.callers.values { caller.continuation.resume(with: result) }
                        }
                    }
                    downloads[staging] = Download(task: task, callers: [callerID: caller])
                }
            }
            try Task.checkCancellation()
            return installed
        } onCancel: {
            cancelled.withLock { $0 = true }
            Task { await self.cancel(callerID, staging: staging) }
        }
    }

    private func cancel(_ callerID: UUID, staging: URL) {
        guard var download = downloads[staging], let caller = download.callers[callerID] else { return }
        if download.callers.count == 1 {
            download.isCancelling = true
            download.task.cancel()
        } else {
            download.callers.removeValue(forKey: callerID)
            caller.continuation.resume(throwing: CancellationError())
        }
        downloads[staging] = download
    }

    private func report(_ progress: Progress, staging: URL) {
        guard var download = downloads[staging], !download.isCancelling else { return }
        download.progress = progress
        downloads[staging] = download
        for caller in download.callers.values where !caller.cancelled.withLock({ $0 }) { caller.progress(progress) }
        for (id, caller) in download.callers where caller.cancelled.withLock({ $0 }) { cancel(id, staging: staging) }
    }

    private func performDownload(_ entry: ModelBundleCatalog.Entry, into root: URL, staging: URL,
                                 catalog: ModelBundleCatalog, baseURL: URL?) async throws -> URL {
        try Task.checkCancellation()
        let manager = FileManager.default
        let total = entry.bytes
        var completed = stagedBytes(of: entry, in: root)
        // The download and the store's installed copy, before the staging directory goes.
        let required = total - completed + total + Self.reserveBytes
        try manager.createDirectory(at: root, withIntermediateDirectories: true)
        if let available = availableCapacity(root), available < required {
            throw Failure.insufficientStorage(requiredBytes: required, availableBytes: available)
        }
        try manager.createDirectory(at: staging, withIntermediateDirectories: true)
        report(Progress(completedBytes: completed, totalBytes: total), staging: staging)
        for name in entry.files.keys.sorted() {
            let expected = entry.files[name]!
            guard let url = catalog.url(of: name, in: entry).map({ url in
                baseURL?.appendingPathComponent(url.lastPathComponent) ?? url
            }) else { throw Failure.notHosted(dataset: entry.dataset) }
            let file = staging.appendingPathComponent(name)
            if Self.size(of: file) > expected.bytes { try manager.removeItem(at: file) }
            if !manager.fileExists(atPath: file.path) { manager.createFile(atPath: file.path, contents: nil) }
            var offset = Self.size(of: file)
            while offset < expected.bytes {
                try Task.checkCancellation()
                let chunk = try await fetch(url, from: offset, count: min(chunkBytes, expected.bytes - offset))
                let handle = try FileHandle(forWritingTo: file)
                defer { try? handle.close() }
                if chunk.start == 0, offset > 0 { try handle.truncate(atOffset: 0) }
                try handle.seek(toOffset: UInt64(chunk.start))
                try handle.write(contentsOf: chunk.data)
                try handle.synchronize()
                let written = chunk.start + chunk.data.count
                completed += Int64(written - offset)
                offset = written
                guard offset <= expected.bytes else {
                    try manager.removeItem(at: file)
                    throw Failure.corrupted(file: name)
                }
                report(Progress(completedBytes: completed, totalBytes: total), staging: staging)
            }
            guard try Self.sha256(of: file) == expected.sha256 else {
                try manager.removeItem(at: file)
                throw Failure.corrupted(file: name)
            }
        }
        try Task.checkCancellation()
        let installed = try await store.install(from: staging, to: root)
        try manager.removeItem(at: staging)
        return installed
    }

    /// `count` bytes of `url` from `offset`, or the whole file when the server ignores the range.
    private func fetch(_ url: URL, from offset: Int, count: Int) async throws -> (start: Int, data: Data) {
        var request = URLRequest(url: url)
        request.setValue("bytes=\(offset)-\(offset + count - 1)", forHTTPHeaderField: "Range")
        let (data, response): (Data, URLResponse)
        do {
            (data, response) = try await session.data(for: request)
        } catch let error as URLError where [.notConnectedToInternet, .networkConnectionLost, .cannotFindHost,
                                             .cannotConnectToHost, .dataNotAllowed].contains(error.code) {
            throw Failure.offline
        } catch let error as URLError where error.code == .cancelled {
            throw CancellationError()
        }
        guard let http = response as? HTTPURLResponse else { throw Failure.server(status: 0) }
        switch http.statusCode {
        case 206:
            let range = http.value(forHTTPHeaderField: "Content-Range") ?? ""
            guard range.hasPrefix("bytes \(offset)-"), !data.isEmpty else { throw Failure.server(status: 206) }
            return (offset, data)
        case 200:
            guard !data.isEmpty else { throw Failure.server(status: 200) }
            return (0, data)
        default:
            throw Failure.server(status: http.statusCode)
        }
    }

    private static func size(of url: URL) -> Int {
        (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
    }

    private static func sha256(of url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hash = SHA256()
        // A pool per block: blocks are autoreleased, and this actor's thread has no pool that drains.
        while try autoreleasepool(invoking: {
            guard let block = try handle.read(upToCount: 1_048_576), !block.isEmpty else { return false }
            hash.update(data: block)
            return true
        }) {
            try Task.checkCancellation()
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
}
