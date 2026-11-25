//
//  ModelBundleCatalog.swift
//  TotalSegmentatorCore
//
//  The MLX bundles the app trusts (IsiX issue #2754): per dataset and precision, the SHA-256 and
//  size of every file. A bundle is accepted, whether included, downloaded or imported, only when
//  all its files match one entry. A hosted entry can be downloaded from the published release (IsiX
//  issue #2763), whose address is part of this catalog and not of any remote index.
//  `tools/register_mlx_bundle.py` writes the entries.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation

/// The MLX bundles the app trusts (Isis issue #2754): per dataset and precision, the SHA-256 and size of every
/// file. A bundle is accepted, whether included, downloaded or imported, only when all its files match one entry.
/// A hosted entry can be downloaded from the published release (Isis issue #2763), whose address is part of this
/// catalog and not of any remote index. `tools/register_mlx_bundle.py` writes the entries.
public struct ModelBundleCatalog: Decodable, Sendable {
    public static let expectedFormat = "isis-totalsegmentator-model-bundles-v1"

    public struct File: Decodable, Sendable, Equatable {
        public let sha256: String
        public let bytes: Int

        public init(sha256: String, bytes: Int) {
            self.sha256 = sha256
            self.bytes = bytes
        }
    }

    /// Where a trusted bundle comes from.
    public enum Origin: String, Decodable, Sendable {
        /// Included in the app.
        case bundled
        /// Published in the release of `download`, and installed by downloading it.
        case hosted
        /// Accepted only when imported from a local folder.
        case imported
    }

    /// The release that hosts the `hosted` bundles: each file is the asset `<dataset>-<dtype>-<file>`.
    public struct Download: Decodable, Sendable, Equatable {
        public let baseURL: URL

        public init(baseURL: URL) {
            self.baseURL = baseURL
        }
    }

    public struct Entry: Decodable, Sendable {
        public let dataset: Int
        public let dtype: String
        public let origin: Origin
        /// The license of the tasks the bundle runs (Isis issue #2764); only open bundles are downloaded.
        public let license: TaskCatalog.License
        public let files: [String: File]

        public init(dataset: Int, dtype: String, origin: Origin, license: TaskCatalog.License,
                    files: [String: File]) {
            self.dataset = dataset
            self.dtype = dtype
            self.origin = origin
            self.license = license
            self.files = files
        }

        /// The size of every file together.
        public var bytes: Int64 { files.values.reduce(0) { $0 + Int64($1.bytes) } }

        /// SHA-256 over the sorted file names and hashes, which also names the installed directory.
        public var identity: String {
            var input = ""
            for name in files.keys.sorted() { input += name + "\n" + files[name]!.sha256 + "\n" }
            return SHA256.hex(Data(input.utf8))
        }
    }

    public let format: String
    public let download: Download?
    public let bundles: [Entry]

    public init(bundles: [Entry], download: Download? = nil) {
        format = Self.expectedFormat
        self.download = download
        self.bundles = bundles
    }

    /// The download address of `file` of a hosted entry.
    public func url(of file: String, in entry: Entry) -> URL? {
        guard entry.origin == .hosted, entry.files[file] != nil, let download else { return nil }
        return download.baseURL.appendingPathComponent("\(entry.dataset)-\(entry.dtype)-\(file)")
    }

    /// The entry whose manifest has `manifestSHA256`.
    public func entry(manifestSHA256: String) -> Entry? {
        bundles.first { $0.files["mlx-manifest.json"]?.sha256 == manifestSHA256 }
    }

    public static func read(_ data: Data) throws -> ModelBundleCatalog {
        let catalog = try JSONDecoder().decode(ModelBundleCatalog.self, from: data)
        let allowed = Set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
        // A plain file name: no directory, and not hidden.
        func safe(_ name: String) -> Bool { !name.isEmpty && name.first != "." && name.allSatisfy(allowed.contains) }
        guard catalog.format == expectedFormat,
              catalog.download.map({ $0.baseURL.scheme == "https" }) ?? true,
              catalog.bundles.contains(where: { $0.origin == .hosted }) ? catalog.download != nil : true,
              catalog.bundles.allSatisfy({ entry in
                  ["float32", "float16"].contains(entry.dtype) && entry.files["mlx-manifest.json"] != nil
                      && entry.files.allSatisfy { name, file in
                          safe(name) && file.bytes > 0
                              && file.sha256.count == 64 && file.sha256.allSatisfy(\.isHexDigit)
                      }
              }) else {
            throw TSError.invalid("The model bundle catalog is invalid")
        }
        return catalog
    }

    /// The catalog bundled with this package.
    public static func bundled() throws -> ModelBundleCatalog {
        guard let url = Bundle.module.url(forResource: "ModelBundles", withExtension: "json") else {
            throw TSError.io("Cannot find the model bundle catalog")
        }
        return try read(Data(contentsOf: url))
    }
}
