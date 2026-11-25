//
//  ModelBundleContractTests.swift
//  CompactPipelineTests
//
//  IsiX issue #2754: the v2 bundle contract and the catalog of trusted bundles.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import XCTest
@testable import TotalSegmentatorCore

/// Isis issue #2754: the v2 bundle contract and the catalog of trusted bundles.
final class ModelBundleContractTests: XCTestCase {
    private var includedBundle: URL {
        get throws {
            let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
                .appendingPathComponent("../../../Packages/Binaries/TotalSegmentator/total-fast-fp16").standardizedFileURL
            guard FileManager.default.fileExists(atPath: url.appendingPathComponent("mlx-manifest.json").path) else {
                throw XCTSkip("The included bundle is only beside the package inside Isis")
            }
            return url
        }
    }

    func test_includedBundle_isTrustedAndAgreesWithTheTaskCatalog() throws {
        let directory = try includedBundle
        let configuration = try CompactTaskConfiguration.read(from: directory)
        XCTAssertEqual(configuration.dataset, 297)
        XCTAssertEqual(configuration.tasks, [.init(task: "total", profile: .fast)])
        XCTAssertEqual(configuration.folds.map(\.weightsFile), ["weights-fold0.safetensors"])
        XCTAssertEqual(configuration.labelNames.count, 117)
        // Issue #2761: 32 + 64/8 + 128/64 + 256/512 + 320/4096 encoder channels per block voxel.
        XCTAssertEqual(configuration.encoderChannelsPerVoxel, 42.578125, accuracy: 1e-9)
        try configuration.validate(against: TaskCatalog.bundled())

        let manifest = try Data(contentsOf: directory.appendingPathComponent("mlx-manifest.json"))
        let entry = try XCTUnwrap(ModelBundleCatalog.bundled().entry(manifestSHA256: SHA256.hex(manifest)))
        XCTAssertEqual(entry.dataset, 297)
        XCTAssertEqual(entry.dtype, "float16")
        for (name, file) in entry.files {
            let data = try Data(contentsOf: directory.appendingPathComponent(name))
            XCTAssertEqual(SHA256.hex(data), file.sha256, name)
            XCTAssertEqual(data.count, file.bytes, name)
        }
        XCTAssertEqual(entry.files["weights-fold0.safetensors"]?.sha256,
                       "f883c389fb26b8af06583e8fd40097ecbf0c71c4a046c98f8809005c973dc6e4")
    }

    func test_aBundleThatDiffersFromTheTaskCatalog_isRejected() throws {
        let directory = try includedBundle
        let catalog = try TaskCatalog.bundled()
        let original = try JSONSerialization.jsonObject(
            with: Data(contentsOf: directory.appendingPathComponent("mlx-manifest.json"))) as! [String: Any]
        func configuration(_ change: (inout [String: Any]) -> Void) throws -> CompactTaskConfiguration {
            var manifest = original
            change(&manifest)
            return try JSONDecoder().decode(CompactTaskConfiguration.self,
                                            from: JSONSerialization.data(withJSONObject: manifest))
        }
        XCTAssertNoThrow(try configuration { _ in }.validate(against: catalog))
        // The fastest profile runs Dataset298, not this one.
        XCTAssertThrowsError(try configuration { $0["tasks"] = [["task": "total", "profile": "fastest"]] }
            .validate(against: catalog))
        XCTAssertThrowsError(try configuration { $0["trainer"] = "nnUNetTrainer" }.validate(against: catalog))
        XCTAssertThrowsError(try configuration {
            var window = $0["preprocessing"] as! [String: Any]
            window["step_fraction"] = 0.8
            $0["preprocessing"] = window
        }.validate(against: catalog))
        XCTAssertThrowsError(try configuration {
            var labels = $0["labels"] as! [String: String]
            labels.removeValue(forKey: "117")
            $0["labels"] = labels
        }.validate())
        XCTAssertThrowsError(try configuration { $0["catalog"] = ["format": "x", "upstreamCommit": "0"] }
            .validate(against: catalog))
    }

    func test_catalogOfTrustedBundles_rejectsUnsafeNamesAndBadHashes() throws {
        func read(_ name: String, _ sha256: String, origin: String = "imported", license: String = "open",
                  download: String = "") throws -> ModelBundleCatalog {
            let json = """
            {"format": "isis-totalsegmentator-model-bundles-v1", \(download)
             "bundles": [{"dataset": 1, "dtype": "float16", "origin": "\(origin)", "license": "\(license)",
             "files": {"mlx-manifest.json": {"sha256": "\(String(repeating: "a", count: 64))", "bytes": 1},
                       "\(name)": {"sha256": "\(sha256)", "bytes": 2}}}]}
            """
            return try ModelBundleCatalog.read(Data(json.utf8))
        }
        // Issue #2763: a hosted bundle downloads from the release the catalog names, over https only.
        let release = #""download": {"baseURL": "https://example.org/releases/download/models/"},"#
        let hosted = try read("weights-fold0.safetensors", String(repeating: "b", count: 64), origin: "hosted",
                              download: release)
        let entry = try XCTUnwrap(hosted.bundles.first)
        XCTAssertEqual(entry.origin, .hosted)
        XCTAssertEqual(hosted.url(of: "weights-fold0.safetensors", in: entry)?.absoluteString,
                       "https://example.org/releases/download/models/1-float16-weights-fold0.safetensors")
        XCTAssertNil(hosted.url(of: "other.json", in: entry))
        XCTAssertThrowsError(try read("weights-fold0.safetensors", String(repeating: "b", count: 64), origin: "hosted"))
        XCTAssertThrowsError(try read("weights-fold0.safetensors", String(repeating: "b", count: 64), origin: "hosted",
                                      download: release.replacingOccurrences(of: "https", with: "http")))
        XCTAssertNil(try read("weights-fold0.safetensors", String(repeating: "b", count: 64))
            .url(of: "weights-fold0.safetensors", in: entry), "an imported bundle is not downloadable")
        let catalog = try read("weights-fold0.safetensors", String(repeating: "b", count: 64))
        XCTAssertEqual(catalog.entry(manifestSHA256: String(repeating: "a", count: 64))?.dataset, 1)
        XCTAssertNil(catalog.entry(manifestSHA256: String(repeating: "b", count: 64)))
        XCTAssertThrowsError(try read("../weights.safetensors", String(repeating: "b", count: 64)))
        XCTAssertThrowsError(try read(".hidden", String(repeating: "b", count: 64)))
        XCTAssertThrowsError(try read("weights-fold0.safetensors", "not a hash"))
        // Issue #2764: every bundle declares the license of its tasks.
        XCTAssertEqual(try read("weights-fold0.safetensors", String(repeating: "b", count: 64), license: "licensed")
            .bundles.first?.license, .licensed)
        XCTAssertThrowsError(try read("weights-fold0.safetensors", String(repeating: "b", count: 64), license: "free"))
    }

    /// Issue #2764: a bundle's license is the license of every task whose model it is, and only open bundles
    /// are hosted.
    func test_catalogLicenses_matchTheTasksOfEachDataset() throws {
        let tasks = try TaskCatalog.bundled()
        for entry in try ModelBundleCatalog.bundled().bundles {
            let licenses = Set(tasks.tasks.filter { record in
                record.profiles.values.contains { $0.datasets.contains(entry.dataset) }
            }.map(\.license))
            XCTAssertEqual(licenses, [entry.license], "dataset \(entry.dataset)")
            if entry.origin == .hosted { XCTAssertEqual(entry.license, .open, "dataset \(entry.dataset)") }
        }
    }
}
