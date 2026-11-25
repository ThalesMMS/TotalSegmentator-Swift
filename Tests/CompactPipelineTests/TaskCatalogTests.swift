//
//  TaskCatalogTests.swift
//  CompactPipelineTests
//
//  IsiX issue #2752: the task catalog generated from the pinned upstream commit.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import XCTest
@testable import TotalSegmentatorCore

/// Isis issue #2752: the task catalog generated from the pinned upstream commit.
final class TaskCatalogTests: XCTestCase {
    func test_bundledCatalog_readsAndNamesItsUpstreamCommit() throws {
        let catalog = try TaskCatalog.bundled()
        XCTAssertEqual(catalog.upstream.commit, "d75c48db3b677181976fc548f9ef0c6344ac9867")
        XCTAssertEqual(catalog.upstream.version, "2.18.0")
        XCTAssertNotNil(catalog.upstream.sources["totalsegmentator/map_tasks_config.py"])
        XCTAssertEqual(catalog.tasks.count, 53)
        XCTAssertEqual(catalog.record("total")?.group, "Whole Body")
    }

    func test_totalFast_matchesTheBundledModel() throws {
        let total = try XCTUnwrap(TaskCatalog.bundled().record("total"))
        let fast = try XCTUnwrap(total.profiles[.fast])
        XCTAssertEqual(fast.datasets, [297])
        XCTAssertEqual(fast.resample, [3, 3, 3])
        XCTAssertEqual(fast.trainer, "nnUNetTrainer_4000epochs_NoMirroring")
        XCTAssertEqual(fast.configuration, "3d_fullres")
        XCTAssertEqual(fast.folds, .list([0]))
        XCTAssertEqual(total.labels.count, 117)
        // Isis keeps the step the bundle was validated with; upstream moved the fast models to 0.8.
        XCTAssertEqual(fast.step, 0.5)
        XCTAssertEqual(fast.upstreamStep, 0.8)
        XCTAssertEqual(total.profiles[.standard]?.step, 0.8)

        let manifestURL = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("../../../Packages/Binaries/TotalSegmentator/total-fast-fp16/mlx-manifest.json")
            .standardizedFileURL
        guard let data = try? Data(contentsOf: manifestURL) else {
            throw XCTSkip("The bundled model is only beside the package inside Isis")
        }
        let manifest = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(manifest["dataset"] as? Int, fast.datasets.first)
        let spacing = try XCTUnwrap((manifest["outerResampling"] as? [String: Any])?["spacing"] as? [Double])
        XCTAssertEqual(spacing, fast.resample)
        let window = try XCTUnwrap(manifest["slidingWindow"] as? [String: Any])
        XCTAssertEqual(window["stepFraction"] as? Double, fast.step)
        let labels = try XCTUnwrap(manifest["labels"] as? [String: String]).filter { $0.key != "0" }
        XCTAssertEqual(Dictionary(uniqueKeysWithValues: labels.map { (Int($0.key)!, $0.value) }), total.labels)
    }

    func test_tasks_fallIntoOpenSupportedLicensedAndExcluded() throws {
        let catalog = try TaskCatalog.bundled()
        let supported = catalog.tasks.filter { $0.availability.status == .supported }
        let licensed = catalog.tasks.filter { $0.license == .licensed }
        let excludedOpen = catalog.tasks.filter { $0.license == .open && $0.availability.status == .excluded }
        XCTAssertEqual(supported.count, 30)
        // Issue #2767: an open task the MLX engine cannot run keeps its profiles and says why.
        let unsupported = catalog.tasks.filter { $0.availability.status == .unsupported }
        XCTAssertEqual(unsupported.map(\.task), ["lung_nodules"])
        XCTAssertTrue(unsupported.allSatisfy { $0.availability.reason?.contains("ResidualEncoderUNet") == true
            && !$0.profiles.isEmpty })
        // Issues #2767, #2768: a supported task can refuse one profile that failed the equivalence.
        let refusedProfiles = supported.flatMap { record in
            record.profiles.filter { $0.value.unsupportedReason != nil }.map { "\(record.task).\($0.key.rawValue)" }
        }
        XCTAssertEqual(Set(refusedProfiles), ["total.fastest", "total_mr.fast", "total_mr.fastest"])
        XCTAssertTrue(supported.allSatisfy { $0.license == .open })
        XCTAssertEqual(licensed.count, 18)
        XCTAssertTrue(licensed.allSatisfy { $0.availability.status == .excluded && !$0.profiles.isEmpty })
        XCTAssertEqual(Set(excludedOpen.map(\.task)), ["total_v3", "brain_aneurysm", "total_highres_test", "test"])
        XCTAssertTrue(excludedOpen.allSatisfy { $0.availability.reason?.isEmpty == false && $0.profiles.isEmpty })
        // Licence flags come from upstream, where vertebrae_body is open.
        XCTAssertEqual(catalog.record("vertebrae_body")?.license, .open)
        XCTAssertEqual(catalog.record("total_mr")?.modality, .mr)
        XCTAssertEqual(catalog.record("heartchambers_highres")?.license, .licensed)
    }

    func test_defaultCropModels_useTheEffectiveTwentyMillimetreMargin() throws {
        let catalog = try TaskCatalog.bundled()
        let kidney = try XCTUnwrap(catalog.record("kidney_cysts")?.crop)
        XCTAssertEqual(kidney.configuredMarginMillimeters, [10, 10, 10])
        XCTAssertEqual(kidney.marginMillimeters, [20, 20, 20])
        XCTAssertEqual(kidney.model, .init(task: "total", profile: .fast, dataset: 297))
        XCTAssertEqual(kidney.upstreamModel, .init(task: "total", profile: .fastest, dataset: 298))
        XCTAssertTrue(kidney.differsFromUpstream)
        XCTAssertEqual(catalog.record("ventricle_parts")?.crop?.marginMillimeters, [20, 20, 20])
        // A robust crop already runs the 297 upstream.
        XCTAssertEqual(catalog.record("lung_vessels")?.crop?.differsFromUpstream, false)
        XCTAssertEqual(catalog.record("liver_segments_mr")?.crop?.model.dataset, 852)
        XCTAssertEqual(catalog.record("abdominal_muscles")?.crop?.model.dataset, 300)
    }

    func test_teeth_cropsByCraniofacialStructuresWithItsOwnMargin() throws {
        let crop = try XCTUnwrap(TaskCatalog.bundled().record("teeth")?.crop)
        XCTAssertEqual(crop.model, .init(task: "craniofacial_structures", profile: nil, dataset: nil))
        XCTAssertFalse(crop.differsFromUpstream)
        XCTAssertEqual(crop.labels, ["teeth_lower", "teeth_upper"])
        XCTAssertEqual(crop.marginMillimeters, [10, 10, 10])
    }

    func test_headneckMuscles_predictsInTwoPartsCoveringItsLabels() throws {
        let record = try XCTUnwrap(TaskCatalog.bundled().record("headneck_muscles"))
        let profile = try XCTUnwrap(record.profiles[.standard])
        XCTAssertEqual(profile.datasets, [778, 779])
        let parts = try XCTUnwrap(profile.parts)
        XCTAssertEqual(parts.map(\.name), ["class_map_part_muscles_1", "class_map_part_muscles_2"])
        XCTAssertEqual(Set(parts.flatMap(\.labels.values)), Set(record.labels.values))
        XCTAssertEqual(record.profiles[.standard]?.configuration, "3d_fullres_high")
    }

    func test_kidneyCysts_removesItsAuxiliaryKidneys() throws {
        let record = try XCTUnwrap(TaskCatalog.bundled().record("kidney_cysts"))
        XCTAssertEqual(record.postprocessing?.removeAuxiliaryLabels, [3: "kidney_left", 4: "kidney_right"])
        XCTAssertEqual(record.labels, [1: "kidney_cyst_left", 2: "kidney_cyst_right"])
    }

    func test_validation_rejectsDuplicateLabelsUncoveredPartsUnknownCropTasksAndMissingDatasets() throws {
        assertRejected("unique labels") { tasks in
            tasks["kidney_cysts"]!["labels"] = ["1": "kidney_cyst_left", "2": "kidney_cyst_left"]
        }
        assertRejected("do not cover") { tasks in
            var profiles = tasks["headneck_muscles"]!["profiles"] as! [String: [String: Any]]
            var parts = profiles["standard"]!["parts"] as! [[String: Any]]
            parts[1]["labels"] = ["1": (parts[0]["labels"] as! [String: String])["1"]!]
            profiles["standard"]!["parts"] = parts
            tasks["headneck_muscles"]!["profiles"] = profiles
        }
        assertRejected("not another task") { tasks in
            var crop = tasks["teeth"]!["crop"] as! [String: Any]
            crop["model"] = ["task": "jaw"]
            crop["upstreamModel"] = ["task": "jaw"]
            tasks["teeth"]!["crop"] = crop
        }
        assertRejected("does not list") { tasks in
            var profiles = tasks["breasts"]!["profiles"] as! [String: [String: Any]]
            profiles["standard"]!["datasets"] = [99999]
            tasks["breasts"]!["profiles"] = profiles
        }
        XCTAssertNoThrow(try read { _ in })
    }

    private func assertRejected(_ message: String, _ change: (inout [String: [String: Any]]) -> Void,
                                line: UInt = #line) {
        XCTAssertThrowsError(try read(change), line: line) { error in
            XCTAssertTrue("\(error)".contains(message), "\(error)", line: line)
        }
    }

    /// The bundled catalog with one change applied to its tasks, keyed by task name.
    private func read(_ change: (inout [String: [String: Any]]) -> Void) throws -> TaskCatalog {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "TaskCatalog", withExtension: "json"))
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        let records = try XCTUnwrap(object["tasks"] as? [[String: Any]])
        let order = records.map { $0["task"] as! String }
        var tasks = Dictionary(uniqueKeysWithValues: zip(order, records))
        change(&tasks)
        object["tasks"] = order.map { tasks[$0]! }
        return try TaskCatalog.read(JSONSerialization.data(withJSONObject: object))
    }

    /// Isis issue #2763: what a task needs installed before it runs.
    func test_datasets_listTheCropModelStagesPartsAndRefinement() throws {
        let catalog = try TaskCatalog.bundled()
        XCTAssertEqual(try catalog.datasets(task: "total", profile: .fast), [297])
        XCTAssertEqual(try catalog.datasets(task: "total", profile: .standard), [291, 292, 293, 294, 295])
        XCTAssertEqual(try catalog.datasets(task: "pleural_pericard_effusion", profile: nil), [297, 315])
        XCTAssertEqual(try catalog.datasets(task: "teeth", profile: nil), [297, 115, 113])
        XCTAssertEqual(try catalog.datasets(task: "headneck_muscles", profile: nil), [297, 778, 779])
        XCTAssertEqual(try catalog.datasets(task: "vertebrae_pp_refined", profile: nil), [803, 305])
        XCTAssertEqual(try catalog.datasets(task: "total_mr", profile: .standard).first, 850)
        XCTAssertThrowsError(try catalog.datasets(task: "total_v3", profile: nil), "an excluded task needs nothing")
    }
}
