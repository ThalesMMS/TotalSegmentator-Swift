//
//  CompactReferenceTests.swift
//  CompactPipelineTests
//
//  Plan types of IsiX issue #2756 against nnU-Net's DefaultPreprocessor and logits export, written
//  by `tools/mlx_preprocessing_reference.py --plan-cases`.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import XCTest
@testable import TotalSegmentatorCore

final class CompactReferenceTests: XCTestCase {
    func testScipyCoefficientRoundingOccursBeforeInt32Cast() throws {
        // scipy 1.18.1 zoom(Float64[8,7,6]=11, [6/8,5/7,4/6], order=1,
        // mode="nearest").astype(Int32) rounds these two sums below 11.
        let dimensions = try VolumeDimensions([8, 7, 6])
        let source = try FloatVolume(dimensions: dimensions, affine: .identity,
                                     samples: [Float](repeating: 11, count: dimensions.count))
        let target = try VolumeDimensions([6, 5, 4])
        let actual = try CompactPreprocessing.linearResample(source.view, dimensions: target, int32Output: true)
        var expected = [Float](repeating: 11, count: target.count)
        expected[target.index(x: 2, y: 1, z: 2)] = 10
        expected[target.index(x: 2, y: 3, z: 2)] = 10
        XCTAssertEqual(actual, expected)
    }

    func testPublicPreprocessingReferences() throws {
        guard let path = ProcessInfo.processInfo.environment["TS_REFERENCE_ROOT"] else {
            throw XCTSkip("Set TS_REFERENCE_ROOT to prepared local .mlx-models references")
        }
        let root = URL(fileURLWithPath: path)
        let configuration = try CompactTaskConfiguration.read(from: root.appendingPathComponent("total-fast-fp32"))
        var results = [[String: Any]]()
        for (name, filename) in [("example_ct", "example_ct.nii.gz"), ("aorta", "aorta-example_ct.nii.gz"), ("pulmonary", "pulmonary-ct_cropped.nii.gz")] {
            let input = try NIfTI.read(root.appendingPathComponent("source/\(filename)"))
            let dimensions = try VolumeDimensions(input.data.shape)
            let source = try ScalarVolumeView(dimensions: dimensions, affine: input.affine) { x, y, z in
                input.data.values[(x * dimensions.height + y) * dimensions.depth + z]
            }
            let started = Date()
            let prepared = try configuration.prepare(source)
            let data = try Data(contentsOf: root.appendingPathComponent("preprocessing-reference/\(name)-preprocessed.f32"))
            let expected = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            XCTAssertEqual(prepared.image.samples.count, expected.count)
            var maximum: Float = 0, changed = 0
            for (actual, reference) in zip(prepared.image.samples, expected) {
                maximum = max(maximum, abs(actual - reference))
                if actual != reference { changed += 1 }
            }
            results.append(["case": name, "maximumError": maximum, "differentVoxels": changed,
                            "count": expected.count, "seconds": Date().timeIntervalSince(started)])
            XCTAssertEqual(maximum, 0, name)
            XCTAssertEqual(changed, 0, name)
        }
        let output = try JSONSerialization.data(withJSONObject: results, options: [.prettyPrinted, .sortedKeys])
        try output.write(to: root.appendingPathComponent("native-preprocessing-report.json"))
    }
}

/// Plan types of Isis issue #2756 against nnU-Net's DefaultPreprocessor and logits export, written by
/// `tools/mlx_preprocessing_reference.py --plan-cases`.
final class CompactPlanReferenceTests: XCTestCase {
    func testPlanPreprocessingAndRestorationReferences() throws {
        guard let path = ProcessInfo.processInfo.environment["TS_PLAN_REFERENCE_ROOT"],
              let upstream = ProcessInfo.processInfo.environment["TS_UPSTREAM_ROOT"] else {
            throw XCTSkip("Set TS_PLAN_REFERENCE_ROOT and TS_UPSTREAM_ROOT to the plan references and TotalSegmentator")
        }
        let root = URL(fileURLWithPath: path), upstreamRoot = URL(fileURLWithPath: upstream)
        let manifest = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("plan-cases.json")))
            as! [String: Any]
        var results = [[String: Any]]()
        for item in manifest["cases"] as! [[String: Any]] {
            let name = item["name"] as! String
            let file = item["sourceFile"] as! String
            let sourceURL = item["sourceZoomsOverride"] is NSNull
                ? upstreamRoot.appendingPathComponent(file) : root.appendingPathComponent(file)
            let input = try NIfTI.read(sourceURL)
            let dimensions = try VolumeDimensions(input.data.shape)
            let source = try ScalarVolumeView(dimensions: dimensions, affine: input.affine) { x, y, z in
                input.data.values[(x * dimensions.height + y) * dimensions.depth + z]
            }
            let plan = try JSONDecoder().decode(PreprocessingPlan.self,
                                                from: JSONSerialization.data(withJSONObject: item["plan"]!))
            let started = Date()
            let prepared = try CompactPreprocessing.prepare(source, plan: plan,
                                                            outerSpacing: item["outerSpacingXYZ"] as? [Double])
            let seconds = Date().timeIntervalSince(started)
            let expected = try floats(root.appendingPathComponent(item["file"] as! String))
            XCTAssertEqual(prepared.image.dimensions.dhw, item["preprocessedShapeDHW"] as! [Int], name)
            XCTAssertEqual(prepared.image.samples.count, expected.count, name)
            var maximum: Float = 0, different = 0
            for (actual, reference) in zip(prepared.image.samples, expected) {
                maximum = max(maximum, abs(actual - reference))
                if actual != reference { different += 1 }
            }
            // Without inner resampling the input is bit-identical; the spline evaluation differs in rounding.
            XCTAssertLessThanOrEqual(maximum, prepared.scoreResampling == nil ? 0 : 1e-6, name)
            var result: [String: Any] = ["case": name, "voxels": expected.count, "differentVoxels": different,
                                         "maximumError": maximum, "prepareSeconds": seconds,
                                         "innerResampling": prepared.scoreResampling != nil]
            if let logitsFile = item["logitsFile"] as? String {
                let channels = item["channels"] as! Int
                let scores = try floats(root.appendingPathComponent(logitsFile))
                let reference = try Data(contentsOf: root.appendingPathComponent(item["labelsFile"] as! String))
                let started = Date()
                let labels = try CompactLabelRestoration.restore(
                    scores: scores, channels: channels, prepared: prepared,
                    labels: Dictionary(uniqueKeysWithValues: (1..<channels).map { ($0, "\($0)") }), roundsToFloat16: true)
                XCTAssertEqual(labels.dimensions.xyz, item["labelsShapeXYZ"] as! [Int], name)
                let mismatched = (0..<reference.count).filter { labels.label(at: $0) != Int(reference[$0]) }.count
                XCTAssertEqual(mismatched, 0, name)
                result["labelVoxels"] = reference.count
                result["mismatchedLabels"] = mismatched
                result["restoreSeconds"] = Date().timeIntervalSince(started)
            }
            results.append(result)
        }
        let output = try JSONSerialization.data(withJSONObject: results, options: [.prettyPrinted, .sortedKeys])
        try output.write(to: root.appendingPathComponent("native-plan-report.json"))
        print(String(decoding: output, as: UTF8.self))
    }

    private func floats(_ url: URL) throws -> [Float] {
        let data = try Data(contentsOf: url)
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
}
