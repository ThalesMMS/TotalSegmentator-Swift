//
//  CompactPostprocessingReferenceTests.swift
//  CompactPipelineTests
//
//  IsiX issue #2760: every rule against upstream's `postprocessing.py` on the synthetic volumes of
//  `tools/mlx_postprocessing_reference.py`.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import XCTest
@testable import TotalSegmentatorCore

/// Isis issue #2760: every rule against upstream's `postprocessing.py` on the synthetic volumes of
/// `tools/mlx_postprocessing_reference.py`.
final class CompactPostprocessingReferenceTests: XCTestCase {
    private struct Reference: Decodable {
        struct Case: Decodable {
            let name, rule, task, input, expected: String
            let spacingXYZ: [Double]
            let dimensionsXYZ: [Int]
            let removeSmallBlobsCubicMillimeters: Double?
            let bodies: String?
        }
        struct Ellipsoid: Decodable {
            let spacingXYZ: [Float]
            let radiusMillimeters: Int
            let shapeXYZ: [Int]
            let offsetsXYZ: [[Int]]
        }
        let cases: [Case]
        let ellipsoids: [Ellipsoid]
    }

    private static let reference: Reference = {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("../../validation/mlx/postprocessing/2760-rules.json")
        return try! JSONDecoder().decode(Reference.self, from: Data(contentsOf: url))
    }()

    private func volume(_ base64: String, _ item: Reference.Case, labels: [Int: String]) throws -> LabelVolume {
        let spacing = item.spacingXYZ
        let affine = try Affine([spacing[0], 0, 0, 0, 0, spacing[1], 0, 0, 0, 0, spacing[2], 0, 0, 0, 0, 1])
        return try LabelVolume(dimensions: VolumeDimensions(item.dimensionsXYZ), affine: affine, labels: labels,
                               storage: .uint8([UInt8](try XCTUnwrap(Data(base64Encoded: base64)))))
    }

    private func values(_ volume: LabelVolume) -> [Int] { (0..<volume.dimensions.count).map(volume.label(at:)) }

    func test_everyRule_matchesUpstreamOnSyntheticVolumes() throws {
        let catalog = try TaskCatalog.bundled()
        XCTAssertEqual(Self.reference.cases.count, 10)
        for item in Self.reference.cases {
            let record = try XCTUnwrap(catalog.record(item.task))
            // The model's labels: the task's and the auxiliary ones it predicts.
            let labels = record.labels.merging(record.postprocessing?.removeAuxiliaryLabels ?? [:]) { first, _ in first }
            let input = try volume(item.input, item, labels: labels)
            let result: LabelVolume
            if item.rule == "refinement" {
                let bodies = try volume(try XCTUnwrap(item.bodies), item,
                                        labels: [1: "vertebrae_body", 2: "intervertebral_discs"])
                result = try CompactPostprocessing.refined(input, bodies: bodies)
            } else {
                let rules = CompactPostprocessing(record: record,
                                                  smallBlobCubicMillimeters: item.removeSmallBlobsCubicMillimeters)
                XCTAssertTrue(rules.changesModelGrid, item.name)
                result = try rules.modelGrid(input)
                XCTAssertEqual(result.labels, record.labels, item.name)
            }
            XCTAssertEqual(values(result), values(try volume(item.expected, item, labels: labels)), item.name)
        }
    }

    func test_ellipsoid_matchesUpstreamsElement() {
        for item in Self.reference.ellipsoids {
            let element = CompactEllipsoid(spacing: item.spacingXYZ, radiusMillimeters: item.radiusMillimeters)
            XCTAssertEqual(element.shape, item.shapeXYZ, "\(item.spacingXYZ) \(item.radiusMillimeters)")
            XCTAssertEqual(element.offsets, item.offsetsXYZ, "\(item.spacingXYZ) \(item.radiusMillimeters)")
        }
    }

    func test_tasksWithoutRules_leaveTheModelGridUnchanged() throws {
        let catalog = try TaskCatalog.bundled()
        XCTAssertFalse(CompactPostprocessing(record: try XCTUnwrap(catalog.record("total"))).changesModelGrid)
        XCTAssertTrue(CompactPostprocessing(record: try XCTUnwrap(catalog.record("total")),
                                            smallBlobCubicMillimeters: 200).changesModelGrid)
        XCTAssertEqual(CompactPostprocessing(record: try XCTUnwrap(catalog.record("vertebrae_pp_refined")))
            .vertebraeBodyRefinement?.dataset, 305)
    }
}
