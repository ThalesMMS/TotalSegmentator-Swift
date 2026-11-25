//
//  CompactVolumeTests.swift
//  CompactPipelineTests
//
//  Tests volume coordinate preservation, scalar validation, label masks, and UInt16 boundaries.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import XCTest
@testable import TotalSegmentatorCore

final class CompactVolumeTests: XCTestCase {
    func testCanonicalViewPreservesPhysicalCoordinatesWithoutTransposingStorage() throws {
        let dimensions = try VolumeDimensions([2, 3, 4])
        let affine = try Affine([0, -2, 0, 20, 3, 0, 0, 10, 0, 0, -4, 30, 0, 0, 0, 1])
        let image = try FloatVolume(dimensions: dimensions, affine: affine,
                                    samples: (0..<dimensions.count).map(Float.init))
        let canonical = try image.view.canonical()
        XCTAssertEqual(canonical.dimensions.xyz, [3, 2, 4])
        for z in 0..<4 { for y in 0..<2 { for x in 0..<3 {
            XCTAssertEqual(canonical[x, y, z], Double(image.samples[dimensions.index(x: y, y: 2-x, z: 3-z)]))
            XCTAssertEqual(canonical.affine.transform([Double(x), Double(y), Double(z)]),
                           affine.transform([Double(y), Double(2-x), Double(3-z)]))
        } } }
    }

    func testIntegerLabelMaskAndUInt16Boundary() throws {
        let dimensions = try VolumeDimensions([3, 1, 2])
        let data = try LabelVolume(dimensions: dimensions, affine: .identity,
                                  labels: [117: "organ", 256: "other", 65535: "last"],
                                  storage: .uint16([0, 117, 256, 65535, 0, 117]))
        XCTAssertEqual(data.payloadByteCount, 12)
        XCTAssertEqual(try data.mask(slice: 1, label: 117), Data([0, 0, 1]))
        XCTAssertEqual(data.label(at: 3), 65535)
        XCTAssertThrowsError(try data.mask(slice: 2, label: 117))
        XCTAssertThrowsError(try LabelVolume(dimensions: dimensions, affine: .identity,
                                             labels: [117: "organ"], storage: .uint8([0, 0, 0, 0, 0, 255])))
    }

    func testRejectsInvalidShapesAndSamples() throws {
        XCTAssertThrowsError(try VolumeDimensions([1, 0, 3]))
        XCTAssertThrowsError(try VolumeDimensions([Int.max, 2, 2]))
        XCTAssertThrowsError(try FloatVolume(dimensions: VolumeDimensions([1, 1, 1]), affine: .identity,
                                             samples: [.nan]))
    }
}
