//
//  CompactGaussianReferenceTests.swift
//  CompactPipelineTests
//
//  Tests that the compact Gaussian weighting map matches the reference Float16 values.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import XCTest
@testable import TotalSegmentatorCore

final class CompactGaussianReferenceTests: XCTestCase {
    func testNominalGaussianMatchesOfficialFloat16MapExactly() throws {
        guard let path = ProcessInfo.processInfo.environment["TS_REFERENCE_ROOT"] else {
            throw XCTSkip("Set TS_REFERENCE_ROOT to the local public model references")
        }
        let url = URL(fileURLWithPath: path).appendingPathComponent("full-volume-reference/gaussian.f16")
        let bytes = try Data(contentsOf: url)
        let expected = bytes.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)).map(HalfPrecision.value) }
        let actual = CompactSlidingWindow.gaussian(try VolumeDimensions([128, 112, 112]))
        XCTAssertEqual(actual.count, expected.count)
        var different = 0
        for (value, reference) in zip(actual, expected) where value != reference { different += 1 }
        XCTAssertEqual(different, 0)
    }
}
