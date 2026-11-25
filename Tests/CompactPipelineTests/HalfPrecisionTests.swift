//
//  HalfPrecisionTests.swift
//  CompactPipelineTests
//
//  Tests Half Precision behavior. Covers software conversion matches binary16 known values, every
//  finite binary16 pattern round trips exactly, software conversion matches native rounding at
//  every finite boundary.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import XCTest
@testable import TotalSegmentatorCore

final class HalfPrecisionTests: XCTestCase {
    func test_softwareConversion_matchesBinary16KnownValues() {
        let cases: [(Double, UInt16)] = [
            (0, 0), (-0.0, 0x8000), (1, 0x3c00), (-2, 0xc000),
            (0x1p-24, 1), (0x1p-25, 0), (0x1p-14, 0x400),
            (65504, 0x7bff), (65520, 0x7c00), (-65520, 0xfc00)
        ]
        for (value, bits) in cases { XCTAssertEqual(HalfPrecision.softwareBits(value), bits) }
        XCTAssertTrue(HalfPrecision.softwareValue(0x7e00).isNaN)
    }

    func test_everyFiniteBinary16Pattern_roundTripsExactly() {
        for raw in UInt32(0)...UInt32(UInt16.max) {
            let bits = UInt16(raw)
            if bits & 0x7c00 == 0x7c00 { continue }
            XCTAssertEqual(HalfPrecision.softwareBits(Double(HalfPrecision.softwareValue(bits))), bits)
        }
    }

    #if !(os(macOS) && arch(x86_64))
    func test_softwareConversion_matchesNativeRoundingAtEveryFiniteBoundary() {
        for raw in UInt16(0)..<UInt16(0x7bff) {
            let value = Double(Float16(bitPattern: raw))
            XCTAssertEqual(HalfPrecision.softwareValue(raw), Float(value))
            let next = Double(Float16(bitPattern: raw + 1))
            let midpoint = (value + next) / 2
            for sample in [midpoint.nextDown, midpoint, midpoint.nextUp] {
                for signed in [sample, -sample] {
                    XCTAssertEqual(HalfPrecision.softwareBits(signed), Float16(signed).bitPattern)
                }
            }
        }
    }
    #endif
}
