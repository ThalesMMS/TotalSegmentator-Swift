//
//  MLXInterruptedCommandBufferTests.swift
//  TotalSegmentatorMLXTests
//
//  Issue #2790: a block cut short by iOS is computed again; any other error ends the run at once.
//
//  Thales Matheus Mendonça Santos — September 2026
//

@testable import TotalSegmentatorMLX
import XCTest

/// Issue #2790: a block cut short by iOS is computed again; any other error ends the run at once.
final class MLXInterruptedCommandBufferTests: XCTestCase {
    private struct Failure: Error, CustomStringConvertible {
        let description: String
    }

    private static let interruption = Failure(description: "caught(\"[METAL] Command buffer execution failed: Impacting "
        + "Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity).\")")

    func test_interruptedBlock_isComputedAgain() throws {
        var attempts = 0
        let value = try MLXInterruptedCommandBuffer.retrying(pause: 0) { () throws -> Int in
            attempts += 1
            if attempts < 3 { throw Self.interruption }
            return 7
        }
        XCTAssertEqual(value, 7)
        XCTAssertEqual(attempts, 3)
    }

    func test_repeatedInterruptions_andOtherErrors_endTheRun() {
        var attempts = 0
        XCTAssertThrowsError(try MLXInterruptedCommandBuffer.retrying(pause: 0) { () throws -> Int in
            attempts += 1
            throw Self.interruption
        })
        XCTAssertEqual(attempts, MLXInterruptedCommandBuffer.retries + 1)
        attempts = 0
        XCTAssertThrowsError(try MLXInterruptedCommandBuffer.retrying(pause: 0) { () throws -> Int in
            attempts += 1
            throw Failure(description: "Insufficient memory")
        })
        XCTAssertEqual(attempts, 1)
    }
}
