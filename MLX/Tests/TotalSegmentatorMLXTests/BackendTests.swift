//
//  BackendTests.swift
//  TotalSegmentatorMLXTests
//
//  Tests MLX GPU operator execution and mixed-precision normalization accuracy.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Testing
@testable import TotalSegmentatorMLX

@Test func requiredOperatorsExecuteOnAppleGPU() async throws {
    let report = try await MLXSegmentationSession.shared.operatorSmoke()
    for result in report.results {
        #expect(result.passed, "\(result.name): absolute error \(result.maximumAbsoluteError)")
    }
}

@Test func mixedPrecisionKeepsNormalizationAccurate() async throws {
    let report = try await MLXSegmentationSession.shared.operatorSmoke(precision: .mixedFloat16)
    #expect(report.passed)
}
