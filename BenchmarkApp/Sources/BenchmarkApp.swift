//
//  BenchmarkApp.swift
//  BenchmarkApp
//
//  Launches the iOS TotalSegmentator benchmark application and installs its benchmark controller.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import os
import UIKit
import TotalSegmentatorMLX

@main
final class BenchmarkApp: UIResponder, UIApplicationDelegate {
    func application(_ application: UIApplication, configurationForConnecting session: UISceneSession,
                     options: UIScene.ConnectionOptions) -> UISceneConfiguration {
        // iOS 27 refuses apps without the scene lifecycle.
        let configuration = UISceneConfiguration(name: nil, sessionRole: session.role)
        configuration.delegateClass = BenchmarkSceneDelegate.self
        return configuration
    }
}

final class BenchmarkSceneDelegate: UIResponder, UIWindowSceneDelegate {
    var window: UIWindow?

    func scene(_ scene: UIScene, willConnectTo session: UISceneSession, options: UIScene.ConnectionOptions) {
        guard let scene = scene as? UIWindowScene else { return }
        let window = UIWindow(windowScene: scene)
        window.rootViewController = BenchmarkController()
        window.makeKeyAndVisible()
        self.window = window
    }
}

@MainActor
final class BenchmarkController: UIViewController {
    private let status = UILabel()
    private let telemetry = BenchmarkTelemetry()

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .systemBackground
        status.numberOfLines = 0
        status.textAlignment = .center
        status.font = .preferredFont(forTextStyle: .title2)
        status.text = "TotalSegmentator\nPhysical-device benchmark\n\nMeasuring empty app…"
        status.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(status)
        NSLayoutConstraint.activate([
            status.leadingAnchor.constraint(equalTo: view.safeAreaLayoutGuide.leadingAnchor, constant: 24),
            status.trailingAnchor.constraint(equalTo: view.safeAreaLayoutGuide.trailingAnchor, constant: -24),
            status.centerYAnchor.constraint(equalTo: view.centerYAnchor)
        ])
        UIDevice.current.isBatteryMonitoringEnabled = true
        telemetry.startSampling()
        Task { await runBenchmark() }
    }

    private func runBenchmark() async {
        let arguments = ProcessInfo.processInfo.arguments
        let runID = argument("--run-id", in: arguments) ?? UUID().uuidString
        let benchmarkCase = argument("--case", in: arguments) ?? "baseline"
        var metadata: [String: Any] = [
            "runID": runID,
            "case": benchmarkCase,
            "configuration": "Release",
            "physicalDevice": true,
            "anatomicalInferenceValidated": false,
            "batteryStateAtStart": UIDevice.current.batteryState.rawValue,
            "batteryLevelAtStart": UIDevice.current.batteryLevel,
            "profilingRequested": arguments.contains("--profiled")
        ]
        do {
            try await Task.sleep(for: .seconds(3))
            if benchmarkCase == "operators" {
                telemetry.transition(to: .patchInference)
                status.text = "Checking MLX 3D operators on the GPU…"
                var operatorReports: [[String: Any]] = []
                for precision in [MLXPrecision.float32, .mixedFloat16] {
                    for repetition in 0..<4 {
                        let result = try await MLXSegmentationSession.shared.operatorSmoke(precision: precision)
                        var report = try JSONSerialization.jsonObject(with: JSONEncoder().encode(result)) as! [String: Any]
                        report["repetition"] = repetition + 1
                        report["condition"] = repetition == 0 ? "first-in-process-for-precision" : "warm"
                        report["passed"] = result.passed
                        operatorReports.append(report)
                        metadata["operatorReports"] = operatorReports
                        guard result.passed else { throw NSError(domain: "Benchmark", code: 2, userInfo: [NSLocalizedDescriptionKey: "MLX operator numerical validation failed."]) }
                    }
                }
                try await MLXSegmentationSession.shared.unload()
                metadata["mlxAfterUnload"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(await MLXSegmentationSession.shared.memoryMetrics()))
            } else if benchmarkCase == "nominal" {
                let precision: MLXPrecision = arguments.contains("--mixed-float16") ? .mixedFloat16 : .float32
                // Admission v2 estimates (2.2 GiB FP16, 2.85 GiB FP32) plus the 256 MiB reserve, compared with the
                // process limit the system reports, not with installed RAM.
                let required: UInt64 = (precision == .float32 ? 2_918 : 2_253) * 1_048_576 + 256 * 1_048_576
                metadata["admissionRequiredBytes"] = required
                metadata["availableBytesAtAdmission"] = UInt64(os_proc_available_memory())
                guard UInt64(os_proc_available_memory()) >= required else {
                    throw NSError(domain: "Benchmark", code: 4, userInfo: [NSLocalizedDescriptionKey: "Not enough available memory for the bounded nominal-patch gate."])
                }
                telemetry.transition(to: .loadWeights)
                status.text = "Checking the trained patch on the physical GPU…"
                let bundle = URL.documentsDirectory.appendingPathComponent("Model")
                let load = try await MLXSegmentationSession.shared.load(bundleURL: bundle, configuration: .init(precision: precision))
                metadata["loadReport"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(load))
                let golden = URL.documentsDirectory.appendingPathComponent("Golden")
                let input = try readFloats(golden.appendingPathComponent("input.f32"))
                var reports: [[String: Any]] = []
                var numericalFailure = false
                telemetry.transition(to: .patchInference)
                let iterations = min(20, max(1, Int(argument("--iterations", in: arguments) ?? "2") ?? 2))
                for repetition in 0..<iterations {
                    telemetry.markIteration(repetition + 1, boundary: "start")
                    let comparator = NominalComparator(directory: golden)
                    let started = Date()
                    try await MLXSegmentationSession.shared.predictChunks(input: input,
                        shapeDHW: [112, 112, 128], channelsPerChunk: 4) { channels, values in
                        try await comparator.consume(channels, values: values)
                    }
                    let elapsed = Date().timeIntervalSince(started)
                    let comparison = try await comparator.result()
                    telemetry.markIteration(repetition + 1, boundary: "end")
                    var report = try JSONSerialization.jsonObject(with: JSONEncoder().encode(comparison)) as! [String: Any]
                    report["passed"] = comparison.passed
                    report["repetition"] = repetition + 1
                    report["elapsedSecondsIncludingReferenceComparison"] = elapsed
                    report["memory"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(await MLXSegmentationSession.shared.memoryMetrics()))
                    reports.append(report)
                    metadata["nominalReports"] = reports
                    if !comparison.passed { numericalFailure = true }
                }
                telemetry.transition(to: .discard)
                try await MLXSegmentationSession.shared.unload()
                metadata["mlxAfterUnload"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(await MLXSegmentationSession.shared.memoryMetrics()))
                if numericalFailure {
                    throw NSError(domain: "Benchmark", code: 3, userInfo: [NSLocalizedDescriptionKey: "Nominal reference patch numerical validation failed."])
                }
            } else if benchmarkCase == "golden" {
                let precision: MLXPrecision = arguments.contains("--mixed-float16") ? .mixedFloat16 : .float32
                telemetry.transition(to: .loadWeights)
                status.text = "Loading anatomical weights for a bounded reference patch…"
                let bundle = URL.documentsDirectory.appendingPathComponent("Model")
                let load = try await MLXSegmentationSession.shared.load(bundleURL: bundle, configuration: .init(precision: precision))
                metadata["loadReport"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(load))
                let golden = URL.documentsDirectory.appendingPathComponent("Golden")
                let input = try readFloats(golden.appendingPathComponent("patch32-input.f32"))
                let expected = try readFloats(golden.appendingPathComponent("patch32-logits.f32"))
                var predictions: [[String: Any]] = []
                var numericalFailure = false
                telemetry.transition(to: .patchInference)
                for repetition in 0..<4 {
                    let prediction = try await MLXSegmentationSession.shared.predict(input: input, shape: [1, 32, 32, 32, 1])
                    var validation = compare(prediction.logits, expected: expected, channels: 118)
                    validation["repetition"] = repetition + 1
                    validation["elapsedSeconds"] = prediction.elapsedSeconds
                    validation["condition"] = repetition == 0 ? "first-patch-after-load" : "warm"
                    validation["memory"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(prediction.memory))
                    predictions.append(validation)
                    metadata["predictions"] = predictions
                    if validation["passed"] as? Bool != true { numericalFailure = true }
                }
                try await MLXSegmentationSession.shared.unload()
                metadata["mlxAfterUnload"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(await MLXSegmentationSession.shared.memoryMetrics()))
                if numericalFailure {
                    telemetry.transition(to: .discard)
                    try await Task.sleep(for: .seconds(2))
                    throw NSError(domain: "Benchmark", code: 3, userInfo: [NSLocalizedDescriptionKey: "Anatomical reference patch numerical validation failed."])
                }
            } else {
                telemetry.transition(to: .prepare)
                status.text = "Measuring synthetic buffers…"
                let checksum = await Task.detached(priority: .userInitiated) { () -> Double in
                    // A bounded allocation fixture proves sampler and lifecycle behavior.
                    // It is not a model and contains no patient data.
                    let count = 128 * 128 * 128
                    var image = [Float](repeating: 0, count: count)
                    var labels = [UInt8](repeating: 0, count: count)
                    for index in image.indices { image[index] = Float(index % 1024) - 512; labels[index] = image[index] > 0 ? 1 : 0 }
                    try? await Task.sleep(for: .seconds(1))
                    return Double(image.reduce(0, +)) + Double(labels.reduce(UInt64(0)) { $0 + UInt64($1) })
                }.value
                metadata["syntheticBufferChecksum"] = checksum
            }
            telemetry.transition(to: .discard)
            try await Task.sleep(for: .seconds(2))
            metadata["status"] = "passed"
            metadata["batteryStateAtEnd"] = UIDevice.current.batteryState.rawValue
            let directory = URL.documentsDirectory.appendingPathComponent("BenchmarkResults").appendingPathComponent(runID)
            let report = try telemetry.finish(directory: directory, metadata: metadata)
            status.text = "Benchmark completed\n\nPeak footprint: \((report["peakFootprintBytes"] as? UInt64 ?? 0) / 1_048_576) MiB\n\nReport saved locally."
            print("TS_BENCHMARK_COMPLETE \(runID)")
            if arguments.contains("--auto-exit") { try await Task.sleep(for: .milliseconds(300)); exit(0) }
        } catch {
            metadata["status"] = "failed"
            metadata["error"] = String(describing: error)
            let directory = URL.documentsDirectory.appendingPathComponent("BenchmarkResults").appendingPathComponent(runID)
            _ = try? telemetry.finish(directory: directory, metadata: metadata)
            status.text = "Benchmark failed\n\(error.localizedDescription)"
            print("TS_BENCHMARK_FAILED \(error)")
            if arguments.contains("--auto-exit") { exit(1) }
        }
    }

    private func readFloats(_ url: URL) throws -> [Float] {
        let data = try Data(contentsOf: url)
        guard data.count % 4 == 0 else { throw CocoaError(.fileReadCorruptFile) }
        var values = [Float](repeating: 0, count: data.count / 4)
        _ = values.withUnsafeMutableBytes { data.copyBytes(to: $0) }
        return values
    }

    private func compare(_ actual: [Float], expected: [Float], channels: Int) -> [String: Any] {
        guard actual.count == expected.count, actual.count % channels == 0 else {
            return ["passed": false, "error": "shape mismatch"]
        }
        var maximum: Float = 0
        var errorSum = 0.0
        var failures = 0
        var matchingLabels = 0
        for index in actual.indices {
            let error = abs(actual[index] - expected[index])
            maximum = max(maximum, error)
            errorSum += Double(error)
            if !actual[index].isFinite || error > 0.0001 + 0.001 * abs(expected[index]) { failures += 1 }
        }
        for voxel in stride(from: 0, to: actual.count, by: channels) {
            var actualLabel = 0
            var expectedLabel = 0
            for channel in 1..<channels {
                if actual[voxel + channel] > actual[voxel + actualLabel] { actualLabel = channel }
                if expected[voxel + channel] > expected[voxel + expectedLabel] { expectedLabel = channel }
            }
            if actualLabel == expectedLabel { matchingLabels += 1 }
        }
        return ["passed": failures == 0, "maximumAbsoluteError": maximum,
                "meanAbsoluteError": errorSum / Double(actual.count), "toleranceFailureCount": failures,
                "absoluteTolerance": 0.0001, "relativeTolerance": 0.001,
                "labelAgreement": Double(matchingLabels) / Double(actual.count / channels),
                "logitCount": actual.count]
    }

    private func argument(_ name: String, in values: [String]) -> String? {
        guard let index = values.firstIndex(of: name), index + 1 < values.count else { return nil }
        let value = values[index + 1]
        guard !value.isEmpty, value.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" }) else { return nil }
        return value
    }
}
