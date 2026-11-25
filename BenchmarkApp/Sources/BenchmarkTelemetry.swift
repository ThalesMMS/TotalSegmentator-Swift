//
//  BenchmarkTelemetry.swift
//  BenchmarkApp
//
//  Samples benchmark stages, process footprint, and Metal allocation metrics for performance
//  reports.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Darwin
import Foundation
import Metal
import os
import UIKit

enum BenchmarkStage: String, Codable {
    case emptyApp, dicomDecode, prepare, loadWeights, patchInference, blending, restore, overlay, discard
}

/// Process footprint includes CPU and GPU allocations on unified-memory devices.
/// Metal allocations are recorded separately and must never be added to footprint.
final class BenchmarkTelemetry: @unchecked Sendable {
    private let queue = DispatchQueue(label: "org.totalsegmentator.benchmark.telemetry", qos: .userInitiated)
    private let log = OSLog(subsystem: "org.totalsegmentator.benchmark", category: .pointsOfInterest)
    private let device = MTLCreateSystemDefaultDevice()
    private var timer: DispatchSourceTimer?
    private var stage: BenchmarkStage = .emptyApp
    private var rows: [Sample] = []
    private var iterationMarkers: [[String: Any]] = []
    private var signpost = OSSignpostID.invalid
    private let start = ProcessInfo.processInfo.systemUptime

    struct Sample: Codable {
        let seconds: Double
        let stage: String
        let footprintBytes: UInt64?
        let availableBytes: UInt64
        let metalAllocatedBytes: Int?
        let thermalState: Int
    }

    func startSampling() {
        queue.sync {
            let timer = DispatchSource.makeTimerSource(queue: queue)
            timer.schedule(deadline: .now(), repeating: .milliseconds(50), leeway: .milliseconds(1))
            timer.setEventHandler { [weak self] in self?.capture() }
            self.timer = timer
            timer.resume()
        }
        transition(to: .emptyApp)
    }

    func transition(to next: BenchmarkStage) {
        queue.sync {
            if signpost != .invalid { os_signpost(.end, log: log, name: "Stage", signpostID: signpost) }
            stage = next
            signpost = OSSignpostID(log: log)
            os_signpost(.begin, log: log, name: "Stage", signpostID: signpost, "%{public}s", next.rawValue)
            capture()
        }
    }

    func markIteration(_ index: Int, boundary: String) {
        queue.sync {
            capture()
            if let sample = rows.last {
                iterationMarkers.append(["iteration": index, "boundary": boundary,
                    "seconds": sample.seconds, "footprintBytes": sample.footprintBytes ?? 0,
                    "availableBytes": sample.availableBytes])
            }
        }
    }

    func finish(directory: URL, metadata: [String: Any]) throws -> [String: Any] {
        let samples = queue.sync { () -> [Sample] in
            timer?.cancel()
            timer = nil
            capture()
            if signpost != .invalid { os_signpost(.end, log: log, name: "Stage", signpostID: signpost) }
            return rows
        }
        var report = metadata
        let process = ProcessInfo.processInfo
        report["schema"] = "ts-swift-device-benchmark-v1"
        report["sampleIntervalMilliseconds"] = 50
        report["maxObservedSampleGapMilliseconds"] = zip(samples, samples.dropFirst()).map { ($1.seconds - $0.seconds) * 1000 }.max() ?? 0
        report["physicalMemoryBytes"] = process.physicalMemory
        report["osVersion"] = process.operatingSystemVersionString
        report["metalDevice"] = device?.name ?? "unavailable"
        report["metalRecommendedMaxWorkingSetBytes"] = device?.recommendedMaxWorkingSetSize ?? 0
        report["metalHasUnifiedMemory"] = device?.hasUnifiedMemory ?? false
        report["metalAppleFamilySupport"] = (1...9).filter { device?.supportsFamily(MTLGPUFamily(rawValue: 1000 + $0)!) == true }
        report["peakFootprintBytes"] = samples.compactMap(\.footprintBytes).max() ?? 0
        report["minimumAvailableBytes"] = samples.map(\.availableBytes).min() ?? 0
        report["sampleCount"] = samples.count
        report["iterationMarkers"] = iterationMarkers
        report["durationSeconds"] = samples.last?.seconds ?? 0
        report["memoryAccounting"] = "phys_footprint is the process total; Metal is a subset and is not added"
        report["stages"] = Dictionary(grouping: samples, by: \.stage).mapValues { rows in
            ["peakFootprintBytes": rows.compactMap(\.footprintBytes).max() ?? 0,
             "minimumAvailableBytes": rows.map(\.availableBytes).min() ?? 0,
             "samples": UInt64(rows.count)]
        }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: directory.appendingPathComponent("report.json"), options: .atomic)
        let header = "seconds,stage,footprintBytes,availableBytes,metalAllocatedBytes,thermalState\n"
        let csv = header + samples.map {
            "\($0.seconds),\($0.stage),\($0.footprintBytes.map(String.init) ?? ""),\($0.availableBytes),\($0.metalAllocatedBytes.map(String.init) ?? ""),\($0.thermalState)"
        }.joined(separator: "\n") + "\n"
        try csv.write(to: directory.appendingPathComponent("samples.csv"), atomically: true, encoding: .utf8)
        return report
    }

    private func capture() {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        rows.append(Sample(seconds: ProcessInfo.processInfo.systemUptime - start,
                           stage: stage.rawValue,
                           footprintBytes: result == KERN_SUCCESS ? info.phys_footprint : nil,
                           availableBytes: UInt64(os_proc_available_memory()),
                           metalAllocatedBytes: device?.currentAllocatedSize,
                           thermalState: ProcessInfo.processInfo.thermalState.rawValue))
    }
}
