//
//  RunMonitor.swift
//  TSMLXVolumeValidate
//
//  Block time and the process footprint of each stage over every model of a run, sampled every 50
//  ms, for the memory table (IsiX issue #2761).
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
import TotalSegmentatorMLXPipeline

/// Block time and the process footprint of each stage over every model of a run, sampled every 50 ms, for the
/// memory table (Isis issue #2761).
final class RunMonitor: @unchecked Sendable {
    private let lock = NSLock()
    private let baseline: UInt64
    private var started: Date?
    private var seconds = 0.0
    private var blocks = 0
    private var stage = "start"
    private var model = 0
    /// Peak footprint above the baseline, by "<model>.<stage>".
    private var peaks = [String: UInt64]()
    private var sampling = true

    init() {
        baseline = MLXProcessMemory.current()?.footprintBytes ?? 0
        Thread.detachNewThread { [self] in
            while lock.withLock({ sampling }) {
                sample()
                Thread.sleep(forTimeInterval: 0.05)
            }
        }
    }

    private func sample() {
        let footprint = MLXProcessMemory.current()?.footprintBytes ?? 0
        lock.withLock {
            let key = "\(model).\(stage)"
            peaks[key] = max(peaks[key] ?? 0, footprint > baseline ? footprint - baseline : 0)
        }
    }

    func step() {
        sample()
        lock.withLock { model += 1 }
    }

    func stage(_ next: MLXVolumeStage) {
        sample()
        lock.withLock {
            stage = next.rawValue
            if next == .patchInference {
                started = Date()
            } else if let begin = started {
                seconds += Date().timeIntervalSince(begin)
                started = nil
            }
        }
    }

    func block(_ done: Int, of total: Int) {
        lock.withLock { if done == total { blocks += total } }
    }

    /// Stops sampling and reports.
    func report() -> [String: Any] {
        sample()
        return lock.withLock {
            sampling = false
            return ["blockSeconds": seconds, "blocks": blocks,
                    "secondsPerBlock": blocks == 0 ? 0 : seconds / Double(blocks),
                    "footprintBaselineBytes": baseline, "peakFootprintAboveBaselineByStage": peaks]
        }
    }
}
