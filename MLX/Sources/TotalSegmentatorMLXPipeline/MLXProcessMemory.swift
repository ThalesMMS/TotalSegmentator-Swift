//
//  MLXProcessMemory.swift
//  TotalSegmentatorMLXPipeline
//
//  Process memory as the kernel accounts it for jetsam; Metal allocations are included.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Darwin
#if os(iOS)
import os
#endif

/// Process memory as the kernel accounts it for jetsam; Metal allocations are included.
public struct MLXProcessMemory: Sendable, Codable, Equatable {
    public let footprintBytes: UInt64
    public let peakFootprintBytes: UInt64
    /// Bytes left before this process reaches its limit. Only iOS reports it.
    public let availableBytes: UInt64?

    public static func current() -> Self? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return nil }
        #if os(iOS)
        let available: UInt64? = UInt64(os_proc_available_memory())
        #else
        let available: UInt64? = nil
        #endif
        return Self(footprintBytes: info.phys_footprint,
                    peakFootprintBytes: UInt64(max(0, info.ledger_phys_footprint_peak)),
                    availableBytes: available)
    }
}
