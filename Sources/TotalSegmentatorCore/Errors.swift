//
//  Errors.swift
//  TotalSegmentatorCore
//
//  Defines TotalSegmentator input-validation, I/O, and cancellation errors and shared validation
//  helpers.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation

public enum TSError: Error, CustomStringConvertible {
    case invalid(String)
    case unsupported(String)
    case io(String)
    case cancelled

    public var description: String {
        switch self {
        case .invalid(let message): return message
        case .unsupported(let message): return "Unsupported: \(message)"
        case .io(let message): return "I/O: \(message)"
        case .cancelled: return "Operation cancelled"
        }
    }
    public var code: String {
        switch self {
        case .invalid: return "invalid_argument"
        case .unsupported: return "unsupported_operation"
        case .io: return "io_error"
        case .cancelled: return "cancelled"
        }
    }
}

public func checkedCount(_ shape: [Int]) throws -> Int {
    guard !shape.isEmpty, shape.count <= 7, shape.allSatisfy({ $0 > 0 }) else {
        throw TSError.invalid("Shape must contain 1...7 positive dimensions")
    }
    var count = 1
    for dimension in shape {
        let (next, overflow) = count.multipliedReportingOverflow(by: dimension)
        guard !overflow, next <= Int.max / MemoryLayout<Double>.stride else {
            throw TSError.invalid("Tensor shape overflows addressable memory")
        }
        count = next
    }
    return count
}

public final class CancellationToken: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    public init() {}
    public func cancel() { lock.lock(); cancelled = true; lock.unlock() }
    public func check() throws {
        lock.lock(); let value = cancelled; lock.unlock()
        if value { throw TSError.cancelled }
    }
}
