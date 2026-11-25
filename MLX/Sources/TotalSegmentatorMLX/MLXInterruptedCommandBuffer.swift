//
//  MLXInterruptedCommandBuffer.swift
//  TotalSegmentatorMLX
//
//  iOS aborts a GPU command buffer that holds the GPU too long while the app is in front, more
//  often when the device is hot (IsiX issue #2790). A block whose features were cut short that way
//  is computed again after a pause; its scores are only added to the window once the features
//  exist, so a repeat adds nothing twice.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation

/// iOS aborts a GPU command buffer that holds the GPU too long while the app is in front, more often when the device
/// is hot (Isis issue #2790). A block whose features were cut short that way is computed again after a pause; its
/// scores are only added to the window once the features exist, so a repeat adds nothing twice.
enum MLXInterruptedCommandBuffer {
    static let retries = 2
    static let pause: TimeInterval = 2

    static func isInterruption(_ error: any Error) -> Bool {
        String(describing: error).contains("ImpactingInteractivity")
    }

    static func retrying<T>(pause: TimeInterval = pause, _ body: () throws -> T) throws -> T {
        var attempt = 0
        while true {
            do {
                return try body()
            } catch where isInterruption(error) && attempt < retries {
                attempt += 1
                Thread.sleep(forTimeInterval: pause)
            }
        }
    }
}
