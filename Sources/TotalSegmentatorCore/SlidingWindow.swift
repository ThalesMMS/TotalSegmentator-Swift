//
//  SlidingWindow.swift
//  TotalSegmentatorCore
//
//  Validates sliding-window configuration and calculates patch origins for padded volumes.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation

public struct SlidingWindow {
    public let patchSize: [Int]
    public let stepFraction: Double
    public let mirrorAxes: [Int]
    public let gaussian: Bool
    public init(patchSize: [Int], stepFraction: Double = 0.5, mirrorAxes: [Int] = [], gaussian: Bool = true) throws {
        guard patchSize.count == 3, stepFraction > 0, stepFraction <= 1, stepFraction.isFinite,
              Set(mirrorAxes).count == mirrorAxes.count, mirrorAxes.allSatisfy({ (0..<3).contains($0) }) else { throw TSError.invalid("Invalid sliding-window configuration") }
        _ = try checkedCount(patchSize)
        self.patchSize = patchSize; self.stepFraction = stepFraction; self.mirrorAxes = mirrorAxes; self.gaussian = gaussian
    }
    public func steps(for shape: [Int]) throws -> [[Int]] {
        guard shape.count == 3, zip(shape,patchSize).allSatisfy({ $0 >= $1 }) else { throw TSError.invalid("Image must be padded to patch size") }
        return (0..<3).map { axis in
            let delta = shape[axis]-patchSize[axis]
            let count = Int(ceil(Double(delta)/(Double(patchSize[axis])*stepFraction)))+1
            return count == 1 ? [0] : (0..<count).map { Int((Double($0)*Double(delta)/Double(count-1)).rounded(.toNearestOrEven)) }
        }
    }
}
