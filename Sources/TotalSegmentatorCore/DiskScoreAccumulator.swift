//
//  DiskScoreAccumulator.swift
//  TotalSegmentatorCore
//
//  Channel-major scores on disk. Only one bounded band is resident while merging a patch; MLX never
//  has to send all channels back to the CPU simultaneously.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// Channel-major scores on disk. Only one bounded band is resident while merging
/// a patch; MLX never has to send all channels back to the CPU simultaneously.
public actor DiskScoreAccumulator {
    public let dimensions: VolumeDimensions
    public let patchDimensions: VolumeDimensions
    public let channelCount: Int
    private let file: Int32
    private let url: URL
    private let importance: [Float]
    private let scratchBytes: Int
    private let precision: ScoreAccumulationPrecision
    private let cancellation: CancellationToken?
    private var normalization: [Float]
    private var activeOrigin: [Int]?
    private var received = Set<Int>()

    public init(directory: URL, dimensions: VolumeDimensions, patchDimensions: VolumeDimensions,
                channelCount: Int, importance: [Float], scratchBytes: Int = 16 * 1_048_576,
                precision: ScoreAccumulationPrecision = .float32, cancellation: CancellationToken? = nil) throws {
        guard channelCount > 1, channelCount <= 65536,
              importance.count == patchDimensions.count, importance.allSatisfy({ $0.isFinite && $0 > 0 }),
              zip(dimensions.xyz, patchDimensions.xyz).allSatisfy({ $0 >= $1 }),
              scratchBytes >= dimensions.width * dimensions.height * MemoryLayout<Float>.stride else {
            throw TSError.invalid("Invalid disk score dimensions or scratch budget")
        }
        let elements = try checkedCount([channelCount, dimensions.count])
        let (byteCount, overflow) = elements.multipliedReportingOverflow(by: precision.scalarBytes)
        guard !overflow else { throw TSError.invalid("Score storage exceeds address space") }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let attributes = try FileManager.default.attributesOfFileSystem(forPath: directory.path)
        if let free = attributes[.systemFreeSize] as? NSNumber,
           free.uint64Value < UInt64(byteCount) + 128 * 1_048_576 {
            throw TSError.io("Insufficient space for bounded-memory score storage")
        }
        url = directory.appendingPathComponent("scores-\(UUID().uuidString).\(precision.rawValue)")
        let descriptor = open(url.path, O_CREAT | O_EXCL | O_RDWR, S_IRUSR | S_IWUSR)
        guard descriptor >= 0 else { throw TSError.io("Cannot create score storage") }
        guard ftruncate(descriptor, off_t(byteCount)) == 0 else {
            close(descriptor); try? FileManager.default.removeItem(at: url)
            throw TSError.io("Cannot size score storage")
        }
        file = descriptor
        self.dimensions = dimensions; self.patchDimensions = patchDimensions
        self.channelCount = channelCount; self.importance = importance; self.scratchBytes = scratchBytes
        self.precision = precision
        self.cancellation = cancellation
        normalization = [Float](repeating: 0, count: dimensions.count)
    }

    deinit { close(file); try? FileManager.default.removeItem(at: url) }

    public func beginPatch(originXYZ: [Int]) throws {
        try checkCancellation()
        guard activeOrigin == nil, originXYZ.count == 3,
              (0..<3).allSatisfy({ originXYZ[$0] >= 0 && originXYZ[$0] <= dimensions.xyz[$0] - patchDimensions.xyz[$0] }) else {
            throw TSError.invalid("Overlapping patch transaction or invalid origin")
        }
        activeOrigin = originXYZ; received.removeAll(keepingCapacity: true)
        for z in 0..<patchDimensions.depth { for y in 0..<patchDimensions.height { for x in 0..<patchDimensions.width {
            let destination = dimensions.index(x: x + originXYZ[0], y: y + originXYZ[1], z: z + originXYZ[2])
            normalization[destination] = precision.rounded(normalization[destination] + importance[patchDimensions.index(x: x, y: y, z: z)])
        } } }
    }

    public func add(channels: Range<Int>, values: [Float]) throws {
        guard let origin = activeOrigin, channels.lowerBound >= 0, channels.upperBound <= channelCount,
              !channels.isEmpty, received.isDisjoint(with: channels),
              values.count == patchDimensions.count * channels.count, values.allSatisfy(\.isFinite) else {
            throw TSError.invalid("Invalid, repeated or nonfinite prediction channels")
        }
        let plane = dimensions.width * dimensions.height
        let bandDepth = min(patchDimensions.depth, scratchBytes / MemoryLayout<Float>.stride / plane)
        for channel in channels {
            try checkCancellation()
            for firstZ in stride(from: 0, to: patchDimensions.depth, by: bandDepth) {
                try checkCancellation()
                let depth = min(bandDepth, patchDimensions.depth - firstZ)
                let first = channel * dimensions.count + (origin[2] + firstZ) * plane
                var band = try read(offset: first, count: depth * plane)
                for z in 0..<depth { for y in 0..<patchDimensions.height { for x in 0..<patchDimensions.width {
                    let patchIndex = patchDimensions.index(x: x, y: y, z: z + firstZ)
                    let destination = (z * dimensions.height + y + origin[1]) * dimensions.width + x + origin[0]
                    let weighted = values[patchIndex * channels.count + channel - channels.lowerBound] * importance[patchIndex]
                    band[destination] = precision.rounded(band[destination] + weighted)
                } } }
                try write(band, offset: first)
            }
            received.insert(channel)
        }
    }

    public func endPatch() throws {
        guard activeOrigin != nil, received.count == channelCount else {
            throw TSError.invalid("Predictor did not return every output channel")
        }
        activeOrigin = nil
    }

    /// The pinned 3 mm model has the same preprocessor/restoration spacing.
    /// Scores are normalized before argmax; padding is removed without interpolation.
    public func labels(cropOriginXYZ: [Int], cropDimensions: VolumeDimensions,
                       channelLabels: [Int]) throws -> [UInt16] {
        guard activeOrigin == nil, channelLabels.count == channelCount, channelLabels.first == 0,
              Set(channelLabels).count == channelCount,
              channelLabels.allSatisfy({ $0 >= 0 && $0 <= 65535 }),
              cropOriginXYZ.count == 3,
              (0..<3).allSatisfy({ cropOriginXYZ[$0] >= 0 && cropOriginXYZ[$0] + cropDimensions.xyz[$0] <= dimensions.xyz[$0] }) else {
            throw TSError.invalid("Invalid logit restoration geometry or labels")
        }
        var winners = [UInt16](repeating: 0, count: cropDimensions.count)
        var best = [Float](repeating: -.infinity, count: cropDimensions.count)
        let plane = dimensions.width * dimensions.height
        let bandDepth = max(1, min(cropDimensions.depth, scratchBytes / MemoryLayout<Float>.stride / plane))
        for channel in 0..<channelCount {
            try checkCancellation()
            for firstZ in stride(from: 0, to: cropDimensions.depth, by: bandDepth) {
                try checkCancellation()
                let depth = min(bandDepth, cropDimensions.depth - firstZ)
                let sourceOffset = (cropOriginXYZ[2] + firstZ) * plane
                let scores = try read(offset: channel * dimensions.count + sourceOffset, count: depth * plane)
                for z in 0..<depth { for y in 0..<cropDimensions.height { for x in 0..<cropDimensions.width {
                    let index = (z * dimensions.height + y + cropOriginXYZ[1]) * dimensions.width + x + cropOriginXYZ[0]
                    let destination = cropDimensions.index(x: x, y: y, z: z + firstZ)
                    let norm = normalization[sourceOffset + index]
                    guard norm > 0, norm.isFinite else { throw TSError.invalid("Uncovered voxel or normalization overflow") }
                    let score = precision.rounded(scores[index] / norm)
                    guard score.isFinite else { throw TSError.invalid("Nonfinite accumulated score") }
                    if score > best[destination] {
                        best[destination] = score; winners[destination] = UInt16(channelLabels[channel])
                    }
                } } }
            }
        }
        return winners
    }

    private func checkCancellation() throws {
        try Task.checkCancellation()
        try cancellation?.check()
    }

    private func read(offset: Int, count: Int) throws -> [Float] {
        if precision == .referenceFloat16 {
            var half = [UInt16](repeating: 0, count: count)
            try half.withUnsafeMutableBytes { try readBytes($0, offset: offset) }
            return half.map(HalfPrecision.value)
        }
        var result = [Float](repeating: 0, count: count)
        try result.withUnsafeMutableBytes { try readBytes($0, offset: offset) }
        return result
    }

    private func readBytes(_ bytes: UnsafeMutableRawBufferPointer, offset: Int) throws {
            var done = 0
            while done < bytes.count {
                let n = pread(file, bytes.baseAddress!.advanced(by: done), bytes.count - done, off_t(offset * precision.scalarBytes + done))
                if n < 0 && errno == EINTR { continue }
                guard n > 0 else { throw TSError.io("Could not read score storage") }
                done += n
            }
    }

    private func write(_ values: [Float], offset: Int) throws {
        if precision == .referenceFloat16 {
            let half = values.map { HalfPrecision.bits(Double($0)) }
            try half.withUnsafeBytes { try writeBytes($0, offset: offset) }
        } else {
            try values.withUnsafeBytes { try writeBytes($0, offset: offset) }
        }
    }

    private func writeBytes(_ bytes: UnsafeRawBufferPointer, offset: Int) throws {
            var done = 0
            while done < bytes.count {
                let n = pwrite(file, bytes.baseAddress!.advanced(by: done), bytes.count - done, off_t(offset * precision.scalarBytes + done))
                if n < 0 && errno == EINTR { continue }
                guard n > 0 else { throw TSError.io("Could not write score storage") }
                done += n
            }
    }
}
