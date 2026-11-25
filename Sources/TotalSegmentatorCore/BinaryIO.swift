//
//  BinaryIO.swift
//  TotalSegmentatorCore
//
//  Reads and writes bounded binary values used by volume and model artifacts.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
#if canImport(Darwin)
import zlib
#else
import CZlib
#endif

public enum BinaryIO {
    public static func integer(_ data: Data, _ offset: Int, _ bytes: Int, littleEndian: Bool = true) throws -> UInt64 {
        guard offset >= 0, bytes >= 1, bytes <= 8, offset <= data.count - bytes else { throw TSError.io("Truncated binary value") }
        var value: UInt64 = 0
        for index in 0..<bytes {
            let shift = littleEndian ? index : bytes - 1 - index
            value |= UInt64(data[offset + index]) << (shift * 8)
        }
        return value
    }
    public static func float(_ data: Data, _ offset: Int, littleEndian: Bool = true) throws -> Double {
        Double(Float(bitPattern: UInt32(try integer(data,offset,4,littleEndian:littleEndian))))
    }
    public static func put(_ value: UInt64, in data: inout Data, at offset: Int, bytes: Int) {
        precondition(offset >= 0 && offset + bytes <= data.count)
        for index in 0..<bytes { data[offset+index] = UInt8(truncatingIfNeeded: value >> (8*index)) }
    }
    public static func putFloat(_ value: Double, in data: inout Data, at offset: Int) {
        put(UInt64(Float(value).bitPattern),in:&data,at:offset,bytes:4)
    }
    public static func gunzip(_ input: Data, limit: Int = 4 * 1024 * 1024 * 1024) throws -> Data {
        guard input.count <= Int(UInt32.max), limit > 0 else { throw TSError.io("Compressed input is too large") }
        var stream = z_stream()
        guard inflateInit2_(&stream, 15 + 32, ZLIB_VERSION, Int32(MemoryLayout<z_stream>.size)) == Z_OK else {
            throw TSError.io("Cannot initialize gzip decompressor")
        }
        defer { inflateEnd(&stream) }
        var output = Data()
        try input.withUnsafeBytes { raw in
            stream.next_in = UnsafeMutablePointer(mutating: raw.bindMemory(to: Bytef.self).baseAddress)
            stream.avail_in = uInt(input.count)
            var status: Int32 = Z_OK
            repeat {
                var buffer = [UInt8](repeating: 0, count: 65536)
                status = buffer.withUnsafeMutableBufferPointer { ptr in
                    stream.next_out = ptr.baseAddress; stream.avail_out = uInt(ptr.count)
                    return inflate(&stream, Z_NO_FLUSH)
                }
                guard status == Z_OK || status == Z_STREAM_END else { throw TSError.io("Invalid or truncated gzip stream (\(status))") }
                let written = buffer.count - Int(stream.avail_out)
                guard written <= limit - output.count else { throw TSError.io("Decompressed data exceeds safety limit") }
                output.append(contentsOf: buffer.prefix(written))
                if status == Z_OK && stream.avail_in == 0 && written == 0 { throw TSError.io("Truncated gzip stream") }
            } while status != Z_STREAM_END
        }
        return output
    }
    /// RFC1951 stream, used by ZIP and Deflated Explicit VR Little Endian DICOM.
    public static func inflateRaw(_ input: Data, limit: Int, allowNullPadding: Bool = false) throws -> Data {
        guard input.count <= Int(UInt32.max), limit > 0 else { throw TSError.io("Invalid raw deflate limits") }
        var stream = z_stream()
        guard inflateInit2_(&stream,-15,ZLIB_VERSION,Int32(MemoryLayout<z_stream>.size)) == Z_OK else {
            throw TSError.io("Cannot initialize raw deflate decoder")
        }
        defer { inflateEnd(&stream) }
        var result = Data()
        try input.withUnsafeBytes { source in
            stream.next_in = UnsafeMutablePointer(mutating:source.bindMemory(to:Bytef.self).baseAddress)
            stream.avail_in = uInt(input.count)
            var status: Int32 = Z_OK
            repeat {
                var buffer = [UInt8](repeating:0,count:65536)
                status = buffer.withUnsafeMutableBufferPointer { target in
                    stream.next_out = target.baseAddress; stream.avail_out = uInt(target.count)
                    return inflate(&stream,Z_NO_FLUSH)
                }
                guard status == Z_OK || status == Z_STREAM_END else { throw TSError.io("Invalid/truncated raw deflate stream") }
                let count = buffer.count-Int(stream.avail_out)
                guard count <= limit-result.count else { throw TSError.io("Raw deflate output exceeds safety limit") }
                result.append(contentsOf:buffer.prefix(count))
                if status == Z_OK && count == 0 && stream.avail_in == 0 { throw TSError.io("Truncated raw deflate stream") }
            } while status != Z_STREAM_END
            let extra = Int(stream.avail_in)
            guard extra == 0 || (allowNullPadding && extra == 1 && input.last == 0) else {
                throw TSError.io("Trailing bytes after raw deflate stream")
            }
        }
        return result
    }
    public static func gzip(_ input: Data) throws -> Data {
        guard input.count <= Int(UInt32.max) else { throw TSError.io("Input too large for this gzip encoder") }
        var stream = z_stream()
        guard deflateInit2_(&stream, Z_DEFAULT_COMPRESSION, Z_DEFLATED, 15+16, 8, Z_DEFAULT_STRATEGY,
                            ZLIB_VERSION, Int32(MemoryLayout<z_stream>.size)) == Z_OK else { throw TSError.io("Cannot initialize gzip compressor") }
        defer { deflateEnd(&stream) }
        var output = Data()
        try input.withUnsafeBytes { raw in
            stream.next_in = UnsafeMutablePointer(mutating: raw.bindMemory(to: Bytef.self).baseAddress)
            stream.avail_in = uInt(input.count)
            var status: Int32 = Z_OK
            repeat {
                var buffer = [UInt8](repeating: 0, count: 65536)
                status = buffer.withUnsafeMutableBufferPointer { ptr in
                    stream.next_out = ptr.baseAddress; stream.avail_out = uInt(ptr.count)
                    return deflate(&stream, Z_FINISH)
                }
                guard status == Z_OK || status == Z_STREAM_END else { throw TSError.io("Gzip compression failed") }
                output.append(contentsOf: buffer.prefix(buffer.count - Int(stream.avail_out)))
            } while status != Z_STREAM_END
        }
        return output
    }
    public static func read(_ url: URL) throws -> Data {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        return data.starts(with: [0x1f,0x8b]) ? try gunzip(data) : data
    }
    public static func write(_ data: Data, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
    }
}
