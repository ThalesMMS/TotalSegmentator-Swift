import Foundation
#if canImport(Darwin)
import zlib
#else
import CZlib
#endif
#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// Private temporary storage with deterministic cleanup; never merges into a caller's directory.
final class TemporaryDirectory {
    let url: URL
    init(prefix: String = "ts-dicom-") throws {
        var template = Array(FileManager.default.temporaryDirectory.appendingPathComponent(prefix+"XXXXXX").path.utf8CString)
        guard let path = template.withUnsafeMutableBufferPointer({ mkdtemp($0.baseAddress!) }) else {
            throw TSError.io("Cannot create private temporary directory")
        }
        url = URL(fileURLWithPath:String(cString:path),isDirectory:true)
    }
    deinit { try? FileManager.default.removeItem(at:url) }
}

/// Bounded, single-disk ZIP32 reader for DICOM input. No external unzip executable.
/// Stored/Deflate entries only; encryption, symlinks, traversal, overlapping records,
/// inconsistent local/central headers and ambiguous case-insensitive paths are rejected.
public struct ZIPArchive {
    struct Entry {
        let name: String
        let directory: Bool
        let method: Int
        let flags: Int
        let crc: UInt32
        let compressed: Int
        let uncompressed: Int
        let payload: Range<Int>
        let record: Range<Int>
    }
    let data: Data
    let entries: [Entry]
    public let sha256: String
    public let uncompressedBytes: Int
    public var fileCount: Int { entries.filter { !$0.directory }.count }
    private static let archiveLimit = 1024*1024*1024
    private static let fileLimit = 512*1024*1024
    private static let totalLimit = 4*1024*1024*1024

    public init(url: URL) throws {
        let size = try url.resourceValues(forKeys:[.fileSizeKey]).fileSize ?? 0
        guard (22...Self.archiveLimit).contains(size) else { throw TSError.invalid("ZIP size outside supported bounds") }
        let data = try Data(contentsOf:url,options:.mappedIfSafe)
        func number(_ at: Int, _ count: Int = 4) throws -> Int { Int(try BinaryIO.integer(data,at,count)) }
        var end: Int?
        for position in stride(from:data.count-22,through:max(0,data.count-22-65535),by:-1) {
            if (try number(position)) == 0x06054b50, position+22+(try number(position+20,2)) == data.count {
                end = position; break
            }
        }
        guard let end else { throw TSError.invalid("ZIP end-of-central-directory missing or trailing bytes present") }
        let count = (try number(end+10,2)), centralSize = (try number(end+12)), centralStart = (try number(end+16))
        guard (try number(end+4,2)) == 0, (try number(end+6,2)) == 0, (try number(end+8,2)) == count,
              (1...10000).contains(count), centralStart != 0xffffffff, centralSize != 0xffffffff,
              centralStart <= end, centralSize == end-centralStart else {
            throw TSError.unsupported("ZIP64, empty, oversized or multi-disk archives are not supported")
        }
        var cursor = centralStart, entries = [Entry](), total = 0
        var paths = [String:Bool]()
        for _ in 0..<count {
            guard cursor <= end-46, (try number(cursor)) == 0x02014b50 else { throw TSError.invalid("Invalid ZIP central header") }
            let creator = (try number(cursor+4,2)), needed = (try number(cursor+6,2)), flags = (try number(cursor+8,2))
            let method = (try number(cursor+10,2)), crc = (try number(cursor+16))
            let compressed = (try number(cursor+20)), uncompressed = (try number(cursor+24))
            let nameLength = (try number(cursor+28,2)), extraLength = (try number(cursor+30,2)), commentLength = (try number(cursor+32,2))
            let attributes = (try number(cursor+38)), local = (try number(cursor+42))
            guard needed <= 20, flags & ~0x080e == 0, [0,8].contains(method), method == 8 || flags & 6 == 0,
                  (try number(cursor+34,2)) == 0, compressed <= Self.fileLimit, uncompressed <= Self.fileLimit,
                  (1...4096).contains(nameLength), nameLength+extraLength+commentLength <= end-cursor-46 else {
                throw TSError.unsupported("Unsupported ZIP flags, method, version, entry size or disk number")
            }
            let rawName = data.subdata(in:cursor+46..<cursor+46+nameLength)
            guard (flags & 0x0800 != 0 || rawName.allSatisfy({ $0 < 128 })),
                  let name = String(data:rawName,encoding:.utf8) else {
                throw TSError.unsupported("ZIP filenames must be ASCII or explicitly UTF-8")
            }
            let directory = name.hasSuffix("/"), mode = creator >> 8 == 3 ? (attributes >> 16) & 0xf000 : 0
            guard mode == 0 || (directory ? mode == 0x4000 : mode == 0x8000) else {
                throw TSError.invalid("ZIP symbolic links and non-regular files are forbidden")
            }
            let normalized = try Self.safeName(name,directory:directory)
            guard paths.updateValue(directory,forKey:normalized) == nil else { throw TSError.invalid("Duplicate/ambiguous ZIP filename") }
            try Self.validateExtra(data,range:cursor+46+nameLength..<cursor+46+nameLength+extraLength)
            guard uncompressed <= Self.totalLimit-total else { throw TSError.invalid("ZIP expansion exceeds total safety limit") }
            total += uncompressed
            guard local <= centralStart-30, (try number(local)) == 0x04034b50,
                  (try number(local+4,2)) == needed, (try number(local+6,2)) == flags, (try number(local+8,2)) == method else {
                throw TSError.invalid("ZIP local header does not match its central header")
            }
            let localName = (try number(local+26,2)), localExtra = (try number(local+28,2))
            guard localName == nameLength, localName+localExtra <= centralStart-local-30,
                  data.subdata(in:local+30..<local+30+localName) == rawName else { throw TSError.invalid("Inconsistent ZIP local filename") }
            try Self.validateExtra(data,range:local+30+localName..<local+30+localName+localExtra)
            let payloadStart = local+30+localName+localExtra
            guard compressed <= centralStart-payloadStart else { throw TSError.invalid("ZIP payload overlaps central directory") }
            let payloadEnd = payloadStart+compressed
            var recordEnd = payloadEnd
            if flags & 8 == 0 {
                guard (try number(local+14)) == crc, (try number(local+18)) == compressed, (try number(local+22)) == uncompressed else {
                    throw TSError.invalid("ZIP CRC or sizes disagree between headers")
                }
            } else {
                guard [0,crc].contains((try number(local+14))), [0,compressed].contains((try number(local+18))),
                      [0,uncompressed].contains((try number(local+22))), payloadEnd <= centralStart-12 else {
                    throw TSError.invalid("Invalid ZIP streaming header/descriptor")
                }
                let signed = (try number(payloadEnd)) == 0x08074b50
                let base = payloadEnd+(signed ? 4 : 0)
                guard base <= centralStart-12, (try number(base)) == crc,
                      (try number(base+4)) == compressed, (try number(base+8)) == uncompressed else {
                    throw TSError.invalid("ZIP data descriptor CRC/sizes do not match")
                }
                recordEnd = base+12
            }
            guard !directory || uncompressed == 0 else { throw TSError.invalid("ZIP directory has nonempty content") }
            if method == 0, compressed != uncompressed { throw TSError.invalid("Stored ZIP sizes disagree") }
            entries.append(Entry(name:name,directory:directory,method:method,flags:flags,crc:UInt32(crc),
                compressed:compressed,uncompressed:uncompressed,payload:payloadStart..<payloadEnd,record:local..<recordEnd))
            cursor += 46+nameLength+extraLength+commentLength
        }
        guard cursor == end else { throw TSError.invalid("ZIP central directory count/size mismatch") }
        let sorted = entries.sorted { $0.record.lowerBound < $1.record.lowerBound }
        guard sorted.first?.record.lowerBound == 0 else { throw TSError.unsupported("Self-extracting ZIP preambles are not supported") }
        for pair in zip(sorted,sorted.dropFirst()) {
            guard pair.0.record.upperBound <= pair.1.record.lowerBound else { throw TSError.invalid("Overlapping ZIP file records") }
        }
        for path in paths.keys {
            var parts = path.split(separator:"/").map(String.init)
            while parts.count > 1 {
                parts.removeLast()
                guard paths[parts.joined(separator:"/")] != false else { throw TSError.invalid("ZIP path is both a file and a directory") }
            }
        }
        self.data = data; self.entries = entries; self.uncompressedBytes = total; self.sha256 = SHA256.hex(data)
    }
    private static func safeName(_ name: String, directory: Bool) throws -> String {
        let value = directory ? String(name.dropLast()) : name
        try TaskManifest.validateRelativePath(value)
        guard !value.contains(":"), !value.unicodeScalars.contains(where: { $0.value < 32 || $0.value == 127 }) else {
            throw TSError.invalid("Unsafe ZIP path characters")
        }
        let pieces = value.split(separator:"/")
        guard pieces.allSatisfy({ !$0.hasSuffix(".") && !$0.hasSuffix(" ") }) else {
            throw TSError.invalid("Ambiguous ZIP path component")
        }
        return value.precomposedStringWithCanonicalMapping.lowercased()
    }
    private static func validateExtra(_ data: Data, range: Range<Int>) throws {
        var cursor = range.lowerBound
        while cursor < range.upperBound {
            guard cursor <= range.upperBound-4 else { throw TSError.invalid("Truncated ZIP extra field") }
            let type = try BinaryIO.integer(data,cursor,2), length = Int(try BinaryIO.integer(data,cursor+2,2))
            guard type != 1, length <= range.upperBound-cursor-4 else { throw TSError.unsupported("ZIP64 or malformed extra fields are not supported") }
            cursor += 4+length
        }
    }
    func extractTemporary() throws -> TemporaryDirectory {
        let storage = try TemporaryDirectory()
        for entry in entries {
            let target = storage.url.appendingPathComponent(entry.name).standardizedFileURL
            guard target.path.hasPrefix(storage.url.path+"/") else { throw TSError.invalid("ZIP path escapes destination") }
            let compressed = data.subdata(in:entry.payload)
            let decoded = entry.method == 0 ? compressed : try BinaryIO.inflateRaw(compressed,limit:max(1,entry.uncompressed))
            guard decoded.count == entry.uncompressed else { throw TSError.invalid("ZIP decompressed byte count mismatch") }
            let checksum = decoded.withUnsafeBytes { raw in
                crc32(0,raw.bindMemory(to:Bytef.self).baseAddress,uInt(raw.count))
            }
            guard UInt32(checksum) == entry.crc else { throw TSError.io("ZIP CRC-32 verification failed") }
            if entry.directory {
                try FileManager.default.createDirectory(at:target,withIntermediateDirectories:true)
            } else {
                try FileManager.default.createDirectory(at:target.deletingLastPathComponent(),withIntermediateDirectories:true)
                try decoded.write(to:target,options:.withoutOverwriting)
            }
        }
        return storage
    }
}

/// Keeps expanded archive files alive for DICOM-derived output references, then removes them.
final class DICOMInputDirectory {
    let url: URL
    let archive: ZIPArchive?
    private let temporary: TemporaryDirectory?
    init(path: URL) throws {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath:path.path,isDirectory:&isDirectory) else { throw TSError.io("DICOM input does not exist") }
        if isDirectory.boolValue { url = path; archive = nil; temporary = nil }
        else {
            let archive = try ZIPArchive(url:path)
            let temporary = try archive.extractTemporary()
            self.archive = archive; self.temporary = temporary; self.url = temporary.url
        }
    }
    var provenance: [String:Any]? {
        guard let archive else { return nil }
        return ["format":"dicom-zip","archive_sha256":archive.sha256,"archive_files":archive.fileCount,
                "expanded_bytes":archive.uncompressedBytes,"filename_included":false]
    }
}
