import Foundation

/// Deliberately bounded PS3.10 reader: classic CT/MR, native 8/16-bit pixels,
/// Explicit/Implicit VR Little Endian. It is not a general DICOM implementation.
public struct DICOMFile {
    let bytes: Data
    let ranges: [UInt32:Range<Int>]
    public let transferSyntax: String
    public let explicitVR: Bool
    public init(url: URL) throws {
        let size = try url.resourceValues(forKeys:[.fileSizeKey]).fileSize ?? 0
        guard size >= 132, size <= 512*1024*1024 else { throw TSError.invalid("DICOM file size outside supported range") }
        let data = try Data(contentsOf:url,options:.mappedIfSafe)
        guard data.count >= 132, Array(data[128..<132]) == [68,73,67,77] else {
            throw TSError.unsupported("DICOM input requires a Part 10 DICM header; raw datasets are not guessed")
        }
        var cursor = 132, fields = [UInt32:Range<Int>]()
        while cursor < data.count {
            let group = try Self.unsigned(data,cursor,2)
            if group != 2 { break }
            let item = try Self.element(data,&cursor,explicit:true)
            guard fields.updateValue(item.range,forKey:item.tag) == nil else { throw TSError.invalid("Duplicate DICOM meta tag") }
        }
        guard let syntaxRange = fields[0x00020010], let syntaxText = String(data:data.subdata(in:syntaxRange),encoding:.ascii) else {
            throw TSError.invalid("DICOM TransferSyntaxUID is required")
        }
        let syntax = syntaxText.trimmingCharacters(in:CharacterSet(charactersIn:" \0"))
        guard ["1.2.840.10008.1.2","1.2.840.10008.1.2.1"].contains(syntax) else {
            throw TSError.unsupported("Only native Explicit/Implicit VR Little Endian is implemented; compressed/deflated/big-endian DICOM rejected")
        }
        let explicit = syntax == "1.2.840.10008.1.2.1"
        var count = 0
        while cursor < data.count {
            count += 1
            guard count < 100000 else { throw TSError.invalid("Excessive DICOM element count") }
            let item = try Self.element(data,&cursor,explicit:explicit)
            guard fields.updateValue(item.range,forKey:item.tag) == nil else { throw TSError.invalid("Duplicate DICOM dataset tag") }
        }
        bytes = data; ranges = fields; transferSyntax = syntax; explicitVR = explicit
    }
    private static func element(_ data: Data, _ cursor: inout Int, explicit: Bool) throws -> (tag:UInt32,range:Range<Int>) {
        let group = try unsigned(data,cursor,2), element = try unsigned(data,cursor+2,2)
        guard group != 0xfffe else { throw TSError.unsupported("Unexpected DICOM sequence item at dataset level") }
        var length: Int, header: Int
        if explicit {
            guard cursor+8 <= data.count else { throw TSError.invalid("Truncated DICOM element") }
            let vr = String(decoding:data[cursor+4..<cursor+6],as:UTF8.self)
            let all: Set<String> = ["AE","AS","AT","CS","DA","DS","DT","FD","FL","IS","LO","LT","OB","OD","OF","OL","OV","OW","PN","SH","SL","SQ","SS","ST","SV","TM","UC","UI","UL","UN","UR","US","UT","UV"]
            guard all.contains(vr) else { throw TSError.invalid("Invalid Explicit VR DICOM element") }
            let long: Set<String> = ["OB","OD","OF","OL","OV","OW","SQ","SV","UC","UN","UR","UT","UV"]
            if long.contains(vr) {
                guard try unsigned(data,cursor+6,2) == 0 else { throw TSError.invalid("Nonzero DICOM reserved bytes") }
                header = 12; length = try unsigned(data,cursor+8,4)
            } else { header = 8; length = try unsigned(data,cursor+6,2) }
        } else { header = 8; length = try unsigned(data,cursor+4,4) }
        guard length != 0xffffffff else {
            throw TSError.unsupported("Undefined-length sequences/pixel encapsulation are not supported by this bounded reader")
        }
        guard length % 2 == 0, cursor <= data.count-header, length <= data.count-cursor-header else {
            throw TSError.invalid("Truncated or odd-length DICOM value")
        }
        let range = cursor+header..<cursor+header+length
        cursor = range.upperBound
        return (UInt32(group)<<16 | UInt32(element),range)
    }
    static func unsigned(_ data: Data, _ start: Int, _ count: Int) throws -> Int {
        guard start >= 0, count > 0, start <= data.count-count else { throw TSError.invalid("Truncated DICOM integer") }
        var value = 0
        for i in 0..<count { value |= Int(data[start+i]) << (8*i) }
        return value
    }
    public func string(_ tag: UInt32, default fallback: String? = nil) throws -> String {
        guard let range = ranges[tag] else {
            if let fallback { return fallback }
            throw TSError.invalid(String(format:"Required DICOM tag (%04X,%04X) missing",tag>>16,tag&65535))
        }
        guard range.count <= 4096, let value = String(data:bytes.subdata(in:range),encoding:.ascii) else {
            throw TSError.invalid("Unsupported non-ASCII/oversized DICOM numeric or identity value")
        }
        let text = value.trimmingCharacters(in:CharacterSet(charactersIn:" \0\r\n"))
        guard !text.isEmpty else {
            if let fallback { return fallback }; throw TSError.invalid("Required DICOM value is empty")
        }
        return text
    }
    public func integers(_ tag: UInt32) throws -> Int {
        guard let range = ranges[tag], range.count == 2 else { throw TSError.invalid("Missing/invalid DICOM US value") }
        return try Self.unsigned(bytes,range.lowerBound,2)
    }
    public func decimals(_ tag: UInt32, count: Int, default fallback: String? = nil) throws -> [Double] {
        let parts = try string(tag,default:fallback).split(separator:"\\",omittingEmptySubsequences:false)
        let values = parts.compactMap { Double($0.trimmingCharacters(in:.whitespaces)) }
        guard parts.count == count, values.count == count, values.allSatisfy(\.isFinite) else { throw TSError.invalid("Invalid DICOM decimal value multiplicity/number") }
        return values
    }
}
