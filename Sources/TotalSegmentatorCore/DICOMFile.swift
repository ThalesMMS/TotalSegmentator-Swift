import Foundation

/// Deliberately bounded PS3.10 reader: classic CT/MR, native 8/16-bit pixels,
/// Explicit/Implicit LE, Explicit BE, Deflated Explicit LE and monochrome RLE Lossless. It is not a general DICOM implementation.
public struct DICOMFile {
    let bytes: Data
    let ranges: [UInt32:Range<Int>]
    public let transferSyntax: String
    public let explicitVR: Bool
    public let littleEndian: Bool
    let fragments: [Range<Int>]?
    public init(url: URL) throws {
        let size = try url.resourceValues(forKeys:[.fileSizeKey]).fileSize ?? 0
        guard size >= 132, size <= 512*1024*1024 else { throw TSError.invalid("DICOM file size outside supported range") }
        var data = try Data(contentsOf:url,options:.mappedIfSafe)
        guard data.count >= 132, Array(data[128..<132]) == [68,73,67,77] else {
            throw TSError.unsupported("DICOM input requires a Part 10 DICM header; raw datasets are not guessed")
        }
        var cursor = 132, fields = [UInt32:Range<Int>]()
        var parser = DICOMParser(data:data)
        while cursor < data.count {
            let group = try Self.unsigned(data,cursor,2)
            if group != 2 { break }
            let item = try parser.element(&cursor,explicit:true,little:true)
            guard fields.updateValue(item.range,forKey:item.tag) == nil else { throw TSError.invalid("Duplicate DICOM meta tag") }
        }
        guard let syntaxRange = fields[0x00020010], let syntaxText = String(data:data.subdata(in:syntaxRange),encoding:.ascii) else {
            throw TSError.invalid("DICOM TransferSyntaxUID is required")
        }
        let syntax = syntaxText.trimmingCharacters(in:CharacterSet(charactersIn:" \0"))
        let supported = ["1.2.840.10008.1.2","1.2.840.10008.1.2.1","1.2.840.10008.1.2.2",
                         "1.2.840.10008.1.2.1.99","1.2.840.10008.1.2.5"]
        guard supported.contains(syntax) else { throw TSError.unsupported("DICOM transfer syntax not implemented: \(syntax)") }
        let explicit = syntax != "1.2.840.10008.1.2", little = syntax != "1.2.840.10008.1.2.2"
        if syntax == "1.2.840.10008.1.2.1.99" {
            let decoded = try BinaryIO.inflateRaw(Data(data[cursor...]),limit:512*1024*1024,allowNullPadding:true)
            data = Data(data[..<cursor])+decoded
            parser = DICOMParser(data:data)
        }
        var pixelFragments: [Range<Int>]?
        while cursor < data.count {
            let item = try parser.element(&cursor,explicit:explicit,little:little,encapsulation:syntax == "1.2.840.10008.1.2.5")
            guard fields.updateValue(item.range,forKey:item.tag) == nil else { throw TSError.invalid("Duplicate DICOM dataset tag") }
            if item.tag == 0x7fe00010 { pixelFragments = item.fragments }
        }
        if syntax == "1.2.840.10008.1.2.5", fields[0x7fe00010] != nil, pixelFragments == nil {
            throw TSError.invalid("RLE transfer syntax requires encapsulated PixelData")
        }
        bytes = data; ranges = fields; transferSyntax = syntax; explicitVR = explicit
        littleEndian = little; fragments = pixelFragments
    }
    public func pixelData(count: Int, columns: Int, allocated: Int) throws -> (Data,Bool) {
        guard let range = ranges[0x7fe00010] else { throw TSError.invalid("DICOM PixelData missing") }
        if let fragments {
            guard transferSyntax == "1.2.840.10008.1.2.5", fragments.count == 2 else {
                throw TSError.unsupported("Classic RLE input requires one frame in one fragment")
            }
            let offsets = fragments[0]
            guard try offsets.isEmpty || (offsets.count == 4 && BinaryIO.integer(bytes,offsets.lowerBound,4) == 0) else {
                throw TSError.invalid("Invalid single-frame RLE basic offset table")
            }
            let pixels = try DICOMRLE.decode(bytes.subdata(in:fragments[1]),pixels:count,columns:columns,allocated:allocated)
            return (pixels,true)
        }
        let length = count*(allocated/8)
        guard range.count == length+(length%2) else { throw TSError.invalid("DICOM PixelData byte count does not match matrix") }
        if length%2 == 1, bytes[range.upperBound-1] != 0 { throw TSError.invalid("Nonzero DICOM PixelData padding byte") }
        return (bytes.subdata(in:range.lowerBound..<range.lowerBound+length),littleEndian)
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
        return Int(try BinaryIO.integer(bytes,range.lowerBound,2,littleEndian:tag >> 16 == 2 ? true : littleEndian))
    }
    public func decimals(_ tag: UInt32, count: Int, default fallback: String? = nil) throws -> [Double] {
        let parts = try string(tag,default:fallback).split(separator:"\\",omittingEmptySubsequences:false)
        let values = parts.compactMap { Double($0.trimmingCharacters(in:.whitespaces)) }
        guard parts.count == count, values.count == count, values.allSatisfy(\.isFinite) else { throw TSError.invalid("Invalid DICOM decimal value multiplicity/number") }
        return values
    }
}
