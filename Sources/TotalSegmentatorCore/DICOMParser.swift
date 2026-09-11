import Foundation

/// Structural parser for the supported transfer syntaxes. Nested values never replace top-level geometry.
struct DICOMParser {
    struct Element {
        let tag: UInt32
        let vr: String
        let range: Range<Int>
        let fragments: [Range<Int>]?
    }
    let data: Data
    var budget = 100000
    private mutating func consume(_ depth: Int) throws {
        budget -= 1
        guard budget >= 0, depth <= 32 else { throw TSError.invalid("DICOM nesting/element budget exceeded") }
    }
    func integer(_ offset: Int, _ count: Int, _ little: Bool) throws -> Int {
        Int(try BinaryIO.integer(data,offset,count,littleEndian:little))
    }
    func tag(_ offset: Int, _ little: Bool) throws -> UInt32 {
        try UInt32(integer(offset,2,little)) << 16 | UInt32(integer(offset+2,2,little))
    }
    mutating func element(_ cursor: inout Int, explicit: Bool, little: Bool, depth: Int = 0,
                          encapsulation: Bool = false) throws -> Element {
        try consume(depth)
        let key = try tag(cursor,little)
        guard key >> 16 != 0xfffe else { throw TSError.invalid("Unexpected DICOM item/delimiter at dataset level") }
        let length: Int, header: Int, vr: String
        if explicit {
            guard cursor+8 <= data.count else { throw TSError.invalid("Truncated DICOM element") }
            vr = String(decoding:data[cursor+4..<cursor+6],as:UTF8.self)
            let all: Set<String> = ["AE","AS","AT","CS","DA","DS","DT","FD","FL","IS","LO","LT","OB","OD","OF","OL","OV","OW","PN","SH","SL","SQ","SS","ST","SV","TM","UC","UI","UL","UN","UR","US","UT","UV"]
            guard all.contains(vr) else { throw TSError.invalid("Invalid Explicit VR DICOM element") }
            let long: Set<String> = ["OB","OD","OF","OL","OV","OW","SQ","SV","UC","UN","UR","UT","UV"]
            if long.contains(vr) {
                guard try integer(cursor+6,2,little) == 0 else { throw TSError.invalid("Nonzero DICOM reserved bytes") }
                header = 12; length = try integer(cursor+8,4,little)
            } else { header = 8; length = try integer(cursor+6,2,little) }
        } else { vr = ""; header = 8; length = try integer(cursor+4,4,little) }
        let start = cursor+header
        guard start <= data.count else { throw TSError.invalid("Truncated DICOM element header") }
        if length == 0xffffffff {
            cursor = start
            if key == 0x7fe00010 {
                guard encapsulation, explicit, ["OB","OW"].contains(vr) else { throw TSError.unsupported("Unexpected encapsulated PixelData") }
                let (end,fragments) = try fragmentSequence(&cursor,little:little,depth:depth+1)
                return Element(tag:key,vr:vr,range:start..<end,fragments:fragments)
            }
            guard !explicit || vr == "SQ" || vr == "UN" else { throw TSError.invalid("Undefined length is only allowed for SQ/UN or encapsulated pixels") }
            let end = try sequence(&cursor,end:nil,explicit:vr == "UN" ? false : explicit,
                little:vr == "UN" ? true : little,depth:depth+1,encapsulation:encapsulation)
            return Element(tag:key,vr:vr,range:start..<end,fragments:nil)
        }
        guard length % 2 == 0, length <= data.count-start else { throw TSError.invalid("Truncated or odd-length DICOM value") }
        let end = start+length
        if vr == "SQ" {
            cursor = start
            _ = try sequence(&cursor,end:end,explicit:explicit,little:little,depth:depth+1,encapsulation:encapsulation)
        } else { cursor = end }
        return Element(tag:key,vr:vr,range:start..<end,fragments:nil)
    }
    private mutating func fragmentSequence(_ cursor: inout Int, little: Bool, depth: Int) throws -> (Int,[Range<Int>]) {
        var fragments = [Range<Int>]()
        while cursor < data.count {
            try consume(depth)
            let key = try tag(cursor,little), length = try integer(cursor+4,4,little)
            if key == 0xfffee0dd {
                guard length == 0, !fragments.isEmpty else { throw TSError.invalid("Invalid empty encapsulated PixelData/delimiter") }
                let end = cursor; cursor += 8; return (end,fragments)
            }
            guard key == 0xfffee000, length != 0xffffffff, length % 2 == 0,
                  cursor+8 <= data.count, length <= data.count-cursor-8 else { throw TSError.invalid("Invalid DICOM pixel fragment") }
            fragments.append(cursor+8..<cursor+8+length); cursor += 8+length
        }
        throw TSError.invalid("Missing encapsulated PixelData sequence delimiter")
    }
    private mutating func sequence(_ cursor: inout Int, end: Int?, explicit: Bool, little: Bool,
                                   depth: Int, encapsulation: Bool) throws -> Int {
        let limit = end ?? data.count
        while cursor < limit {
            try consume(depth)
            let key = try tag(cursor,little), length = try integer(cursor+4,4,little)
            if key == 0xfffee0dd {
                guard end == nil, length == 0 else { throw TSError.invalid("Unexpected/nonzero DICOM sequence delimiter") }
                let result = cursor; cursor += 8; return result
            }
            guard key == 0xfffee000, cursor+8 <= limit else { throw TSError.invalid("DICOM sequence must contain items") }
            cursor += 8
            let itemEnd: Int?
            if length == 0xffffffff { itemEnd = nil }
            else {
                guard length % 2 == 0, length <= limit-cursor else { throw TSError.invalid("Invalid DICOM item length") }
                itemEnd = cursor+length
            }
            var foundDelimiter = false
            while cursor < (itemEnd ?? limit) {
                if try tag(cursor,little) == 0xfffee00d {
                    guard itemEnd == nil, try integer(cursor+4,4,little) == 0 else { throw TSError.invalid("Unexpected/nonzero DICOM item delimiter") }
                    cursor += 8; foundDelimiter = true; break
                }
                _ = try element(&cursor,explicit:explicit,little:little,depth:depth+1,encapsulation:encapsulation)
                guard cursor <= (itemEnd ?? limit) else { throw TSError.invalid("DICOM nested element exceeds item boundary") }
            }
            guard itemEnd != nil || foundDelimiter else { throw TSError.invalid("Missing DICOM item delimiter") }
        }
        guard let end, cursor == end else { throw TSError.invalid("Missing DICOM sequence delimiter") }
        return end
    }
}
