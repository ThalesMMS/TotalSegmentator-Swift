// Native Explicit VR Little Endian Part 10 encoding. See docs/DICOM_EXPORT.md.
import Foundation

public struct DICOMElement {
    public let tag: UInt32
    public let vr: String
    public let value: Data
    public init(_ tag: UInt32, _ vr: String, _ value: Data) {
        self.tag = tag; self.vr = vr; self.value = value
    }
}

public enum DICOMWriter {
    static let longVR: Set<String> = ["OB","OD","OF","OL","OV","OW","SQ","SV","UC","UN","UR","UT","UV"]
    static let allVR: Set<String> = longVR.union(["AE","AS","AT","CS","DA","DS","DT","FD","FL","IS","LO","LT","PN","SH","SL","SS","ST","TM","UI","UL","US"])
    public static func text(_ tag: UInt32, _ vr: String, _ text: String) throws -> DICOMElement {
        guard allVR.contains(vr), !text.contains("\0") else { throw TSError.invalid("Invalid DICOM string/VR") }
        let limits = ["AE":16,"AS":4,"CS":16,"DA":8,"DS":16,"DT":26,"IS":12,"LO":64,"PN":64,"SH":16,"TM":16,"UI":64]
        if let maximum = limits[vr] {
            let components = text.split(separator:"\\",omittingEmptySubsequences:false)
            guard components.allSatisfy({ $0.count <= maximum }) else { throw TSError.invalid("DICOM \(vr) string exceeds value length") }
        }
        if vr == "UI" && !text.isEmpty { try validateUID(text) }
        if ["CS","DA","DS","DT","IS","TM","UI","AS","AE"].contains(vr), !text.utf8.allSatisfy({ $0 < 128 }) {
            throw TSError.invalid("DICOM \(vr) must use ASCII")
        }
        return DICOMElement(tag,vr,Data(text.utf8))
    }
    public static func validateUID(_ uid: String) throws {
        let pieces = uid.split(separator:".",omittingEmptySubsequences:false)
        guard uid.utf8.count <= 64, pieces.count >= 2,
              pieces.allSatisfy({ !$0.isEmpty && $0.utf8.allSatisfy({ $0 >= 48 && $0 <= 57 }) && ($0.count == 1 || !$0.hasPrefix("0")) }) else {
            throw TSError.invalid("Invalid DICOM UID")
        }
    }
    public static func us(_ tag: UInt32, _ values: [Int]) throws -> DICOMElement {
        guard !values.isEmpty, values.allSatisfy({ (0...65535).contains($0) }) else { throw TSError.invalid("DICOM US out of range") }
        var data = Data(repeating:0,count:values.count*2)
        for (i,x) in values.enumerated() { BinaryIO.put(UInt64(x),in:&data,at:i*2,bytes:2) }
        return DICOMElement(tag,"US",data)
    }
    public static func ul(_ tag: UInt32, _ values: [Int]) throws -> DICOMElement {
        guard !values.isEmpty, values.allSatisfy({ $0 >= 0 && UInt64($0) <= UInt64(UInt32.max) }) else { throw TSError.invalid("DICOM UL out of range") }
        var data = Data(repeating:0,count:values.count*4)
        for (i,x) in values.enumerated() { BinaryIO.put(UInt64(x),in:&data,at:i*4,bytes:4) }
        return DICOMElement(tag,"UL",data)
    }
    public static func at(_ tag: UInt32, _ value: UInt32) -> DICOMElement {
        var data = Data(repeating:0,count:4)
        BinaryIO.put(UInt64(value>>16),in:&data,at:0,bytes:2)
        BinaryIO.put(UInt64(value&65535),in:&data,at:2,bytes:2)
        return DICOMElement(tag,"AT",data)
    }
    public static func decimal(_ value: Double) throws -> String {
        guard value.isFinite else { throw TSError.invalid("Nonfinite DICOM DS value") }
        // DS permits at most 16 bytes per component. Locale must not introduce commas.
        for precision in stride(from:14,through:1,by:-1) {
            let text = String(format:"%.*g",locale:Locale(identifier:"en_US_POSIX"),precision,value == 0 ? 0 : value)
            if text.utf8.count <= 16 { return text }
        }
        throw TSError.invalid("Value cannot be represented by DICOM DS")
    }
    public static func ds(_ tag: UInt32, _ values: [Double], allowUN: Bool = false) throws -> DICOMElement {
        let text = try values.map(decimal).joined(separator:"\\")
        if text.utf8.count > 65534 && allowUN {
            var bytes = Data(text.utf8); if bytes.count%2 == 1 { bytes.append(32) }
            return DICOMElement(tag,"UN",bytes)
        }
        return try self.text(tag,"DS",text)
    }
    public static func sequence(_ tag: UInt32, _ items: [[DICOMElement]]) throws -> DICOMElement {
        var data = Data()
        for item in items {
            let body = try dataset(item)
            guard body.count < Int(UInt32.max) else { throw TSError.invalid("DICOM item too large") }
            var header = Data(repeating:0,count:8)
            BinaryIO.put(0xfffe,in:&header,at:0,bytes:2); BinaryIO.put(0xe000,in:&header,at:2,bytes:2)
            BinaryIO.put(UInt64(body.count),in:&header,at:4,bytes:4)
            data.append(header); data.append(body)
        }
        return DICOMElement(tag,"SQ",data)
    }
    public static func dataset(_ elements: [DICOMElement]) throws -> Data {
        guard Set(elements.map(\.tag)).count == elements.count else { throw TSError.invalid("Duplicate DICOM output tag") }
        var result = Data()
        for item in elements.sorted(by:{ $0.tag < $1.tag }) {
            guard allVR.contains(item.vr), item.tag>>16 != 0xfffe else { throw TSError.invalid("Invalid output DICOM element") }
            var data = item.value
            if data.count%2 != 0 { data.append(["UI","OB","OD","OF","OL","OV","OW","UN"].contains(item.vr) ? 0 : 32) }
            let long = longVR.contains(item.vr)
            guard data.count < Int(UInt32.max), long || data.count <= 65534 else { throw TSError.invalid("DICOM element exceeds Explicit VR length") }
            var header = Data(repeating:0,count:long ? 12 : 8)
            BinaryIO.put(UInt64(item.tag>>16),in:&header,at:0,bytes:2)
            BinaryIO.put(UInt64(item.tag&65535),in:&header,at:2,bytes:2)
            header.replaceSubrange(4..<6,with:Array(item.vr.utf8))
            BinaryIO.put(UInt64(data.count),in:&header,at:long ? 8 : 6,bytes:long ? 4 : 2)
            result.append(header); result.append(data)
        }
        return result
    }
    /// UUID-derived 2.25 UID without losing 128-bit precision through floating point.
    public static func uid() -> String {
        let raw = UUID().uuid
        let bytes = withUnsafeBytes(of:raw) { Array($0) }
        var digits = [0]
        for byte in bytes {
            var carry = Int(byte)
            for i in 0..<digits.count { let n = digits[i]*256+carry; digits[i] = n%10; carry = n/10 }
            while carry > 0 { digits.append(carry%10); carry /= 10 }
        }
        return "2.25."+digits.reversed().map(String.init).joined()
    }
    public static func part10(_ elements: [DICOMElement], sopClass: String, instance: String) throws -> Data {
        let meta = try dataset([
            DICOMElement(0x00020001,"OB",Data([0,1])), text(0x00020002,"UI",sopClass),
            text(0x00020003,"UI",instance), text(0x00020010,"UI","1.2.840.10008.1.2.1"),
            text(0x00020012,"UI","2.25.211446410859413230123966145928865466457"),
            text(0x00020013,"SH","TSSWIFT_030")])
        var result = Data(repeating:0,count:128); result.append(Data("DICM".utf8))
        result.append(try dataset([ul(0x00020000,[meta.count])]))
        result.append(meta); result.append(try dataset(elements)); return result
    }
    public static func writeNew(_ data: Data, to url: URL) throws {
        // Foundation withoutOverwriting uses exclusive creation; never truncates an existing destination.
        try FileManager.default.createDirectory(at:url.deletingLastPathComponent(),withIntermediateDirectories:true)
        do { try data.write(to:url,options:.withoutOverwriting) }
        catch { throw TSError.io("Could not exclusively create DICOM output: \(error)") }
    }
}
