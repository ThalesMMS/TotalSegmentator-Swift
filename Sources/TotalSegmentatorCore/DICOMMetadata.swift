import Foundation

public struct DICOMCode {
    public var value: String
    public var scheme: String
    public var meaning: String
    public init(value: String, scheme: String, meaning: String) throws {
        guard !value.isEmpty, !scheme.isEmpty, !meaning.isEmpty, !value.contains("\\"), !scheme.contains("\\"), !meaning.contains("\\") else {
            throw TSError.invalid("DICOM code must have nonempty single-valued value/scheme/meaning")
        }
        _ = try DICOMWriter.text(0x00080100,"SH",value)
        _ = try DICOMWriter.text(0x00080102,"SH",scheme)
        _ = try DICOMWriter.text(0x00080104,"LO",meaning)
        self.value = value; self.scheme = scheme; self.meaning = meaning
    }
    public func elements() throws -> [DICOMElement] {
        try [DICOMWriter.text(0x00080100,"SH",value),DICOMWriter.text(0x00080102,"SH",scheme),DICOMWriter.text(0x00080104,"LO",meaning)]
    }
}
public struct DICOMLabel {
    public let index: Int
    public let name: String
    public let color: [Int]
    public let category: DICOMCode
    public let property: DICOMCode
    public init(index: Int, name: String, color: [Int]? = nil, category: DICOMCode? = nil, property: DICOMCode? = nil) throws {
        guard (1...65535).contains(index), !name.isEmpty, !name.contains("\\"), !name.contains("\0"), name.count <= 64 else { throw TSError.invalid("Invalid DICOM label ID/name") }
        if let color { guard color.count == 3, color.allSatisfy({ (0...255).contains($0) }) else { throw TSError.invalid("DICOM display color must be three uint8 values") } }
        self.index = index; self.name = name; self.color = color ?? DICOMMetadata.color(index:index,name:name)
        // No invented SNOMED mappings: absent terminology uses an explicit local coding scheme.
        self.category = try category ?? DICOMCode(value:"SEGMENT",scheme:"99TSSWIFT",meaning:"Segmented structure")
        self.property = try property ?? DICOMCode(value:"L\(index)",scheme:"99TSSWIFT",meaning:name)
    }
}
public enum DICOMMetadata {
    public static let palette = [[230,25,75],[60,180,75],[255,225,25],[67,99,216],[245,130,49],[145,30,180],[70,240,240],[240,50,230],[188,246,12],[250,190,212],[0,128,128],[220,190,255],[154,99,36],[255,250,200],[128,0,0],[170,255,195],[128,128,0],[255,216,177],[0,0,117],[128,128,128]]
    public static func color(index: Int, name: String) -> [Int] {
        if (1...palette.count).contains(index) { return palette[index-1] }
        let digest = SHA256.hex(Data("\(index):\(name)".utf8))
        let bytes = stride(from:0,to:8,by:2).map { UInt8(digest.dropFirst($0).prefix(2),radix:16)! }
        let h = Double(Int(bytes[0])*256+Int(bytes[1]))/65535, s = 0.65+Double(bytes[2])/255*0.25, v = 0.82+Double(bytes[3])/255*0.15
        let sector = Int(h*6), f = h*6-Double(sector), p = v*(1-s), q = v*(1-f*s), t = v*(1-(1-f)*s)
        let values = [[v,t,p],[q,v,p],[p,v,t],[p,q,v],[t,p,v],[v,p,q]][sector%6]
        return values.map { Int(($0*255).rounded(.toNearestOrEven)) }
    }
    /// sRGB -> D50 PCS Lab (Bradford-adapted matrix); DICOM unsigned Lab encoding.
    public static func cielab(_ rgb: [Int]) -> [Int] {
        let linear: [Double] = rgb.map { byte in
            let x = Double(byte)/255.0
            return x <= 0.04045 ? x/12.92 : pow((x+0.055)/1.055,2.4)
        }
        let r = linear[0], g = linear[1], b = linear[2]
        let xyz: [Double] = [(0.4360747*r+0.3850649*g+0.1430804*b)/0.96422,
                   0.2225045*r+0.7168786*g+0.0606169*b,
                   (0.0139322*r+0.0971045*g+0.7141733*b)/0.82521]
        let f: [Double] = xyz.map { x in
            if x > 216.0/24389.0 { return pow(x,1.0/3.0) }
            return (903.2962962962963*x+16.0)/116.0
        }
        let lab: [Double] = [(116.0*f[1]-16.0)/100.0,(500.0*(f[0]-f[1])+128.0)/255.0,(200.0*(f[1]-f[2])+128.0)/255.0]
        return lab.map { Int((min(1,max(0,$0))*65535).rounded(.toNearestOrEven)) }
    }
    static func dateAndTime() -> (String,String) {
        let now = Date(), format = DateFormatter(); format.locale = Locale(identifier:"en_US_POSIX"); format.timeZone = TimeZone(secondsFromGMT:0)
        format.dateFormat = "yyyyMMdd"; let date = format.string(from:now)
        format.dateFormat = "HHmmss.SSSSSS"; return (date,format.string(from:now))
    }
    public static func common(_ reference: DICOMReferenceSlice, sopClass: String, instance: String, series: String, modality: String) throws -> [DICOMElement] {
        let (date,time) = dateAndTime()
        var fields = try [DICOMWriter.text(0x00080005,"CS","ISO_IR 192"),DICOMWriter.text(0x00080016,"UI",sopClass),
            DICOMWriter.text(0x00080018,"UI",instance),DICOMWriter.text(0x00080012,"DA",date),DICOMWriter.text(0x00080013,"TM",time),
            DICOMWriter.text(0x00080021,"DA",date),DICOMWriter.text(0x00080031,"TM",time),DICOMWriter.text(0x00080060,"CS",modality),
            DICOMWriter.text(0x00080070,"LO","TotalSegmentator Swift experimental"),DICOMWriter.text(0x00081090,"LO","Native CPU backend"),
            DICOMWriter.text(0x00181000,"LO","NOT_CLINICALLY_VALIDATED"),DICOMWriter.text(0x00181020,"LO","0.3"),
            DICOMWriter.text(0x0020000d,"UI",reference.study),DICOMWriter.text(0x0020000e,"UI",series),
            DICOMWriter.text(0x00200011,"IS","9001"),DICOMWriter.text(0x00200013,"IS","1"),
            DICOMWriter.text(0x00200052,"UI",reference.frame),DICOMWriter.text(0x00201040,"LO","")]
        let copied: [(UInt32,String)] = [(0x00100010,"PN"),(0x00100020,"LO"),(0x00100030,"DA"),(0x00100040,"CS"),
            (0x00080020,"DA"),(0x00080030,"TM"),(0x00080050,"SH"),(0x00080090,"PN"),(0x00200010,"SH")]
        for (tag,vr) in copied { fields.append(try DICOMWriter.text(tag,vr,reference.file.textAttribute(tag))) }
        // Source times retain their source semantics; do not set a dataset-wide UTC offset for copied study time.
        return fields
    }
}
