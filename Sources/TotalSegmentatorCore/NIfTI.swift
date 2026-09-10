import Foundation
#if canImport(FoundationXML)
import FoundationXML
#endif

public enum NIfTI {
    public static func read(_ url: URL) throws -> Volume { try decode(BinaryIO.read(url)) }
    public static func decode(_ bytes: Data) throws -> Volume {
        let data = bytes.starts(with: [0x1f,0x8b]) ? try BinaryIO.gunzip(bytes) : bytes
        guard data.count >= 352 else { throw TSError.io("Truncated NIfTI-1 header") }
        let little = try BinaryIO.integer(data,0,4) == 348
        guard try little || BinaryIO.integer(data,0,4,littleEndian:false) == 348 else {
            throw TSError.unsupported("Only single-file NIfTI-1 (.nii/.nii.gz) is supported")
        }
        guard Array(data[344..<347]) == [110,43,49] else { throw TSError.unsupported("NIfTI pair/Analyze format") }
        func uint(_ offset: Int, _ size: Int = 2) throws -> UInt64 { try BinaryIO.integer(data,offset,size,littleEndian:little) }
        func float(_ offset: Int) throws -> Double { try BinaryIO.float(data,offset,littleEndian:little) }
        let rank = Int(try uint(40))
        guard (1...7).contains(rank) else { throw TSError.io("Invalid NIfTI dimension count") }
        let shape = try (0..<rank).map { Int(try uint(42 + $0*2)) }
        let count = try checkedCount(shape)
        let code = Int(try uint(70)); let bitpix = Int(try uint(72))
        let widths = [2:1,4:2,8:4,16:4,64:8,256:1,512:2,768:4,1024:8,1280:8]
        guard let width = widths[code], bitpix == width*8 else { throw TSError.unsupported("NIfTI datatype \(code)/bitpix \(bitpix)") }
        let rawOffset = try float(108)
        guard rawOffset.isFinite, rawOffset >= 352, rawOffset < Double(Int.max), rawOffset.rounded() == rawOffset else {
            throw TSError.io("Invalid NIfTI voxel offset")
        }
        let offset = Int(rawOffset)
        guard offset <= data.count, count <= (data.count-offset)/width else { throw TSError.io("Truncated NIfTI pixel data") }
        var slope = try float(112); var intercept = try float(116)
        if slope == 0 || !slope.isFinite { slope = 1; intercept = 0 }
        if !intercept.isFinite { intercept = 0 }
        var tensor = try Tensor(shape: shape)
        var fStrides = [Int](repeating: 1, count: rank)
        if rank > 1 { for i in 1..<rank { fStrides[i] = fStrides[i-1] * shape[i-1] } }
        for cIndex in 0..<count {
            let coords = tensor.index(cIndex)
            let fIndex = zip(coords,fStrides).reduce(0) { $0 + $1.0 * $1.1 }
            let raw = try uint(offset + fIndex*width,width)
            let value: Double
            switch code {
            case 2: value = Double(raw)
            case 4: value = Double(Int16(bitPattern: UInt16(raw)))
            case 8: value = Double(Int32(bitPattern: UInt32(raw)))
            case 16: value = Double(Float(bitPattern: UInt32(raw)))
            case 64: value = Double(bitPattern: raw)
            case 256: value = Double(Int8(bitPattern: UInt8(raw)))
            case 512,768,1280: value = Double(raw)
            case 1024: value = Double(Int64(bitPattern: raw))
            default: throw TSError.unsupported("NIfTI scalar type")
            }
            tensor.values[cIndex] = value * slope + intercept
        }
        var affine = Affine.identity
        let sform = try uint(254); let qform = try uint(252)
        if sform > 0 {
            for row in 0..<3 { for col in 0..<4 { affine[row,col] = try float(280+row*16+col*4) } }
        } else if qform > 0 {
            var b = try float(256), c = try float(260), d = try float(264)
            let sum = b*b+c*c+d*d
            let a: Double
            if sum > 1 {
                let norm = sqrt(sum); b /= norm; c /= norm; d /= norm; a = 0
            } else { a = sqrt(max(0,1-sum)) }
            let rotation = [a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c),
                            2*(b*c+a*d), a*a+c*c-b*b-d*d, 2*(c*d-a*b),
                            2*(b*d-a*c), 2*(c*d+a*b), a*a+d*d-c*c-b*b]
            let qfac = try float(76) < 0 ? -1.0 : 1.0
            let pixdim = try (0..<3).map { max(abs(try float(80+$0*4)),1e-12) * ($0 == 2 ? qfac : 1) }
            for row in 0..<3 {
                for col in 0..<3 { affine[row,col] = rotation[row*3+col] * pixdim[col] }
                affine[row,3] = try float(268+row*4)
            }
        } else {
            // Match nibabel's Analyze-compatible centered LAS fallback.
            for axis in 0..<3 {
                let spacing = abs(try float(80+axis*4))
                affine[axis,axis] = (spacing > 0 ? spacing : 1) * (axis == 0 ? -1 : 1)
                affine[axis,3] = -Double((axis < shape.count ? shape[axis] : 1)-1) / 2 * affine[axis,axis]
            }
        }
        affine = try Affine(affine.values)
        var labels = [Int:String]()
        if data[348] != 0 {
            var extensionOffset = 352
            while extensionOffset + 8 <= offset {
                let size = Int(try uint(extensionOffset,4))
                let code = Int(try uint(extensionOffset+4,4))
                guard size >= 8, size % 16 == 0, size <= offset-extensionOffset else { throw TSError.io("Invalid NIfTI extension") }
                if code == 0 || code == 6 {
                    let content = Data(data[(extensionOffset+8)..<(extensionOffset+size)].prefix { $0 != 0 })
                    let parser = XMLParser(data: content)
                    let delegate = LabelXMLDelegate(); parser.delegate = delegate
                    if parser.parse() { labels.merge(delegate.labels) { _,new in new } }
                }
                extensionOffset += size
            }
        }
        return Volume(data: tensor, affine: affine, labels: labels)
    }
    public static func encode(_ volume: Volume, datatype: String = "float32") throws -> Data {
        let types = ["uint8":(2,1),"int16":(4,2),"int32":(8,4),"float32":(16,4),"float64":(64,8),"int8":(256,1),"uint16":(512,2),"uint32":(768,4)]
        guard let (code,width) = types[datatype], volume.data.shape.allSatisfy({ $0 <= 32767 }) else {
            throw TSError.invalid("Unsupported datatype or dimensions exceed NIfTI-1 int16 range")
        }
        var extensionData = Data()
        if !volume.labels.isEmpty {
            let xml = labelXML(volume.labels)
            let size = ((xml.count+8+15)/16)*16
            extensionData = Data(repeating: 0, count: size)
            BinaryIO.put(UInt64(size),in:&extensionData,at:0,bytes:4)
            BinaryIO.put(0,in:&extensionData,at:4,bytes:4)
            extensionData.replaceSubrange(8..<(8+xml.count),with:xml)
        }
        let offset = 352 + extensionData.count
        var header = Data(repeating: 0, count: 352)
        BinaryIO.put(348,in:&header,at:0,bytes:4)
        BinaryIO.put(UInt64(volume.data.rank),in:&header,at:40,bytes:2)
        for axis in 0..<7 { BinaryIO.put(UInt64(axis < volume.data.rank ? volume.data.shape[axis] : 1),in:&header,at:42+axis*2,bytes:2) }
        BinaryIO.put(UInt64(code),in:&header,at:70,bytes:2)
        BinaryIO.put(UInt64(width*8),in:&header,at:72,bytes:2)
        BinaryIO.putFloat(1,in:&header,at:76)
        for axis in 0..<7 { BinaryIO.putFloat(axis < 3 ? volume.affine.spacing[axis] : 1,in:&header,at:80+axis*4) }
        BinaryIO.putFloat(Double(offset),in:&header,at:108)
        BinaryIO.putFloat(1,in:&header,at:112)
        header[123] = 2 // millimeters
        BinaryIO.put(1,in:&header,at:254,bytes:2)
        for row in 0..<3 { for col in 0..<4 { BinaryIO.putFloat(volume.affine[row,col],in:&header,at:280+row*16+col*4) } }
        header.replaceSubrange(344..<348,with:[110,43,49,0])
        if !extensionData.isEmpty { header[348] = 1 }
        var voxels = Data(repeating: 0, count: volume.data.count*width)
        var fStrides = [Int](repeating: 1,count:volume.data.rank)
        if volume.data.rank > 1 { for axis in 1..<volume.data.rank { fStrides[axis] = fStrides[axis-1]*volume.data.shape[axis-1] } }
        for source in 0..<volume.data.count {
            let fIndex = zip(volume.data.index(source),fStrides).reduce(0) { $0 + $1.0*$1.1 }
            let value = volume.data.values[source]
            let raw: UInt64
            if code == 16 { raw = UInt64(Float(value).bitPattern) }
            else if code == 64 { raw = value.bitPattern }
            else {
                let signed = code == 4 || code == 8 || code == 256
                let bits = width*8
                let low = signed ? -pow(2,Double(bits-1)) : 0
                let high = signed ? pow(2,Double(bits-1))-1 : pow(2,Double(bits))-1
                guard value.isFinite, value >= low, value <= high else { throw TSError.invalid("Value outside \(datatype) range") }
                raw = UInt64(bitPattern: Int64(value.rounded(.towardZero)))
            }
            BinaryIO.put(raw,in:&voxels,at:fIndex*width,bytes:width)
        }
        header.append(extensionData); header.append(voxels)
        return header
    }
    public static func write(_ volume: Volume, to url: URL, datatype: String = "float32") throws {
        let data = try encode(volume,datatype:datatype)
        try BinaryIO.write(url.pathExtension.lowercased() == "gz" ? BinaryIO.gzip(data) : data,to:url)
    }
    public static func labelXML(_ labels: [Int:String]) -> Data {
        let entries = labels.keys.sorted().map { key in
            "<Label Key=\"\(key)\" Red=\"0\" Green=\"0\" Blue=\"0\" Alpha=\"1\">\(xmlEscaped(labels[key]!))</Label>"
        }.joined()
        return Data("<?xml version=\"1.0\" encoding=\"UTF-8\"?><CaretExtension><VolumeInformation Index=\"0\"><LabelTable>\(entries)</LabelTable><VolumeType>Label</VolumeType></VolumeInformation></CaretExtension>".utf8)
    }
    public static func parseLabelXML(_ data: Data) throws -> [Int:String] {
        let parser = XMLParser(data:data)
        parser.shouldResolveExternalEntities = false
        let delegate = LabelXMLDelegate(); parser.delegate = delegate
        guard parser.parse(), parser.parserError == nil else { throw TSError.invalid("Malformed NIfTI label XML") }
        return delegate.labels
    }
    private static func xmlEscaped(_ value: String) -> String {
        value.replacingOccurrences(of:"&",with:"&amp;").replacingOccurrences(of:"<",with:"&lt;")
            .replacingOccurrences(of:">",with:"&gt;").replacingOccurrences(of:"\"",with:"&quot;")
    }
}
private final class LabelXMLDelegate: NSObject, XMLParserDelegate {
    var labels = [Int:String]()
    private var key: Int?
    private var text = ""
    func parser(_ parser: XMLParser, didStartElement elementName: String, namespaceURI: String?, qualifiedName qName: String?, attributes attributeDict: [String:String]) {
        if elementName == "Label" { key = Int(attributeDict["Key"] ?? ""); text = "" }
    }
    func parser(_ parser: XMLParser, foundCDATA CDATABlock: Data) {
        if key != nil { text += String(decoding:CDATABlock,as:UTF8.self) }
    }
    func parser(_ parser: XMLParser, foundCharacters string: String) { if key != nil { text += string } }
    func parser(_ parser: XMLParser, didEndElement elementName: String, namespaceURI: String?, qualifiedName qName: String?) {
        if elementName == "Label", let key { labels[key] = text; self.key = nil }
    }
}
