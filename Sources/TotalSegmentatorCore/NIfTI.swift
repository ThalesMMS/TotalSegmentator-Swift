//
//  NIfTI.swift
//  TotalSegmentatorCore
//
//  Reads and writes NIfTI volume data while preserving scalar types and affine geometry.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation
#if canImport(FoundationXML)
import FoundationXML
#endif

public enum NIfTI {
    public static func read(_ url: URL) throws -> Volume { try decode(BinaryIO.read(url)) }
    public static func decode(_ bytes: Data) throws -> Volume {
        let data = bytes.starts(with: [0x1f,0x8b]) ? try BinaryIO.gunzip(bytes) : bytes
        let header = try Header(data)
        let (shape, count, width, offset, little) = (header.shape, header.count, header.width, header.offset, header.little)
        let (slope, intercept) = (header.slope, header.intercept)
        let rank = shape.count
        var tensor = try Tensor(shape: shape)
        // The file is F-ordered (first axis fastest) and the tensor C-ordered: walk the file in order and step the
        // tensor index by its strides, carrying like an odometer. A per-voxel coordinate array made a whole-body CT
        // take a minute.
        func load<T: FixedWidthInteger>(_ raw: UnsafeRawBufferPointer, _ at: Int, _: T.Type) -> T {
            let value = raw.loadUnaligned(fromByteOffset: at, as: T.self)
            return little ? T(littleEndian: value) : T(bigEndian: value)
        }
        let decode: (UnsafeRawBufferPointer, Int) -> Double
        switch header.code {
        case 2: decode = { Double($0[$1]) }
        case 4: decode = { Double(Int16(bitPattern: load($0, $1, UInt16.self))) }
        case 8: decode = { Double(Int32(bitPattern: load($0, $1, UInt32.self))) }
        case 16: decode = { Double(Float(bitPattern: load($0, $1, UInt32.self))) }
        case 64: decode = { Double(bitPattern: load($0, $1, UInt64.self)) }
        case 256: decode = { Double(Int8(bitPattern: $0[$1])) }
        case 512: decode = { Double(load($0, $1, UInt16.self)) }
        case 768: decode = { Double(load($0, $1, UInt32.self)) }
        case 1024: decode = { Double(Int64(bitPattern: load($0, $1, UInt64.self))) }
        case 1280: decode = { Double(load($0, $1, UInt64.self)) }
        default: throw TSError.unsupported("NIfTI scalar type")
        }
        let strides = tensor.strides
        data.withUnsafeBytes { raw in
            tensor.values.withUnsafeMutableBufferPointer { values in
                var coordinates = [Int](repeating: 0, count: rank)
                var cIndex = 0
                for fIndex in 0..<count {
                    values[cIndex] = decode(raw, offset + fIndex * width) * slope + intercept
                    var axis = 0
                    while axis < rank {
                        coordinates[axis] += 1
                        cIndex += strides[axis]
                        if coordinates[axis] < shape[axis] { break }
                        cIndex -= strides[axis] * shape[axis]
                        coordinates[axis] = 0
                        axis += 1
                    }
                }
            }
        }
        return Volume(data: tensor, affine: try header.affine(data), labels: try header.labels(data))
    }

    /// A 3D volume read without decoding its samples. Int16, UInt16, Float32 and Float64 data become, as stored, the
    /// buffer of a `ScalarVolumeView` with the header's scaling, which the view applies as `decode` does; the file's
    /// first axis is the fastest, as the buffer's X is. Preparation then resamples the volume in parallel, as it
    /// does a viewer's volume. Other types are decoded and then copied.
    public static func readScalars(_ url: URL) throws -> ScalarVolumeView {
        let bytes = try BinaryIO.read(url)
        let data = bytes.starts(with: [0x1f,0x8b]) ? try BinaryIO.gunzip(bytes) : bytes
        let header = try Header(data)
        guard header.shape.count == 3 else { throw TSError.invalid("Expected a three-dimensional volume") }
        let formats: [Int: ScalarSampleBuffer.Format] = [4: .int16, 512: .uint16, 16: .float32, 64: .float64]
        guard let format = formats[header.code] else { return try ScalarVolumeView(decode(data)) }
        let dimensions = try VolumeDimensions(header.shape)
        let width = header.width
        var samples = data.withUnsafeBytes { raw in
            Data(UnsafeRawBufferPointer(rebasing: raw[header.offset ..< header.offset + header.count * width]))
        }
        if !header.little {
            samples.withUnsafeMutableBytes { raw in
                for start in stride(from: 0, to: raw.count, by: width) {
                    var low = start, high = start + width - 1
                    while low < high { raw.swapAt(low, high); low += 1; high -= 1 }
                }
            }
        }
        return try ScalarVolumeView(dimensions: dimensions, affine: try header.affine(data),
                                    samples: ScalarSampleBuffer(
                                        data: samples, format: format,
                                        slopes: [Double](repeating: header.slope, count: dimensions.depth),
                                        intercepts: [Double](repeating: header.intercept, count: dimensions.depth)))
    }

    /// The fields of a single-file NIfTI-1 header that place and scale its samples.
    private struct Header {
        let little: Bool
        let shape: [Int]
        let count: Int
        let code: Int
        let width: Int
        /// The first sample's byte offset.
        let offset: Int
        let slope: Double
        let intercept: Double

        init(_ data: Data) throws {
            guard data.count >= 352 else { throw TSError.io("Truncated NIfTI-1 header") }
            let little = try BinaryIO.integer(data,0,4) == 348
            guard try little || BinaryIO.integer(data,0,4,littleEndian:false) == 348 else {
                throw TSError.unsupported("Only single-file NIfTI-1 (.nii/.nii.gz) is supported")
            }
            guard Array(data[344..<347]) == [110,43,49] else { throw TSError.unsupported("NIfTI pair/Analyze format") }
            func uint(_ offset: Int) throws -> UInt64 { try BinaryIO.integer(data,offset,2,littleEndian:little) }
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
            self.little = little; self.shape = shape; self.count = count; self.code = code; self.width = width
            self.offset = offset; self.slope = slope; self.intercept = intercept
        }

        func affine(_ data: Data) throws -> Affine {
            func uint(_ offset: Int) throws -> UInt64 { try BinaryIO.integer(data,offset,2,littleEndian:little) }
            func float(_ offset: Int) throws -> Double { try BinaryIO.float(data,offset,littleEndian:little) }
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
            return try Affine(affine.values)
        }

        func labels(_ data: Data) throws -> [Int:String] {
            var labels = [Int:String]()
            if data[348] != 0 {
                var extensionOffset = 352
                while extensionOffset + 8 <= offset {
                    let size = Int(try BinaryIO.integer(data,extensionOffset,4,littleEndian:little))
                    let code = Int(try BinaryIO.integer(data,extensionOffset+4,4,littleEndian:little))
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
            return labels
        }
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
        var header = header(shape: volume.data.shape, affine: volume.affine, code: code, width: width, offset: offset)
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
    /// The 352-byte NIfTI-1 header: dimensions, datatype, spacing, millimetre units and the affine as the sform.
    /// `quaternion` also writes it as the qform, for readers that ignore the sform.
    static func header(shape: [Int], affine: Affine, code: Int, width: Int, offset: Int, quaternion: Bool = false) -> Data {
        var header = Data(repeating: 0, count: 352)
        BinaryIO.put(348,in:&header,at:0,bytes:4)
        BinaryIO.put(UInt64(shape.count),in:&header,at:40,bytes:2)
        for axis in 0..<7 { BinaryIO.put(UInt64(axis < shape.count ? shape[axis] : 1),in:&header,at:42+axis*2,bytes:2) }
        BinaryIO.put(UInt64(code),in:&header,at:70,bytes:2)
        BinaryIO.put(UInt64(width*8),in:&header,at:72,bytes:2)
        BinaryIO.putFloat(1,in:&header,at:76)
        for axis in 0..<7 { BinaryIO.putFloat(axis < 3 ? affine.spacing[axis] : 1,in:&header,at:80+axis*4) }
        BinaryIO.putFloat(Double(offset),in:&header,at:108)
        BinaryIO.putFloat(1,in:&header,at:112)
        header[123] = 2 // millimeters
        BinaryIO.put(1,in:&header,at:254,bytes:2)
        for row in 0..<3 { for col in 0..<4 { BinaryIO.putFloat(affine[row,col],in:&header,at:280+row*16+col*4) } }
        if quaternion, let (b, c, d, qfac) = quaternionParameters(affine) {
            BinaryIO.put(1,in:&header,at:252,bytes:2)
            BinaryIO.putFloat(qfac,in:&header,at:76)
            for (index, value) in [b, c, d, affine[0,3], affine[1,3], affine[2,3]].enumerated() {
                BinaryIO.putFloat(value,in:&header,at:256+index*4)
            }
        }
        header.replaceSubrange(344..<348,with:[110,43,49,0])
        return header
    }

    /// quatern_b/c/d and qfac of the affine's rotation (nifti1_io `nifti_mat44_to_quatern`); nil when the columns are
    /// degenerate.
    static func quaternionParameters(_ affine: Affine) -> (Double, Double, Double, Double)? {
        let spacing = affine.spacing
        guard spacing.allSatisfy({ $0 > 0 }) else { return nil }
        var r = (0..<3).map { row in (0..<3).map { col in affine[row,col] / spacing[col] } }
        let determinant = r[0][0]*(r[1][1]*r[2][2]-r[1][2]*r[2][1]) - r[0][1]*(r[1][0]*r[2][2]-r[1][2]*r[2][0])
            + r[0][2]*(r[1][0]*r[2][1]-r[1][1]*r[2][0])
        let qfac: Double = determinant < 0 ? -1 : 1
        if qfac < 0 { for row in 0..<3 { r[row][2] = -r[row][2] } }
        var a = r[0][0] + r[1][1] + r[2][2] + 1, b: Double, c: Double, d: Double
        if a > 0.5 {
            a = 0.5 * sqrt(a)
            b = 0.25 * (r[2][1] - r[1][2]) / a; c = 0.25 * (r[0][2] - r[2][0]) / a; d = 0.25 * (r[1][0] - r[0][1]) / a
        } else {
            let xd = 1 + r[0][0] - (r[1][1] + r[2][2]), yd = 1 + r[1][1] - (r[0][0] + r[2][2])
            let zd = 1 + r[2][2] - (r[0][0] + r[1][1])
            if xd > 1 {
                b = 0.5 * sqrt(xd); c = 0.25 * (r[0][1] + r[1][0]) / b; d = 0.25 * (r[0][2] + r[2][0]) / b
                a = 0.25 * (r[2][1] - r[1][2]) / b
            } else if yd > 1 {
                c = 0.5 * sqrt(yd); b = 0.25 * (r[0][1] + r[1][0]) / c; d = 0.25 * (r[1][2] + r[2][1]) / c
                a = 0.25 * (r[0][2] - r[2][0]) / c
            } else {
                d = 0.5 * sqrt(zd); b = 0.25 * (r[0][2] + r[2][0]) / d; c = 0.25 * (r[1][2] + r[2][1]) / d
                a = 0.25 * (r[1][0] - r[0][1]) / d
            }
            if a < 0 { b = -b; c = -c; d = -d }
        }
        return (b, c, d, qfac)
    }

    /// Writes a scalar volume as single-file NIfTI-1 float32, one slice at a time with the first axis fastest, so a
    /// whole series never becomes a tensor in memory. The affine goes into both the sform and the qform.
    public static func write(_ volume: ScalarVolumeView, to url: URL) throws {
        let dimensions = volume.dimensions
        guard dimensions.xyz.allSatisfy({ $0 <= 32767 }) else { throw TSError.invalid("Dimensions exceed NIfTI-1 int16 range") }
        guard FileManager.default.createFile(atPath: url.path, contents: nil),
              let handle = try? FileHandle(forWritingTo: url) else { throw TSError.io("Cannot create \(url.lastPathComponent)") }
        defer { try? handle.close() }
        try handle.write(contentsOf: header(shape: dimensions.xyz, affine: volume.affine, code: 16, width: 4, offset: 352,
                                            quaternion: true))
        var slice = [Float](repeating: 0, count: dimensions.width * dimensions.height)
        for z in 0..<dimensions.depth {
            for y in 0..<dimensions.height {
                for x in 0..<dimensions.width { slice[y * dimensions.width + x] = Float(volume[x, y, z]) }
            }
            try slice.withUnsafeBytes { try handle.write(contentsOf: Data($0)) }
        }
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
