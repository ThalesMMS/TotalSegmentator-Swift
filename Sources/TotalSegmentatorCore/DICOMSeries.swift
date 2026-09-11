import Foundation

public struct DICOMSeriesResult {
    public let volume: Volume
    public let provenance: [String:Any]
    public let references: [DICOMReferenceSlice]
}

public enum DICOMSeries {
    private struct Slice {
        var file: DICOMFile
        var position: [Double]
        var orientation: [Double]
        var spacing: [Double]
        var rows: Int
        var columns: Int
        var instance: String
        var series: String
        var study: String
        var frame: String
        var sopClass: String
    }
    public static func read(directory: URL) throws -> DICOMSeriesResult {
        let root = directory.standardizedFileURL.resolvingSymlinksInPath()
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath:root.path,isDirectory:&isDir), isDir.boolValue else {
            throw TSError.invalid("DICOM input must be a directory containing a single classic CT/MR series")
        }
        var enumerationError: Error?
        guard let enumerator = FileManager.default.enumerator(at:root,includingPropertiesForKeys:[.isRegularFileKey,.isSymbolicLinkKey],options:[.skipsHiddenFiles],errorHandler:{ _,error in
            enumerationError = error; return false
        }) else {
            throw TSError.io("Could not enumerate DICOM directory")
        }
        var slices = [Slice](), instances = Set<String>()
        for case let url as URL in enumerator {
            let properties = try url.resourceValues(forKeys:[.isRegularFileKey,.isSymbolicLinkKey])
            guard properties.isSymbolicLink != true else { throw TSError.invalid("DICOM input cannot contain symbolic links") }
            if properties.isRegularFile != true { continue }
            guard url.resolvingSymlinksInPath().path.hasPrefix(root.path+"/") else { throw TSError.invalid("DICOM symlink escapes source directory") }
            guard slices.count < 10000 else { throw TSError.invalid("DICOM series exceeds supported slice count") }
            let slice = try readSlice(url)
            guard instances.insert(slice.instance).inserted else { throw TSError.invalid("Duplicate SOPInstanceUID in DICOM series") }
            slices.append(slice)
        }
        if let enumerationError { throw enumerationError }
        guard let first = slices.first, slices.count >= 2 else { throw TSError.invalid("DICOM volume requires at least two distinct slice planes") }
        let row = Array(first.orientation[0..<3]), column = Array(first.orientation[3..<6])
        let crossProduct = cross(row,column)
        let length = sqrt(dot(crossProduct,crossProduct))
        let normal = crossProduct.map { $0/length }
        for slice in slices {
            for tag: UInt32 in [0x00100010,0x00100020,0x00100030,0x00100040] {
                guard try slice.file.textAttribute(tag) == first.file.textAttribute(tag) else { throw TSError.invalid("DICOM source patient identity differs between slices") }
            }
            guard slice.series == first.series, slice.study == first.study, slice.frame == first.frame,
                  slice.sopClass == first.sopClass else { throw TSError.invalid("DICOM folder mixes series/studies/frames of reference or SOP classes") }
            guard slice.rows == first.rows, slice.columns == first.columns,
                  close(slice.spacing,first.spacing,tolerance:1e-6),
                  close(slice.orientation,first.orientation,tolerance:1e-4) else { throw TSError.invalid("DICOM slices do not share dimensions, spacing and orientation") }
        }
        slices.sort { dot($0.position,normal) < dot($1.position,normal) }
        let origin = slices[0].position
        let spacingZ = dot(zip(slices[1].position,origin).map(-),normal)
        guard spacingZ > 1e-4 else { throw TSError.invalid("Duplicate or coincident DICOM slice planes") }
        for (index,slice) in slices.enumerated() {
            let expected = (0..<3).map { origin[$0]+normal[$0]*Double(index)*spacingZ }
            guard close(slice.position,expected,tolerance:max(1e-3,spacingZ*1e-3)) else {
                throw TSError.unsupported("Irregular slice spacing, missing planes or gantry-tilted/sheared DICOM geometry; no interpolation/guessing performed")
            }
        }
        let shape = [first.columns,first.rows,slices.count]
        _ = try checkedCount(shape)
        var volume = try Tensor(shape:shape)
        for (z,slice) in slices.enumerated() {
            let values = try pixels(slice)
            for y in 0..<first.rows { for x in 0..<first.columns {
                volume.values[(x*first.rows+y)*slices.count+z] = values[y*first.columns+x]
            } }
        }
        var affine = Affine.identity
        for axis in 0..<3 {
            let ras = axis < 2 ? -1.0 : 1.0
            affine[axis,0] = row[axis]*first.spacing[1]*ras
            affine[axis,1] = column[axis]*first.spacing[0]*ras
            affine[axis,2] = normal[axis]*spacingZ*ras
            affine[axis,3] = origin[axis]*ras
        }
        return DICOMSeriesResult(volume:Volume(data:volume,affine:affine),provenance:[
            "format":"classic-dicom","series_instance_uid":first.series,
            "study_instance_uid":first.study,"frame_of_reference_uid":first.frame,
            "sop_instance_uids":slices.map(\.instance),"slice_count":slices.count,
            "transfer_syntaxes":Array(Set(slices.map { $0.file.transferSyntax })).sorted(),
            "geometry_policy":"physical-plane sort; uniform orthogonal spacing required; LPS to RAS",
            "patient_names_included":false], references:slices.map {
                DICOMReferenceSlice(file:$0.file,position:$0.position,orientation:$0.orientation,spacing:$0.spacing,
                    rows:$0.rows,columns:$0.columns,instance:$0.instance,series:$0.series,study:$0.study,frame:$0.frame,sopClass:$0.sopClass) })
    }
    private static func readSlice(_ url: URL) throws -> Slice {
        let file = try DICOMFile(url:url)
        let sop = try file.string(0x00080016)
        let modalities = ["1.2.840.10008.5.1.4.1.1.2":"CT","1.2.840.10008.5.1.4.1.1.4":"MR"]
        guard let expected = modalities[sop], try file.string(0x00080060) == expected else {
            throw TSError.unsupported("Only classic CT Image Storage or MR Image Storage is implemented")
        }
        let instance = try file.string(0x00080018)
        guard try file.string(0x00020002) == sop, try file.string(0x00020003) == instance else {
            throw TSError.invalid("DICOM file-meta and dataset SOP identity mismatch")
        }
        guard try Int(file.string(0x00280008,default:"1")) == 1 else { throw TSError.unsupported("Multiframe/enhanced DICOM is not supported") }
        guard try file.string(0x00102210,default:"BIPED") == "BIPED" else { throw TSError.unsupported("Only BIPED patient coordinate geometry is supported") }
        let imageType = try file.string(0x00080008,default:"ORIGINAL\\PRIMARY").uppercased()
        guard !imageType.contains("MOSAIC"), !imageType.contains("LOCALIZER"), !imageType.contains("SCOUT") else {
            throw TSError.unsupported("Mosaic/localizer/scout images are not supported as segmentation volumes")
        }
        guard file.ranges[0x00283000] == nil, file.ranges[0x00409096] == nil else {
            throw TSError.unsupported("Modality LUT and real-world-value mapping sequences require an unimplemented intensity transform")
        }
        let orientation = try file.decimals(0x00200037,count:6)
        let row = Array(orientation[0..<3]), column = Array(orientation[3..<6])
        guard abs(dot(row,row)-1) <= 1e-4, abs(dot(column,column)-1) <= 1e-4,
              abs(dot(row,column)) <= 1e-4 else { throw TSError.invalid("DICOM direction cosines must be orthonormal") }
        let spacing = try file.decimals(0x00280030,count:2)
        guard spacing.allSatisfy({ $0 > 0 }) else { throw TSError.invalid("DICOM PixelSpacing must be positive") }
        let rows = try file.integers(0x00280010), columns = try file.integers(0x00280011)
        guard rows > 0, columns > 0, rows <= 8192, columns <= 8192 else { throw TSError.invalid("DICOM matrix dimensions exceed supported range") }
        return try Slice(file:file,position:file.decimals(0x00200032,count:3),orientation:orientation,spacing:spacing,
                         rows:rows,columns:columns,instance:instance,series:file.string(0x0020000e),
                         study:file.string(0x0020000d),frame:file.string(0x00200052),sopClass:sop)
    }
    private static func pixels(_ slice: Slice) throws -> [Double] {
        let file = slice.file
        guard try file.integers(0x00280002) == 1,
              ["MONOCHROME1","MONOCHROME2"].contains(try file.string(0x00280004)) else {
            throw TSError.unsupported("Only single-sample monochrome DICOM pixels are supported")
        }
        let allocated = try file.integers(0x00280100), stored = try file.integers(0x00280101)
        let high = try file.integers(0x00280102), representation = try file.integers(0x00280103)
        guard [8,16].contains(allocated), stored > 0, stored <= allocated, high == stored-1,
              [0,1].contains(representation) else { throw TSError.unsupported("Unsupported DICOM bit depth/high bit/pixel representation") }
        let width = allocated/8, count = slice.rows*slice.columns
        let (pixelData,little) = try file.pixelData(count:count,columns:slice.columns,allocated:allocated)
        let slope = try file.decimals(0x00281053,count:1,default:"1")[0]
        let intercept = try file.decimals(0x00281052,count:1,default:"0")[0]
        guard slope != 0 else { throw TSError.invalid("DICOM RescaleSlope cannot be zero") }
        let mask = (1<<stored)-1, sign = 1<<(stored-1)
        var output = [Double](repeating:0,count:count)
        for i in 0..<count {
            let raw = Int(try BinaryIO.integer(pixelData,i*width,width,littleEndian:little)) & mask
            let value = representation == 1 && raw & sign != 0 ? raw-(1<<stored) : raw
            let rescaled = Double(value)*slope+intercept
            guard rescaled.isFinite, Float(rescaled).isFinite else { throw TSError.invalid("DICOM rescaled pixel is not finite float32") }
            output[i] = rescaled
        }
        return output
    }
    private static func dot(_ a: [Double], _ b: [Double]) -> Double { zip(a,b).reduce(0) { $0+$1.0*$1.1 } }
    private static func cross(_ a: [Double], _ b: [Double]) -> [Double] {
        [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
    }
    private static func close(_ a: [Double], _ b: [Double], tolerance: Double) -> Bool {
        a.count == b.count && zip(a,b).allSatisfy { abs($0-$1) <= tolerance }
    }
}
