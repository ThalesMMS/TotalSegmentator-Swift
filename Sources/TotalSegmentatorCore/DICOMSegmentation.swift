import Foundation

public enum DICOMSegmentation {
    public static let sopClass = "1.2.840.10008.5.1.4.1.1.66.4"
    public static func encode(_ reference: DICOMSegmentationReference) throws -> (Data,[String:Any]) {
        let first = reference.series.references[0], instance = DICOMWriter.uid(), series = DICOMWriter.uid(), dimensionUID = DICOMWriter.uid()
        var fields = try DICOMMetadata.common(first,sopClass:sopClass,instance:instance,series:series,modality:"SEG")
        let (date,time) = DICOMMetadata.dateAndTime()
        let frameCount = try checkedCount([reference.labels.count,reference.samples.count])
        let bitCount = try checkedCount([frameCount,first.rows,first.columns])
        var pixelData = Data(repeating:0,count:(bitCount+7)/8)
        fields += try [DICOMWriter.text(0x00080008,"CS","DERIVED\\PRIMARY"),DICOMWriter.text(0x00080023,"DA",date),DICOMWriter.text(0x00080033,"TM",time),
            DICOMWriter.text(0x0008103e,"LO","TotalSegmentator Swift experimental SEG"),DICOMWriter.text(0x00280301,"CS","NO"),
            DICOMWriter.text(0x00280008,"IS",String(frameCount)),DICOMWriter.us(0x00280002,[1]),DICOMWriter.text(0x00280004,"CS","MONOCHROME2"),
            DICOMWriter.us(0x00280010,[first.rows]),DICOMWriter.us(0x00280011,[first.columns]),DICOMWriter.us(0x00280100,[1]),
            DICOMWriter.us(0x00280101,[1]),DICOMWriter.us(0x00280102,[0]),DICOMWriter.us(0x00280103,[0]),
            DICOMWriter.text(0x00620001,"CS","BINARY"),DICOMWriter.text(0x00620013,"CS","NO"),
            DICOMWriter.text(0x00700080,"CS","TS_SWIFT"),DICOMWriter.text(0x00700081,"LO","Native binary segmentation"),DICOMWriter.text(0x00700084,"PN","")]
        let lossy = try reference.series.references.contains { try $0.file.string(0x00282110,default:"00") == "01" }
        fields.append(try DICOMWriter.text(0x00282110,"CS",lossy ? "01" : "00"))
        if lossy {
            let ratios = try Set(reference.series.references.map { try $0.file.textAttribute(0x00282112) }.filter { !$0.isEmpty }).sorted()
            let methods = try Set(reference.series.references.map { try $0.file.textAttribute(0x00282114) }.filter { !$0.isEmpty }).sorted()
            // Cannot reconstruct compression history; preserve available information and fail if incomplete.
            guard !ratios.isEmpty, !methods.isEmpty, ratios.count == 1, methods.count == 1 else {
                throw TSError.unsupported("Inconsistent/incomplete lossy source history cannot be propagated safely")
            }
            fields += try [DICOMWriter.text(0x00282112,"DS",ratios[0]),DICOMWriter.text(0x00282114,"CS",methods[0])]
        }
        var segmentItems = [[DICOMElement]]()
        for label in reference.labels {
            segmentItems.append(try [DICOMWriter.us(0x00620004,[label.index]),DICOMWriter.text(0x00620005,"LO",label.name),
                DICOMWriter.text(0x00620008,"CS","AUTOMATIC"),DICOMWriter.text(0x00620009,"LO","TotalSegmentatorSwift"),
                DICOMWriter.sequence(0x00620003,[label.category.elements()]),DICOMWriter.sequence(0x0062000f,[label.property.elements()]),
                DICOMWriter.us(0x0062000d,DICOMMetadata.cielab(label.color))])
        }
        fields.append(try DICOMWriter.sequence(0x00620002,segmentItems))
        let zSpacing = reference.series.volume.affine.spacing[2]
        let measures = try [DICOMWriter.ds(0x00280030,first.spacing),DICOMWriter.ds(0x00180050,[zSpacing]),DICOMWriter.ds(0x00180088,[zSpacing])]
        fields.append(try DICOMWriter.sequence(0x52009229,[[DICOMWriter.sequence(0x00289110,[measures]),
            DICOMWriter.sequence(0x00209116,[[DICOMWriter.ds(0x00200037,first.orientation)]])]]))
        fields.append(try DICOMWriter.sequence(0x00209221,[[DICOMWriter.text(0x00209164,"UI",dimensionUID)]]))
        fields.append(try DICOMWriter.sequence(0x00209222,[
            [DICOMWriter.text(0x00209164,"UI",dimensionUID),DICOMWriter.at(0x00209165,0x0062000b),DICOMWriter.at(0x00209167,0x0062000a),DICOMWriter.text(0x00209421,"LO","Segment")],
            [DICOMWriter.text(0x00209164,"UI",dimensionUID),DICOMWriter.at(0x00209165,0x00200032),DICOMWriter.at(0x00209167,0x00209113),DICOMWriter.text(0x00209421,"LO","Image position")]]))
        let derivationCode = try DICOMCode(value:"113076",scheme:"DCM",meaning:"Segmentation")
        let purpose = try DICOMCode(value:"121322",scheme:"DCM",meaning:"Source image for image processing operation")
        var frames = [[DICOMElement]](), bit = 0
        for (segmentIndex,label) in reference.labels.enumerated() {
            for (z,sample) in reference.samples.enumerated() {
                for value in sample.values {
                    if value == Double(label.index) { pixelData[bit/8] |= UInt8(1<<(bit%8)) }
                    bit += 1
                }
                let source = reference.series.references[z]
                let sourceReference = try source.sopReference()+[DICOMWriter.sequence(0x0040a170,[purpose.elements()]),DICOMWriter.text(0x0028135a,"CS","YES")]
                frames.append(try [DICOMWriter.sequence(0x0062000a,[[DICOMWriter.us(0x0062000b,[label.index])]]),
                    DICOMWriter.sequence(0x00209113,[[DICOMWriter.ds(0x00200032,source.position)]]),
                    DICOMWriter.sequence(0x00209111,[[DICOMWriter.ul(0x00209157,[segmentIndex+1,z+1])]]),
                    DICOMWriter.sequence(0x00089124,[[DICOMWriter.sequence(0x00089215,[derivationCode.elements()]),DICOMWriter.sequence(0x00082112,[sourceReference])]])])
            }
        }
        fields.append(try DICOMWriter.sequence(0x52009230,frames))
        let imageRefs = try reference.series.references.map { try $0.sopReference() }
        fields.append(try DICOMWriter.sequence(0x00081115,[[DICOMWriter.text(0x0020000e,"UI",first.series),DICOMWriter.sequence(0x0008114a,imageRefs)]]))
        fields.append(DICOMElement(0x7fe00010,"OB",pixelData))
        let data = try DICOMWriter.part10(fields,sopClass:sopClass,instance:instance)
        return (data,["format":"DICOM_SEG_BINARY","sop_class_uid":sopClass,"sop_instance_uid":instance,"series_instance_uid":series,
            "referenced_series_instance_uid":first.series,"frame_of_reference_uid":first.frame,"segment_count":reference.labels.count,
            "frame_count":frameCount,"segment_numbers":reference.labels.map(\.index),"bit_packing":"continuous little-endian bitstream, no per-frame padding",
            "uses_local_terminology":reference.labels.contains { $0.category.scheme == "99TSSWIFT" || $0.property.scheme == "99TSSWIFT" },
            "python_runtime":false,"clinical_validation":false])
    }
}
