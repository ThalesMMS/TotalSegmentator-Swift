import Foundation

public enum RTStructureSet {
    public static let sopClass = "1.2.840.10008.5.1.4.1.1.481.3"
    public static func encode(_ reference: DICOMSegmentationReference) throws -> (Data,[String:Any]) {
        let first = reference.series.references[0], instance = DICOMWriter.uid(), series = DICOMWriter.uid()
        var fields = try DICOMMetadata.common(first,sopClass:sopClass,instance:instance,series:series,modality:"RTSTRUCT")
        let (date,time) = DICOMMetadata.dateAndTime()
        fields += try [DICOMWriter.text(0x30060002,"SH","TS_SWIFT"),DICOMWriter.text(0x30060004,"LO","Native segmentation"),
            DICOMWriter.text(0x30060006,"ST","Experimental Swift export; not clinically validated"),
            DICOMWriter.text(0x30060008,"DA",date),DICOMWriter.text(0x30060009,"TM",time),
            DICOMWriter.text(0x300e0002,"CS","UNAPPROVED")]
        let imageRefs = try reference.series.references.map { try $0.sopReference() }
        let referencedSeries = try [DICOMWriter.text(0x0020000e,"UI",first.series),DICOMWriter.sequence(0x30060016,imageRefs)]
        // Retired Detached Study Management SOP Class is explicitly permitted as a study reference in PS3.3.
        let study = try [DICOMWriter.text(0x00081150,"UI","1.2.840.10008.3.1.2.3.1"),
            DICOMWriter.text(0x00081155,"UI",first.study),DICOMWriter.sequence(0x30060014,[referencedSeries])]
        fields.append(try DICOMWriter.sequence(0x30060010,[[DICOMWriter.text(0x00200052,"UI",first.frame),DICOMWriter.sequence(0x30060012,[study])]]))
        var definitions = [[DICOMElement]](), roiContours = [[DICOMElement]](), observations = [[DICOMElement]]()
        var contourCount = 0, totalPoints = 0
        for label in reference.labels {
            definitions.append(try [DICOMWriter.text(0x30060022,"IS",String(label.index)),DICOMWriter.text(0x30060024,"UI",first.frame),
                DICOMWriter.text(0x30060026,"LO",label.name),DICOMWriter.text(0x30060036,"CS","AUTOMATIC"),
                DICOMWriter.text(0x30060038,"LO","Swift native voxel-cell boundary extraction")])
            var contours = [[DICOMElement]]()
            for (z,sample) in reference.samples.enumerated() {
                let mask = try sample.mapped { $0 == Double(label.index) ? 1 : 0 }
                let polygons = try MaskContours.extract(mask)
                let source = reference.series.references[z], plane = try source.plane(z)
                for polygon in polygons {
                    let points = MaskContours.patientPoints(polygon,plane:plane)
                    contours.append(try [DICOMWriter.sequence(0x30060016,[source.sopReference()]),
                        DICOMWriter.text(0x30060042,"CS","CLOSEDPLANAR_XOR"),DICOMWriter.text(0x30060046,"IS",String(points.count)),
                        DICOMWriter.ds(0x30060050,points.flatMap { $0 },allowUN:true)])
                    contourCount += 1; totalPoints += points.count
                }
            }
            roiContours.append(try [DICOMWriter.text(0x30060084,"IS",String(label.index)),DICOMWriter.text(0x3006002a,"IS",label.color.map(String.init).joined(separator:"\\")),
                DICOMWriter.sequence(0x30060040,contours)])
            observations.append(try [DICOMWriter.text(0x30060082,"IS",String(label.index)),DICOMWriter.text(0x30060084,"IS",String(label.index)),
                DICOMWriter.text(0x30060085,"SH","ROI_\(label.index)"),DICOMWriter.text(0x300600a4,"CS",""),DICOMWriter.text(0x300600a6,"PN","")])
        }
        fields += try [DICOMWriter.sequence(0x30060020,definitions),DICOMWriter.sequence(0x30060039,roiContours),DICOMWriter.sequence(0x30060080,observations)]
        let data = try DICOMWriter.part10(fields,sopClass:sopClass,instance:instance)
        return (data,["format":"RTSTRUCT","sop_class_uid":sopClass,"sop_instance_uid":instance,"series_instance_uid":series,
            "referenced_series_instance_uid":first.series,"frame_of_reference_uid":first.frame,"roi_count":reference.labels.count,
            "contour_count":contourCount,"point_count":totalPoints,"contour_fill":"CLOSEDPLANAR_XOR","python_runtime":false,
            "clinical_validation":false,"geometry":"same physical voxel grid; half-voxel boundaries"])
    }
}
