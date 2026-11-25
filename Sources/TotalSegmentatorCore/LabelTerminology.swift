//
//  LabelTerminology.swift
//  TotalSegmentatorCore
//
//  Resolves TotalSegmentator labels to SNOMED CT terminology, display names, and task-specific
//  colors.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation

/// SNOMED CT codes, display names and colours of the TotalSegmentator labels, per task (Isis issues #2503 and
/// #2765). `tools/generate_task_catalog.py` builds `LabelTerminology.json` from the upstream table and
/// SlicerTotalSegmentator's CSV and terminology. A label the table does not know, e.g. from an imported model,
/// gets explicit local codes and a generated colour, never a generic code.
public struct LabelTerminology: Sendable {
    public static let expectedFormat = "isis-totalsegmentator-label-terminology-v1"

    public struct Code: Sendable, Equatable, Hashable, Decodable {
        public let value: String
        public let scheme: String
        public let meaning: String

        public init(value: String, scheme: String, meaning: String) {
            self.value = value
            self.scheme = scheme
            self.meaning = meaning
        }
    }

    public struct Entry: Sendable, Equatable {
        public let category: Code
        public let type: Code
        public let typeModifier: Code?
        public let anatomicRegion: Code?
        public let anatomicRegionModifier: Code?
        /// "Right kidney", nil for the local fallback.
        public let displayName: String?
        /// Recommended display colour, sRGB 0...255.
        public let red: UInt8
        public let green: UInt8
        public let blue: UInt8
        /// False for the local fallback of a label the table does not map.
        public let isMapped: Bool
    }

    /// Per task, the entry of each label by its structure name.
    public let tasks: [String: [String: Entry]]

    /// The table bundled with this package.
    public static func bundled() throws -> LabelTerminology {
        guard let url = Bundle.module.url(forResource: "LabelTerminology", withExtension: "json") else {
            throw TSError.io("Cannot read the TotalSegmentator terminology table")
        }
        return try LabelTerminology(json: Data(contentsOf: url))
    }

    public init(json: Data) throws {
        struct Row: Decodable {
            let name: String
            let displayName: String
            let category: Code
            let type: Code
            let typeModifier: Code?
            let anatomicRegion: Code?
            let anatomicRegionModifier: Code?
            let color: [UInt8]
        }
        struct Table: Decodable {
            let format: String
            let tasks: [String: [Row]]
        }
        let table = try JSONDecoder().decode(Table.self, from: json)
        guard table.format == Self.expectedFormat else { throw TSError.invalid("Unknown terminology table") }
        tasks = try table.tasks.mapValues { rows in
            try Dictionary(rows.map { row in
                guard row.color.count == 3 else { throw TSError.invalid("Incomplete terminology row: \(row.name)") }
                return (row.name, Entry(category: row.category, type: row.type, typeModifier: row.typeModifier,
                                        anatomicRegion: row.anatomicRegion,
                                        anatomicRegionModifier: row.anatomicRegionModifier,
                                        displayName: row.displayName, red: row.color[0], green: row.color[1],
                                        blue: row.color[2], isMapped: true))
            }, uniquingKeysWith: { first, _ in first })
        }
    }

    /// The mapped entry of `structure` in `task`, or local codes and a generated colour for label `index`.
    public func entry(task: String?, structure: String, label index: Int) -> Entry {
        if let task, let entry = tasks[task]?[structure] { return entry }
        let color = Self.generatedColor(index: index, name: structure)
        return Entry(
            category: Code(value: "SEGMENT", scheme: "99TSSWIFT", meaning: "Segmented structure"),
            type: Code(value: "L\(index)", scheme: "99TSSWIFT", meaning: structure),
            typeModifier: nil, anatomicRegion: nil, anatomicRegionModifier: nil, displayName: nil,
            red: UInt8(clamping: color[0]), green: UInt8(clamping: color[1]), blue: UInt8(clamping: color[2]),
            isMapped: false)
    }

    /// A distinct colour for an unmapped structure: the palette for the first labels, then a hash of the name.
    static let palette = [[230,25,75],[60,180,75],[255,225,25],[67,99,216],[245,130,49],[145,30,180],[70,240,240],[240,50,230],[188,246,12],[250,190,212],[0,128,128],[220,190,255],[154,99,36],[255,250,200],[128,0,0],[170,255,195],[128,128,0],[255,216,177],[0,0,117],[128,128,128]]
    static func generatedColor(index: Int, name: String) -> [Int] {
        if (1...palette.count).contains(index) { return palette[index-1] }
        let digest = SHA256.hex(Data("\(index):\(name)".utf8))
        let bytes = stride(from:0,to:8,by:2).map { UInt8(digest.dropFirst($0).prefix(2),radix:16)! }
        let h = Double(Int(bytes[0])*256+Int(bytes[1]))/65535, s = 0.65+Double(bytes[2])/255*0.25, v = 0.82+Double(bytes[3])/255*0.15
        let sector = Int(h*6), f = h*6-Double(sector), p = v*(1-s), q = v*(1-f*s), t = v*(1-(1-f)*s)
        let values = [[v,t,p],[q,v,p],[p,v,t],[p,q,v],[t,p,v],[v,p,q]][sector%6]
        return values.map { Int(($0*255).rounded(.toNearestOrEven)) }
    }
}
