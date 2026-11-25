//
//  LabelTerminologyTests.swift
//  CompactPipelineTests
//
//  IsiX issues #2503 and #2765: every label of the supported tasks resolves to SNOMED CT codes, a
//  display name and a colour distinct within its task; unknown labels get local codes.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import XCTest
@testable import TotalSegmentatorCore

/// Isis issues #2503 and #2765: every label of the supported tasks resolves to SNOMED CT codes, a display name
/// and a colour distinct within its task; unknown labels get local codes.
final class LabelTerminologyTests: XCTestCase {
    private static let tools = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .appendingPathComponent("../../tools/terminology").standardizedFileURL

    func test_bundledTable_keepsLateralityAnatomicRegionAndDisplayName() throws {
        let terminology = try LabelTerminology.bundled()
        let adrenal = try XCTUnwrap(terminology.tasks["total"]?["adrenal_gland_left"])
        XCTAssertEqual(adrenal.category, .init(value: "123037004", scheme: "SCT", meaning: "Anatomical Structure"))
        XCTAssertEqual(adrenal.type, .init(value: "23451007", scheme: "SCT", meaning: "Adrenal gland"))
        XCTAssertEqual(adrenal.typeModifier, .init(value: "7771000", scheme: "SCT", meaning: "Left"))
        XCTAssertEqual(adrenal.displayName, "Left adrenal gland")
        XCTAssertEqual([adrenal.red, adrenal.green, adrenal.blue], [241, 172, 34])
        // The two kidney cysts share their type; the anatomic region with laterality tells them apart.
        let cysts = try XCTUnwrap(terminology.tasks["kidney_cysts"])
        let left = try XCTUnwrap(cysts["kidney_cyst_left"]), right = try XCTUnwrap(cysts["kidney_cyst_right"])
        XCTAssertEqual(left.type, right.type)
        XCTAssertEqual(left.anatomicRegion?.meaning, "Kidney")
        XCTAssertNotEqual(left.anatomicRegionModifier, right.anatomicRegionModifier)
        XCTAssertEqual(left.displayName, "Cyst of left kidney")
        // Codes that do not tell upper from lower teeth leave the structure's own name.
        XCTAssertEqual(terminology.tasks["teeth"]?["upper_right_central_incisor_fdi11"]?.displayName,
                       "Upper right central incisor fdi11")
    }

    func test_everySupportedTask_mapsEveryLabelWithDistinctColours() throws {
        let terminology = try LabelTerminology.bundled()
        let supported = try TaskCatalog.bundled().tasks.filter { $0.availability.status == .supported }
        XCTAssertEqual(supported.count, terminology.tasks.count)
        for record in supported {
            let entries = record.labels.map { terminology.entry(task: record.task, structure: $0.value, label: $0.key) }
            XCTAssertTrue(entries.allSatisfy(\.isMapped), record.task)
            XCTAssertTrue(entries.allSatisfy { $0.category.scheme != "99TSSWIFT" }, record.task)
            let colours = entries.map { [$0.red, $0.green, $0.blue] }
            XCTAssertFalse(colours.contains([0, 0, 0]), record.task)
            XCTAssertEqual(Set(colours).count, colours.count, record.task)
            XCTAssertEqual(Set(entries.compactMap(\.displayName)).count, entries.count, record.task)
        }
    }

    /// `total` keeps the codes and colours of the upstream table it had before (issue #2503).
    func test_total_keepsTheCodesAndColoursOfTheUpstreamTable() throws {
        let text = try String(contentsOf: Self.tools.appendingPathComponent("totalsegmentator_snomed_mapping.csv"),
                              encoding: .utf8)
        let rows = Self.rows(of: text)
        let columns = Dictionary(rows[0].enumerated().map { ($1, $0) }, uniquingKeysWith: { first, _ in first })
        let table = Dictionary(rows.dropFirst().map { ($0[columns["Structure"]!], $0) },
                               uniquingKeysWith: { first, _ in first })
        func field(_ row: [String], _ name: String) -> String { row[columns[name]!].trimmingCharacters(in: .whitespaces) }
        let total = try XCTUnwrap(TaskCatalog.bundled().record("total"))
        let terminology = try LabelTerminology.bundled()
        XCTAssertEqual(total.labels.count, 117)
        for (label, name) in total.labels {
            let row = try XCTUnwrap(table[name], name)
            let entry = terminology.entry(task: "total", structure: name, label: label)
            XCTAssertEqual(entry.category.value, field(row, "SegmentedPropertyCategoryCodeSequence.CodeValue"), name)
            XCTAssertEqual(entry.type.value, field(row, "SegmentedPropertyTypeCodeSequence.CodeValue"), name)
            XCTAssertEqual(entry.typeModifier?.value ?? "",
                           field(row, "SegmentedPropertyTypeModifierCodeSequence.CodeValue"), name)
            XCTAssertEqual(entry.anatomicRegion?.value ?? "", field(row, "AnatomicRegionSequence.CodeValue"), name)
            XCTAssertEqual("\(entry.red),\(entry.green),\(entry.blue)",
                           field(row, "DicomRGBColor").replacingOccurrences(of: " ", with: ""), name)
        }
    }

    func test_unknownLabel_getsLocalCodesAndAGeneratedColour() throws {
        let terminology = try LabelTerminology.bundled()
        for task in [nil, "total", "imported_task"] {
            let entry = terminology.entry(task: task, structure: "imported_structure", label: 42)
            XCTAssertFalse(entry.isMapped)
            XCTAssertNil(entry.displayName)
            XCTAssertEqual(entry.category.scheme, "99TSSWIFT")
            XCTAssertEqual(entry.type, .init(value: "L42", scheme: "99TSSWIFT", meaning: "imported_structure"))
            XCTAssertEqual([Int(entry.red), Int(entry.green), Int(entry.blue)],
                           LabelTerminology.generatedColor(index: 42, name: "imported_structure"))
        }
        // A known structure outside its task is not guessed from another task.
        XCTAssertFalse(terminology.entry(task: nil, structure: "spleen", label: 1).isMapped)
    }

    /// RFC 4180 rows: quoted fields may hold commas, `""` is a quote, and lines end in CRLF or LF.
    private static func rows(of text: String) -> [[String]] {
        var rows: [[String]] = [], row: [String] = [], field = ""
        var quoted = false, previousWasQuote = false
        for character in text {
            if quoted {
                if character == "\"" { quoted = false; previousWasQuote = true } else { field.append(character) }
                continue
            }
            switch character {
            case "\"":
                if previousWasQuote { field.append("\"") }
                quoted = true
            case ",":
                row.append(field); field = ""
            case "\n", "\r\n", "\r":
                row.append(field); field = ""
                if row != [""] { rows.append(row) }
                row = []
            default:
                field.append(character)
            }
            previousWasQuote = false
        }
        row.append(field)
        if row != [""] { rows.append(row) }
        return rows
    }
}
