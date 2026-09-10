import Foundation

public struct LabelCatalog: Sendable {
    public var maps: [String:[Int:String]]
    public var commercialModels: [String:Int]
    public init() throws {
        guard let url = Bundle.module.url(forResource: "labels", withExtension: "json"),
              let root = try JSONSerialization.jsonObject(with: Data(contentsOf:url)) as? [String:Any],
              let rawMaps = root["class_map"] as? [String:[String:String]],
              let commercial = root["commercial_models"] as? [String:Int] else { throw TSError.io("Cannot read label catalog") }
        var maps = [String:[Int:String]]()
        for (task, entries) in rawMaps {
            var converted = [Int:String]()
            for (key,name) in entries {
                guard let label = Int(key), label > 0 else { throw TSError.invalid("Invalid catalog label") }
                converted[label] = name
            }
            maps[task] = converted
        }
        self.maps = maps; self.commercialModels = commercial
    }
    public func map(_ task: String) throws -> [Int:String] {
        guard let map = maps[task] else { throw TSError.invalid("Unknown task: \(task)") }
        return map
    }
    public static func select(_ map: [Int:String], first: Int, last: Int) throws -> [Int:String] {
        guard first <= last else { throw TSError.invalid("Invalid label range: first_label (\(first)) is greater than last_label (\(last))") }
        let missing = (first...last).filter { map[$0] == nil }
        guard missing.isEmpty else { throw TSError.invalid("Source label map is missing expected label(s): \(missing)") }
        return Dictionary(uniqueKeysWithValues: (first...last).enumerated().map { ($0.offset+1,map[$0.element]!) })
    }
    public func exports() throws -> [String:Any] {
        let total = try map("total"), mr = try map("total_mr"), head = try map("headneck_muscles")
        let parts = try ["class_map_part_organs":Self.select(total,first:1,last:24),
                         "class_map_part_vertebrae":Self.select(total,first:25,last:50),
                         "class_map_part_cardiac":Self.select(total,first:51,last:68),
                         "class_map_part_muscles":Self.select(total,first:69,last:91),
                         "class_map_part_ribs":Self.select(total,first:92,last:117),"test":map("test")]
        return try ["class_map":maps.mapValues(stringKeys),"commercial_models":commercialModels,
                "class_map_5_parts":parts.mapValues(stringKeys),
                "class_map_parts_mr":["class_map_part_organs":stringKeys(Self.select(mr,first:1,last:29)),"class_map_part_muscles":stringKeys(Self.select(mr,first:30,last:50))],
                "class_map_parts_headneck_muscles":["class_map_part_muscles_1":stringKeys(Self.select(head,first:1,last:11)),"class_map_part_muscles_2":stringKeys(Self.select(head,first:12,last:23))],
                "map_taskid_to_partname_ct":["291":"class_map_part_organs","292":"class_map_part_vertebrae","293":"class_map_part_cardiac","294":"class_map_part_muscles","295":"class_map_part_ribs","517":"test"],
                "map_taskid_to_partname_mr":["850":"class_map_part_organs","851":"class_map_part_muscles"],
                "map_taskid_to_partname_headneck_muscles":["778":"class_map_part_muscles_1","779":"class_map_part_muscles_2"]]
    }
    private func stringKeys(_ map: [Int:String]) -> [String:String] {
        Dictionary(uniqueKeysWithValues: map.map { (String($0.key),$0.value) })
    }
}

public enum Device {
    public static func validate(_ value: String) throws -> String {
        if ["cpu","gpu","mps"].contains(value) { return value }
        if value.hasPrefix("gpu:"), value.count > 4,
           value.dropFirst(4).unicodeScalars.allSatisfy({ (48...57).contains($0.value) }) { return value }
        throw TSError.invalid("Invalid device type '\(value)'. Use cpu, gpu, mps, or gpu:<nonnegative integer>.")
    }
}
