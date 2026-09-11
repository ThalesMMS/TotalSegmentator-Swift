import Foundation
import TotalSegmentatorCore

let rpc = NativeRPC()
if CommandLine.arguments.dropFirst().first == "export-dicom" {
    do { try DICOMExportCLI.run(Array(CommandLine.arguments.dropFirst(2))) }
    catch { FileHandle.standardError.write(Data(("ts-swift: \(error)\n").utf8)); exit(1) }
} else if CommandLine.arguments.dropFirst().first == "segment" {
    do { try SegmentationCLI.run(Array(CommandLine.arguments.dropFirst(2))) }
    catch {
        FileHandle.standardError.write(Data(("ts-swift: \(error)\n").utf8))
        exit(1)
    }
} else if CommandLine.arguments.contains("--help") {
    print("""
    ts-swift — native Swift volume-processing RPC
    Usage: ts-swift [--capabilities | --request request.json]
    Segmentation: ts-swift segment --help
    DICOM output: ts-swift export-dicom --help
    Without arguments: one JSON request and response per line on stdin/stdout.
    This experimental backend is NOT a certified replacement for TotalSegmentator.
    Unsupported operations return explicit errors; no Python fallback is used.
    """)
} else if CommandLine.arguments.contains("--capabilities") {
    let response = rpc.execute(["operation":"capabilities"])
    let data = try JSONSerialization.data(withJSONObject:response,options:[.prettyPrinted,.sortedKeys])
    print(String(decoding:data,as:UTF8.self))
} else if let index = CommandLine.arguments.firstIndex(of:"--request"), index+1 < CommandLine.arguments.count {
    let data = try Data(contentsOf:URL(fileURLWithPath:CommandLine.arguments[index+1]))
    guard let request = try JSONSerialization.jsonObject(with:data) as? [String:Any] else { throw TSError.invalid("Expected JSON object") }
    let result = rpc.execute(request)
    print(String(decoding:try JSONSerialization.data(withJSONObject:result,options:[.sortedKeys]),as:UTF8.self))
    if result["ok"] as? Bool == false { exit(1) }
} else {
    while let line = readLine(strippingNewline:true) {
        do {
            guard let data = line.data(using:.utf8), let request = try JSONSerialization.jsonObject(with:data) as? [String:Any] else {
                throw TSError.invalid("Expected a JSON request object")
            }
            let response = rpc.execute(request)
            let output = try JSONSerialization.data(withJSONObject:response,options:[.sortedKeys])
            FileHandle.standardOutput.write(output)
            FileHandle.standardOutput.write(Data([10]))
        } catch {
            let response: [String:Any] = ["protocol":1,"backend":"swift-native","ok":false,"error":["code":"protocol_error","message":String(describing:error)]]
            let output = try JSONSerialization.data(withJSONObject:response,options:[.sortedKeys])
            FileHandle.standardOutput.write(output); FileHandle.standardOutput.write(Data([10]))
        }
    }
}
