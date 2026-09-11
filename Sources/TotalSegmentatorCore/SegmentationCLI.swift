import Foundation

public enum SegmentationCLI {
    public static func run(_ arguments: [String]) throws {
        if arguments.contains("--help") || arguments.contains("-h") {
            print("""
            ts-swift segment -i input.nii.gz|dicom-directory -o output --model exported_bundle [options]
            Native CPU inference; an exported task.json, graphs and weights are required.
              --model-root DIR     Registry directory; or set TS_SWIFT_MODEL_ROOT
              --output-type TYPE   nifti (default), rtstruct or dicom_seg
              --reference DIR      Source DICOM directory for DICOM output (inferred for DICOM input)
              --normalized-intensities Normalize intensities for statistics
              --task NAME          Must match the bundle's task (default: total)
              --model DIRECTORY    Exported bundle; or set TS_SWIFT_MODEL_DIR
              --ml, -ml            Write multilabel .nii/.nii.gz instead of per-label masks
              --fast / --fastest   Require a matching bundle profile; never select different weights silently
              --roi_subset NAMES   Space-separated subset of named labels
              --statistics         Write volume/intensity statistics
              --include-incomplete Include masks at image borders in statistics
              --tta                Enable the model's permitted mirror axes
              --device cpu         Other devices fail explicitly
              --quiet              Suppress progress (not errors)
            Existing destinations are never overwritten. No model downloads or Python fallback.
            """)
            return
        }
        var request: [String:Any] = ["operation":"segment","return_data":false]
        var quiet = false, index = 0, seen = Set<String>()
        while index < arguments.count {
            let flag = arguments[index]; index += 1
            func value() throws -> String {
                guard index < arguments.count, !arguments[index].hasPrefix("-") else { throw TSError.invalid("Missing value after \(flag)") }
                let result = arguments[index]; index += 1; return result
            }
            let key: String
            switch flag {
            case "-i","--input": key="input";request[key]=try value()
            case "-o","--output": key="output";request[key]=try value()
            case "--model-root": key="model_root";request[key]=try value()
            case "--output-type": key="output_format";request[key]=try value()
            case "--reference": key="reference_directory";request[key]=try value()
            case "--normalized-intensities": key="normalized_intensities";request[key]=true
            case "--model": key="model_directory";request[key]=try value()
            case "--task","-ta": key="task";request[key]=try value()
            case "--device": key="device";request[key]=try value()
            case "--ml","-ml": key="ml";request[key]=true
            case "--fast": key="fast";request[key]=true
            case "--fastest": key="fastest";request[key]=true
            case "--statistics","-s": key="statistics";request[key]=true
            case "--include-incomplete": key="exclude_border";request[key]=false
            case "--tta": key="tta";request[key]=true
            case "--quiet","-q": key="quiet";quiet=true
            case "--roi_subset":
                key="roi_subset";var names = [String]()
                while index < arguments.count, !arguments[index].hasPrefix("-") { names.append(arguments[index]);index += 1 }
                guard !names.isEmpty else { throw TSError.invalid("Empty --roi_subset") };request[key]=names
            default: throw TSError.unsupported("CLI argument \(flag)")
            }
            guard seen.insert(key).inserted else { throw TSError.invalid("Repeated CLI option \(flag)") }
        }
        if request["model_directory"] == nil && request["model_root"] == nil {
            request["model_directory"] = ProcessInfo.processInfo.environment["TS_SWIFT_MODEL_DIR"]
            if request["model_directory"] == nil { request["model_root"] = ProcessInfo.processInfo.environment["TS_SWIFT_MODEL_ROOT"] }
        }
        guard request["input"] != nil, request["output"] != nil, (request["model_directory"] != nil || request["model_root"] != nil) else {
            throw TSError.invalid("Input, output and exported model bundle are required; see ts-swift segment --help")
        }
        let response = try NativeRPC().segmentRequest(request) { name,done,total in
            if !quiet && (done == 0 || done == total) {
                FileHandle.standardError.write(Data(("\(name): \(done)/\(total)\n").utf8))
            }
        }
        let data = try JSONSerialization.data(withJSONObject:response,options:[.sortedKeys])
        print(String(decoding:data,as:UTF8.self))
    }
}
