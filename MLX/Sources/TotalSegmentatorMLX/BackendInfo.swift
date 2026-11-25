//
//  BackendInfo.swift
//  TotalSegmentatorMLX
//
//  Records the MLX backend revision and tensor layout used by the segmentation implementation.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation

public enum MLXBackendInfo {
    public static let revision = "19601207e9a0de51e03ee6ec0c3c5f3784275075"
    public static let layout = "NDHWC"
}
