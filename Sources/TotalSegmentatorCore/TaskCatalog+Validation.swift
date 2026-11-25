//
//  TaskCatalog+Validation.swift
//  TotalSegmentatorCore
//
//  Validates TotalSegmentator task profiles, label mappings, crop settings, and dataset references.
//
//  Thales Matheus Mendonça Santos — September 2026
//

import Foundation

extension TaskCatalog {
    /// Structural checks: unique tasks and labels, parts that cover the labels, crop and refinement models that
    /// name a task of the catalog with the labels asked of it, and weights for every dataset a task needs.
    public func validate() throws {
        guard format == Self.expectedFormat else {
            throw TSError.unsupported("Task catalog format \(format)")
        }
        guard upstream.commit.count == 40, upstream.commit.allSatisfy(\.isHexDigit),
              !upstream.sources.isEmpty,
              upstream.sources.values.allSatisfy({ $0.count == 64 && $0.allSatisfy(\.isHexDigit) }) else {
            throw TSError.invalid("The task catalog does not identify its upstream commit and sources")
        }
        var names = Set<String>()
        for record in tasks where !names.insert(record.task).inserted {
            throw TSError.invalid("Task \(record.task) appears twice in the catalog")
        }
        for record in tasks {
            try validate(record)
        }
    }

    private func validate(_ record: Record) throws {
        let task = record.task
        guard !record.labels.isEmpty, record.labels.keys.allSatisfy({ $0 > 0 }),
              Set(record.labels.values).count == record.labels.count else {
            throw TSError.invalid("Task \(task) needs unique labels with positive values")
        }
        switch (record.availability.status, record.license) {
        case (.supported, .licensed):
            throw TSError.invalid("Licensed task \(task) cannot be supported")
        case (.excluded, _) where (record.availability.reason ?? "").isEmpty:
            throw TSError.invalid("Excluded task \(task) needs a reason")
        default:
            break
        }
        let runnable = record.availability.status == .supported || record.license == .licensed
        guard !runnable || !record.profiles.isEmpty else {
            throw TSError.invalid("Task \(task) has no profile")
        }
        for (name, profile) in record.profiles {
            try validate(profile, named: name, of: record)
        }
        if let crop = record.crop {
            try validate(crop, of: record)
        }
        if let postprocessing = record.postprocessing {
            try validate(postprocessing, of: record)
        }
    }

    private func validate(_ profile: Profile, named name: ProfileName, of record: Record) throws {
        let label = "\(record.task) \(name.rawValue)"
        guard !profile.datasets.isEmpty, Set(profile.datasets).count == profile.datasets.count,
              profile.step > 0, profile.step <= 1, profile.upstreamStep > 0, profile.upstreamStep <= 1 else {
            throw TSError.invalid("Profile \(label) needs distinct datasets and a step in (0, 1]")
        }
        if let resample = profile.resample, resample.count != 3 || !resample.allSatisfy({ $0 > 0 }) {
            throw TSError.invalid("Profile \(label) resamples to an invalid spacing")
        }
        if case .list(let folds) = profile.folds, folds.isEmpty || folds.contains(where: { $0 < 0 }) {
            throw TSError.invalid("Profile \(label) lists no valid fold")
        }
        try requireWeights(for: profile.datasets, of: record)
        guard profile.datasets.count > 1 else {
            guard profile.parts == nil else { throw TSError.invalid("Profile \(label) has parts but one dataset") }
            return
        }
        guard let parts = profile.parts, parts.map(\.dataset) == profile.datasets else {
            throw TSError.invalid("Profile \(label) needs one part per dataset, in dataset order")
        }
        var covered = Set<String>()
        for part in parts {
            guard !part.labels.isEmpty, Set(part.labels.values).isSubset(of: record.labels.values) else {
                throw TSError.invalid("Part \(part.name) of \(label) predicts labels the task does not have")
            }
            covered.formUnion(part.labels.values)
        }
        guard covered == Set(record.labels.values) else {
            throw TSError.invalid("The parts of \(label) do not cover the task's labels")
        }
    }

    private func validate(_ crop: Crop, of record: Record) throws {
        let task = record.task
        guard !crop.labels.isEmpty,
              crop.configuredMarginMillimeters.count == 3, crop.marginMillimeters.count == 3,
              (crop.configuredMarginMillimeters + crop.marginMillimeters).allSatisfy({ $0 >= 0 }),
              crop.differsFromUpstream == (crop.model != crop.upstreamModel) else {
            throw TSError.invalid("Task \(task) has an invalid crop")
        }
        for model in [crop.model, crop.upstreamModel] {
            let target = try resolve(model, from: record)
            guard Set(crop.labels).isSubset(of: target.labels.values) else {
                throw TSError.invalid("Task \(task) crops by labels \(model.task) does not predict")
            }
        }
    }

    private func validate(_ postprocessing: Postprocessing, of record: Record) throws {
        let task = record.task
        if let auxiliary = postprocessing.removeAuxiliaryLabels,
           auxiliary.isEmpty || !Set(auxiliary.keys).isDisjoint(with: record.labels.keys) {
            throw TSError.invalid("The auxiliary labels of \(task) overlap its labels")
        }
        let kept = (postprocessing.keepLargestBlob ?? []) + (postprocessing.removeSmallBlobs ?? []).flatMap(\.labels)
        guard Set(kept).isSubset(of: record.labels.values) else {
            throw TSError.invalid("The postprocessing of \(task) names labels the task does not have")
        }
        if let removeOutside = postprocessing.removeOutside {
            guard let crop = record.crop, removeOutside.dilationMillimeters >= 0,
                  Set(removeOutside.labels).isSubset(of: try resolve(crop.model, from: record).labels.values) else {
                throw TSError.invalid("Task \(task) removes outside labels its crop model does not predict")
            }
        }
        if let refinement = postprocessing.vertebraeBodyRefinement {
            _ = try resolve(refinement, from: record)
        }
    }

    /// The task a model reference names; a dataset, when given, must be that of the named profile.
    private func resolve(_ model: ModelReference, from record: Record) throws -> Record {
        guard model.task != record.task, let target = self.record(model.task) else {
            throw TSError.invalid("Task \(record.task) refers to \(model.task), which is not another task")
        }
        if let dataset = model.dataset {
            let datasets = model.profile.flatMap { target.profiles[$0]?.datasets }
                ?? target.profiles.values.flatMap(\.datasets)
            guard datasets.contains(dataset) else {
                throw TSError.invalid(
                    "Task \(record.task) refers to dataset \(dataset), which \(model.task) does not run")
            }
            try requireWeights(for: [dataset], of: record)
        }
        return target
    }

    /// An open task needs published weights; a licensed one needs its dataset listed.
    private func requireWeights(for datasets: [Int], of record: Record) throws {
        for dataset in datasets {
            guard let weights = self.datasets[dataset], !weights.folder.isEmpty else {
                throw TSError.invalid("Task \(record.task) needs dataset \(dataset), which the catalog does not list")
            }
            if record.availability.status == .supported, weights.url == nil {
                throw TSError.invalid("Task \(record.task) needs dataset \(dataset), which has no published weights")
            }
        }
    }
}
