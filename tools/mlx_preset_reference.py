#!/usr/bin/env python3
"""Run a task as upstream does, on CPU, for Isis issues #2757 and #2759.

It calls the pinned upstream checkout's own `nnUNet_predict_image` as `python_api.totalsegmentator` does:
the crop model on the whole volume (with `--robust_crop` unless `--no-robust-crop`), or, for a crop by another
task, that task's whole run without `--robust_crop`; then the task's model, or its parts, on the union of the
region's labels grown by the catalog's margin. `python_api` itself is not used, so no usage statistics are
sent. Weights come from the local source ZIPs (`nnUNet_results`); nothing is downloaded. `--device mps` runs the
same code on PyTorch's Metal backend: this PyTorch has no oneDNN, so the CPU's 3D convolutions unfold each block
and a 0.5 mm model needs more memory than a 24 GB Mac has.

    python3 tools/mlx_preset_reference.py --task pleural_pericard_effusion \\
      --input ../../TotalSegmentator/tests/reference_files/example_ct.nii.gz --output .mlx-validation/preset/315 \\
      --isis-region total=<labels.u8 of the Isis total fast run on the same input>

`--isis-step` predicts with the catalog's window step where Isis departs from upstream: 0.5 instead of 0.8 for
`total` fast and fastest (Isis issue #2767).

Labels are written X fastest in the original grid, as `ts-mlx-volume-validate` writes them.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import types

import nibabel as nib
import numpy as np

from prepare_mlx_model import sha256, write_json

CATALOG = Path(__file__).resolve().parent.parent / "Sources/TotalSegmentatorCore/Resources/TaskCatalog.json"
cropping_module = None
# With --isis-step, the window step of the catalog profile being predicted instead of upstream's (Isis issue #2767).
use_isis_step = False
step_override = None


def upstream(checkout, weights):
    os.environ["nnUNet_results"] = str(Path(weights).resolve())
    os.environ.setdefault("nnUNet_raw", str(Path(weights).resolve()))
    os.environ.setdefault("nnUNet_preprocessed", str(Path(weights).resolve()))
    sys.path.insert(0, str(Path(checkout).resolve()))
    # Only the DICOM input path imports it; this run reads NIfTI.
    sys.modules.setdefault("dicom2nifti", types.ModuleType("dicom2nifti"))
    from totalsegmentator import cropping, nnunet
    from totalsegmentator.map_to_binary import class_map
    predict_v2 = nnunet.nnUNetv2_predict

    def predict_with_step(*args, step_size=0.5, **kwargs):
        return predict_v2(*args, step_size=step_size if step_override is None else step_override, **kwargs)

    nnunet.nnUNetv2_predict = predict_with_step
    return nnunet, cropping, class_map


def box(mask, image, margin):
    """`crop_to_mask`'s box: the margin in voxels of the NIfTI zooms nibabel derives from the affine."""
    copy = nib.Nifti1Image(image.get_fdata(), image.affine)
    bounds = cropping_module.get_bbox_from_mask(mask, outside_value=0,
                                                addon=(np.array(margin) / copy.header.get_zooms()).astype(int))
    return [[int(low), int(high)] for low, high in bounds]


def equivalence(reference, native):
    """The epic's criteria: agreement ≥ 99.5 %, Dice ≥ 0.99 for structures of at least 100 voxels, none missing."""
    dice, missing = {}, []
    for value in np.unique(reference[reference > 0]):
        expected, actual = reference == value, native == value
        if not actual.any():
            missing.append(int(value))
        if expected.sum() >= 100:
            dice[str(int(value))] = float(2 * (expected & actual).sum() / (expected.sum() + actual.sum()))
    agreement = float((reference == native).mean())
    return {"agreement": agreement, "dice": dice, "minimumDice": min(dice.values(), default=1.0),
            "missingStructures": missing,
            "passed": agreement >= .995 and min(dice.values(), default=1.0) >= .99 and not missing}


def predict(nnunet, image, task, profile, *, crop=None, margin=None, common, **extra):
    """One `nnUNet_predict_image` call of a catalog profile: one dataset, or its parts combined."""
    global step_override
    step_override = profile["step"] if use_isis_step else None
    datasets = profile["datasets"]
    folds = None if profile["folds"] == "all" else profile["folds"]
    labels, _, _ = nnunet.nnUNet_predict_image(
        image, None, datasets[0] if len(datasets) == 1 else datasets, model=profile["configuration"],
        folds=folds, trainer=profile["trainer"], plans=profile["plans"], resample=profile["resample"], crop=crop,
        task_name=task, crop_addon=margin, **common, **extra)
    return labels


def run_task(nnunet, class_map, catalog, image, task, profile_name, *, robust, common, report, isis_regions,
             crop_by_isis_region=False, roi_subset=None):
    """The task as `python_api.totalsegmentator` runs it; a crop by another task recurses without --robust_crop,
    as upstream does. `crop_by_isis_region` crops by the Isis labels of the crop task instead of running it, so
    the task's own stage is compared on the same box."""
    record = next(item for item in catalog["tasks"] if item["task"] == task)
    profile = record["profiles"][profile_name]
    region = record.get("crop")
    if roi_subset:
        # python_api with --roi_subset: the total model of the crop (3 mm with --robust_crop, 6 mm otherwise)
        # bounds the structures with 20 mm, and nnUNet_predict_image runs only the parts that predict them.
        fast = record["profiles"]["fast"]["datasets"][0]
        fastest = record["profiles"]["fastest"]["datasets"][0]
        region = {"labels": sorted(roi_subset), "marginMillimeters": [20, 20, 20],
                  "model": {"task": task, "profile": "fast", "dataset": fast},
                  "upstreamModel": {"task": task, "profile": "fastest", "dataset": fastest}}
    refinement = (record.get("postprocessing") or {}).get("vertebraeBodyRefinement")
    if refinement is not None:
        # As python_api does for vertebrae_pp_refined: the vertebral-body mask first, then the model predicted as
        # vertebrae_pp (with its own postprocessing) and refined by the mask on the original grid (Isis #2770).
        body_record = next(item for item in catalog["tasks"] if item["task"] == refinement["task"])
        body = predict(nnunet, image, refinement["task"], next(iter(body_record["profiles"].values())),
                       common=common)
        return predict(nnunet, image, task.removesuffix("_refined"), profile, common=common,
                       vertebrae_body_mask=body, output_task_name=task)
    if region is None:
        return predict(nnunet, image, task, profile, common=common)
    model = region["model"] if robust else region["upstreamModel"]
    crop_record = next(item for item in catalog["tasks"] if item["task"] == model["task"])
    crop_profile_name = model.get("profile") or next(iter(crop_record["profiles"]))
    if crop_by_isis_region and model["task"] in isis_regions:
        organs = None
    elif model.get("dataset"):
        organs = predict(nnunet, image, model["task"], crop_record["profiles"][crop_profile_name], common=common)
    else:
        organs = run_task(nnunet, class_map, catalog, image, model["task"], crop_profile_name, robust=False,
                          common=common, report=report, isis_regions=isis_regions)
    names = {name: value for value, name in class_map[model["task"]].items()}
    values = [names[name] for name in region["labels"]]
    margin = region["marginMillimeters"]
    stage = {"task": task, "cropModel": model, "regionLabels": region["labels"], "marginMillimeters": margin}
    if organs is not None:
        organs_data = np.asanyarray(organs.dataobj)
        mask = np.isin(organs_data, values).astype(np.uint8)
        stage["box"] = box(mask, image, margin) if mask.sum() else None
    if model["task"] in isis_regions:
        isis = np.fromfile(isis_regions[model["task"]], dtype=np.uint8).reshape(image.shape, order="F")
        isis_mask = np.isin(isis, values).astype(np.uint8)
        stage["boxFromIsisRegion"] = box(isis_mask, image, margin) if isis_mask.sum() else None
        if organs is None:
            mask = isis_mask
            stage["croppedByIsisRegion"] = True
        else:
            stage["regionAgreement"] = float((isis == organs_data.astype(np.uint8)).mean())
    report.setdefault("stages", []).append(stage)
    affine = (image if organs is None else organs).affine
    extra = {"roi_subset": sorted(roi_subset)} if roi_subset else {}
    return predict(nnunet, image, task, profile, crop=nib.Nifti1Image(mask, affine), margin=margin, common=common,
                   **extra)


def main():
    global cropping_module, use_isis_step
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--profile", default="standard")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=Path("../../TotalSegmentator"))
    parser.add_argument("--weights", type=Path, default=Path(".mlx-models/source"))
    parser.add_argument("--no-robust-crop", action="store_true",
                        help="Crop CT tasks with upstream's default 6 mm total model instead of --robust_crop")
    parser.add_argument("--isis-region", action="append", default=[], metavar="TASK=LABELS",
                        help="Isis labels (u8, X fastest) of a crop task on --input, to compare the box it gives")
    parser.add_argument("--crop-by-isis-region", action="store_true",
                        help="Crop by the --isis-region labels instead of running the crop task")
    parser.add_argument("--native", action="append", default=[], metavar="NAME=LABELS",
                        help="Isis labels (u8, X fastest) to compare with the reference; repeatable")
    parser.add_argument("--roi-subset", help="Comma-separated structures of total or total_mr (--roi_subset)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--isis-step", action="store_true",
                        help="Predict with the catalog's window step where Isis departs from upstream (total fast, fastest)")
    args = parser.parse_args()

    use_isis_step = args.isis_step
    nnunet, cropping_module, class_map = upstream(args.upstream, args.weights)
    import torch
    torch.set_num_threads(args.threads)
    catalog = json.loads(CATALOG.read_text())
    image = nib.load(args.input)
    common = dict(tta=False, multilabel_image=True, crop_path=None, nora_tag="None", preview=False,
                  save_binary=False, nr_threads_resampling=1, nr_threads_saving=1, output_type="nifti",
                  statistics=False, quiet=True, verbose=False, test=0, skip_saving=False, device=args.device,
                  debug=False, resampling_order=1)
    report = {"format": "ts-mlx-preset-reference-v2", "task": args.task, "profile": args.profile,
              "robustCrop": not args.no_robust_crop, "cropByIsisRegion": args.crop_by_isis_region,
              "isisStep": args.isis_step, "roiSubset": args.roi_subset,
              "input": {"file": args.input.name, "sha256": sha256(args.input), "shapeXYZ": list(image.shape)},
              "upstreamCommit": catalog["upstream"]["commit"],
              "reference": f"upstream nnUNet_predict_image on {args.device.upper()}, no TTA"}
    isis_regions = dict(item.split("=", 1) for item in args.isis_region)
    segmentation = run_task(nnunet, class_map, catalog, image, args.task, args.profile,
                            robust=not args.no_robust_crop, common=common, report=report, isis_regions=isis_regions,
                            crop_by_isis_region=args.crop_by_isis_region,
                            roi_subset=args.roi_subset.split(",") if args.roi_subset else None)
    args.output.mkdir(parents=True, exist_ok=True)
    labels = np.asarray(segmentation.dataobj, dtype=np.uint8)
    labels.ravel(order="F").tofile(args.output / "labels.u8")
    report["labels"] = {"file": "labels.u8", "sha256": sha256(args.output / "labels.u8"),
                        "counts": {str(value): int(count) for value, count in
                                   zip(*np.unique(labels, return_counts=True))}}
    report["comparisons"] = {}
    for item in args.native:
        name, path = item.split("=", 1)
        native = np.fromfile(path, dtype=np.uint8).reshape(image.shape, order="F")
        report["comparisons"][name] = {"sha256": sha256(Path(path)), **equivalence(labels, native)}
    write_json(args.output / "reference.json", report)
    print(json.dumps({"stages": report.get("stages"), "comparisons": report["comparisons"]}))


if __name__ == "__main__":
    main()
