#!/usr/bin/env python3
"""Upstream's postprocessing rules on synthetic volumes, for Isis issue #2760.

Each case runs the pinned upstream checkout's own `postprocessing.py` functions, called as `nnunet.py` calls them
on the model's grid (auxiliary labels, `body`, `vertebrae_pp`, `--remove_small_blobs`) or on the original grid
(`vertebrae_pp_refined`), and records the input and the result. `CompactPostprocessingReferenceTests` repeats
every case in Swift.

    python3 tools/mlx_postprocessing_reference.py --output validation/mlx/postprocessing/2760-rules.json

Volumes are stored X fastest, one byte per voxel, in Base64.
"""
from __future__ import annotations

import argparse
import base64
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

from prepare_mlx_model import write_json


def upstream(checkout):
    sys.path.insert(0, str(Path(checkout).resolve()))
    from totalsegmentator import postprocessing
    from totalsegmentator.map_to_binary import class_map
    return postprocessing, class_map


def model_grid(pp, class_map, task, data, spacing, remove_small_blobs):
    """`nnunet.py`'s rules on the model's grid, in its order, on an image whose zooms are `spacing`."""
    img_pred = nib.Nifti1Image(data, np.diag([*spacing, 1.0]))
    img_pred = pp.remove_auxiliary_labels(img_pred, task)
    if task == "body":
        img_pred_pp = pp.keep_largest_blob_multilabel(img_pred.get_fdata().astype(np.uint8), class_map[task],
                                                      ["body_trunc"], debug=False, quiet=True)
        img_pred = nib.Nifti1Image(img_pred_pp, img_pred.affine)
        vox_vol = np.prod(img_pred.header.get_zooms())
        img_pred_pp = pp.remove_small_blobs_multilabel(img_pred.get_fdata().astype(np.uint8), class_map[task],
                                                       ["body_extremities"], interval=[50000 / vox_vol, 1e10],
                                                       debug=False, quiet=True)
        img_pred = nib.Nifti1Image(img_pred_pp, img_pred.affine)
    if task == "vertebrae_pp":
        voxel_spacing = img_pred.header.get_zooms()
        vox_vol = np.prod(img_pred.header.get_zooms())
        img_pred_pp = pp.postprocess_vertebrae_pp(img_pred.get_fdata().astype(np.uint8), class_map[task],
                                                  voxel_volume=vox_vol, voxel_spacing=voxel_spacing)
        img_pred = nib.Nifti1Image(img_pred_pp, img_pred.affine)
    if remove_small_blobs:
        vox_vol = np.prod(img_pred.header.get_zooms())
        img_pred_pp = pp.remove_small_blobs_multilabel(img_pred.get_fdata().astype(np.uint8), class_map[task],
                                                       list(class_map[task].values()),
                                                       interval=[remove_small_blobs / vox_vol, 1e10],
                                                       debug=False, quiet=True)
        img_pred = nib.Nifti1Image(img_pred_pp, img_pred.affine)
    return img_pred.get_fdata().astype(np.uint8)


def encode(volume):
    return base64.b64encode(np.asarray(volume, dtype=np.uint8).ravel(order="F").tobytes()).decode()


def boxes(shape, items):
    volume = np.zeros(shape, dtype=np.uint8)
    for label, lower, upper in items:
        volume[tuple(slice(low, high) for low, high in zip(lower, upper))] = label
    return volume


def sphere(volume, label, center, radius):
    grid = np.indices(volume.shape)
    inside = sum((axis - c) ** 2 for axis, c in zip(grid, center)) <= radius ** 2
    volume[inside] = label


def cases():
    rng = np.random.default_rng(2760)
    # kidney_cysts: cysts, kidneys (auxiliary 3 and 4) and specks of every label.
    cysts = boxes((14, 12, 10), [(3, (1, 1, 1), (6, 10, 8)), (4, (8, 1, 1), (13, 10, 8)),
                                 (1, (2, 2, 2), (4, 5, 5)), (2, (9, 3, 3), (12, 6, 7))])
    specks = rng.random(cysts.shape) < 0.03
    cysts[specks] = rng.integers(1, 5, cysts.shape)[specks]
    yield {"name": "kidney_cysts auxiliary labels", "task": "kidney_cysts", "spacing": [1.5, 1.5, 1.5],
           "input": cysts}
    yield {"name": "kidney_cysts with small blobs removed", "task": "kidney_cysts", "spacing": [3.0, 3.0, 3.0],
           "removeSmallBlobs": 200, "input": cysts}
    # body at 6 mm (216 mm³ a voxel): two trunk blobs of equal size, whose first in raster order is kept, and
    # a larger one; extremities of 231, 232 and 300 voxels around the 231.48-voxel limit.
    body = np.zeros((20, 18, 16), dtype=np.uint8)
    body[1:4, 1:4, 1:4] = 1
    body[15:18, 1:4, 1:4] = 1
    body[5:12, 5:12, 5:10] = 1
    body[0:11, 13:17, 0:5] = 2
    body[13:20, 13:17, 0:8] = 2
    body[0:7, 0:3, 8:16] = 2
    body[0, 0, 7] = 2
    body[19, 17, 15] = 2
    tie = np.zeros((10, 10, 10), dtype=np.uint8)
    tie[0:2, 0:2, 0:2] = 1
    tie[6:8, 6:8, 6:8] = 1
    tie[0:2, 6:8, 0:2] = 1
    yield {"name": "body: largest trunk and small extremities", "task": "body", "spacing": [6.0, 6.0, 6.0],
           "input": body}
    yield {"name": "body: equal trunks keep the first in raster order", "task": "body", "spacing": [6.0, 6.0, 6.0],
           "input": tie}
    # vertebrae_pp: bodies stacked along Z.
    separate = boxes((12, 11, 40), [(20, (3, 3, 2), (9, 8, 7)), (21, (3, 3, 9), (9, 8, 14)),
                                    (22, (3, 3, 16), (9, 8, 21)), (23, (4, 3, 23), (9, 8, 28)),
                                    (24, (3, 3, 30), (9, 9, 35))])
    yield {"name": "vertebrae_pp: separate bodies are only dilated", "task": "vertebrae_pp",
           "spacing": [1.5, 1.5, 1.5], "input": separate}
    yield {"name": "vertebrae_pp: anisotropic dilation", "task": "vertebrae_pp", "spacing": [0.8, 0.8, 1.3],
           "input": separate}
    mixed = boxes((12, 11, 40), [(24, (3, 3, 2), (9, 8, 7)), (23, (3, 3, 9), (9, 8, 12)),
                                 (22, (3, 3, 12), (9, 8, 14)), (21, (3, 3, 16), (9, 8, 21)),
                                 (20, (4, 3, 23), (9, 8, 28)), (18, (3, 3, 30), (9, 9, 35))])
    mixed[0:2, 0:2, 37:39] = 17   # 8 voxels, 27 mm³: removed
    mixed[0:3, 0:3, 0:4] = 19     # 36 voxels, 121.5 mm³: kept, lowest
    yield {"name": "vertebrae_pp: touching labels are counted from the bottom", "task": "vertebrae_pp",
           "spacing": [1.5, 1.5, 1.5], "input": mixed}
    head = boxes((12, 11, 30), [(1, (3, 3, 24), (9, 8, 28)), (2, (3, 3, 18), (9, 8, 22)), (3, (3, 3, 14), (9, 8, 18)),
                                (5, (3, 3, 8), (9, 8, 12)), (6, (3, 3, 2), (9, 8, 6))])
    yield {"name": "vertebrae_pp: C1 without L5 counts from the top", "task": "vertebrae_pp",
           "spacing": [1.5, 1.5, 1.5], "input": head}
    # Equal centroids keep the component order of the raster scan.
    level = boxes((16, 8, 12), [(22, (1, 2, 2), (5, 6, 7)), (23, (5, 2, 2), (6, 6, 7)), (21, (9, 2, 2), (14, 6, 7))])
    yield {"name": "vertebrae_pp: equal centroids keep the raster order", "task": "vertebrae_pp",
           "spacing": [1.5, 1.5, 1.5], "input": level}
    # vertebrae_pp_refined on the original grid.
    refined = boxes((14, 12, 24), [(20, (4, 4, 2), (10, 9, 7)), (21, (4, 4, 10), (10, 9, 15)),
                                   (22, (4, 4, 18), (10, 9, 22))])
    vertebral = boxes((14, 12, 24), [(1, (2, 2, 1), (12, 11, 8)), (2, (2, 2, 8), (12, 11, 9)),
                                     (1, (2, 2, 9), (12, 11, 16)), (1, (3, 3, 17), (11, 10, 23))])
    yield {"name": "vertebrae_pp_refined: dilated within the vertebral bodies", "rule": "refinement",
           "task": "vertebrae_pp", "spacing": [0.7, 0.7, 1.1], "input": refined, "bodies": vertebral}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=Path("../../TotalSegmentator"))
    args = parser.parse_args()
    pp, class_map = upstream(args.upstream)
    records = []
    for case in cases():
        spacing = tuple(np.float32(value) for value in case["spacing"])
        data = case["input"]
        if case.get("rule") == "refinement":
            result = pp.refine_vertebrae_pp_with_body_mask(data.copy(), case["bodies"], class_map[case["task"]],
                                                           voxel_spacing=spacing, dilation_mm=2)
        else:
            result = model_grid(pp, class_map, case["task"], data.copy(), spacing, case.get("removeSmallBlobs"))
        record = {"name": case["name"], "rule": case.get("rule", "modelGrid"), "task": case["task"],
                  "spacingXYZ": case["spacing"], "dimensionsXYZ": list(data.shape), "input": encode(data),
                  "expected": encode(result)}
        if "removeSmallBlobs" in case:
            record["removeSmallBlobsCubicMillimeters"] = case["removeSmallBlobs"]
        if "bodies" in case:
            record["bodies"] = encode(case["bodies"])
        if np.array_equal(data, result):
            raise ValueError(f"{case['name']}: the rule changed nothing")
        records.append(record)
    # The ellipsoid element, whose grid starts at -radius in steps of one voxel, for spacings of real grids.
    elements = []
    for spacing in ([1.5, 1.5, 1.5], [0.8, 0.8, 1.3], [0.7, 0.7, 1.1], [0.48828125, 0.48828125, 0.7],
                    [6.0, 6.0, 6.0], [0.5, 0.75, 1.0]):
        for millimeters in (2, 3):
            element = pp.get_ellipsoid_structuring_element(tuple(np.float32(v) for v in spacing), millimeters)
            center = [size // 2 for size in element.shape]
            elements.append({"spacingXYZ": spacing, "radiusMillimeters": millimeters, "shapeXYZ": list(element.shape),
                             "offsetsXYZ": [[int(i) - c for i, c in zip(index, center)]
                                            for index in np.argwhere(element)]})
    write_json(args.output, {"format": "ts-mlx-postprocessing-reference-v1",
                             "source": "upstream totalsegmentator/postprocessing.py, called as nnunet.py calls it",
                             "cases": records, "ellipsoids": elements})


if __name__ == "__main__":
    main()
