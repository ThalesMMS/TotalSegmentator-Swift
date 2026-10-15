#!/usr/bin/env python3
"""Generate the TotalSegmentator task catalog from a pinned upstream checkout.

The catalog turns the upstream task configuration into data: one record per
task with its profiles, labels, crop, postprocessing and weights. Next to it,
the terminology table gives every (task, label) of the supported tasks its
SNOMED CT codes, display name and colour (Isis issue #2765). It reads the
pure-data upstream modules (`map_tasks_config.py`, `map_to_binary.py`,
`registry.py`) and restates the rules that live in code (`python_api.py`,
`nnunet.py`), refusing a checkout whose code no longer carries them. The same
commit always produces the same bytes.

    python3 tools/generate_task_catalog.py --upstream ../../TotalSegmentator
"""
from __future__ import annotations

import argparse
import colorsys
import csv
import hashlib
import json
import re
import runpy
import subprocess
import sys
import types
from collections import Counter
from pathlib import Path

PINNED_COMMIT = "d75c48db3b677181976fc548f9ef0c6344ac9867"
FORMAT = "isis-totalsegmentator-task-catalog-v1"
REPOSITORY = "https://github.com/wasserth/TotalSegmentator"
RELEASES = f"{REPOSITORY}/releases/download"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "Sources/TotalSegmentatorCore/Resources/TaskCatalog.json"
TERMINOLOGY_FORMAT = "isis-totalsegmentator-label-terminology-v1"
TERMINOLOGY_OUTPUT = DEFAULT_OUTPUT.with_name("LabelTerminology.json")
TERMINOLOGY_SOURCES = Path(__file__).resolve().parent / "terminology"
# The upstream TotalSegmentator table (Isis issue #2503) and SlicerTotalSegmentator's CSV and terminology,
# vendored unchanged (Isis issue #2765).
UPSTREAM_TABLE = "totalsegmentator_snomed_mapping.csv"
SLICER_TABLE = "slicer/totalsegmentator_snomed_mapping.csv"
SLICER_TERMS = "slicer/SegmentationCategoryTypeModifier-TotalSegmentator.term.json"
CODE_FIELDS = {
    "category": ("Category", "SegmentedPropertyCategoryCodeSequence"),
    "type": ("Type", "SegmentedPropertyTypeCodeSequence"),
    "typeModifier": ("TypeModifier", "SegmentedPropertyTypeModifierCodeSequence"),
    "anatomicRegion": ("Region", "AnatomicRegionSequence"),
    "anatomicRegionModifier": ("RegionModifier", "AnatomicRegionModifierSequence"),
}

SOURCES = [
    "setup.py",
    "totalsegmentator/map_tasks_config.py",
    "totalsegmentator/map_to_binary.py",
    "totalsegmentator/registry.py",
    "totalsegmentator/python_api.py",
    "totalsegmentator/nnunet.py",
    "totalsegmentator/libs.py",
]

# Rules the catalog restates from upstream code. Each must still be in the
# checkout, or the generator stops before writing.
CODE_RULES = {
    "totalsegmentator/python_api.py": [
        'crop_model_task = 852 if task.endswith("_mr") else 297',
        "crop_model_task = 298",
        'if crop is not None and ("body_trunc" in crop or "body_extremities" in crop):',
        "crop_model_task = 300",
        "crop_addon = [20,20,20] if crop_model is None else crop_addon",
        'prediction_task = "vertebrae_pp" if task == "vertebrae_pp_refined" else task',
        "vertebrae_body_mask, _, _ = nnUNet_predict_image(input, None, 305,",
    ],
    "totalsegmentator/nnunet.py": [
        'if task_name in ["total", "total_v3", "total_mr"]:\n            step_size = 0.8\n'
        "        else:\n            step_size = 0.5",
        "img_pred = remove_auxiliary_labels(img_pred, task_name)",
        'class_map[task_name], ["body_trunc"], debug=False, quiet=quiet)',
        "size_thr_mm3 = 50000",
        'class_map[task_name], ["body_extremities"],',
        'if task_name == "vertebrae_pp":',
    ],
    "totalsegmentator/libs.py": [
        'url = "https://github.com/wasserth/TotalSegmentator/releases/download"',
        'WEIGHTS_URL = f"{url}/{version}/{filename}.zip"',
    ],
}

# Tasks the epic leaves out, with the reason (decision of 2026-09-23).
EXCLUDED = {
    "total_v3": "Weights 831-837 were published on 2026-09-07 and are not in the upstream README yet; "
                "the decision is deferred.",
    "brain_aneurysm": "The weights are CC BY-NC 4.0, not Apache-2.0.",
    "total_highres_test": "The weights are not published upstream.",
    "test": "Internal upstream test task.",
}
LICENSED_REASON = "Licensed upstream model: Isis has no license flow."
# Profiles of supported tasks that failed the equivalence against upstream, with the reason (Isis issues #2767, #2768).
UNSUPPORTED_PROFILES = {
    ("total", "fastest"): "The FP16 6 mm model is not equivalent to upstream: minimum Dice 0.62 on a whole-body CT at "
                          "upstream's 0.8 window step and 0.92 at the same 0.5 step, where the FP32 model matches "
                          "exactly. It would need an FP32 bundle.",
    ("total_mr", "fast"): "The FP16 3 mm model is not equivalent to upstream on a lumbar-spine MR: minimum Dice 0.95 "
                          "(gluteus_medius_left), where the FP32 model matches exactly. It would need an FP32 bundle.",
    ("total_mr", "fastest"): "The FP16 6 mm model is not equivalent to upstream: minimum Dice 0.81 on an abdominal MR "
                             "at upstream's 0.8 window step.",
}
# Open tasks the MLX engine cannot run yet, with the reason (Isis issue #2767).
UNSUPPORTED = {
    "lung_nodules": "Dataset913 is a ResidualEncoderUNet (nnUNetResEncUNetLPlans); the MLX network implements "
                    "only PlainConvUNet.",
}

# Name and group of each task in the task picker.
PRESENTATION = {
    "total": ("Total (multi-organ)", "Whole Body"),
    "total_v3": ("Total v3 (multi-organ)", "Whole Body"),
    "body": ("Body", "Whole Body"),
    "body_mr": ("Body MR", "Whole Body"),
    "vertebrae_mr": ("Vertebrae MR", "Musculoskeletal"),
    "lung_vessels": ("Lung Vessels", "Thorax and Cardiac"),
    "lung_vessels_LEGACY": ("Lung Vessels (legacy)", "Thorax and Cardiac"),
    "cerebral_bleed": ("Cerebral Bleed", "Neuro and Head/Neck"),
    "hip_implant": ("Hip Implant", "Musculoskeletal"),
    "coronary_arteries": ("Coronary Arteries", "Thorax and Cardiac"),
    "coronary_arteries_LEGACY": ("Coronary Arteries (legacy)", "Thorax and Cardiac"),
    "pleural_pericard_effusion": ("Pleural/Pericardial Effusion", "Thorax and Cardiac"),
    "test": ("Test", "Other Focused Tasks"),
    "appendicular_bones": ("Appendicular Bones", "Musculoskeletal"),
    "appendicular_bones_mr": ("Appendicular Bones MR", "Musculoskeletal"),
    "tissue_types": ("Tissue Types", "Tissue and Body Composition"),
    "heartchambers_highres": ("Heart Chambers Highres", "Thorax and Cardiac"),
    "face": ("Face", "Neuro and Head/Neck"),
    "vertebrae_body": ("Vertebrae Body", "Musculoskeletal"),
    "vertebrae_pp": ("Vertebrae PP", "Musculoskeletal"),
    "vertebrae_pp_refined": ("Vertebrae PP Refined", "Musculoskeletal"),
    "total_mr": ("Total MR", "Whole Body"),
    "tissue_types_mr": ("Tissue Types MR", "Tissue and Body Composition"),
    "tissue_4_types": ("Tissue 4 Types", "Tissue and Body Composition"),
    "face_mr": ("Face MR", "Neuro and Head/Neck"),
    "head_glands_cavities": ("Head Glands and Cavities", "Neuro and Head/Neck"),
    "head_muscles": ("Head Muscles", "Neuro and Head/Neck"),
    "headneck_bones_vessels": ("Head/Neck Bones and Vessels", "Neuro and Head/Neck"),
    "headneck_muscles": ("Head/Neck Muscles", "Neuro and Head/Neck"),
    "brain_structures": ("Brain Structures", "Neuro and Head/Neck"),
    "liver_vessels": ("Liver Vessels", "Abdomen"),
    "liver_lesions": ("Liver Lesions", "Abdomen"),
    "liver_lesions_mr": ("Liver Lesions MR", "Abdomen"),
    "oculomotor_muscles": ("Oculomotor Muscles", "Neuro and Head/Neck"),
    "thigh_shoulder_muscles": ("Thigh/Shoulder Muscles", "Musculoskeletal"),
    "thigh_shoulder_muscles_mr": ("Thigh/Shoulder Muscles MR", "Musculoskeletal"),
    "lung_nodules": ("Lung Nodules", "Thorax and Cardiac"),
    "kidney_cysts": ("Kidney Cysts", "Abdomen"),
    "breasts": ("Breasts", "Other Focused Tasks"),
    "ventricle_parts": ("Ventricle Parts", "Neuro and Head/Neck"),
    "aortic_sinuses": ("Aortic Sinuses", "Thorax and Cardiac"),
    "liver_segments": ("Liver Segments", "Abdomen"),
    "liver_segments_mr": ("Liver Segments MR", "Abdomen"),
    "total_highres_test": ("Total Highres (test)", "Whole Body"),
    "craniofacial_structures": ("Craniofacial Structures", "Other Focused Tasks"),
    "abdominal_muscles": ("Abdominal Muscles", "Other Focused Tasks"),
    "teeth": ("Teeth", "Other Focused Tasks"),
    "trunk_cavities": ("Trunk Cavities", "Whole Body"),
    "brain_aneurysm": ("Brain Aneurysm (TOF MR)", "Neuro and Head/Neck"),
    "renal_arteries": ("Renal Arteries", "Abdomen"),
    "aorta_annulus": ("Aorta Annulus", "Thorax and Cardiac"),
    "aortic_dissection": ("Aortic Dissection", "Thorax and Cardiac"),
    "pulmonary_artery_landmarks": ("Pulmonary Artery Landmarks", "Thorax and Cardiac"),
}

# Upstream sub-mode name -> catalog profile name.
PROFILE_NAMES = {"default": "standard", "fast": "fast", "fastest": "fastest"}

# Isis departs from upstream on the window step of the fast and fastest total
# models: the bundled Dataset297 was converted and validated with 0.5, the step
# upstream used for them before `fd81a3b`.
ISIS_STEP_BY_PROFILE = {"standard": 0.8}


def load_upstream(root: Path) -> dict:
    tasks_config = runpy.run_path(str(root / "totalsegmentator/map_tasks_config.py"))
    binary = runpy.run_path(str(root / "totalsegmentator/map_to_binary.py"))
    package = types.ModuleType("totalsegmentator")
    package.__path__ = []
    binary_module = types.ModuleType("totalsegmentator.map_to_binary")
    binary_module.__dict__.update(binary)
    sys.modules["totalsegmentator"] = package
    sys.modules["totalsegmentator.map_to_binary"] = binary_module
    registry = runpy.run_path(str(root / "totalsegmentator/registry.py"))
    return {**tasks_config, **binary, "registry": registry}


def check_code_rules(root: Path) -> None:
    for path, snippets in CODE_RULES.items():
        text = (root / path).read_text()
        for snippet in snippets:
            if snippet not in text:
                sys.exit(f"{path} no longer contains the rule the catalog restates:\n{snippet}")


def git(root: Path, *arguments: str) -> str:
    return subprocess.run(["git", "-C", str(root), *arguments], check=True, capture_output=True,
                          text=True).stdout.strip()


def labels(mapping: dict) -> dict:
    return {str(index): name for index, name in sorted(mapping.items())}


def triple(value):
    if value is None:
        return None
    return [float(v) for v in value] if isinstance(value, (list, tuple)) else [float(value)] * 3


def profiles(task: str, raw: dict, upstream: dict) -> dict:
    defaults = upstream["DEFAULT_CONFIG"]
    part_maps = {
        "total": (upstream["class_map_5_parts"], upstream["map_taskid_to_partname_ct"]),
        "total_mr": (upstream["class_map_parts_mr"], upstream["map_taskid_to_partname_mr"]),
        "headneck_muscles": (upstream["class_map_parts_headneck_muscles"],
                             upstream["map_taskid_to_partname_headneck_muscles"]),
    }
    modes = raw["sub_modes"] if "sub_modes" in raw else {"default": raw}
    result = {}
    for mode in ("default", "fast", "fastest"):
        if mode not in modes:
            continue
        config = {**defaults, **{k: v for k, v in raw.items() if k != "sub_modes"}, **modes[mode]}
        name = PROFILE_NAMES[mode]
        datasets = config["task_id"] if isinstance(config["task_id"], list) else [config["task_id"]]
        upstream_step = 0.8 if task in ("total", "total_v3", "total_mr") else 0.5
        step = ISIS_STEP_BY_PROFILE.get(name, 0.5) if task in ("total", "total_v3", "total_mr") else upstream_step
        profile = {
            "datasets": datasets,
            "trainer": config["trainer"],
            "plans": config["plans"] or "nnUNetPlans",
            "configuration": config["model"],
            "folds": "all" if config["folds"] is None else config["folds"],
            "resample": triple(config["resample"]),
            "step": step,
            "upstreamStep": upstream_step,
        }
        if (task, name) in UNSUPPORTED_PROFILES:
            profile["unsupportedReason"] = UNSUPPORTED_PROFILES[(task, name)]
        if len(datasets) > 1:
            maps, part_names = part_maps[task]
            profile["parts"] = [{"dataset": dataset, "name": part_names[dataset],
                                 "labels": labels(maps[part_names[dataset]])} for dataset in datasets]
        result[name] = profile
    return result


def crop(task: str, raw: dict, modality: str) -> dict | None:
    crop_labels = raw.get("crop")
    if crop_labels is None:
        return None
    configured = raw.get("crop_addon", [3, 3, 3])
    if raw.get("crop_model") is not None:
        model = upstream_model = {"task": raw["crop_model"]}
        margin = configured
    else:
        if "body_trunc" in crop_labels or "body_extremities" in crop_labels:
            model = upstream_model = {"task": "body", "profile": "fast", "dataset": 300}
        elif modality == "MR":
            model = upstream_model = {"task": "total_mr", "profile": "fast", "dataset": 852}
        else:
            model = {"task": "total", "profile": "fast", "dataset": 297}
            fastest = {"task": "total", "profile": "fastest", "dataset": 298}
            upstream_model = model if raw.get("robust_crop") else fastest
        margin = [20, 20, 20]
    return {
        "labels": crop_labels,
        "model": model,
        "upstreamModel": upstream_model,
        "differsFromUpstream": model != upstream_model,
        "configuredMarginMillimeters": configured,
        "marginMillimeters": margin,
    }


def postprocessing(task: str, raw: dict, class_map: dict) -> dict:
    result = {}
    auxiliary = class_map.get(f"{'vertebrae_pp' if task == 'vertebrae_pp_refined' else task}_auxiliary")
    if auxiliary:
        result["removeAuxiliaryLabels"] = labels(auxiliary)
    if raw.get("remove_outside"):
        result["removeOutside"] = {"labels": raw["remove_outside"],
                                   "dilationMillimeters": raw.get("remove_outside_dilation") or 0}
    if task == "body":
        result["keepLargestBlob"] = ["body_trunc"]
        result["removeSmallBlobs"] = [{"labels": ["body_extremities"], "minimumCubicMillimeters": 50000}]
    if task in ("vertebrae_pp", "vertebrae_pp_refined"):
        result["vertebraePostprocessing"] = True
    if task == "vertebrae_pp_refined":
        result["vertebraeBodyRefinement"] = {"task": "vertebrae_body", "dataset": 305}
    return result


def weights(upstream: dict, datasets: set[int]) -> dict:
    result = {}
    for dataset in sorted(datasets):
        info = upstream["TASK_ID_WEIGHTS_CONFIGS"][dataset]
        version = info.get("version")
        published = version is not None and version != "TODO"
        result[str(dataset)] = {
            "folder": info["foldername"],
            "release": version if published else None,
            "url": f"{RELEASES}/{version}/{info['foldername']}.zip" if published else None,
        }
    return result


def build(root: Path) -> dict:
    commit = git(root, "rev-parse", "HEAD")
    if commit != PINNED_COMMIT:
        sys.exit(f"The upstream checkout is at {commit}; the catalog is pinned to {PINNED_COMMIT}.")
    check_code_rules(root)
    upstream = load_upstream(root)
    registry = upstream["registry"]
    class_map = upstream["class_map"]
    configs = upstream["TASK_CONFIGS"]
    missing = [task for task in registry["TASKS"] if task not in PRESENTATION]
    if missing:
        sys.exit(f"Tasks without a name and group: {missing}")

    tasks, datasets = [], set()
    for task in registry["TASKS"]:
        raw = configs[task]
        display_name, group = PRESENTATION[task]
        modality = registry["task_modality"](task)
        licensed = registry["requires_license"](task)
        record = {
            "task": task,
            "displayName": display_name,
            "group": group,
            "modality": modality,
            "license": "licensed" if licensed else "open",
        }
        if task in EXCLUDED:
            record["availability"] = {"status": "excluded", "reason": EXCLUDED[task]}
            record["labels"] = labels(class_map[task])
            tasks.append(record)
            continue
        if licensed:
            record["availability"] = {"status": "excluded", "reason": LICENSED_REASON}
        elif task in UNSUPPORTED:
            record["availability"] = {"status": "unsupported", "reason": UNSUPPORTED[task]}
        else:
            record["availability"] = {"status": "supported"}
        record["labels"] = labels(class_map[task])
        record["profiles"] = profiles(task, raw, upstream)
        record["crop"] = crop(task, raw, modality)
        record["postprocessing"] = postprocessing(task, raw, class_map)
        for profile in record["profiles"].values():
            datasets.update(profile["datasets"])
        if record["crop"] and "dataset" in record["crop"]["model"]:
            datasets.add(record["crop"]["model"]["dataset"])
        if "vertebraeBodyRefinement" in record["postprocessing"]:
            datasets.add(record["postprocessing"]["vertebraeBodyRefinement"]["dataset"])
        tasks.append(record)

    return {
        "format": FORMAT,
        "upstream": {
            "repository": REPOSITORY,
            "commit": commit,
            "describe": git(root, "describe", "--tags"),
            "version": re.search(r"version='([^']+)'", (root / "setup.py").read_text()).group(1),
            "sources": {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in SOURCES},
        },
        "datasets": weights(upstream, datasets),
        "tasks": tasks,
    }


def absent(color) -> bool:
    """Slicer treats black and its 127 grey as no colour."""
    return color is None or list(color) in ([0, 0, 0], [127, 127, 127])


def slicer_color(row: dict, terms: dict) -> list[int] | None:
    """Slicer's rule: the type modifier's recommended colour, else the type's."""
    code = (row["Type_CodingScheme"], row["Type_CodeValue"])
    found = [(category, kind) for category in terms["SegmentationCodes"]["Category"]
             for kind in category.get("Type", []) if (kind["CodingSchemeDesignator"], kind["CodeValue"]) == code]
    found.sort(key=lambda item: item[0]["CodeValue"] != row["Category_CodeValue"])
    if not found:
        return None
    kind = found[0][1]
    if row["TypeModifier_CodeValue"]:
        for modifier in kind.get("Modifier", []):
            if (modifier["CodingSchemeDesignator"], modifier["CodeValue"]) == (row["TypeModifier_CodingScheme"],
                                                                                 row["TypeModifier_CodeValue"]):
                if not absent(modifier.get("recommendedDisplayRGBValue")):
                    return list(modifier["recommendedDisplayRGBValue"])
    return None if absent(kind.get("recommendedDisplayRGBValue")) else list(kind["recommendedDisplayRGBValue"])


def generated_color(task: str, name: str) -> list[int]:
    digest = hashlib.sha256(f"{task}:{name}".encode()).digest()
    hue, saturation, value = digest[0] / 255, 0.55 + digest[1] / 255 * 0.3, 0.75 + digest[2] / 255 * 0.2
    return [round(channel * 255) for channel in colorsys.hsv_to_rgb(hue, saturation, value)]


def distinct(color: list[int], used: set) -> list[int]:
    """The colour, or, when the task already uses it, the same saturation and value turned by golden-ratio steps
    of hue until the task does not use it."""
    hue, saturation, value = colorsys.rgb_to_hsv(*(channel / 255 for channel in color))
    # A grey has no hue to turn: give it a little saturation.
    saturation = max(saturation, 0.35)
    candidate, step = color, 0
    while tuple(candidate) in used or absent(candidate):
        step += 1
        rgb = colorsys.hsv_to_rgb((hue + 0.618034 * step) % 1, saturation, max(value, 0.3))
        candidate = [round(channel * 255) for channel in rgb]
        if step > 1000:
            sys.exit(f"No distinct colour near {color}")
    return candidate


def lowered(meaning: str) -> str:
    """The first letter lowered unless it starts an acronym or a code (C1 vertebra)."""
    return meaning[0].lower() + meaning[1:] if len(meaning) > 1 and meaning[1].islower() else meaning


def display_name(codes: dict) -> str:
    """"Right kidney", "Cyst of left kidney": the type after its modifier, then the anatomic region after its
    modifier."""
    name = codes["type"]["meaning"]
    if "typeModifier" in codes:
        name = f"{codes['typeModifier']['meaning']} {lowered(name)}"
    if "anatomicRegion" in codes:
        region = lowered(codes["anatomicRegion"]["meaning"])
        if "anatomicRegionModifier" in codes:
            region = f"{codes['anatomicRegionModifier']['meaning'].lower()} {region}"
        name = f"{name} of {region}"
    return name


def structure_name(name: str) -> str:
    """"Upper right central incisor fdi11" from `upper_right_central_incisor_fdi11`."""
    text = name.replace("_", " ")
    return text[0].upper() + text[1:]


def terminology(catalog: dict, sources: Path) -> dict:
    """Codes from Slicer's CSV (today's table for a name it lacks); the colour of today's table, else Slicer's
    rule, else the Slicer CSV's colour, else a generated one, made distinct within each task; the display name
    from the codes, or the structure's name where the codes repeat within the task."""
    def read(path):
        with (sources / path).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    upstream = {row["Structure"]: row for row in read(UPSTREAM_TABLE)}
    slicer = {row["Name"]: row for row in read(SLICER_TABLE)}
    terms = json.loads((sources / SLICER_TERMS).read_text(encoding="utf-8"))

    def codes(name):
        if name in slicer:
            row, columns = slicer[name], {key: (f"{prefix}_CodingScheme", f"{prefix}_CodeValue", f"{prefix}_CodeMeaning")
                                          for key, (prefix, _) in CODE_FIELDS.items()}
        elif name in upstream:
            row, columns = upstream[name], {key: (f"{prefix}.CodingSchemeDesignator", f"{prefix}.CodeValue",
                                                  f"{prefix}.CodeMeaning") for key, (_, prefix) in CODE_FIELDS.items()}
        else:
            sys.exit(f"No terminology for {name}")
        result = {}
        for key, (scheme, value, meaning) in columns.items():
            if row[value].strip():
                result[key] = {"scheme": row[scheme].strip(), "value": row[value].strip(),
                               "meaning": row[meaning].strip()}
        if "category" not in result or "type" not in result:
            sys.exit(f"Incomplete terminology for {name}")
        return result

    def color(task, name):
        if name in upstream:
            rgb = [int(value) for value in upstream[name]["DicomRGBColor"].split(",")]
            if not absent(rgb):
                return rgb, "table"
        if name in slicer:
            rgb = slicer_color(slicer[name], terms)
            if rgb:
                return rgb, "slicerTerminology"
            columns = [slicer[name][f"Color_{channel}"].strip() for channel in "RGB"]
            if all(columns) and not absent([int(value) for value in columns]):
                return [int(value) for value in columns], "slicerTable"
        return generated_color(task, name), "generated"

    tasks = {}
    for record in catalog["tasks"]:
        if record["availability"]["status"] != "supported":
            continue
        used, entries = set(), []
        for value, name in sorted(record["labels"].items(), key=lambda item: int(item[0])):
            entry = codes(name)
            rgb, source = color(record["task"], name)
            final = distinct(rgb, used)
            used.add(tuple(final))
            entries.append({"label": int(value), "name": name, "displayName": display_name(entry), **entry,
                            "color": final, "colorSource": source if final == rgb else source + "Adjusted"})
        # Codes that do not tell labels apart (upper and lower teeth) leave the structure's own name.
        repeated = {name for name, count in Counter(entry["displayName"] for entry in entries).items() if count > 1}
        for entry in entries:
            if entry["displayName"] in repeated:
                entry["displayName"] = structure_name(entry["name"])
        tasks[record["task"]] = entries
    return {
        "format": TERMINOLOGY_FORMAT,
        "sources": {path: hashlib.sha256((sources / path).read_bytes()).hexdigest()
                    for path in (UPSTREAM_TABLE, SLICER_TABLE, SLICER_TERMS)},
        "tasks": tasks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upstream", type=Path, required=True, help="TotalSegmentator checkout at the pinned commit")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--terminology-output", type=Path, default=TERMINOLOGY_OUTPUT)
    arguments = parser.parse_args()
    catalog = build(arguments.upstream.resolve())
    arguments.output.write_text(json.dumps(catalog, indent=1, ensure_ascii=False) + "\n")
    print(f"{arguments.output}: {len(catalog['tasks'])} tasks, {len(catalog['datasets'])} datasets")
    table = terminology(catalog, TERMINOLOGY_SOURCES)
    arguments.terminology_output.write_text(json.dumps(table, indent=1, ensure_ascii=False) + "\n")
    print(f"{arguments.terminology_output}: {sum(map(len, table['tasks'].values()))} labels of "
          f"{len(table['tasks'])} tasks")


if __name__ == "__main__":
    main()
