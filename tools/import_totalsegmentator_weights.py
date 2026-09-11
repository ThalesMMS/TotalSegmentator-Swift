#!/usr/bin/env python3
"""Import local TotalSegmentator historical weights into one native Swift task bundle.

Reference must be explicit: these six recipes come from b9e0de6's reference tree,
NOT the plugin's installed 2.18 distribution. No network, trainer execution,
weight fabrication, licensing bypass or original Python inference is performed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'adapters'))
from totalsegmentator._native import call, executable
from compose_task_bundle import compose, native_validate
from export_nnunet_checkpoint import export_checkpoint, contained_file, write_json


def locate_model(root: Path, dataset: int, trainer: str, configuration: str) -> Path:
    """Never choose the first match when two dataset/plans versions are present."""
    prefix=f'Dataset{dataset:03d}_'
    datasets=[p for p in [root,*root.iterdir()] if p.name.startswith(prefix) and p.is_dir()]
    if not datasets: raise FileNotFoundError(f'Missing {prefix}* under {root}')
    candidates=[]
    for directory in datasets:
        resolved=directory.resolve()
        if not resolved.is_relative_to(root): raise ValueError('Dataset symlink escapes weights root')
        for model in directory.iterdir():
            fields=model.name.split('__')
            if len(fields)==3 and fields[0]==trainer and fields[2]==configuration and fields[1] and model.is_dir():
                resolved=model.resolve()
                if not resolved.is_relative_to(root): raise ValueError('Model symlink escapes weights root')
                candidates.append(resolved)
    if len(candidates)!=1:
        raise ValueError(f'Dataset {dataset}: expected exactly one {trainer}__<plans>__{configuration}, found {len(candidates)}')
    return candidates[0]


def import_weights(weights: Path, output: Path, *, task: str, profile: str, reference: str) -> dict:
    root=Path(weights).expanduser().resolve(strict=True)
    if not root.is_dir(): raise ValueError('Weights root must be a directory')
    output=Path(output).expanduser().resolve()
    if output.exists(): raise FileExistsError('Refusing to overwrite output')
    recipe=call('historical_task_recipe',task=task,profile=profile,reference=reference)
    native=executable().resolve(strict=True)
    sources=[]
    # Validate all dataset identities before performing expensive conversions.
    for part in recipe['parts']:
        source=locate_model(root,part['dataset_id'],recipe['trainer'],recipe['configuration'])
        dataset=json.loads(contained_file(source,'dataset.json').read_text())
        actual=dataset.get('labels')
        if not isinstance(actual,dict) or any(type(v) is not int for v in actual.values()):
            raise ValueError('Dataset must contain scalar integer labels')
        actual={str(v):k for k,v in actual.items() if v!=0}
        if actual!=part['labels']:
            raise ValueError(f'Dataset {part["dataset_id"]}: label IDs/names do not match the pinned historical recipe')
        for fold in recipe['folds']: contained_file(source,f'fold_{fold}/checkpoint_final.pth')
        sources.append((part,source))
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.ts-import-',dir=output.parent))
    try:
        parts=[];lineage=[]
        for part,source in sources:
            target=stage/part['name']
            manifest=export_checkpoint(source,target,task=task,profile=profile,folds=tuple(recipe['folds']),
                canonical=recipe['canonical'],outer_spacing=recipe['outer_spacing'],outer_int32=recipe['outer_int32'],
                global_label_map=recipe['labels'],step_fraction=recipe['step_fraction'],
                expected_trainer=recipe['trainer'],expected_configuration=recipe['configuration'])
            # Dataset files could change after the early check: verify converted lineage too.
            if set(manifest['labels'].values())!=set(part['labels'].values()):
                raise ValueError('Dataset labels changed during conversion')
            parts.append({'name':part['name'],'source':str(target)})
            lineage.append({'dataset_id':part['dataset_id'],'model_source':source.relative_to(root).as_posix(),
                            'conversion':json.loads((target/'conversion.json').read_text())})
        combined=stage/'combined'
        compose({'format':'ts-swift-composition-v1','task':task,'profile':profile,
                 'labels':recipe['labels'],'parts':parts},combined,executable=native)
        manifest=json.loads((combined/'task.json').read_text())
        # Preserve the exact plans, class metadata and source checkpoint hashes for each part.
        for part,_ in sources:
            for name in ('conversion.json','nnunet_plans.json','nnunet_dataset.json','architecture.json'):
                destination=combined/'provenance'/part['name']/name
                destination.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(stage/part['name']/name,destination)
                manifest['artifact_sha256'][destination.relative_to(combined).as_posix()]=hashlib.sha256(destination.read_bytes()).hexdigest()
        write_json(combined/'import.json',{'format':'ts-swift-historical-import-v1','recipe':recipe,
            'models':lineage,'network_used':False,'python_runtime_required':False,
            'trained_anatomical_output_parity_validated':False,'clinical_validation':False})
        manifest['artifact_sha256']['import.json']=hashlib.sha256((combined/'import.json').read_bytes()).hexdigest()
        write_json(combined/'task.json',manifest)
        native_validate(native,combined)
        if output.exists(): raise FileExistsError('Output appeared during import')
        os.rename(combined,output)
        return manifest
    finally:
        shutil.rmtree(stage,ignore_errors=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference',choices=['historical-b9e0de6'],required=True)
    parser.add_argument('--task',choices=['total','total_mr'],required=True)
    parser.add_argument('--profile',choices=['standard','fast','fastest'],default='standard')
    args=parser.parse_args()
    import_weights(args.weights,args.output,task=args.task,profile=args.profile,reference=args.reference)
    print(f'Imported {args.output}. Anatomical prediction parity is NOT established; validate before use.')

if __name__=='__main__': main()
