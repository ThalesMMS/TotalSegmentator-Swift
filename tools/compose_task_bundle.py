#!/usr/bin/env python3
"""Compose explicit, already-exported model parts and precursor bundles offline.

This is packaging, not an inference adapter. It never downloads weights, imports
PyTorch, changes an anatomical name or guesses an nnU-Net configuration. Every
input bundle is checksum-verified and the native manifest validator is invoked
before publication. Restricted-task authorization is not bypassed.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

FORMAT = 'ts-swift-composition-v1'
REPO = Path(__file__).resolve().parents[1]
COMMERCIAL = set(json.loads((REPO/'Sources/TotalSegmentatorCore/Resources/labels.json').read_text())['commercial_models'])


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024*1024):
            h.update(chunk)
    return h.hexdigest()


def safe_name(value: str) -> str:
    if not isinstance(value,str) or not value or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in value):
        raise ValueError('Part/dependency names must be nonempty ASCII names without path separators')
    return value


def relative(root: Path, value: str) -> Path:
    if not isinstance(value,str) or not value or '\\' in value or '\0' in value or value.startswith('/') or any(p in ('','.','..') for p in value.split('/')):
        raise ValueError('Unsafe bundle-relative path')
    path=(root/value).resolve(strict=True)
    path.relative_to(root)
    return path


def verify_bundle(source: Path, stack=()) -> tuple[dict, str]:
    source=source.resolve(strict=True)
    if source in stack or len(stack)>=16:
        raise ValueError('Cyclic or excessively deep bundle dependency')
    raw=relative(source,'task.json').read_bytes()
    manifest=json.loads(raw)
    if manifest.get('format')!='ts-swift-task-v1' or not manifest.get('artifact_sha256') or not manifest.get('models'):
        raise ValueError('Only explicit, hash-locked native task bundles are accepted')
    for name, expected in manifest['artifact_sha256'].items():
        if sha(relative(source,name))!=expected:
            raise ValueError('Artifact checksum mismatch: '+name)
    for model in manifest['models']:
        for fold in model['folds']:
            for filename in ('graph.json','weights.safetensors'):
                name=fold+'/'+filename
                if sha(relative(source,name))!=manifest['artifact_sha256'].get(name):
                    raise ValueError('Model artifact checksum mismatch: '+name)
    for dep in manifest.get('dependencies',[]):
        _, digest=verify_bundle(relative(source,dep['bundle']),(*stack,source))
        if digest!=dep['manifest_sha256']:
            raise ValueError('Dependency manifest checksum mismatch')
    return manifest,hashlib.sha256(raw).hexdigest()


def copy_bundle(source: Path, destination: Path):
    """Copy only artifacts named by the checked manifest, not arbitrary neighboring files."""
    manifest,_=verify_bundle(source)
    destination.mkdir(parents=True)
    shutil.copyfile(relative(source,'task.json'),destination/'task.json')
    for name in manifest['artifact_sha256']:
        target=destination/name
        source_file=relative(source,name)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source_file,target)
        if sha(target)!=manifest['artifact_sha256'][name]:
            raise ValueError('Artifact changed while copying')
    for dep in manifest.get('dependencies',[]):
        copy_bundle(relative(source,dep['bundle']),destination/dep['bundle'])


def native_validate(executable: Path, directory: Path):
    # This operation only parses/preflights the bundle; it does not load/execute a network.
    result=subprocess.run([str(executable)],input=json.dumps({'operation':'validate_bundle','path':str(directory)})+'\n',
                          text=True,capture_output=True,timeout=60,check=True)
    payload=json.loads(result.stdout)
    if not payload.get('ok'):
        raise ValueError('Native bundle validation failed: '+payload.get('error',{}).get('message','unknown error'))


def compose(spec: dict, output: Path, *, executable: Path, base: Path=Path('.')) -> dict:
    allowed={'format','task','profile','parts','labels','dependencies','largest_components'}
    if set(spec)-allowed or spec.get('format')!=FORMAT or not spec.get('parts'):
        raise ValueError('Invalid composition format/fields/parts')
    if spec.get('profile','standard') not in ('standard','fast','fastest'):
        raise ValueError('Invalid profile')
    task=spec.get('task')
    if not isinstance(task,str) or not task:
        raise ValueError('Task name is required')
    output=output.expanduser().resolve()
    if output.exists():
        raise FileExistsError('Refusing to overwrite output')
    executable=executable.resolve(strict=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.ts-compose-',dir=output.parent))
    try:
        models=[];hashes={};labels={};sources=[];names=set();settings=None;restricted=task in COMMERCIAL
        provided=spec.get('labels')
        if provided is not None:
            labels={str(k):v for k,v in provided.items()}
            if any(not k.isdigit() or str(int(k))!=k or not 1<=int(k)<=65535 or not isinstance(v,str) or not v for k,v in labels.items()):
                raise ValueError('Global labels require canonical positive uint16 IDs and names')
            if len(set(labels.values()))!=len(labels):raise ValueError('Duplicate anatomical names')
        for part in spec['parts']:
            if set(part)-{'name','source','cascade_inputs'}:
                raise ValueError('Unknown part field')
            name=safe_name(part['name'])
            if name in names:raise ValueError('Repeated part name')
            names.add(name);source=(base/part['source']).resolve(strict=True)
            manifest,digest=verify_bundle(source)
            if manifest.get('dependencies'):
                raise ValueError('A model part cannot have hidden dependencies; declare them in this composition')
            current={k:manifest.get(k) for k in ['canonical','outer_spacing','outer_int32']}
            current['outer_int32']=bool(current['outer_int32'])
            if settings is None:settings=current
            elif settings!=current:raise ValueError('Parts disagree about canonical/outer resampling geometry')
            restricted |= manifest.get('requires_license',False) or manifest['task'] in COMMERCIAL
            source_labels=manifest['labels']
            if provided is None:
                for key,value in source_labels.items():
                    if key in labels and labels[key]!=value:raise ValueError('Parts reuse an ID for different anatomy; provide global labels')
                    if value in labels.values() and labels.get(key)!=value:raise ValueError('One anatomical name has inconsistent IDs; provide global labels')
                    labels[key]=value
            inverse={value:int(key) for key,value in labels.items()}
            if any(value not in inverse for value in source_labels.values()):
                raise ValueError('Global labels omit an anatomy produced by a part')
            for index,model in enumerate(manifest['models']):
                native=deepcopy(model);native['name']=name+'_'+str(index);folds=[]
                native['channel_labels']=[0 if i==0 else inverse[source_labels[str(i)]] for i in model['channel_labels']]
                for f,fold in enumerate(model['folds']):
                    target=stage/'parts'/name/str(index)/('fold_'+str(f));target.mkdir(parents=True)
                    folds.append(target.relative_to(stage).as_posix())
                    for filename in ['graph.json','weights.safetensors']:
                        path=relative(source,fold+'/'+filename)
                        shutil.copyfile(path,target/filename)
                        h=sha(target/filename)
                        if h!=manifest['artifact_sha256'][fold+'/'+filename]:raise ValueError('Artifact changed while copying')
                        hashes[(target/filename).relative_to(stage).as_posix()]=h
                native['folds']=folds
                if 'cascade_inputs' in part:native['cascade_inputs']=deepcopy(part['cascade_inputs'])
                models.append(native)
            sources.append({'part':name,'source_task':manifest['task'],'source_profile':manifest['profile'],'manifest_sha256':digest})
        dependencies=[];dep_names=set()
        for dep in spec.get('dependencies',[]):
            if set(dep)-{'name','source','use','labels','margin_mm','dilation'}:
                raise ValueError('Unknown dependency field')
            name=safe_name(dep['name'])
            if name in dep_names:raise ValueError('Repeated dependency name')
            dep_names.add(name)
            source=(base/dep['source']).resolve(strict=True)
            manifest,digest=verify_bundle(source)
            target=stage/'dependencies'/name;copy_bundle(source,target)
            item={k:deepcopy(v) for k,v in dep.items() if k!='source'}
            item.update(bundle=target.relative_to(stage).as_posix(),manifest_sha256=digest)
            dependencies.append(item)
            restricted |= manifest.get('requires_license',False) or manifest['task'] in COMMERCIAL
        result=dict(format='ts-swift-task-v1',task=task,profile=spec.get('profile','standard'),labels=labels,
                    models=models,artifact_sha256=hashes,requires_license=bool(restricted),**settings)
        if dependencies:result['dependencies']=dependencies
        if 'largest_components' in spec:result['largest_components']=spec['largest_components']
        (stage/'task.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        (stage/'composition.json').write_text(json.dumps({'format':FORMAT,'sources':sources,'python_runtime_required':False,
             'clinical_parity_validated':False},indent=2)+'\n')
        native_validate(executable,stage)
        # Publication is create-only. Refuse a destination appearing since preflight.
        if output.exists():raise FileExistsError('Output appeared during composition')
        os.rename(stage,output)
        return result
    finally:
        if stage.exists():shutil.rmtree(stage)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--native',type=Path,required=True,help='Compiled ts-swift for manifest validation')
    args=parser.parse_args()
    compose(json.loads(args.spec.read_text()),args.output,executable=args.native,base=args.spec.resolve().parent)
    print(args.output)


if __name__=='__main__':main()
