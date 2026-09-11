#!/usr/bin/env python3
"""Convert declared PlainConvUNet/ResidualEncoderUNet checkpoints without importing nnU-Net or DNA.

Checkpoint extraction uses torch.load(weights_only=True), NEVER an unsafe pickle
fallback. Swift reconstructs and validates the inference graph. Custom trainers
are not executed; only explicitly reviewed stock trainer names are accepted.
No downloads, clinical-parity claims or automatic licensing decisions are made.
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
from totalsegmentator._native import call
from checkpoint_metadata import architecture_specification, canonicalize_weights
from nnunet_plan import resolve_configuration, translate_plan


# These classes change training length/augmentation, not network construction.
# Their names are metadata, not authentication: validate source provenance separately.
SUPPORTED_TRAINERS = frozenset({
    'nnUNetTrainer', 'nnUNetTrainerNoMirroring',
    'nnUNetTrainer_2000epochs_NoMirroring', 'nnUNetTrainer_4000epochs_NoMirroring',
})


def file_sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        while block:=stream.read(1024*1024): digest.update(block)
    return digest.hexdigest()


def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def contained_file(root,relative):
    file=(root/relative).resolve()
    if not file.is_relative_to(root) or not file.is_file(): raise ValueError(f'Missing/escaping source file: {relative}')
    return file

def export_checkpoint(source, output, *, task, folds=('0',), checkpoint='checkpoint_final.pth',
                      profile='standard', canonical=True, outer_spacing=None, outer_int32=False,
                      global_label_map=None, requires_license=False, step_fraction=.5,
                      expected_trainer=None, expected_configuration=None):
    import torch
    from safetensors.torch import save_file
    source=Path(source).expanduser().resolve();output=Path(output).expanduser().resolve()
    if not source.is_dir(): raise FileNotFoundError(source)
    if output.exists(): raise FileExistsError(f'Refusing to overwrite {output}')
    if not isinstance(task,str) or not task or profile not in ('standard','fast','fastest'): raise ValueError('Invalid task/profile')
    if not folds or len(set(folds))!=len(folds) or any(not isinstance(f,str) or (f!='all' and not f.isdigit()) for f in folds):
        raise ValueError('Fold IDs must be unique integers or all')
    if Path(checkpoint).name!=checkpoint: raise ValueError('Checkpoint must be a basename')
    plans_file=contained_file(source,'plans.json');dataset_file=contained_file(source,'dataset.json')
    plans=json.loads(plans_file.read_text());dataset=json.loads(dataset_file.read_text())
    states=[];identity=None;dedup=[];source_hashes={}
    for filename in ('plans.json','dataset.json'):
        source_hashes[filename]=file_sha256(contained_file(source,filename))
    for fold in folds:
        relative=f'fold_{fold}/{checkpoint}';path=contained_file(source,relative)
        # Safe loader failures remain failures. Never silently switch to weights_only=False.
        checkpoint_data=torch.load(path,map_location='cpu',weights_only=True)
        if not isinstance(checkpoint_data,dict): raise ValueError('Expected a nnU-Net checkpoint dictionary')
        trainer=checkpoint_data.get('trainer_name')
        if trainer not in SUPPORTED_TRAINERS:
            raise NotImplementedError('Direct loader accepts reviewed stock trainers only; use the predictor exporter for reviewed custom trainers')
        if expected_trainer is not None and trainer!=expected_trainer:
            raise ValueError('Checkpoint trainer does not match the task recipe')
        name=checkpoint_data.get('init_args',{}).get('configuration')
        if not isinstance(name,str): raise ValueError('Missing nnU-Net configuration name')
        if expected_configuration is not None and name!=expected_configuration:
            raise ValueError('Checkpoint configuration does not match the task recipe')
        mirrors=checkpoint_data.get('inference_allowed_mirroring_axes') or ()
        if trainer.endswith('NoMirroring') and mirrors:
            raise ValueError('NoMirroring trainer contradicts checkpoint mirror axes')
        config=resolve_configuration(plans,name)
        preparation=translate_plan(plans,config,dataset,mirrors,step_fraction)
        if plans['image_reader_writer']=='NibabelIOWithReorient' and not canonical: raise ValueError('Reorient reader requires canonical=True')
        labels={index:label for label,index in dataset['labels'].items()}
        spec=architecture_specification(config,len(preparation['normalizations']),len(labels))
        current=(name,preparation,spec,trainer)
        if identity is not None and current!=identity: raise ValueError('Folds have incompatible inference metadata')
        identity=current
        weights,report=canonicalize_weights(checkpoint_data.get('network_weights'),spec)
        states.append(weights);dedup.append(report)
        source_hashes[relative]=file_sha256(path)
    assert identity is not None
    name,preparation,spec,trainer=identity
    if global_label_map is None:global_label_map={str(k):v for k,v in labels.items() if k}
    else:global_label_map={str(int(k)):v for k,v in global_label_map.items()}
    inverse={v:int(k) for k,v in global_label_map.items()}
    if len(inverse)!=len(global_label_map) or any(not isinstance(v,str) for v in global_label_map.values()): raise ValueError('Invalid global label map')
    if any(v not in inverse for k,v in labels.items() if k): raise ValueError('Global map missing network labels')
    channel_labels=[0]+[inverse[labels[i]] for i in range(1,len(labels))]
    if any(not 0<k<=65535 for k in channel_labels[1:]): raise ValueError('Output foreground IDs must fit uint16')
    if outer_spacing is not None:
        from nnunet_plan import _positive_three
        outer_spacing=_positive_three(outer_spacing,'outer spacing')
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.ts-checkpoint-',dir=output.parent))
    try:
        graph_folders=[];hashes={};reports=[]
        for index,state in enumerate(states):
            relative=f'fold_{folds[index]}';directory=stage/relative;directory.mkdir()
            save_file(state,str(directory/'weights.safetensors'))
            graph=call('nnunet_build_graph',architecture=spec,weights=str(directory/'weights.safetensors'),patch_size=preparation['patch_size'])
            write_json(directory/'graph.json',graph)
            reports.append({'fold':folds[index],**dedup[index],'graph_nodes':len(graph['nodes'])})
            graph_folders.append(relative)
            for filename in ('graph.json','weights.safetensors'):
                key=f'{relative}/{filename}';hashes[key]=file_sha256(stage/key)
        manifest={'format':'ts-swift-task-v1','task':task,'profile':profile,
            'labels':{str(k):global_label_map[str(k)] for k in channel_labels if k},'canonical':bool(canonical),
            'requires_license':bool(requires_license),'models':[{'name':task,'folds':graph_folders,'channel_labels':channel_labels,'preprocessing':preparation}],
            'artifact_sha256':hashes}
        if outer_spacing is not None:manifest.update(outer_spacing=outer_spacing,outer_int32=bool(outer_int32))
        write_json(stage/'task.json',manifest)
        # Ask Swift to validate the task contract before publishing, without running any inference.
        call('validate_bundle',path=str(stage))
        write_json(stage/'nnunet_plans.json',plans);write_json(stage/'nnunet_dataset.json',dataset)
        write_json(stage/'architecture.json',spec)
        write_json(stage/'conversion.json',{'format':'ts-swift-conversion-v2','converter':'direct-checkpoint',
            'graph_builder':'swift-native','torch_version':torch.__version__,'pickle_weights_only':True,
            'nnunet_imported':False,'source_sha256':source_hashes,'trainer':trainer,'configuration':name,'folds':reports,
            'real_weight_inference_validated':False,'clinical_validation':False,
            'note':'Declared stock DNA U-Net architecture only; task crop/cascade and trained-model parity must be validated separately.'})
        if output.exists(): raise FileExistsError('Output appeared during conversion')
        os.rename(stage,output)
        return manifest
    finally:
        if stage.exists():shutil.rmtree(stage)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--task',required=True);parser.add_argument('--folds',nargs='+',default=['0'])
    parser.add_argument('--checkpoint',default='checkpoint_final.pth')
    parser.add_argument('--profile',choices=['standard','fast','fastest'],default='standard')
    parser.add_argument('--orientation',choices=['ras','original'],default='ras')
    parser.add_argument('--outer-spacing',type=float,nargs=3);parser.add_argument('--outer-int32',action='store_true')
    parser.add_argument('--label-map',type=Path);parser.add_argument('--requires-license',action='store_true')
    parser.add_argument('--step-fraction',type=float,default=.5)
    args=parser.parse_args()
    export_checkpoint(args.source,args.output,task=args.task,folds=args.folds,checkpoint=args.checkpoint,
        profile=args.profile,canonical=args.orientation=='ras',outer_spacing=args.outer_spacing,outer_int32=args.outer_int32,
        global_label_map=json.loads(args.label_map.read_text()) if args.label_map else None,
        requires_license=args.requires_license,step_fraction=args.step_fraction)
    print(f'Exported {args.output}; trained-model output parity has NOT been established.')

if __name__=='__main__':main()
