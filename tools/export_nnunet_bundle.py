#!/usr/bin/env python3
"""Offline nnU-Net -> native Swift task bundle conversion.

Python/PyTorch/nnU-Net are used ONLY during conversion. The exported bundle is read
by Swift. Never point this tool at an untrusted checkpoint: nnU-Net loads pickle.
The native runtime performs no download and does not load .pth/.pkl files.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import tempfile
from nnunet_plan import translate_plan


def _write(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def export_predictor(predictor, output: Path, *, task: str, profile='standard',
                     canonical=True, outer_spacing=None, outer_int32=False, requires_license=False,
                     global_label_map=None, step_fraction=.5) -> dict:
    """Export an already initialized predictor. Unknown graph operators fail atomically."""
    from export_torch_graph import export_network
    plans=predictor.plans_manager.plans
    configuration=predictor.configuration_manager.configuration
    dataset=predictor.dataset_json
    preparation=translate_plan(plans,configuration,dataset,predictor.allowed_mirroring_axes or (),step_fraction)
    if plans.get('image_reader_writer')=='NibabelIOWithReorient' and not canonical:
        raise ValueError('NibabelIOWithReorient requires canonical=True')
    if profile not in ('standard','fast','fastest'): raise ValueError('Invalid profile')
    if outer_spacing is not None:
        from nnunet_plan import _positive_three
        outer_spacing=_positive_three(outer_spacing,'outer spacing')
    names_by_local={index:name for name,index in dataset['labels'].items()}
    if global_label_map is None:
        global_label_map={str(i):name for i,name in sorted(names_by_local.items()) if i != 0}
    else:
        global_label_map={str(int(k)):v for k,v in global_label_map.items()}
    inverse={name:int(k) for k,name in global_label_map.items()}
    if len(inverse)!=len(global_label_map) or any(x<=0 or x>65535 for x in inverse.values()):
        raise ValueError('Output anatomy labels must have unique names and uint16 foreground IDs')
    if any(name not in inverse for i,name in names_by_local.items() if i):
        raise ValueError('Global label map is missing labels produced by the network')
    channel_labels=[0]+[inverse[names_by_local[i]] for i in range(1,len(names_by_local))]
    labels={str(i):global_label_map[str(i)] for i in channel_labels if i}
    output=Path(output).expanduser().resolve()
    if output.exists(): raise FileExistsError(f'Refusing to overwrite {output}')
    if not predictor.list_of_parameters: raise ValueError('Predictor has no fold parameters')
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.ts-export-',dir=output.parent))
    try:
        folds=[];hashes={}
        network=predictor.network
        if hasattr(network,'_orig_mod'): network=network._orig_mod
        network=network.cpu().eval()
        for index,state in enumerate(predictor.list_of_parameters):
            network.load_state_dict(state,strict=True)
            name=f'fold_{index}';export_network(network,stage/name);folds.append(name)
            for file in ('graph.json','weights.safetensors'):
                relative=f'{name}/{file}';hashes[relative]=hashlib.sha256((stage/relative).read_bytes()).hexdigest()
        manifest={'format':'ts-swift-task-v1','task':task,'profile':profile,'labels':labels,
                  'canonical':bool(canonical),'requires_license':bool(requires_license),
                  'models':[{'name':task,'folds':folds,'channel_labels':channel_labels,'preprocessing':preparation}],
                  'artifact_sha256':hashes}
        if outer_spacing is not None: manifest.update(outer_spacing=list(outer_spacing),outer_int32=bool(outer_int32))
        _write(stage/'task.json',manifest)
        _write(stage/'nnunet_plans.json',plans);_write(stage/'nnunet_dataset.json',dataset)
        versions={}
        for name in ('torch','nnunetv2','dynamic-network-architectures','safetensors'):
            try: versions[name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError: versions[name]='not installed'
        _write(stage/'conversion.json',{'format':'ts-swift-conversion-v1','versions':versions,
            'runtime_python_required':False,'real_weight_inference_validated':False,
            'limitations':'Only the metadata/operator subset supported by this exporter; no automatic crop/cascade/radiomics or licensing parity.'})
        os.rename(stage,output)
        return manifest
    finally:
        if stage.exists(): shutil.rmtree(stage)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True,help='nnU-Net trained-model directory containing plans.json, dataset.json and fold directories')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--task',required=True)
    parser.add_argument('--profile',choices=['standard','fast','fastest'],default='standard')
    parser.add_argument('--folds',nargs='+',default=['0'])
    parser.add_argument('--checkpoint',default='checkpoint_final.pth')
    parser.add_argument('--trusted-checkpoints',action='store_true',help='Explicitly authorize nnU-Net to unpickle your trusted checkpoint')
    parser.add_argument('--orientation',choices=['ras','original'],default='ras')
    parser.add_argument('--outer-spacing',type=float,nargs=3)
    parser.add_argument('--outer-int32',action='store_true')
    parser.add_argument('--label-map',type=Path,help='JSON mapping of global integer IDs to anatomical names')
    parser.add_argument('--requires-license',action='store_true',help='Mark restricted model; native inference refuses it until license support exists')
    parser.add_argument('--step-fraction',type=float,default=.5)
    args=parser.parse_args()
    if not args.trusted_checkpoints: parser.error('--trusted-checkpoints is required; .pth checkpoints may execute arbitrary pickle code')
    if args.output.exists(): parser.error('Output directory already exists')
    if Path(args.checkpoint).name != args.checkpoint: parser.error('Checkpoint must be a basename')
    if any(f != 'all' and not f.isdigit() for f in args.folds): parser.error('Fold identifiers must be integers or all')
    os.environ['nnUNet_compile']='false'
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    predictor=nnUNetPredictor(device=torch.device('cpu'),perform_everything_on_device=False,
        use_mirroring=False,verbose=False,verbose_preprocessing=False,allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(args.source),args.folds,checkpoint_name=args.checkpoint)
    mapping=json.loads(args.label_map.read_text()) if args.label_map else None
    export_predictor(predictor,args.output,task=args.task,profile=args.profile,canonical=args.orientation=='ras',
        outer_spacing=args.outer_spacing,outer_int32=args.outer_int32,requires_license=args.requires_license,
        global_label_map=mapping,step_fraction=args.step_fraction)
    print(f'Exported {args.output}; validate native predictions against the original model before use.')


if __name__=='__main__': main()
