#!/usr/bin/env python3
"""Reproduce a synthetic trained-checkpoint -> Swift CLI validation, not clinical inference.

Requires requirements-tests.txt because it deliberately reuses the independent
PyTorch test fixture. Source checkpoint, input and output are all synthetic.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
for path in ('adapters','tools','python_tests'):sys.path.insert(0,str(ROOT/path))


def validate(directory: Path) -> dict:
    import nibabel as nib
    import numpy as np
    import torch
    from test_direct_checkpoint import save_source
    from export_nnunet_checkpoint import export_checkpoint
    from totalsegmentator._native import call,pack,unpack,executable
    directory=directory.expanduser().resolve()
    directory.mkdir(parents=True,exist_ok=False)
    source=directory/'synthetic_checkpoint';bundle=directory/'native_bundle'
    model=save_source(source,train=True)[0]
    export_checkpoint(source,bundle,task='synthetic')
    image=np.random.default_rng(991).normal(size=(8,8,8)).astype('float32')
    input_path=directory/'synthetic_input.nii.gz';output_path=directory/'synthetic_segmentation.nii.gz'
    nib.save(nib.Nifti1Image(image,np.eye(4)),input_path)
    network_input=torch.from_numpy(image.transpose(2,1,0).copy()[None,None])
    with torch.no_grad(): logits=model(network_input).numpy()
    expected=logits.argmax(1)[0].transpose(2,1,0)
    native_logits=unpack(call('predict_graph',model_directory=str(bundle/'fold_0'),data=pack(network_input.numpy())))
    command=[str(executable()),'segment','-i',str(input_path),'-o',str(output_path),'--model',str(bundle),
             '--task','synthetic','--device','cpu','--ml']
    environment=dict(os.environ,PATH='/nonexistent')
    result=subprocess.run(command,env=environment,capture_output=True,text=True,timeout=120,check=True)
    (directory/'native-cli.log').write_text(result.stdout+'\n'+result.stderr)
    actual=nib.load(output_path).get_fdata()
    differences=int(np.count_nonzero(actual!=expected))
    if differences: raise AssertionError(f'Swift/PyTorch synthetic segmentation mismatch: {differences} voxels')
    np.testing.assert_allclose(native_logits,logits,atol=4e-5,rtol=5e-5)
    checkpoint=source/'fold_0/checkpoint_final.pth'
    report={'format':'ts-swift-checkpoint-validation-v1','training_source':'synthetic random tensors',
            'optimizer_steps':3,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            'architecture':'PlainConvUNet','network_reference':'adapted PyTorch test fixture, NOT official DNA installation',
            'input_shape':list(image.shape),'parameter_count':sum(p.numel() for p in model.parameters()),
            'graph_nodes':len(json.loads((bundle/'fold_0/graph.json').read_text())['nodes']),
            'logit_max_abs_difference':float(np.max(np.abs(native_logits-logits))),
            'segmentation_voxel_differences':differences,'runtime_path':'/nonexistent',
            'native_cli_exit_code':result.returncode,'nnunet_package_imported':'nnunetv2' in sys.modules,
            'anatomical_totalsegmentator_weights':False,'clinical_validation':False}
    (directory/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True,help='New directory for synthetic files and evidence')
    args=parser.parse_args();print(json.dumps(validate(args.output_dir),indent=2))

if __name__=='__main__':main()
