"""Pinned task recipes and offline conversion using small randomly initialized test checkpoints.

These fixtures use real PyTorch serialization but are NOT pretrained TotalSegmentator weights.
"""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import torch
from reference.plain_unet import PlainUNet
from test_direct_checkpoint import configuration
from test_export_and_api import predictor_model
from export_nnunet_checkpoint import export_checkpoint
from import_totalsegmentator_weights import import_weights,locate_model
from totalsegmentator._native import call,pack,unpack

ROOT=Path(__file__).resolve().parents[1]
REF='historical-b9e0de6'


def recipe(task='total',profile='standard'):
    return call('historical_task_recipe',task=task,profile=profile,reference=REF)


def create_weights(root,task,profile,*,torch_resampling=False):
    r=recipe(task,profile);root.mkdir();paths=[];models=[]
    for part in r['parts']:
        modelpath=root/f'Dataset{part["dataset_id"]:03d}_Fixture'/f'{r["trainer"]}__nnUNetPlans__3d_fullres'
        modelpath.mkdir(parents=True);paths.append(modelpath)
        cfg=configuration(norm='none',stages=2);cfg['spacing']=r['outer_spacing']
        if torch_resampling:
            for key in ('resampling_fn_data','resampling_fn_probabilities'):
                cfg[key]='resample_torch_fornnunet';cfg[key+'_kwargs']={'is_seg':False,'force_separate_z':False}
        plans=copy.deepcopy(predictor_model().plans_manager.plans);plans['configurations']={'3d_fullres':cfg}
        dataset={'channel_names':{'0':'CT' if task=='total' else 'MR'},'file_ending':'.nii.gz',
                 'labels':{'background':0,**{name:int(i) for i,name in part['labels'].items()}}}
        (modelpath/'plans.json').write_text(json.dumps(plans));(modelpath/'dataset.json').write_text(json.dumps(dataset))
        torch.manual_seed(part['dataset_id']);model=PlainUNet(1,len(dataset['labels']),cfg['architecture']['arch_kwargs']).eval();models.append(model)
        (modelpath/'fold_0').mkdir()
        torch.save({'network_weights':model.state_dict(),'trainer_name':r['trainer'],
                    'init_args':{'configuration':'3d_fullres'},'inference_allowed_mirroring_axes':None},modelpath/'fold_0/checkpoint_final.pth')
    return r,paths,models


@pytest.mark.parametrize('task,profile,ids,spacing',[
    ('total','standard',[291,292,293,294,295],1.5),('total','fast',[297],3),('total','fastest',[298],6),
    ('total_mr','standard',[850,851],1.5),('total_mr','fast',[852],3),('total_mr','fastest',[853],6)])
def test_native_recipe_matches_pinned_reference(task,profile,ids,spacing):
    r=recipe(task,profile)
    assert [p['dataset_id'] for p in r['parts']]==ids
    assert r['outer_spacing']==[spacing]*3 and r['outer_int32']
    assert r['step_fraction']==(.8 if task=='total' and profile=='standard' else .5)
    assert r['labels']['5']=='liver' and len(r['labels'])==(117 if task=='total' else 50)
    assert sum(len(p['labels']) for p in r['parts'])==len(r['labels'])
    assert not r['installed_backend_2_18_compatible'] and not r['inference_validated']


@pytest.mark.parametrize('task,profile,ref',[
    ('total','ultra',REF),('body','standard',REF),('total_v3','fast',REF),('total','fast','2.18.0')])
def test_recipe_does_not_guess(task,profile,ref):
    with pytest.raises(Exception):call('historical_task_recipe',task=task,profile=profile,reference=ref)


@pytest.mark.parametrize('task',['total','total_mr'])
@pytest.mark.parametrize('profile',['standard','fast','fastest'])
def test_historical_import_runs_all_parts_in_swift(tmp_path,task,profile):
    source=tmp_path/'weights';output=tmp_path/'native'
    r,paths,models=create_weights(source,task,profile,torch_resampling=True)
    before={p.relative_to(source):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
    manifest=import_weights(source,output,task=task,profile=profile,reference=REF)
    after={p.relative_to(source):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
    assert before==after
    assert len(manifest['models'])==len(models) and manifest['labels']==r['labels']
    assert not json.loads((output/'import.json').read_text())['trained_anatomical_output_parity_validated']
    data=np.random.default_rng(35).integers(-5,7,size=(8,8,8)).astype('float32')
    # Match outer spacing so this independent oracle tests native execution/part remapping,
    # not a second reimplementation of spacing/canonical preprocessing.
    affine=np.diag([*r['outer_spacing'],1]);inp=torch.from_numpy(data.transpose(2,1,0).copy()[None,None])
    expected=np.zeros_like(data,dtype=np.uint16);inverse={v:int(k) for k,v in r['labels'].items()}
    for part,model in zip(r['parts'],models):
        with torch.no_grad():labels=model(inp).argmax(1)[0].numpy().transpose(2,1,0)
        for local,name in part['labels'].items():expected[labels==int(local)]=inverse[name]
    result=call('segment',data=pack(data),affine=affine.tolist(),model_directory=str(output),task=task,fast=profile=='fast',fastest=profile=='fastest')
    np.testing.assert_array_equal(unpack(result['segmentation']['data']),expected)
    assert result['provenance']['artifact_hashes_verified']
    # Copy only for integrity-negative case, no predictions reused as expected output.
    (output/'provenance'/r['parts'][0]['name']/'conversion.json').write_text('{}')
    with pytest.raises(Exception):call('validate_bundle',path=str(output))


@pytest.mark.parametrize('case',['missing','wrong_label','renumber_label','wrong_trainer','wrong_config','mirrors','ambiguous','checkpoint_missing','source_symlink'])
def test_import_refuses_mismatched_local_weights_atomically(tmp_path,case):
    source=tmp_path/'weights';output=tmp_path/'native';r,paths,_=create_weights(source,'total','fast')
    path=paths[0];checkpoint=path/'fold_0/checkpoint_final.pth'
    if case=='missing':path.parent.rename(source/'Dataset999_Other')
    elif case in ('wrong_label','renumber_label'):
        dataset=json.loads((path/'dataset.json').read_text())
        if case=='wrong_label':dataset['labels']['not_liver']=dataset['labels'].pop('liver')
        else:dataset['labels']['liver'],dataset['labels']['spleen']=dataset['labels']['spleen'],dataset['labels']['liver']
        (path/'dataset.json').write_text(json.dumps(dataset))
    elif case in ('wrong_trainer','wrong_config','mirrors'):
        ck=torch.load(checkpoint,weights_only=True)
        if case=='wrong_trainer':ck['trainer_name']='nnUNetTrainer'
        elif case=='wrong_config':ck['init_args']['configuration']='2d'
        else:ck['inference_allowed_mirroring_axes']=(0,)
        torch.save(ck,checkpoint)
    elif case=='ambiguous':(path.parent/path.name.replace('nnUNetPlans','OtherPlans')).mkdir()
    elif case=='checkpoint_missing':checkpoint.unlink()
    elif case=='source_symlink':
        outside=tmp_path/'outside';path.rename(outside);path.symlink_to(outside,target_is_directory=True)
    with pytest.raises((ValueError,FileNotFoundError,NotImplementedError)):
        import_weights(source,output,task='total',profile='fast',reference=REF)
    assert not output.exists() and not list(tmp_path.glob('.ts-import-*'))


def test_converter_supports_reviewed_no_mirroring_trainer(tmp_path):
    source=tmp_path/'weights';r,paths,_=create_weights(source,'total','fast')
    output=tmp_path/'output';manifest=export_checkpoint(paths[0],output,task='synthetic')
    assert manifest['models'][0]['preprocessing']['mirror_axes']==[]
    assert json.loads((output/'conversion.json').read_text())['trainer']==r['trainer']


def test_cli_requires_explicit_reference():
    result=subprocess.run([sys.executable,str(ROOT/'tools/import_totalsegmentator_weights.py'),'--weights','/none','--output','/none','--task','total'],capture_output=True,text=True)
    assert result.returncode and '--reference' in result.stderr


def test_converter_resolves_inherited_plan_with_torch_resampling(tmp_path):
    source=tmp_path/'weights';r,paths,_=create_weights(source,'total','fast',torch_resampling=True)
    p=paths[0]/'plans.json';plans=json.loads(p.read_text());base=plans['configurations'].pop('3d_fullres')
    plans['configurations']={'base':base,'3d_fullres':{'inherits_from':'base'}};p.write_text(json.dumps(plans))
    output=tmp_path/'native';import_weights(source,output,task='total',profile='fast',reference=REF)
    assert json.loads((output/'task.json').read_text())['models'][0]['preprocessing']['data_resampling']['backend']=='torch'
