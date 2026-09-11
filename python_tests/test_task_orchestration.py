"""Task graphs exercise newly executed Swift inference, not canned reference masks."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import torch
from torch import nn
from scipy.ndimage import binary_dilation
from totalsegmentator._native import call, pack, unpack, executable
from test_pipeline import make_bundle, plan, resampling, write_nifti

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from build_model_registry import build_registry


def seal(path, manifest=None):
    if manifest is None: manifest = json.loads((path/'task.json').read_text())
    manifest['artifact_sha256'] = {}
    for model in manifest['models']:
        for fold in model['folds']:
            for file in ('graph.json', 'weights.safetensors'):
                name = fold + '/' + file
                manifest['artifact_sha256'][name] = hashlib.sha256((path/name).read_bytes()).hexdigest()
    (path/'task.json').write_text(json.dumps(manifest))
    return hashlib.sha256((path/'task.json').read_bytes()).hexdigest()


def constant_model(channels=1, foreground=True):
    net = nn.Conv3d(channels, 2, 1)
    with torch.no_grad():
        net.weight.zero_(); net.bias[:] = torch.tensor([0., 1.] if foreground else [1., 0.])
    return net


def dependent_bundle(tmp_path, use='crop', margin=(0., 0., 0.), dilation=0, empty=False):
    net = constant_model(2 if use == 'cascade' else 1)
    if use == 'cascade':
        with torch.no_grad():
            net.bias.zero_(); net.weight[1, 1] = 1; net.bias[0] = .5
    root, manifest = make_bundle(tmp_path/'bundle', model=net)
    child, child_manifest = make_bundle(root/'dependencies'/'coarse', task='coarse',
        model=constant_model(foreground=False) if empty else None)
    digest = seal(child, child_manifest)
    dependency = dict(name='locator', bundle='dependencies/coarse', manifest_sha256=digest, labels=[1], use=use)
    if use=='crop': dependency['margin_mm']=list(margin)
    if use=='mask': dependency['dilation']=dilation
    manifest['dependencies']=[dependency]
    if use=='cascade':
        manifest['models'][0]['cascade_inputs']=[dict(dependency='locator', labels=[1], resampling=resampling(0))]
    seal(root, manifest)
    return root, manifest


def execute(path, x, affine=None, **kw):
    return call('segment', model_directory=str(path), task='synthetic', data=pack(x),
                affine=np.eye(4).tolist() if affine is None else affine.tolist(), **kw)


@pytest.mark.parametrize('flip',[False,True])
@pytest.mark.parametrize('margin',[(0.,0.,0.),(1.,2.,3.),(1000.,1000.,1000.)])
def test_coarse_model_crop_and_uncrop_in_original_space(tmp_path,flip,margin):
    root,_=dependent_bundle(tmp_path,margin=margin)
    x=np.full((9,10,11),-1.);x[2:5,3:7,4:8]=1.
    affine=np.diag([-1. if flip else 1.,2.,3.,1.]);affine[:3,3]=[13.,-15.,10.]
    result=execute(root,x,affine)
    lo=np.maximum(0,np.array([2,3,4])-np.array(margin)//[1,2,3]).astype(int)
    hi=np.minimum(x.shape,np.array([5,7,8])+np.array(margin)//[1,2,3]).astype(int)
    expected=np.zeros(x.shape);expected[tuple(slice(a,b) for a,b in zip(lo,hi))]=1
    np.testing.assert_array_equal(unpack(result['segmentation']['data']),expected)
    np.testing.assert_array_equal(np.array(result['segmentation']['affine']).reshape(4,4),affine)
    assert result['provenance']['task_crop_bbox']==np.stack([lo,hi],axis=1).tolist()
    assert result['provenance']['dependencies'][0]['models_executed']==['part_0']
    assert result['provenance']['models_executed']==['part_0']


def test_empty_coarse_foreground_is_explicit_empty_result(tmp_path):
    root,_=dependent_bundle(tmp_path,empty=True)
    result=execute(root,np.ones((5,6,7)))
    assert result['provenance']['empty_crop'] is True
    assert result['provenance']['models_executed']==[]
    assert result['provenance']['dependencies'][0]['models_executed']==['part_0']
    np.testing.assert_array_equal(unpack(result['segmentation']['data']),0)


@pytest.mark.parametrize('dilation',[0,1,2])
def test_dependency_postprocessing_mask_and_zero_dilation(tmp_path,dilation):
    root,_=dependent_bundle(tmp_path,use='mask',dilation=dilation)
    x=np.full((7,8,9),-1.);x[3,4,5]=1.
    result=execute(root,x)
    expected=(x>0) if dilation==0 else binary_dilation(x>0,iterations=dilation)
    np.testing.assert_array_equal(unpack(result['segmentation']['data']),expected)


@pytest.mark.parametrize('transpose',[(0,1,2),(2,0,1),(1,2,0)])
@pytest.mark.parametrize('outer',[None,[2.,2.,2.]])
def test_previous_stage_onehot_added_after_normalization(tmp_path,transpose,outer):
    root,manifest=dependent_bundle(tmp_path,use='cascade')
    manifest['models'][0]['preprocessing']=plan(normalization='ZScoreNormalization',transpose=transpose)
    if outer: manifest['outer_spacing']=outer
    seal(root,manifest)
    x=np.full((8,8,8),-1.);x[2:6,2:6,2:6]=1.
    result=execute(root,x)
    predicted=unpack(result['segmentation']['data'])
    if outer is None: np.testing.assert_array_equal(predicted,x>0)
    else:
        assert predicted.shape==x.shape and predicted[4,4,4]==1 and predicted[0,0,0]==0
    assert result['provenance']['model_properties'][0]['input_channels']==2


def test_selected_part_does_not_run_unused_cascade(tmp_path):
    root,manifest=dependent_bundle(tmp_path,use='cascade')
    # A second output task part has no cascade channels and is the only requested part.
    second,second_manifest=make_bundle(root/'second',model=constant_model(),channel_labels=[0,2])
    manifest['labels']['2']='other'
    manifest['models'].append(dict(name='other',folds=['second/fold_0'],channel_labels=[0,2],preprocessing=plan()))
    seal(root,manifest)
    result=execute(root,np.ones((5,6,7)),roi_subset=['other'])
    assert result['provenance']['dependencies']==[]
    assert result['provenance']['models_executed']==['other']
    np.testing.assert_array_equal(unpack(result['segmentation']['data']),2)


@pytest.mark.parametrize('bad',['child_hash','child_weights','unknown_label','escape','cycle','repeat','two_crops',
                              'negative_margin','infinite_margin','bad_dilation','missing_cascade','cascade_label','license'])
def test_dependency_contract_errors_do_not_publish_outputs(tmp_path,bad):
    root,manifest=dependent_bundle(tmp_path,use='cascade' if bad.startswith('cascade') or bad=='missing_cascade' else 'crop')
    dep=manifest['dependencies'][0]
    if bad=='child_hash': dep['manifest_sha256']='0'*64
    elif bad=='child_weights': (root/dep['bundle']/'fold_0'/'weights.safetensors').write_bytes(b'bad')
    elif bad=='unknown_label': dep['labels']=[27]
    elif bad=='escape': dep['bundle']='../outside'
    elif bad=='cycle':
        (root/'self').symlink_to(root,target_is_directory=True);dep['bundle']='self'
    elif bad=='repeat': manifest['dependencies'].append(copy.deepcopy(dep))
    elif bad=='two_crops':
        other=copy.deepcopy(dep);other['name']='other';manifest['dependencies'].append(other)
    elif bad=='negative_margin': dep['margin_mm']=[-1,0,0]
    elif bad=='infinite_margin': dep['margin_mm']=[1e308,0,0]
    elif bad=='bad_dilation': dep['dilation']=-1
    elif bad=='missing_cascade': manifest['models'][0]['cascade_inputs'][0]['dependency']='absent'
    elif bad=='cascade_label': manifest['models'][0]['cascade_inputs'][0]['labels']=[27]
    elif bad=='license':
        child=root/dep['bundle'];m=json.loads((child/'task.json').read_text());m['requires_license']=True
        dep['manifest_sha256']=seal(child,m)
    seal(root,manifest)
    out=tmp_path/'output'
    with pytest.raises((ValueError,NotImplementedError)):
        execute(root,np.ones((5,6,7)),output=str(out))
    assert not out.exists() and not list(tmp_path.glob('.ts-swift-*'))


def test_registry_selects_exact_task_and_profile_not_filename(tmp_path):
    for name,profile in [('bundle_a','standard'),('bundle_b','fast')]:
        root,m=make_bundle(tmp_path/name,profile=profile);seal(root,m)
    build_registry(tmp_path,[Path('bundle_b'),Path('bundle_a')])
    listing=call('model_registry',model_root=str(tmp_path))
    assert [(x['task'],x['profile']) for x in listing['models']]==[('synthetic','fast'),('synthetic','standard')]
    for fast,name in [(False,'bundle_a'),(True,'bundle_b')]:
        resolved=call('resolve_model',model_root=str(tmp_path),task='synthetic',profile='fast' if fast else 'standard')
        assert Path(resolved['path']).name==name
        result=call('segment',model_root=str(tmp_path),task='synthetic',fast=fast,data=pack(np.ones((4,5,6))),affine=np.eye(4).tolist())
        assert result['provenance']['profile']==('fast' if fast else 'standard')
        assert result['provenance']['sources'][0]['registry_sha256']==listing['registry_sha256']
    with pytest.raises(ValueError):call('resolve_model',model_root=str(tmp_path),task='synthetic',profile='fastest')
    with pytest.raises(FileExistsError):build_registry(tmp_path,[Path('bundle_a')])


@pytest.mark.parametrize('bad',['duplicate','manifest_hash','wrong_task','wrong_profile','symlink','absolute','traversal','hashless','model_escape'])
def test_registry_rejects_ambiguous_or_changed_installations(tmp_path,bad):
    root,m=make_bundle(tmp_path/'bundle');seal(root,m);registry=build_registry(tmp_path,[Path('bundle')]);e=registry['entries'][0]
    if bad=='duplicate': registry['entries'].append(copy.deepcopy(e))
    elif bad=='manifest_hash':e['manifest_sha256']='0'*64
    elif bad=='wrong_task': e['task']='wrong'
    elif bad=='wrong_profile':e['profile']='fast'
    elif bad=='absolute':e['path']=str(root)
    elif bad=='traversal':e['path']='../bundle'
    elif bad=='model_escape':
        outside=tmp_path.parent/(tmp_path.name+'-outside');outside.mkdir();(root/'task.json').replace(outside/'task.json');(root/'task.json').symlink_to(outside/'task.json')
    elif bad=='hashless':
        m.pop('artifact_sha256',None);(root/'task.json').write_text(json.dumps(m));e['manifest_sha256']=hashlib.sha256((root/'task.json').read_bytes()).hexdigest()
    elif bad=='symlink':
        (tmp_path/'escape').symlink_to(tmp_path.parent,target_is_directory=True);e['path']='escape'
    (tmp_path/'registry.json').write_text(json.dumps(registry))
    with pytest.raises(ValueError):call('resolve_model',model_root=str(tmp_path),task='synthetic')


def test_cli_registry_inference_without_python_on_path(tmp_path):
    root,m=make_bundle(tmp_path/'bundle');seal(root,m);build_registry(tmp_path,[Path('bundle')])
    inp=tmp_path/'input.nii';write_nifti(inp,np.ones((4,5,6)))
    env=dict(os.environ,PATH='/no-python',TS_SWIFT_MODEL_ROOT=str(tmp_path));env.pop('TS_SWIFT_MODEL_DIR',None)
    process=subprocess.run([str(executable()),'segment','--input',str(inp),'--output',str(tmp_path/'seg.nii'),
        '--task','synthetic','--ml','--quiet'],env=env,text=True,capture_output=True)
    assert process.returncode==0,process.stderr
    assert json.loads(process.stdout)['provenance']['python_runtime'] is False


def test_checksum_bound_manifest_symlink_cannot_escape(tmp_path):
    root,manifest=make_bundle(tmp_path/'bundle');other=tmp_path/'other.json'
    (root/'task.json').replace(other);(root/'task.json').symlink_to(other)
    with pytest.raises(ValueError,match='symlink'):execute(root,np.ones((4,5,6)))
