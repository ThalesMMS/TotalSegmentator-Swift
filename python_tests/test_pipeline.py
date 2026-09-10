"""Python acceptance tests for the native pipeline. No original segmentation backend is called."""
import itertools
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import numpy as np
import pytest
from scipy import ndimage
from skimage.transform import resize
import torch
from torch import nn
from totalsegmentator._native import call, pack, unpack, executable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from export_torch_graph import export_network as export_model


def resampling(order=3, order_z=0, separate='auto'):
    return dict(order=order, order_z=order_z, separate_z=separate, anisotropy_threshold=3.)


def plan(normalization='NoNormalization', spacing=(1., 1., 1.), transpose=(0, 1, 2), order=0):
    return {'spacing': list(spacing), 'transpose_forward': list(transpose),
            'patch_size': [4, 4, 4], 'normalizations': [{'scheme': normalization, 'use_mask': False}],
            'data_resampling': resampling(order), 'logits_resampling': resampling(1),
            'mirror_axes': [], 'step_fraction': .5, 'gaussian': True}


def make_bundle(root, model=None, task='synthetic', profile='standard', preprocessing=None,
                channel_labels=None, outer_spacing=None):
    if model is None:
        model = nn.Conv3d(1, 2, 1)
        with torch.no_grad():
            model.weight[:] = torch.tensor([-1., 1.]).reshape(2, 1, 1, 1, 1)
            model.bias.zero_()
    root.mkdir(parents=True, exist_ok=True)
    export_model(nn.Sequential(model).eval(), root/'fold_0')
    manifest = {'format': 'ts-swift-task-v1', 'task': task, 'profile': profile,
        'labels': {'1':'foreground'}, 'canonical': True, 'requires_license': False,
        'models': [{'name':'part_0', 'folds':['fold_0'], 'channel_labels':channel_labels or [0,1],
                    'preprocessing': preprocessing or plan()}]}
    if outer_spacing is not None:
        manifest['outer_spacing'] = list(outer_spacing)
    (root/'task.json').write_text(json.dumps(manifest))
    return root, manifest


def read_nifti_independent(path):
    import gzip
    raw = Path(path).read_bytes()
    if raw[:2] == b'\x1f\x8b': raw = gzip.decompress(raw)
    rank = struct.unpack_from('<h', raw, 40)[0]
    shape = struct.unpack_from('<'+str(rank)+'h',raw,42)
    offset = int(struct.unpack_from('<f',raw,108)[0])
    code = struct.unpack_from('<h',raw,70)[0]
    dtype = {2:'u1',512:'<u2',16:'<f4',64:'<f8'}[code]
    arr = np.frombuffer(raw,dtype=dtype,count=np.prod(shape),offset=offset).reshape(shape,order='F')
    affine = np.eye(4); affine[:3] = np.frombuffer(raw,dtype='<f4',count=12,offset=280).reshape(3,4)
    return arr, affine


def write_nifti(path, data, affine=None):
    call('write_nifti',path=str(path),data=pack(data),affine=np.eye(4).tolist() if affine is None else affine.tolist(),dtype='float32')


@pytest.mark.parametrize('order',range(6))
@pytest.mark.parametrize('shape',[(7,5,9),(2,3,4),(1,8,3)])
def test_half_pixel_resize_matches_skimage(order,shape):
    x=np.random.default_rng(19).normal(size=(4,6,5))
    result=unpack(call('nnunet_resample',data=pack(x[None]),shape=list(shape),
        current_spacing=[1,1,1],target_spacing=[1,1,1],settings=resampling(order,separate='never')))[0]
    expected=resize(x,shape,order=order,mode='edge',anti_aliasing=False,preserve_range=True)
    np.testing.assert_allclose(result,expected,atol=2e-8,rtol=2e-8)


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('order',[0,1,3])
@pytest.mark.parametrize('order_z',[0,1])
def test_separate_z_matches_plane_then_grid_sampling(axis,order,order_z):
    x=np.random.default_rng(23).normal(size=(4,5,6))
    target=(7,8,9); spacing=[1.,1.,1.]; spacing[axis]=5.
    intermediate_shape=list(target);intermediate_shape[axis]=x.shape[axis]
    expected=np.zeros(intermediate_shape)
    for i in range(x.shape[axis]):
        selector=[slice(None)]*3;selector[axis]=i
        expected[tuple(selector)]=resize(x[tuple(selector)],np.delete(target,axis),order=order,
                                        mode='edge',anti_aliasing=False,preserve_range=True)
    coords=np.indices(target,dtype=float)
    for i in range(3): coords[i]=(coords[i]+.5)*expected.shape[i]/target[i]-.5
    expected=ndimage.map_coordinates(expected,coords,order=order_z,mode='nearest')
    actual=unpack(call('nnunet_resample',data=pack(x[None]),shape=list(target),
        current_spacing=spacing,target_spacing=[1.,1.,1.],settings=resampling(order,order_z)))[0]
    np.testing.assert_allclose(actual,expected,atol=2e-8)


@pytest.mark.parametrize('scheme',['CTNormalization','ZScoreNormalization','NoNormalization','RescaleTo01Normalization','RGBTo01Normalization'])
def test_normalization_and_hole_filled_mask(scheme):
    x=np.zeros((1,7,7,7)); x[:,1:6,1:6,1:6]=np.arange(125).reshape(5,5,5)+1.;x[:,3,3,3]=0
    settings={'scheme':scheme,'use_mask':True,'mean':55.,'std':25.,'lower':3.,'upper':100.}
    result=call('nnunet_normalize',data=pack(x),normalizations=[settings])
    mask=ndimage.binary_fill_holes(x[0]!=0); expected=x.astype(np.float32)
    if scheme=='ZScoreNormalization': expected[0,mask]=(expected[0,mask]-expected[0,mask].mean())/expected[0,mask].std()
    elif scheme=='CTNormalization': expected=(np.clip(expected,3,100)-55)/25
    elif scheme=='RescaleTo01Normalization': expected=(expected-expected.min())/(expected.max()-expected.min())
    elif scheme=='RGBTo01Normalization': expected/=255.
    np.testing.assert_allclose(unpack(result['data']),expected,atol=1e-6)
    np.testing.assert_array_equal(unpack(result['mask']),mask)


@pytest.mark.parametrize('transpose',list(itertools.permutations(range(3))))
def test_preprocess_tracks_crop_transpose_and_spacing(transpose):
    x=np.zeros((8,9,10));x[1:6,2:7,3:9]=3
    a=np.diag([1.,2.,4.,1.]);p=plan(transpose=transpose,spacing=(2.,2.,2.))
    result=call('nnunet_preprocess',data=pack(x),affine=a.tolist(),plan=p)
    expected=x.transpose((2,1,0)).transpose(transpose)
    nz=np.argwhere(expected!=0);bbox=np.stack([nz.min(0),nz.max(0)+1],axis=1)
    cropped=expected[tuple(slice(lo,hi) for lo,hi in bbox)]
    sp=np.array([4.,2.,1.])[list(transpose)]
    shape=np.round(np.array(cropped.shape)*sp/2).astype(int)
    assert result['properties']['bbox']==bbox.tolist()
    assert result['properties']['cropped_shape']==list(cropped.shape)
    assert unpack(result['data']).shape==(1,1,*shape)


@pytest.mark.parametrize('perm',list(itertools.permutations(range(3))))
@pytest.mark.parametrize('signs',list(itertools.product([-1,1],repeat=3)))
def test_end_to_end_restores_all_48_axis_orientations(tmp_path,perm,signs):
    bundle,_=make_bundle(tmp_path/'model')
    x=np.random.default_rng(83).normal(size=(5,6,7)); x[x==0]=.1
    a=np.eye(4);a[:3,:3]=np.eye(3)[:,perm]*np.array(signs);a[:3,3]=[10.,-20.,13.]
    result=call('segment',data=pack(x),affine=a.tolist(),model_directory=str(bundle),task='synthetic')
    np.testing.assert_array_equal(unpack(result['segmentation']['data']),x>0)
    np.testing.assert_array_equal(np.array(result['segmentation']['affine']).reshape(4,4),a)
    assert result['provenance']['backend']=='swift-native'
    assert result['provenance']['models_executed']==['part_0']


def test_native_cli_file_to_file_without_python(tmp_path):
    bundle,_=make_bundle(tmp_path/'model')
    x=np.random.default_rng(34).normal(size=(7,5,6));a=np.diag([-1.,2.,3.,1.])
    # Match model spacing to transposed canonical physical spacing.
    manifest=json.loads((bundle/'task.json').read_text()); manifest['models'][0]['preprocessing']['spacing']=[3,2,1]
    (bundle/'task.json').write_text(json.dumps(manifest))
    inp=tmp_path/'input.nii.gz';out=tmp_path/'seg.nii.gz';write_nifti(inp,x,a)
    result=subprocess.run([str(executable()),'segment','-i',str(inp),'-o',str(out),'--model',str(bundle),
        '--task','synthetic','--ml'],text=True,capture_output=True,env={**os.environ,'PATH':'/nonexistent'},timeout=30)
    assert result.returncode==0,result.stderr
    prediction,affine=read_nifti_independent(out)
    np.testing.assert_array_equal(prediction,x>0);np.testing.assert_allclose(affine,a)
    report=json.loads((tmp_path/'seg.nii.gz.provenance.json').read_text())
    assert report['python_runtime'] is False
    assert report['input_shape']==list(x.shape)


def test_roi_subset_multiple_models_skip_irrelevant_parts_and_preserve_ids(tmp_path):
    bundle,m=make_bundle(tmp_path/'model'); m['labels']={'3':'organ_a','7':'organ_b'}
    m['models'][0]['channel_labels']=[0,3]
    m['models'].append({'name':'not_needed','folds':['does_not_exist'],'channel_labels':[0,7],'preprocessing':plan()})
    (bundle/'task.json').write_text(json.dumps(m));x=np.ones((4,5,6))
    result=call('segment',data=pack(x),affine=np.eye(4).tolist(),model_directory=str(bundle),task='synthetic',roi_subset=['organ_a'])
    np.testing.assert_array_equal(unpack(result['segmentation']['data']),3)
    assert result['provenance']['models_executed']==['part_0']


def test_ensemble_and_output_mapping(tmp_path):
    model=nn.Conv3d(1,3,1)
    with torch.no_grad():model.weight.zero_();model.bias[:]=torch.tensor([0.,1.,2.])
    bundle,m=make_bundle(tmp_path/'model',model=model,channel_labels=[0,3,7])
    with torch.no_grad():model.bias[:]=torch.tensor([0.,5.,0.])
    export_model(nn.Sequential(model).eval(),bundle/'fold_1')
    m['labels']={'3':'first','7':'second'};m['models'][0]['folds'].append('fold_1')
    (bundle/'task.json').write_text(json.dumps(m))
    result=call('segment',data=pack(np.ones((5,6,7))),affine=np.eye(4).tolist(),model_directory=str(bundle),task='synthetic')
    np.testing.assert_array_equal(unpack(result['segmentation']['data']),3)


@pytest.mark.parametrize('kind',['task_mismatch','speed_mismatch','license','unknown_roi','singular','nan','bad_model','path_escape'])
def test_invalid_requests_fail_without_creating_outputs(tmp_path,kind):
    bundle,m=make_bundle(tmp_path/'model');a=np.eye(4);x=np.ones((4,5,6));args={};task='synthetic'
    if kind=='task_mismatch':task='total'
    elif kind=='speed_mismatch':args['fast']=True
    elif kind=='license':m['requires_license']=True
    elif kind=='unknown_roi':args['roi_subset']=['missing']
    elif kind=='singular':a[2]=[0,0,0,0]
    elif kind=='nan':x[0,0,0]=np.nan
    elif kind=='bad_model':m['models'][0]['channel_labels']=[0,1,2]
    elif kind=='path_escape':m['models'][0]['folds']=['../model/fold_0']
    (bundle/'task.json').write_text(json.dumps(m));out=tmp_path/'output'
    with pytest.raises((ValueError,NotImplementedError)):
        call('segment',data=pack(x),affine=a.tolist(),model_directory=str(bundle),task=task,output=str(out),**args)
    assert not out.exists()


def test_output_directory_is_transactional_and_never_overwritten(tmp_path):
    bundle,_=make_bundle(tmp_path/'model');out=tmp_path/'output';out.mkdir();(out/'sentinel').write_text('keep')
    with pytest.raises(ValueError):
        call('segment',data=pack(np.ones((4,5,6))),affine=np.eye(4).tolist(),model_directory=str(bundle),task='synthetic',output=str(out))
    assert (out/'sentinel').read_text()=='keep'
    assert list(out.iterdir())==[out/'sentinel']


def test_cropped_zero_border_restored_and_masks_written(tmp_path):
    bundle,_=make_bundle(tmp_path/'model');x=np.zeros((9,10,11));x[2:7,3:8,4:9]=2
    out=tmp_path/'masks'
    result=call('segment',data=pack(x),affine=np.eye(4).tolist(),model_directory=str(bundle),task='synthetic',output=str(out))
    data,_=read_nifti_independent(out/'foreground.nii.gz');np.testing.assert_array_equal(data,x>0)
    assert (out/'provenance.json').is_file()
    assert result['provenance']['output_files']==['foreground.nii.gz']
