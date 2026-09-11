"""Bundle conversion uses real PyTorch, but a predictor-shaped test object, NOT nnU-Net weights."""
import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types
import numpy as np
import pytest
import torch
from torch import nn
from totalsegmentator._native import call, pack, unpack
from test_pipeline import ROOT, make_bundle, plan, read_nifti_independent, write_nifti, resampling
sys.path.insert(0,str(ROOT/'tools'))
from nnunet_plan import resolve_configuration, translate_plan
from export_nnunet_bundle import export_predictor


def predictor_model():
    network=nn.Sequential(nn.Conv3d(1,2,1)).eval()
    with torch.no_grad():
        network[0].weight[:]=torch.tensor([-1.,1.]).reshape(2,1,1,1,1)
        network[0].bias.zero_()
    cfg={'spacing':[1.,1.,1.],'patch_size':[4,4,4],
         'normalization_schemes':['NoNormalization'],'use_mask_for_norm':[False],
         'preprocessor_name':'DefaultPreprocessor',
         'resampling_fn_data':'resample_data_or_seg_to_shape',
         'resampling_fn_probabilities':'resample_data_or_seg_to_shape',
         'resampling_fn_data_kwargs':{'order':3,'order_z':0,'force_separate_z':None,'is_seg':False},
         'resampling_fn_probabilities_kwargs':{'order':1,'order_z':0,'force_separate_z':None,'is_seg':False}}
    plans={'transpose_forward':[0,1,2],'transpose_backward':[0,1,2],
           'image_reader_writer':'NibabelIO','configurations':{'3d_fullres':cfg}}
    dataset={'channel_names':{'0':'MR'},'file_ending':'.nii.gz','labels':{'background':0,'foreground':1}}
    return types.SimpleNamespace(network=network,plans_manager=types.SimpleNamespace(plans=plans),
        configuration_manager=types.SimpleNamespace(configuration=cfg),dataset_json=dataset,
        allowed_mirroring_axes=(0,1,2),list_of_parameters=[copy.deepcopy(network.state_dict())])


@pytest.mark.parametrize('payload',[b'',b'abc',b'a'*55,b'a'*56,b'a'*64,b'a'*1000,bytes(range(256))])
def test_swift_sha256_matches_hashlib(payload):
    assert call('sha256',base64=base64.b64encode(payload).decode())==hashlib.sha256(payload).hexdigest()


def test_real_torch_state_export_through_predictor_metadata_then_native_inference(tmp_path):
    pred=predictor_model();path=tmp_path/'bundle'
    manifest=export_predictor(pred,path,task='synthetic',global_label_map={'5':'foreground'})
    x=np.random.default_rng(72).normal(size=(5,6,7)).astype(np.float32)
    result=call('segment',data=pack(x),affine=np.eye(4).tolist(),model_directory=str(path),task='synthetic')
    np.testing.assert_array_equal(unpack(result['segmentation']['data']),np.where(x>0,5,0))
    assert result['provenance']['artifact_hashes_verified']
    assert len(manifest['artifact_sha256'])==2
    assert json.loads((path/'conversion.json').read_text())['real_weight_inference_validated'] is False
    assert json.loads((path/'nnunet_plans.json').read_text())==pred.plans_manager.plans
    with pytest.raises(FileExistsError):export_predictor(pred,path,task='synthetic')


def test_fold_export_has_independent_parameter_snapshots(tmp_path):
    pred=predictor_model()
    pred.list_of_parameters[0]['0.weight'].zero_()
    pred.list_of_parameters[0]['0.bias'][:]=torch.tensor([2.,0.])
    second=copy.deepcopy(pred.list_of_parameters[0]);second['0.bias'][:]=torch.tensor([0.,5.])
    pred.list_of_parameters.append(second)
    path=tmp_path/'model';export_predictor(pred,path,task='synthetic')
    result=call('segment',data=pack(np.ones((5,5,5))),affine=np.eye(4).tolist(),model_directory=str(path),task='synthetic')
    np.testing.assert_array_equal(unpack(result['segmentation']['data']),1)
    assert result['provenance']['model_properties'][0]['fold_count']==2


@pytest.mark.parametrize('change',['graph','weights','missing_hash','symlink','bad_hash'])
def test_model_integrity_fails_before_output_publication(tmp_path,change):
    pred=predictor_model();root=tmp_path/'bundle';export_predictor(pred,root,task='synthetic')
    file=root/'fold_0'/('graph.json' if change=='graph' else 'weights.safetensors')
    if change in ('graph','weights'):file.write_bytes(file.read_bytes()+b' ')
    elif change=='symlink':
        external=tmp_path/'external';external.write_bytes(file.read_bytes());file.unlink();file.symlink_to(external)
    else:
        manifest=json.loads((root/'task.json').read_text())
        if change=='missing_hash':manifest['artifact_sha256'].pop('fold_0/graph.json')
        else:manifest['artifact_sha256']['fold_0/graph.json']='0'*64
        (root/'task.json').write_text(json.dumps(manifest))
    out=tmp_path/'seg'
    with pytest.raises(ValueError):call('segment',data=pack(np.ones((4,4,4))),affine=np.eye(4).tolist(),
        model_directory=str(root),task='synthetic',output=str(out))
    assert not out.exists()


@pytest.mark.parametrize('change',['resampler','preprocessor','reader','region','ignore','cascade','transpose',
    'norm','ctstats','patch','2d','kwargs','force','label_gap','channel_count','mirror'])
def test_export_rejects_unsupported_or_inconsistent_plans(tmp_path,change):
    pred=predictor_model();cfg=pred.configuration_manager.configuration;plans=pred.plans_manager.plans;dataset=pred.dataset_json
    if change=='resampler':cfg['resampling_fn_data']='resample_torch_fornnunet'
    elif change=='preprocessor':cfg['preprocessor_name']='Custom'
    elif change=='reader':plans['image_reader_writer']='CustomReader'
    elif change=='region':dataset['regions_class_order']=[1]
    elif change=='ignore':dataset['labels']['ignore']=255
    elif change=='cascade':cfg['previous_stage']='3d_lowres'
    elif change=='transpose':plans['transpose_backward']=[1,0,2]
    elif change=='norm':cfg['normalization_schemes']=['Custom']
    elif change=='ctstats':
        cfg['normalization_schemes']=['CTNormalization'];plans['foreground_intensity_properties_per_channel']={'0':{'mean':2.,'std':-1.,'percentile_00_5':0.,'percentile_99_5':2.}}
    elif change=='patch':cfg['patch_size']=[0,4,4]
    elif change=='2d':cfg['spacing']=[1.,1.]
    elif change=='kwargs':cfg['resampling_fn_data_kwargs']['unknown']=2
    elif change=='force':cfg['resampling_fn_data_kwargs']['force_separate_z']='false'
    elif change=='label_gap':dataset['labels']['foreground']=3
    elif change=='channel_count':cfg['normalization_schemes'].append('NoNormalization')
    elif change=='mirror':pred.allowed_mirroring_axes=(3,)
    output=tmp_path/'bundle'
    with pytest.raises((ValueError,NotImplementedError)):
        export_predictor(pred,output,task='synthetic')
    assert not output.exists()
    assert not list(tmp_path.glob('.ts-export-*'))


def test_configuration_inheritance_and_cycle():
    cfg={'configurations':{'base':{'patch_size':[4,4,4],'spacing':[1,1,1]},
                          'child':{'inherits_from':'base','spacing':[2,2,2]}}}
    assert resolve_configuration(cfg,'child')=={'patch_size':[4,4,4],'spacing':[2,2,2]}
    cfg['configurations']['base']['inherits_from']='child'
    with pytest.raises(ValueError,match='Cyclic'):resolve_configuration(cfg,'child')


def test_checkpoint_cli_requires_explicit_trust_before_imports(tmp_path):
    run=subprocess.run([sys.executable,str(ROOT/'tools/export_nnunet_bundle.py'),'--source',str(tmp_path),
        '--output',str(tmp_path/'out'),'--task','synthetic'],text=True,capture_output=True)
    assert run.returncode!=0 and '--trusted-checkpoints is required' in run.stderr
    assert not (tmp_path/'out').exists()


class FakeExtension:
    def __init__(self,code,content):self.code=code;self.content=content
    def get_content(self):return self.content
class FakeImage:
    def __init__(self,data,affine):
        self.dataobj=np.asarray(data);self.affine=np.asarray(affine);self.shape=self.dataobj.shape
        self.header=types.SimpleNamespace(extensions=[],get_zooms=lambda:np.linalg.norm(self.affine[:3,:3],axis=0))
    def get_fdata(self):return self.dataobj.astype(float)

@pytest.fixture
def fake_nibabel(monkeypatch):
    """Adapter object contract only; this is deliberately NOT real nibabel interoperability."""
    fake=types.SimpleNamespace(Nifti1Image=FakeImage,nifti1=types.SimpleNamespace(Nifti1Extension=FakeExtension))
    monkeypatch.setitem(sys.modules,'nibabel',fake)
    return fake


def test_original_shaped_python_api_reaches_native_pipeline(fake_nibabel,tmp_path):
    from totalsegmentator.python_api import totalsegmentator
    from totalsegmentator.nifti_ext_header import load_multilabel_nifti
    root,_=make_bundle(tmp_path/'model');x=np.random.default_rng(25).normal(size=(5,6,7))
    out=tmp_path/'api.nii.gz'
    image=totalsegmentator(FakeImage(x,np.eye(4)),out,ml=True,task='synthetic',device='cpu',quiet=True,native_model_directory=root)
    np.testing.assert_array_equal(image.get_fdata(),x>0)
    assert image.dataobj.dtype==np.uint16
    assert load_multilabel_nifti(image)[1]=={1:'foreground'}
    disk,_=read_nifti_independent(out);np.testing.assert_array_equal(disk,x>0)


def test_api_file_input_environment_bundle_and_skip_saving(fake_nibabel,monkeypatch,tmp_path):
    from totalsegmentator.python_api import totalsegmentator
    root,_=make_bundle(tmp_path/'model');monkeypatch.setenv('TS_SWIFT_MODEL_DIR',str(root))
    inp=tmp_path/'input.nii.gz';write_nifti(inp,np.ones((4,5,6)))
    out=tmp_path/'unused'
    result=totalsegmentator(inp,out,task='synthetic',device='cpu',quiet=True,skip_saving=True)
    np.testing.assert_array_equal(result.dataobj,1);assert not out.exists()


@pytest.mark.parametrize('flag,value',[('preview',True),('radiomics',True),('force_split',True),('body_seg',True),
    ('test',1),('license_number','anything'),('output_type','unsupported-format'),('v1_order',True),('higher_order_resampling',True),
    ('device','gpu'),('device','mps'),('nr_thr_resamp',0)])
def test_api_rejects_unimplemented_flags_before_inference(tmp_path,flag,value):
    from totalsegmentator.python_api import totalsegmentator
    root,_=make_bundle(tmp_path/'model');options={'device':'cpu',flag:value}
    out=tmp_path/'output'
    with pytest.raises((ValueError,NotImplementedError)):
        totalsegmentator('unused.nii.gz',out,task='synthetic',native_model_directory=root,**options)
    assert not out.exists()


@pytest.mark.parametrize('mapping',[{1:'single'},{1:'a & b < c',37:'rim ]]> ç 日本'},{}])
def test_native_label_xml_roundtrip(mapping):
    xml=call('label_xml',mapping={str(k):v for k,v in mapping.items()})
    assert call('parse_label_xml',base64=xml)=={str(k):v for k,v in mapping.items()}


def test_native_label_xml_cdata_and_invalid_xml():
    raw=b'<CaretExtension><Label Key="5"><![CDATA[name & <>]]></Label></CaretExtension>'
    assert call('parse_label_xml',base64=base64.b64encode(raw).decode())=={'5':'name & <>'}
    with pytest.raises(ValueError):call('parse_label_xml',base64=base64.b64encode(b'<bad>').decode())


def test_adapter_label_file_roundtrip_uses_native_io(fake_nibabel,tmp_path):
    from totalsegmentator.nifti_ext_header import save_multilabel_nifti,load_multilabel_nifti
    x=np.ones((4,5,6),dtype=np.uint16)*7;img=FakeImage(x,np.diag([1.,2.,3.,1.]))
    path=tmp_path/'labels.nii.gz'
    save_multilabel_nifti(img,path,{7:'liver'})
    loaded,mapping=load_multilabel_nifti(path)
    np.testing.assert_array_equal(loaded.get_fdata(),x);assert mapping=={7:'liver'}


@pytest.mark.parametrize('mask_only',[False,True])
@pytest.mark.parametrize('axis',range(3))
def test_nnunet_array_adapter_dispatches_native_separate_axis(mask_only,axis):
    from totalsegmentator.resampling import resample_img_nnunet
    x=np.random.default_rng(85).normal(size=(5,6,7)).astype(np.float32)
    seg=(x>0).astype(np.uint16);original=[1.,1.,1.];original[axis]=4.
    data,result=resample_img_nnunet(None if mask_only else x,seg,original,[2.,2.,2.],order_data=3,order_seg=0)
    expected=unpack(call('nnunet_resample',data=pack(seg[None]),current_spacing=original,
        target_spacing=[2.,2.,2.],settings=resampling(0),is_segmentation=True))[0]
    np.testing.assert_array_equal(result,expected)
    assert result.dtype==seg.dtype
    if mask_only: assert data is None
    else: assert data.shape==result.shape and data.dtype==x.dtype
