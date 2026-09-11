"""Data-only checkpoint conversion and native graph numerical integration tests."""
import copy
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import numpy as np
import pytest
import torch
from torch import nn
from reference.plain_unet import PlainUNet,ResidualUNet
from checkpoint_metadata import architecture_specification, canonicalize_weights
from export_nnunet_checkpoint import export_checkpoint
from totalsegmentator._native import call,pack,unpack,executable
from test_export_and_api import predictor_model

ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(1)

def configuration(norm='instance',bias=True,first=False,dropout=False,stages=3):
    kw={'n_stages':stages,'features_per_stage':[2,4,6][:stages],'conv_op':'torch.nn.modules.conv.Conv3d',
        'kernel_sizes':[[3,3,3],[1,3,3],[3,3,3]][:stages],'strides':[[1,1,1],[1,2,2],[2,2,2]][:stages],
        'n_conv_per_stage':[2,1,2][:stages],'n_conv_per_stage_decoder':[1,2][:stages-1],
        'conv_bias':bias,'norm_op':{'instance':'torch.nn.InstanceNorm3d','batch':'torch.nn.BatchNorm3d','none':None}[norm],
        'norm_op_kwargs':{'eps':1e-5,'affine':True} if norm!='none' else None,
        'dropout_op':'torch.nn.Dropout3d' if dropout else None,'dropout_op_kwargs':{'p':.1} if dropout else None,
        'nonlin':'torch.nn.LeakyReLU','nonlin_kwargs':{'negative_slope':.01,'inplace':False},'nonlin_first':first}
    cfg=copy.deepcopy(predictor_model().configuration_manager.configuration)
    cfg['patch_size']=[8,8,8]
    cfg['architecture']={'network_class_name':'dynamic_network_architectures.architectures.unet.PlainConvUNet',
                         'arch_kwargs':kw,'_kw_requires_import':['conv_op','norm_op','dropout_op','nonlin']}
    return cfg

def save_source(root,cfg=None,folds=1,train=False):
    cfg=configuration() if cfg is None else cfg
    pred=predictor_model();plans=copy.deepcopy(pred.plans_manager.plans)
    plans['configurations']={'3d_fullres':cfg}
    dataset={'channel_names':{'0':'MR'},'labels':{'background':0,'positive':1,'high':2},'file_ending':'.nii.gz'}
    root.mkdir(parents=True,exist_ok=True)
    (root/'plans.json').write_text(json.dumps(plans));(root/'dataset.json').write_text(json.dumps(dataset))
    models=[]
    for fold in range(folds):
        torch.manual_seed(333+fold)
        cls=ResidualUNet if cfg['architecture']['network_class_name'].endswith('.ResidualEncoderUNet') else PlainUNet
        model=cls(1,3,cfg['architecture']['arch_kwargs'])
        if train:
            model.train();optimizer=torch.optim.Adam(model.parameters(),lr=.01)
            data=torch.randn(2,1,8,8,8);target=(data[:,0]>0).long()+(data[:,0]>1).long()
            for _ in range(3):
                optimizer.zero_grad();loss=nn.functional.cross_entropy(model(data),target);loss.backward();optimizer.step()
        model.eval();models.append(model)
        (root/f'fold_{fold}').mkdir()
        torch.save({'network_weights':model.state_dict(),'trainer_name':'nnUNetTrainer',
                    'init_args':{'configuration':'3d_fullres'},'inference_allowed_mirroring_axes':(0,1,2)},
                   root/f'fold_{fold}/checkpoint_final.pth')
    return models

@pytest.mark.parametrize('norm',['none','instance','batch'])
@pytest.mark.parametrize('bias',[False,True])
@pytest.mark.parametrize('first,dropout',[(False,False),(True,False),(False,True),(True,True)])
def test_direct_checkpoint_logits_match_independent_pytorch(tmp_path,norm,bias,first,dropout):
    src=tmp_path/'source';out=tmp_path/'native'
    model=save_source(src,configuration(norm,bias,first,dropout),train=True)[0]
    export_checkpoint(src,out,task='synthetic')
    data=np.random.default_rng(313).normal(size=(1,1,8,8,8)).astype('float32')
    with torch.no_grad():expected=model(torch.from_numpy(data)).numpy()
    actual=unpack(call('predict_graph',model_directory=str(out/'fold_0'),data=pack(data)))
    np.testing.assert_allclose(actual,expected,atol=4e-5,rtol=5e-5)
    np.testing.assert_array_equal(actual.argmax(1),expected.argmax(1))
    conversion=json.loads((out/'conversion.json').read_text())
    assert conversion['pickle_weights_only'] and not conversion['nnunet_imported']
    assert conversion['folds'][0]['aliased_tensors_removed']>0
    assert 'nnunetv2' not in sys.modules

@pytest.mark.parametrize('folds',[1,2])
def test_direct_checkpoint_pipeline_outputs(tmp_path,folds):
    source=tmp_path/'source';out=tmp_path/'native'
    models=save_source(source,folds=folds,train=True)
    export_checkpoint(source,out,task='synthetic',folds=tuple(str(i) for i in range(folds)))
    # One patch, no resampling or crop: XYZ -> ZYX -> network -> XYZ.
    data=np.random.default_rng(991).normal(size=(8,8,8)).astype('float32')
    inp=torch.from_numpy(data.transpose(2,1,0).copy()[None,None])
    with torch.no_grad():expected=sum(m(inp) for m in models)/folds
    expected=expected.argmax(1)[0].numpy().transpose(2,1,0)
    result=call('segment',data=pack(data),model_directory=str(out),task='synthetic')
    np.testing.assert_array_equal(unpack(result['segmentation']['data']),expected)
    assert result['provenance']['artifact_hashes_verified']

@pytest.mark.parametrize('change',['missing','shape','extra','alias','nan','sparse','scalar','trainer','fold_config','fold_mirrors'])
def test_corrupt_checkpoint_fails_atomically(tmp_path,change):
    src=tmp_path/'source';out=tmp_path/'native';save_source(src,folds=2)
    path=src/'fold_1/checkpoint_final.pth';checkpoint=torch.load(path,weights_only=True)
    state=checkpoint['network_weights'];key='encoder.stages.0.0.convs.0.conv.weight'
    if change=='missing':
        for k in list(state):
            if k.endswith('stages.0.0.convs.0.conv.weight') or k.endswith('stages.0.0.convs.0.all_modules.0.weight'):state.pop(k)
    elif change=='shape':
        for k in list(state):
            if k.endswith('stages.0.0.convs.0.conv.weight') or k.endswith('stages.0.0.convs.0.all_modules.0.weight'):state[k]=torch.ones(1,1,1,1,1)
    elif change=='extra':state['surprise.weight']=torch.ones(3)
    elif change=='alias':state[key]=state[key].clone()+1
    elif change=='nan':state[key].view(-1)[0]=float('nan')
    elif change=='sparse':state[key]=state[key].to_sparse()
    elif change=='scalar':state[key]=42
    elif change=='trainer':checkpoint['trainer_name']='UnreviewedCustomTrainer'
    elif change=='fold_config':checkpoint['init_args']['configuration']='other'
    elif change=='fold_mirrors':checkpoint['inference_allowed_mirroring_axes']=(1,)
    torch.save(checkpoint,path)
    with pytest.raises((ValueError,NotImplementedError,KeyError)):
        export_checkpoint(src,out,task='synthetic',folds=('0','1'))
    assert not out.exists() and not list(tmp_path.glob('.ts-checkpoint-*'))

class UnsafePayload:
    def __init__(self,path):self.path=path
    def __reduce__(self):return (os.system,(f'touch {self.path}',))

def test_never_falls_back_to_unsafe_pickle(tmp_path):
    src=tmp_path/'source';out=tmp_path/'native';save_source(src)
    marker=tmp_path/'EXECUTED'
    torch.save({'payload':UnsafePayload(str(marker))},src/'fold_0/checkpoint_final.pth')
    with pytest.raises(pickle.UnpicklingError):export_checkpoint(src,out,task='synthetic')
    assert not marker.exists() and not out.exists()

@pytest.mark.parametrize('change',['class','conv','norm','activation','kwargs','norm_kwargs','import','first_stride','even_kernel','patch'])
def test_reject_unsupported_architecture(tmp_path,change):
    src=tmp_path/'source';out=tmp_path/'native';save_source(src)
    path=src/'plans.json';plans=json.loads(path.read_text());cfg=plans['configurations']['3d_fullres'];a=cfg['architecture'];kw=a['arch_kwargs']
    if change=='class':a['network_class_name']='dynamic_network_architectures.architectures.unet.ResidualEncoderUNet'
    elif change=='conv':kw['conv_op']='torch.nn.Conv2d'
    elif change=='norm':kw['norm_op']='torch.nn.GroupNorm'
    elif change=='activation':kw['nonlin']='torch.nn.GELU'
    elif change=='kwargs':kw['unknown']=1
    elif change=='norm_kwargs':kw['norm_op_kwargs']['unknown']=1
    elif change=='import':a['_kw_requires_import'].append('os.system')
    elif change=='first_stride':kw['strides'][0]=[2,2,2]
    elif change=='even_kernel':kw['kernel_sizes'][0]=[2,2,2]
    elif change=='patch':cfg['patch_size']=[7,8,8]
    path.write_text(json.dumps(plans))
    with pytest.raises((ValueError,NotImplementedError)):export_checkpoint(src,out,task='synthetic')
    assert not out.exists()

def test_legacy_plan_conversion():
    legacy={'UNet_class_name':'PlainConvUNet','n_conv_per_stage_encoder':[2,2,2],'n_conv_per_stage_decoder':[2,2],
        'UNet_base_num_features':32,'unet_max_num_features':64,'conv_kernel_sizes':[[3,3,3]]*3,
        'pool_op_kernel_sizes':[[1,1,1],[2,2,2],[2,2,2]]}
    spec=architecture_specification(legacy,1,118)
    assert spec['features_per_stage']==[32,64,64] and spec['num_classes']==118
    assert spec['conv_bias'] and spec['norm']=='instance'

@pytest.mark.parametrize('prefix',['module.','_orig_mod.','_orig_mod.module.'])
def test_compiled_parallel_prefixes(tmp_path,prefix):
    src=tmp_path/'source';out=tmp_path/'native';save_source(src)
    path=src/'fold_0/checkpoint_final.pth';obj=torch.load(path,weights_only=True)
    obj['network_weights']={prefix+k:v for k,v in obj['network_weights'].items()};torch.save(obj,path)
    export_checkpoint(src,out,task='synthetic')
    assert (out/'task.json').exists()

def test_native_validation_rejects_bad_global_names(tmp_path):
    src=tmp_path/'source';out=tmp_path/'native';save_source(src)
    with pytest.raises(ValueError):export_checkpoint(src,out,task='synthetic',global_label_map={'1':'../unsafe','2':'high'})
    assert not out.exists()

def test_direct_cli_without_nnunet_package(tmp_path):
    src=tmp_path/'source';out=tmp_path/'native';save_source(src)
    result=subprocess.run([sys.executable,str(ROOT/'tools/export_nnunet_checkpoint.py'),'--source',str(src),
        '--output',str(out),'--task','synthetic'],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert (out/'task.json').exists()


@pytest.mark.parametrize('norm',['none','instance','batch'])
@pytest.mark.parametrize('bias',[False,True])
@pytest.mark.parametrize('stem,dropout',[(None,False),(3,False),(3,True)])
def test_residual_encoder_checkpoint_logits(tmp_path,norm,bias,stem,dropout):
    cfg=configuration(norm,bias,False,dropout)
    architecture=cfg['architecture'];kw=architecture['arch_kwargs']
    architecture['network_class_name']='dynamic_network_architectures.architectures.unet.ResidualEncoderUNet'
    kw['n_blocks_per_stage']=kw.pop('n_conv_per_stage');kw.pop('nonlin_first')
    if stem is not None:kw['stem_channels']=stem
    src=tmp_path/'source';out=tmp_path/'native'
    model=save_source(src,cfg,train=True)[0]
    export_checkpoint(src,out,task='synthetic')
    data=np.random.default_rng(71).normal(size=(1,1,8,8,8)).astype('float32')
    with torch.no_grad():expected=model(torch.from_numpy(data)).numpy()
    actual=unpack(call('predict_graph',model_directory=str(out/'fold_0'),data=pack(data)))
    np.testing.assert_allclose(actual,expected,atol=6e-5,rtol=7e-5)
    np.testing.assert_array_equal(actual.argmax(1),expected.argmax(1))
    assert json.loads((out/'architecture.json').read_text())['architecture']=='ResidualEncoderUNet'


def test_residual_same_channel_downsample_without_projection(tmp_path):
    cfg=configuration('instance');arch=cfg['architecture'];kw=arch['arch_kwargs']
    arch['network_class_name']='dynamic_network_architectures.architectures.unet.ResidualEncoderUNet'
    kw['n_blocks_per_stage']=kw.pop('n_conv_per_stage');kw.pop('nonlin_first');kw['features_per_stage']=[2,2,2]
    src=tmp_path/'source';out=tmp_path/'native';model=save_source(src,cfg)[0]
    export_checkpoint(src,out,task='synthetic')
    data=torch.randn(1,1,8,8,8)
    with torch.no_grad():expected=model(data).numpy()
    actual=unpack(call('predict_graph',model_directory=str(out/'fold_0'),data=pack(data.numpy())))
    np.testing.assert_allclose(actual,expected,atol=5e-5,rtol=7e-5)
