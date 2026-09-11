"""Strict data-only translation of declared DNA architecture metadata.

Never calls pydoc.locate, imports an architecture from a checkpoint or executes a trainer.
The actual inference graph is built and tensor-validated in Swift.
"""
from __future__ import annotations
import copy
import math

_ALLOWED_CLASSES = {'dynamic_network_architectures.architectures.unet.PlainConvUNet',
                    'dynamic_network_architectures.architectures.unet.ResidualEncoderUNet',
                    'dynamic_network_architectures.architectures.residual_unet.ResidualEncoderUNet'}

def _boolean(value, field):
    if type(value) is not bool: raise ValueError(f'{field} must be boolean')
    return value

def _integers(value, count, name):
    if type(value) is int: value=[value]*count
    if not isinstance(value,(list,tuple)) or len(value)!=count or any(type(x) is not int or x<=0 for x in value):
        raise ValueError(f'{name} requires {count} positive integers')
    return list(value)

def _triples(values, count, name):
    if type(values) is int: values=[values]*count
    if not isinstance(values,(list,tuple)) or len(values)!=count: raise ValueError(f'Invalid {name}')
    return [_integers(v,3,name) for v in values]

def architecture_specification(configuration, input_channels, num_classes):
    config=copy.deepcopy(configuration)
    if 'architecture' not in config:
        if config.get('UNet_class_name') not in ('PlainConvUNet','ResidualEncoderUNet'):
            raise NotImplementedError('Only legacy PlainConvUNet/ResidualEncoderUNet plans are supported by the direct loader')
        n=len(config['n_conv_per_stage_encoder'])
        config['architecture']={'network_class_name':'dynamic_network_architectures.architectures.unet.'+config['UNet_class_name'], 'arch_kwargs':{
            'n_stages':n,'features_per_stage':[min(config['UNet_base_num_features']*2**i,config['unet_max_num_features']) for i in range(n)],
            'conv_op':'torch.nn.Conv3d','kernel_sizes':config['conv_kernel_sizes'],'strides':config['pool_op_kernel_sizes'],
            'n_conv_per_stage':config['n_conv_per_stage_encoder'],'n_conv_per_stage_decoder':config['n_conv_per_stage_decoder'],
            'conv_bias':True,'norm_op':'torch.nn.InstanceNorm3d','norm_op_kwargs':{'eps':1e-5,'affine':True},
            'dropout_op':None,'nonlin':'torch.nn.LeakyReLU','nonlin_kwargs':{'inplace':True}}}
        if config['UNet_class_name']=='ResidualEncoderUNet':
            kw=config['architecture']['arch_kwargs'];kw['n_blocks_per_stage']=kw.pop('n_conv_per_stage')
    arch=config['architecture']
    if set(arch)-{'network_class_name','arch_kwargs','_kw_requires_import'}:
        raise NotImplementedError('Unknown architecture metadata')
    if arch.get('network_class_name') not in _ALLOWED_CLASSES:
        raise NotImplementedError('Direct loader requires a declared supported DNA U-Net architecture')
    residual=arch['network_class_name'].endswith('.ResidualEncoderUNet')
    kwargs=arch.get('arch_kwargs',{})
    allowed={'n_stages','features_per_stage','conv_op','kernel_sizes','strides','n_conv_per_stage',
             'n_conv_per_stage_decoder','conv_bias','norm_op','norm_op_kwargs','dropout_op','dropout_op_kwargs',
             'nonlin','nonlin_kwargs','nonlin_first','deep_supervision'}
    if residual: allowed=(allowed-{'n_conv_per_stage','nonlin_first'})|{'n_blocks_per_stage','stem_channels','block','bottleneck_channels'}
    if set(kwargs)-allowed: raise NotImplementedError(f'Unsupported architecture parameters: {sorted(set(kwargs)-allowed)}')
    if set(arch.get('_kw_requires_import',[]))-{'conv_op','norm_op','dropout_op','nonlin','block'}:
        raise NotImplementedError('Unrecognized dynamic-import metadata')
    if kwargs.get('conv_op') not in ('torch.nn.Conv3d','torch.nn.modules.conv.Conv3d'):
        raise NotImplementedError('Only 3D convolution architectures are supported')
    if residual:
        if kwargs.get('block') not in (None,'dynamic_network_architectures.building_blocks.residual.BasicBlockD'):
            raise NotImplementedError('Only BasicBlockD residual encoders are supported')
        if kwargs.get('bottleneck_channels') is not None: raise NotImplementedError('Bottleneck residual blocks are not supported')
        if 'n_blocks_per_stage' not in kwargs: raise ValueError('Missing residual stage depths')
    n=kwargs['n_stages']
    if type(n) is not int or not 2<=n<=12: raise ValueError('Invalid stage count')
    norm=kwargs.get('norm_op')
    kinds={None:'none','torch.nn.InstanceNorm3d':'instance','torch.nn.modules.instancenorm.InstanceNorm3d':'instance',
           'torch.nn.BatchNorm3d':'batch','torch.nn.modules.batchnorm.BatchNorm3d':'batch'}
    if norm not in kinds: raise NotImplementedError(f'Unsupported normalization: {norm}')
    nk=kwargs.get('norm_op_kwargs') or {}
    if set(nk)-{'eps','momentum','affine','track_running_stats'}: raise NotImplementedError('Unsupported normalization parameters')
    nonlin=kwargs.get('nonlin')
    activations={None:'none','torch.nn.LeakyReLU':'leaky_relu','torch.nn.modules.activation.LeakyReLU':'leaky_relu',
                 'torch.nn.ReLU':'relu','torch.nn.modules.activation.ReLU':'relu'}
    if nonlin not in activations: raise NotImplementedError(f'Unsupported nonlinearity: {nonlin}')
    ak=kwargs.get('nonlin_kwargs') or {}
    if set(ak)-({'negative_slope','inplace'} if activations[nonlin]=='leaky_relu' else {'inplace'}):
        raise NotImplementedError('Unsupported activation parameters')
    dropout=kwargs.get('dropout_op')
    if dropout not in (None,'torch.nn.Dropout','torch.nn.Dropout3d','torch.nn.modules.dropout.Dropout','torch.nn.modules.dropout.Dropout3d'):
        raise NotImplementedError('Unsupported dropout type')
    dk=kwargs.get('dropout_op_kwargs') or {}
    if set(dk)-{'p','inplace'} or not isinstance(dk.get('p',.5),(int,float)) or not 0<=dk.get('p',.5)<=1:
        raise ValueError('Invalid dropout configuration')
    if 'deep_supervision' in kwargs: _boolean(kwargs['deep_supervision'],'deep_supervision')
    result={'architecture':'ResidualEncoderUNet' if residual else 'PlainConvUNet','input_channels':input_channels,'num_classes':num_classes,
        'features_per_stage':_integers(kwargs['features_per_stage'],n,'features_per_stage'),
        'kernel_sizes':_triples(kwargs['kernel_sizes'],n,'kernel_sizes'),'strides':_triples(kwargs['strides'],n,'strides'),
        'n_conv_per_stage':[] if residual else _integers(kwargs['n_conv_per_stage'],n,'n_conv_per_stage'),
        'n_conv_per_stage_decoder':_integers(kwargs['n_conv_per_stage_decoder'],n-1,'n_conv_per_stage_decoder'),
        'conv_bias':_boolean(kwargs.get('conv_bias',False),'conv_bias'),'norm':kinds[norm],
        'norm_affine':_boolean(nk.get('affine',kinds[norm]=='batch'),'norm affine'),
        'norm_track_running_stats':_boolean(nk.get('track_running_stats',kinds[norm]=='batch'),'track_running_stats'),
        'norm_epsilon':nk.get('eps',1e-5),'nonlinearity':activations[nonlin],
        'negative_slope':ak.get('negative_slope',.01),'nonlin_first':_boolean(kwargs.get('nonlin_first',False),'nonlin_first'),
        'dropout':dropout is not None}
    if residual:
        result['n_blocks_per_stage']=_integers(kwargs['n_blocks_per_stage'],n,'n_blocks_per_stage')
        stem=kwargs.get('stem_channels')
        if stem is not None:
            if type(stem) is not int or stem<=0:raise ValueError('Invalid stem channels')
            result['stem_channels']=stem
    for key in ('norm_epsilon','negative_slope'):
        if type(result[key]) not in (float,int) or not math.isfinite(result[key]): raise ValueError(f'Invalid {key}')
    return result

def block_descriptors(spec):
    if spec['architecture']=='ResidualEncoderUNet':
        channels=spec.get('stem_channels',spec['features_per_stage'][0])
        yield 'encoder.stem.convs.0',spec['dropout'],True
        for stage,depth in enumerate(spec['n_blocks_per_stage']):
            output=spec['features_per_stage'][stage]
            for block in range(depth):
                prefix=f'encoder.stages.{stage}.blocks.{block}'
                yield prefix+'.conv1',spec['dropout'],True
                yield prefix+'.conv2',False,False
                downsample=block==0 and spec['strides'][stage]!=[1,1,1]
                if channels!=output:yield prefix+f'.skip.{int(downsample)}',False,False
                channels=output
    else:
        for stage,count in enumerate(spec['n_conv_per_stage']):
            for block in range(count): yield f'encoder.stages.{stage}.0.convs.{block}',spec['dropout'],True
    for stage,count in enumerate(spec['n_conv_per_stage_decoder']):
        for block in range(count): yield f'decoder.stages.{stage}.convs.{block}',spec['dropout'],True

def canonicalize_weights(state, spec):
    import torch
    if not isinstance(state,dict) or not state: raise ValueError('Checkpoint lacks a network_weights mapping')
    if any(not isinstance(k,str) or not isinstance(v,torch.Tensor) for k,v in state.items()):
        raise ValueError('network_weights must contain only named tensors')
    values=dict(state)
    for prefix in ('_orig_mod.','module.'):
        if all(key.startswith(prefix) for key in values): values={key[len(prefix):]:value for key,value in values.items()}
    aliases={}
    counters=set()
    first=spec['nonlin_first'] and spec['nonlinearity']!='none' and spec['norm']!='none'
    for prefix,dropout,nonlinear in block_descriptors(spec):
        norm_index=1+int(dropout)+int(first and nonlinear)
        for suffix in ('weight','bias'): aliases[f'{prefix}.all_modules.0.{suffix}']=f'{prefix}.conv.{suffix}'
        if spec['norm']!='none':
            for suffix in ('weight','bias','running_mean','running_var','num_batches_tracked'):
                aliases[f'{prefix}.all_modules.{norm_index}.{suffix}']=f'{prefix}.norm.{suffix}'
            if spec['norm_track_running_stats']: counters.add(f'{prefix}.norm.num_batches_tracked')
    result={};alias_count=0;counter_count=0
    for original,value in values.items():
        key=original[len('decoder.'):] if original.startswith('decoder.encoder.') else original
        key=aliases.get(key,key)
        if key in counters:
            if value.ndim!=0 or value.dtype!=torch.int64 or value.item()<0: raise ValueError(f'Invalid training counter: {original}')
            counter_count+=1;continue
        if value.layout!=torch.strided or value.dtype not in (torch.float16,torch.bfloat16,torch.float32,torch.float64):
            raise ValueError(f'Unsupported checkpoint tensor: {original}')
        if not torch.isfinite(value).all(): raise ValueError(f'Nonfinite checkpoint tensor: {original}')
        if key in result:
            if result[key].dtype!=value.dtype or result[key].shape!=value.shape or not torch.equal(result[key],value):
                raise ValueError(f'Inconsistent checkpoint alias: {original}')
            alias_count+=1
        else: result[key]=value.detach().cpu().contiguous()
    return {k:v.clone() for k,v in result.items()}, {'aliased_tensors_removed':alias_count,'training_counters_removed':counter_count}
