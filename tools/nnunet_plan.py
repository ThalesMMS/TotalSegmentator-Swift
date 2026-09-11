"""Strict translation of exported nnU-Net metadata, not a Python inference implementation."""
from __future__ import annotations
import math


def resolve_configuration(plans: dict, name: str, seen=()) -> dict:
    if name in seen:
        raise ValueError('Cyclic nnU-Net configuration inheritance')
    configuration = dict(plans['configurations'][name])
    parent = configuration.pop('inherits_from', None)
    if parent is not None:
        inherited = resolve_configuration(plans, parent, (*seen, name))
        inherited.update(configuration)
        configuration = inherited
    return configuration


def _positive_three(values, label, integer=False):
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise NotImplementedError(f'{label} must contain three dimensions; 2D/cascade models are not supported')
    if any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError(f'Invalid {label}')
    if integer and any(not isinstance(x, int) for x in values):
        raise ValueError(f'{label} requires integers')
    return list(values)


def resampling_settings(configuration: dict, name: str) -> dict:
    if configuration.get(name) == 'resample_torch_fornnunet':
        kwargs = dict(configuration.get(name+'_kwargs', {}))
        allowed = {'is_seg','num_threads','device','memefficient_seg_resampling','force_separate_z',
                   'separate_z_anisotropy_threshold','mode','aniso_axis_mode'}
        if set(kwargs)-allowed:
            raise NotImplementedError(f'Unsupported {name} parameters: {sorted(set(kwargs)-allowed)}')
        if kwargs.get('is_seg', False) is not False:
            raise NotImplementedError('Data/logit resampling must use is_seg=False')
        if kwargs.get('device', 'cpu') not in ('cpu', None):
            raise NotImplementedError('Only CPU torch resampling has been validated')
        force = kwargs.get('force_separate_z', None)
        if force is not None and type(force) is not bool:
            raise ValueError('force_separate_z must be boolean or null')
        threshold = kwargs.get('separate_z_anisotropy_threshold', 3.)
        if not isinstance(threshold, (float,int)) or not math.isfinite(threshold) or threshold <= 0:
            raise ValueError('Invalid anisotropy threshold')
        mode = kwargs.get('mode', 'linear'); axis_mode = kwargs.get('aniso_axis_mode', 'nearest-exact')
        if mode not in ('linear','nearest','nearest-exact') or axis_mode not in ('linear','nearest','nearest-exact'):
            raise NotImplementedError('Unsupported torch interpolation mode')
        efficient = kwargs.get('memefficient_seg_resampling', False)
        if type(efficient) is not bool: raise ValueError('memefficient_seg_resampling must be boolean')
        return {'backend':'torch','mode':mode,'aniso_axis_mode':axis_mode,'memefficient_seg_resampling':efficient,
                'order':1,'order_z':0,'separate_z':'auto' if force is None else ('always' if force else 'never'),
                'anisotropy_threshold':threshold}
    if configuration.get(name) != 'resample_data_or_seg_to_shape':
        raise NotImplementedError(f'{name}: only resample_data_or_seg_to_shape has a validated native implementation')
    kwargs = dict(configuration.get(name+'_kwargs', {}))
    allowed = {'is_seg','order','order_z','force_separate_z','separate_z_anisotropy_threshold'}
    if set(kwargs)-allowed:
        raise NotImplementedError(f'Unsupported {name} parameters: {sorted(set(kwargs)-allowed)}')
    if kwargs.get('is_seg',False) is not False:
        raise NotImplementedError('Data/logit resampling must use is_seg=False')
    force = kwargs.get('force_separate_z', False)
    if force is not None and not isinstance(force,bool):
        raise ValueError('force_separate_z must be boolean or null')
    result = {'order':kwargs.get('order',3),'order_z':kwargs.get('order_z',0),
              'separate_z':'auto' if force is None else ('always' if force else 'never'),
              'anisotropy_threshold':kwargs.get('separate_z_anisotropy_threshold',3.)}
    if any(type(result[k]) is not int or result[k] not in range(6) for k in ['order','order_z']):
        raise ValueError('Unsupported interpolation order')
    if not math.isfinite(result['anisotropy_threshold']) or result['anisotropy_threshold'] <= 0:
        raise ValueError('Invalid anisotropy threshold')
    return result


def translate_plan(plans: dict, configuration: dict, dataset: dict, mirror_axes=(), step_fraction=.5) -> dict:
    if configuration.get('previous_stage') is not None:
        raise NotImplementedError('Cascade inputs/previous_stage are not implemented')
    if configuration.get('preprocessor_name','DefaultPreprocessor') != 'DefaultPreprocessor':
        raise NotImplementedError('Only DefaultPreprocessor is supported')
    reader = plans.get('image_reader_writer')
    if reader not in ('NibabelIO','NibabelIOWithReorient','SimpleITKIO'):
        raise NotImplementedError(f'Unsupported image reader: {reader}')
    if dataset.get('file_ending') not in ('.nii.gz','.nii'):
        raise NotImplementedError('Only NIfTI source models are supported by this exporter')
    if dataset.get('regions_class_order') is not None or 'ignore' in dataset.get('labels',{}):
        raise NotImplementedError('Region-based/ignore-label tasks require different output semantics')
    local_labels = dataset.get('labels',{})
    if not local_labels or any(type(x) is not int for x in local_labels.values()):
        raise NotImplementedError('Scalar integer class labels are required')
    if sorted(local_labels.values()) != list(range(len(local_labels))):
        raise ValueError('nnU-Net output channel labels must be contiguous from background=0')
    permutation = plans.get('transpose_forward')
    if not isinstance(permutation,list) or sorted(permutation) != [0,1,2]:
        raise ValueError('Invalid transpose_forward')
    expected_inverse = [permutation.index(i) for i in range(3)]
    if plans.get('transpose_backward',expected_inverse) != expected_inverse:
        raise ValueError('transpose_backward is not the inverse of transpose_forward')
    schemes = configuration['normalization_schemes']; masks=configuration['use_mask_for_norm']
    channels=dataset.get('channel_names',dataset.get('modality',{}))
    if len(schemes) != len(masks) or len(schemes) != len(channels) or not schemes:
        raise ValueError('One normalization scheme/mask flag per input channel is required')
    normalizations=[]
    supported={'CTNormalization','ZScoreNormalization','NoNormalization','RescaleTo01Normalization','RGBTo01Normalization'}
    for i,(scheme,mask) in enumerate(zip(schemes,masks)):
        if scheme not in supported:
            raise NotImplementedError(f'Normalization is not supported: {scheme}')
        if type(mask) is not bool: raise ValueError('use_mask_for_norm must contain booleans')
        item={'scheme':scheme,'use_mask':mask}
        if scheme=='CTNormalization':
            properties=plans['foreground_intensity_properties_per_channel'][str(i)]
            item.update(mean=properties['mean'],std=properties['std'],
                        lower=properties['percentile_00_5'],upper=properties['percentile_99_5'])
            if any(not math.isfinite(item[k]) for k in ('mean','std','lower','upper')) or item['std']<0 or item['lower']>item['upper']:
                raise ValueError('Invalid CT training statistics')
        normalizations.append(item)
    if len(set(mirror_axes))!=len(mirror_axes) or any(type(x) is not int or x not in (0,1,2) for x in mirror_axes):
        raise ValueError('Invalid mirror axes')
    if not math.isfinite(step_fraction) or not 0 < step_fraction <= 1:
        raise ValueError('Invalid sliding window step fraction')
    return {'spacing':_positive_three(configuration['spacing'],'spacing'),
            'patch_size':_positive_three(configuration['patch_size'],'patch_size',True),
            'transpose_forward':permutation,'normalizations':normalizations,
            'data_resampling':resampling_settings(configuration,'resampling_fn_data'),
            'logits_resampling':resampling_settings(configuration,'resampling_fn_probabilities'),
            'mirror_axes':list(mirror_axes),'step_fraction':step_fraction,'gaussian':True}
