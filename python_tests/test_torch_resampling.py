"""Independent PyTorch oracle for the native nnU-Net torch resampling backend."""
import itertools
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from totalsegmentator._native import call, pack, unpack
from nnunet_plan import resampling_settings

def settings(separate='never', mode='linear', axis_mode='nearest-exact', efficient=False):
    return dict(backend='torch',order=1,order_z=0,separate_z=separate,anisotropy_threshold=3.,
                mode=mode,aniso_axis_mode=axis_mode,memefficient_seg_resampling=efficient)

def simple(data, shape, mode='linear', seg=False, efficient=False):
    if tuple(data.shape[1:]) == tuple(shape): return data
    mode = ('trilinear' if data.ndim == 4 else 'bilinear') if mode == 'linear' else mode
    def resize(t): return F.interpolate(t[None].float(),size=shape,mode=mode,antialias=False)[0]
    if not seg: return resize(data)
    labels = torch.unique(data)
    result = torch.zeros((data.shape[0],*shape),dtype=torch.int16)
    if efficient:
        for value in labels: result[resize(data == value) > .5] = int(value)
    else:
        scores = torch.stack([resize((data == value).float()*1000).half() for value in labels])
        done = torch.zeros_like(result,dtype=torch.bool)
        for value, score in zip(labels,scores):
            mask = score > 700
            result[mask] = int(value); done |= mask
        result[~done] = labels[scores[:,~done].argmax(0)].short()
    return result

def reference(data, shape, axis, mode='linear', axis_mode='nearest-exact', seg=False, efficient=False):
    data = torch.from_numpy(data)
    if axis is None: return simple(data,shape,seg=seg,efficient=efficient).numpy()
    others = [i for i in range(3) if i != axis]
    perm = [0,axis+1]+[i+1 for i in others]
    source = data.permute(perm)
    middle = simple(source.reshape(-1,*source.shape[2:]),[shape[i] for i in others],mode,seg,efficient)
    middle = middle.reshape(data.shape[0],data.shape[axis+1],*[shape[i] for i in others]).permute(np.argsort(perm).tolist())
    return simple(middle,shape,axis_mode,seg,efficient).numpy()

@pytest.mark.parametrize('axis',[None,0,1,2])
@pytest.mark.parametrize('new',[(3,8,4),(7,3,9),(1,1,1),(1,8,7)])
@pytest.mark.parametrize('channels',[1,2])
def test_torch_volume_resampling(axis,new,channels):
    data=np.random.default_rng(887).normal(size=(channels,4,5,6)).astype('float32')
    spacing=[1.,1.,1.]
    if axis is not None:spacing[axis]=5
    result=unpack(call('nnunet_resample',data=pack(data),shape=list(new),current_spacing=spacing,
                      target_spacing=[1.,1.,1.],settings=settings('auto' if axis is not None else 'never')))
    expected=reference(data,new,axis)
    np.testing.assert_allclose(result,expected,atol=3e-6,rtol=5e-6)

@pytest.mark.parametrize('axis',[None,0,1,2])
@pytest.mark.parametrize('efficient',[False,True])
@pytest.mark.parametrize('mode',['linear','nearest','nearest-exact'])
def test_torch_label_resampling(axis,efficient,mode):
    data=np.random.default_rng(933).choice([0,1,2,3,126,300],size=(2,4,5,6)).astype('float32')
    shape=[7,3,8];spacing=[1.,1.,1.]
    if axis is not None:spacing[axis]=5.
    result=unpack(call('nnunet_resample',data=pack(data),shape=shape,current_spacing=spacing,
        target_spacing=[1.,1.,1.],is_segmentation=True,
        settings=settings('auto' if axis is not None else 'never',mode,mode,efficient)))
    np.testing.assert_array_equal(result,reference(data,shape,axis,mode,mode,True,efficient))

@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('axis_mode',['linear','nearest','nearest-exact'])
def test_anisotropic_axis_interpolation(axis,axis_mode):
    data=np.arange(120,dtype='float32').reshape(1,4,5,6)
    spacing=[1.,1.,1.];spacing[axis]=5
    result=unpack(call('nnunet_resample',data=pack(data),shape=[7,3,8],current_spacing=spacing,
        target_spacing=[1.,1.,1.],settings=settings('auto',axis_mode=axis_mode)))
    np.testing.assert_allclose(result,reference(data,[7,3,8],axis,axis_mode=axis_mode),atol=2e-5,rtol=1e-6)

@pytest.mark.parametrize('name',['resampling_fn_data','resampling_fn_probabilities'])
@pytest.mark.parametrize('force',[None,False,True])
def test_plan_translation(name,force):
    plan={name:'resample_torch_fornnunet',name+'_kwargs':{'force_separate_z':force,'is_seg':False}}
    translated=resampling_settings(plan,name)
    assert translated['backend']=='torch'
    assert translated['separate_z']=={None:'auto',False:'never',True:'always'}[force]

@pytest.mark.parametrize('change',[{'mode':'bicubic'},{'aniso_axis_mode':'area'},
    {'device':'cuda'},{'is_seg':True},{'force_separate_z':'yes'},{'memefficient_seg_resampling':'yes'},
    {'separate_z_anisotropy_threshold':float('nan')},{'align_corners':True}])
def test_reject_unknown_torch_settings(change):
    with pytest.raises((ValueError,NotImplementedError)):
        resampling_settings({'r':'resample_torch_fornnunet','r_kwargs':change},'r')

@pytest.mark.parametrize('label',[.5,40000.,-200.])
def test_reject_nonrepresentable_labels(label):
    with pytest.raises(ValueError):
        call('nnunet_resample',data=pack(np.ones((1,2,3,4))*label),shape=[4,5,6],
             current_spacing=[1,1,1],target_spacing=[1,1,1],settings=settings(),is_segmentation=True)
