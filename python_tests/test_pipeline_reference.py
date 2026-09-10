"""Independent PyTorch/SciPy/skimage reference for the complete bounded pipeline, synthetic data only."""
import itertools
import json
import math
import numpy as np
import pytest
import torch
from torch import nn
from scipy import ndimage
from skimage.transform import resize
from totalsegmentator._native import call,pack,unpack
from test_pipeline import make_bundle,plan,resampling,write_nifti,read_nifti_independent


class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv3d(1,3,3,padding=1),nn.InstanceNorm3d(3,affine=True),nn.LeakyReLU(.01))
        self.down=nn.Sequential(nn.Conv3d(3,4,2,stride=2),nn.LeakyReLU(.01))
        self.up=nn.ConvTranspose3d(4,3,2,stride=2)
        self.output=nn.Conv3d(6,3,1)
    def forward(self,x):
        skip=self.encoder(x)
        return self.output(torch.cat([skip,self.up(self.down(skip))],dim=1))


def reference_window(x,network,patch=(4,4,4),mirrors=(),gaussian=True):
    spatial=np.maximum(x.shape,patch)
    before=(spatial-x.shape)//2
    padded=np.pad(x,[(int(a),int(b)) for a,b in zip(before,spatial-x.shape-before)])
    starts=[]
    for size,tile in zip(spatial,patch):
        count=math.ceil((size-tile)/(tile*.5))+1
        starts.append(np.rint(np.linspace(0,size-tile,count)).astype(int))
    grid=np.indices(patch)
    importance=np.maximum(np.exp(-sum((grid[a]-patch[a]//2)**2/(2*(patch[a]/8)**2) for a in range(3))),1e-7) if gaussian else np.ones(patch)
    output=None;normalizer=np.zeros(spatial)
    with torch.inference_mode():
        for start in itertools.product(*starts):
            selector=tuple(slice(s,s+t) for s,t in zip(start,patch))
            inp=torch.from_numpy(padded[selector].copy()).float()[None,None]
            logits=[]
            for flags in itertools.product([False,True],repeat=len(mirrors)):
                axes=[axis+2 for axis,flip in zip(mirrors,flags) if flip]
                value=network(torch.flip(inp,axes))
                logits.append(torch.flip(value,axes).numpy()[0].astype(float))
            prediction=np.mean(logits,axis=0)
            if output is None:output=np.zeros((prediction.shape[0],*spatial))
            output[(slice(None),*selector)]+=prediction*importance
            normalizer[selector]+=importance
    output/=normalizer
    return output[(slice(None),*(slice(int(a),int(a+b)) for a,b in zip(before,x.shape)))]


@pytest.mark.parametrize('mirrors',[(),(0,1,2)])
@pytest.mark.parametrize('order',[0,1,3])
def test_complete_unet_crop_normalization_resample_restore_against_reference(tmp_path,order,mirrors):
    torch.manual_seed(107)
    model=TinyUNet().eval()
    x=np.zeros((9,8,7),np.float32)
    x[1:8,2:7,1:6]=np.random.default_rng(136).normal(loc=30.,scale=20.,size=(7,5,5))
    affine=np.diag([1.2,1.7,2.1,1.])
    p=plan(normalization='CTNormalization',spacing=(2.,2.,2.),transpose=(1,2,0),order=order)
    p['normalizations'][0].update(mean=30.,std=20.,lower=-30.,upper=75.)
    p['mirror_axes']=list(mirrors)
    p['logits_resampling']=resampling(1,separate='never')
    root,m=make_bundle(tmp_path/'model',model=model,preprocessing=p,channel_labels=[0,3,7])
    m['labels']={'3':'class_a','7':'class_b'};(root/'task.json').write_text(json.dumps(m))
    transposed=x.transpose((2,1,0)).transpose((1,2,0))
    nz=np.argwhere(transposed!=0);bbox=np.stack([nz.min(0),nz.max(0)+1],axis=1)
    crop=transposed[tuple(slice(a,b) for a,b in bbox)]
    normalized=(np.clip(crop,-30,75)-np.float32(30))/np.float32(20)
    oldspacing=np.diag(affine)[:3][::-1][[1,2,0]]
    newshape=np.rint(np.array(crop.shape)*oldspacing/2).astype(int)
    prepared=resize(normalized.astype(float),newshape,mode='edge',order=order,anti_aliasing=False,preserve_range=True).astype(np.float32)
    logits=reference_window(prepared,model,mirrors=mirrors)
    restored_logits=np.stack([resize(ch,crop.shape,mode='edge',order=1,anti_aliasing=False,preserve_range=True) for ch in logits])
    decoded=np.array([0,3,7])[restored_logits.argmax(0)]
    expected=np.zeros_like(transposed,dtype=np.uint16)
    expected[tuple(slice(a,b) for a,b in bbox)]=decoded
    expected=expected.transpose((2,0,1)).transpose((2,1,0))
    actual=call('segment',data=pack(x),affine=affine.tolist(),model_directory=str(root),task='synthetic',tta=bool(mirrors))
    # An exact mask comparison, not a tolerance relaxed to accommodate label mismatches.
    np.testing.assert_array_equal(unpack(actual['segmentation']['data']),expected)
    assert np.count_nonzero(expected)>0
    assert np.count_nonzero(expected==0)>0


@pytest.mark.parametrize('separate',['never','auto','always'])
@pytest.mark.parametrize('order',[0,1,3])
def test_resampling_segmentations_keeps_original_labels_and_matches_binary_reference(separate,order):
    x=np.zeros((3,5,7),np.uint16);x[:,1:4,1:3]=3;x[:,2:4,4:6]=27
    target=(3,9,11)
    actual=unpack(call('nnunet_resample',data=pack(x[None]),shape=list(target),current_spacing=[6,1,1],
        target_spacing=[6,.5,.5],settings=resampling(order,0,separate),is_segmentation=True))[0]
    expected=np.zeros(target)
    if separate=='never':
        if order==0:expected=resize(x,target,order=0,mode='edge',anti_aliasing=False,preserve_range=True)
        else:
            for label in np.unique(x):
                expected[resize((x==label).astype(float),target,order=order,mode='edge',anti_aliasing=False,preserve_range=True)>=.5]=label
    else:
        for z in range(3):
            if order==0:expected[z]=resize(x[z],target[1:],order=0,mode='edge',anti_aliasing=False,preserve_range=True)
            else:
                for label in np.unique(x[z]):
                    expected[z][resize((x[z]==label).astype(float),target[1:],order=order,mode='edge',anti_aliasing=False,preserve_range=True)>=.5]=label
    np.testing.assert_array_equal(actual,expected)
    assert set(np.unique(actual))<={0,3,27}


def test_multiple_channels_file_input_and_geometry_rejection(tmp_path):
    model=nn.Conv3d(2,2,1)
    with torch.no_grad():
        model.weight.zero_();model.bias.zero_();model.weight[0,0]=1;model.weight[1,1]=1
    p=plan();p['normalizations']*=2
    root,m=make_bundle(tmp_path/'model',model=model,preprocessing=p)
    x=np.random.default_rng(76).normal(size=(4,5,6)).astype(np.float32)
    y=np.random.default_rng(77).normal(size=(4,5,6)).astype(np.float32)
    paths=[tmp_path/'a.nii.gz',tmp_path/'b.nii.gz']
    write_nifti(paths[0],x);write_nifti(paths[1],y)
    result=call('segment',inputs=list(map(str,paths)),model_directory=str(root),task='synthetic')
    np.testing.assert_array_equal(unpack(result['segmentation']['data']),y>x)
    write_nifti(paths[1],y,np.diag([1.,2.,1.,1.]))
    with pytest.raises(ValueError,match='geometry'):
        call('segment',inputs=list(map(str,paths)),model_directory=str(root),task='synthetic')


def test_statistics_native_sidecar(tmp_path):
    root,m=make_bundle(tmp_path/'model');x=np.ones((7,7,7))*12.;out=tmp_path/'seg.nii.gz'
    result=call('segment',data=pack(x),affine=np.diag([1.,2.,3.,1.]).tolist(),model_directory=str(root),
                task='synthetic',statistics=True,exclude_border=False,ml=True,output=str(out))
    stats=json.loads((tmp_path/'seg.nii.gz.statistics.json').read_text())
    assert stats==result['statistics']
    assert stats['foreground']=={'volume':2058.,'intensity':12.}
