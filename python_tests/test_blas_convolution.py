"""Native tiled BLAS versus both scalar Swift and PyTorch, including tile tails."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import numpy as np
import pytest
import torch
from torch import nn
from export_torch_graph import export_network
from totalsegmentator._native import call, pack, unpack


@pytest.mark.parametrize('transposed',[False,True])
@pytest.mark.parametrize('groups',[1,2,4])
@pytest.mark.parametrize('case',['tile_tail','asymmetric_stride','dilated'])
def test_tiled_convolutions_vs_scalar_and_torch(tmp_path,monkeypatch,transposed,groups,case):
    torch.manual_seed(31)
    params={'kernel_size':(3,1,3),'padding':(1,0,1),'stride':1}
    if case=='asymmetric_stride':params.update(stride=(1,2,2),padding=(1,0,2))
    if case=='dilated':params.update(dilation=(1,2,2),padding=(1,0,2))
    cls=nn.ConvTranspose3d if transposed else nn.Conv3d
    if transposed and case=='asymmetric_stride':params['output_padding']=(0,1,1)
    layer=nn.Sequential(cls(4,8,groups=groups,bias=case!='dilated',**params)).double().eval()
    x=np.random.default_rng(31).normal(size=(2,4,9,7,11))
    export_network(layer,tmp_path)
    with torch.no_grad():expected=layer(torch.from_numpy(x)).numpy()
    monkeypatch.setenv('TS_SWIFT_CONVOLUTION_BACKEND','blas')
    got=unpack(call('predict_graph',data=pack(x),model_directory=str(tmp_path)))
    monkeypatch.setenv('TS_SWIFT_CONVOLUTION_BACKEND','reference')
    reference=unpack(call('predict_graph',data=pack(x),model_directory=str(tmp_path)))
    np.testing.assert_allclose(got,expected,rtol=3e-12,atol=3e-12)
    np.testing.assert_allclose(got,reference,rtol=3e-12,atol=3e-12)


def test_unrecognized_blas_backend_is_not_silently_accepted(tmp_path,monkeypatch):
    export_network(nn.Sequential(nn.Conv3d(1,2,1)).eval(),tmp_path)
    monkeypatch.setenv('TS_SWIFT_CONVOLUTION_BACKEND','imaginary-gpu')
    with pytest.raises(ValueError,match='Unknown convolution backend'):
        call('predict_graph',data=pack(np.zeros((1,1,2,2,2))),model_directory=str(tmp_path))
