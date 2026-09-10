"""Independent numerical oracles. These are NEW tests, not upstream TotalSegmentator E2E tests."""
import json
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from export_torch_graph import export_network
from totalsegmentator._native import call, pack, unpack

torch.set_num_threads(1)

class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv3d(1,2,3,padding=1), nn.InstanceNorm3d(2,affine=True), nn.LeakyReLU(.01))
        self.down = nn.Sequential(nn.Conv3d(2,4,3,stride=2,padding=1), nn.InstanceNorm3d(4,affine=True), nn.LeakyReLU(.01))
        self.up = nn.ConvTranspose3d(4,2,2,stride=2)
        self.output = nn.Conv3d(4,3,1)
    def forward(self, x):
        skip = self.encoder(x)
        decoded = self.up(self.down(skip))
        return self.output(torch.cat([decoded, skip], dim=1))


def evaluate(model, data, directory):
    model.eval()
    export_network(model, directory)
    with torch.no_grad():
        expected = model(torch.from_numpy(data)).numpy()
    result = unpack(call("predict_graph", data=pack(data), model_directory=str(directory)))
    np.testing.assert_allclose(result, expected, atol=4e-6, rtol=3e-5)
    return float(np.max(np.abs(expected-result)))


def test_frozen_3d_unet_against_pytorch(tmp_path):
    torch.manual_seed(42)
    x = np.random.default_rng(42).normal(size=(1,1,8,8,8)).astype(np.float32)
    error = evaluate(TinyUNet(), x, tmp_path)
    print(f"TinyUNet maximum absolute error: {error:.9g}")


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("groups", [1,2])
@pytest.mark.parametrize("dilation", [1,2])
def test_convolution_variants(tmp_path, transpose, groups, dilation):
    torch.manual_seed(17)
    cls = nn.ConvTranspose3d if transpose else nn.Conv3d
    kwargs = dict(stride=2, padding=1, dilation=dilation, groups=groups)
    if transpose:
        kwargs["output_padding"] = 1
    model = nn.Sequential(cls(2,4,3,**kwargs))
    x = np.random.default_rng(17).normal(size=(1,2,4,5,6)).astype(np.float32)
    evaluate(model, x, tmp_path)


@pytest.mark.parametrize("layer", [nn.MaxPool3d(2,2), nn.AvgPool3d(3,2,padding=1),
    nn.AvgPool3d(3,2,padding=1,count_include_pad=False), nn.BatchNorm3d(2),
    nn.InstanceNorm3d(2,affine=True), nn.Softmax(dim=1), nn.Sigmoid(), nn.Tanh()])
def test_layers_against_pytorch(tmp_path, layer):
    torch.manual_seed(18)
    x = np.random.default_rng(18).normal(size=(1,2,5,6,7)).astype(np.float32)
    evaluate(nn.Sequential(layer), x, tmp_path)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(2,2,3,padding=1)
    def forward(self, x):
        return torch.relu(self.conv(x)+x)*0.25


def test_residual_and_scalar_arithmetic(tmp_path):
    torch.manual_seed(19)
    evaluate(Residual(), np.ones((1,2,4,4,4), np.float32), tmp_path)


@pytest.mark.parametrize("shape", [(1,1,3,4,5), (1,1,9,10,11)])
@pytest.mark.parametrize("mirror", [[],[0,1,2]])
def test_sliding_window_pointwise_equivalence(tmp_path, shape, mirror):
    torch.manual_seed(10)
    model = nn.Sequential(nn.Conv3d(1,3,1)).eval()
    export_network(model, tmp_path)
    x = np.random.default_rng(10).normal(size=shape).astype(np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(x)).numpy()
    result = unpack(call("predict_graph", data=pack(x), model_directory=str(tmp_path), patch_size=[6,6,6], mirror_axes=mirror))
    np.testing.assert_allclose(result, expected, atol=1e-6, rtol=2e-6)


def test_export_rejects_unknown_operator(tmp_path):
    class Unsupported(nn.Module):
        def forward(self,x): return torch.sin(x)
    with pytest.raises(NotImplementedError):
        export_network(Unsupported().eval(), tmp_path)


def test_graph_rejects_unknown_operator(tmp_path):
    model = nn.Sequential(nn.Conv3d(1,2,1)).eval()
    export_network(model,tmp_path)
    graph = json.loads((tmp_path/"graph.json").read_text())
    graph["nodes"][0]["op"] = "invented_op"
    (tmp_path/"graph.json").write_text(json.dumps(graph))
    with pytest.raises(NotImplementedError):
        call("predict_graph", data=pack(np.ones((1,1,2,2,2))), model_directory=str(tmp_path))
