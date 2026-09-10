#!/usr/bin/env python3
"""Build-time export only. The resulting model is executed by Swift, never Python.

Supported networks must trace to explicitly supported 3D inference operators.
Unknown operations fail export. No arbitrary pickle files are loaded here.
For nnU-Net, initialize its predictor with a TRUSTED trained-model directory,
then call export_network(predictor.network, output_dir). Full nnU-Net
configuration/preprocessing, task orchestration and clinical parity remain separate.
"""
from __future__ import annotations
import json
import operator
from pathlib import Path
import torch
from torch import nn, fx
from torch.nn import functional as F
from safetensors.torch import save_file


def _triple(value):
    return [value] * 3 if isinstance(value, int) else list(value)


def export_network(network: nn.Module, output_dir: str | Path, output_index: int = 0) -> dict:
    if any(module.training for module in network.modules()):
        raise ValueError("Call network.eval() before export")
    graph = fx.symbolic_trace(network)
    weights = {}
    nodes = []
    input_name = None
    output_name = None

    def parameter(prefix, name, value):
        if value is None:
            return None
        key = f"{prefix}.{name}"
        weights[key] = value.detach().cpu().contiguous().clone()
        return key

    def refs(value):
        if isinstance(value, fx.Node):
            return [value.name]
        if isinstance(value, (tuple, list)):
            return [name for item in value for name in refs(item)]
        return []

    for node in graph.graph.nodes:
        if node.op == "placeholder":
            if input_name is not None:
                raise NotImplementedError("Only one input tensor is supported")
            input_name = node.name
            continue
        if node.op == "output":
            value = node.args[0]
            if isinstance(value, (tuple, list)):
                value = value[output_index]
            if not isinstance(value, fx.Node):
                raise NotImplementedError("Output must be a tensor node")
            output_name = value.name
            continue
        record = {"name": node.name, "inputs": refs(node.args)}
        if node.op == "call_module":
            module = graph.get_submodule(node.target)
            if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
                if getattr(module, "padding_mode", "zeros") != "zeros" or isinstance(module.padding, str):
                    raise NotImplementedError("Only explicit zero padding is supported")
                record.update(op="conv_transpose3d" if isinstance(module, nn.ConvTranspose3d) else "conv3d",
                              stride=_triple(module.stride), padding=_triple(module.padding),
                              dilation=_triple(module.dilation), groups=module.groups,
                              weight=parameter(node.target, "weight", module.weight),
                              bias=parameter(node.target, "bias", module.bias))
                if isinstance(module, nn.ConvTranspose3d):
                    record["output_padding"] = _triple(module.output_padding)
            elif isinstance(module, (nn.InstanceNorm3d, nn.BatchNorm3d)):
                fixed = isinstance(module, nn.BatchNorm3d) or module.track_running_stats
                if fixed and (module.running_mean is None or module.running_var is None):
                    raise ValueError("Missing normalization running statistics")
                record.update(op="batch_norm" if fixed else "instance_norm", epsilon=module.eps,
                              weight=parameter(node.target, "weight", module.weight),
                              bias=parameter(node.target, "bias", module.bias))
                if fixed:
                    record.update(mean=parameter(node.target, "mean", module.running_mean),
                                  variance=parameter(node.target, "variance", module.running_var))
            elif isinstance(module, nn.LeakyReLU):
                record.update(op="leaky_relu", negative_slope=module.negative_slope)
            elif isinstance(module, nn.ReLU):
                record["op"] = "relu"
            elif isinstance(module, nn.Sigmoid):
                record["op"] = "sigmoid"
            elif isinstance(module, nn.Tanh):
                record["op"] = "tanh"
            elif isinstance(module, nn.Softmax):
                record.update(op="softmax", axis=module.dim)
            elif isinstance(module, (nn.Identity, nn.Dropout, nn.Dropout3d)):
                record["op"] = "identity"
            elif isinstance(module, (nn.MaxPool3d, nn.AvgPool3d)):
                if module.ceil_mode or getattr(module, "return_indices", False):
                    raise NotImplementedError("Pooling ceil mode/indices are not supported")
                if hasattr(module, "dilation") and _triple(module.dilation) != [1, 1, 1]:
                    raise NotImplementedError("Dilated pooling is not supported")
                if getattr(module, "divisor_override", None) is not None:
                    raise NotImplementedError("Pooling divisor_override is not supported")
                record.update(op="max_pool3d" if isinstance(module, nn.MaxPool3d) else "avg_pool3d",
                              kernel=_triple(module.kernel_size), stride=_triple(module.stride or module.kernel_size),
                              padding=_triple(module.padding), count_include_pad=getattr(module, "count_include_pad", True))
            else:
                raise NotImplementedError(f"Module is not supported: {node.target}: {type(module).__name__}")
        elif node.op == "call_function":
            if node.target in (operator.add, torch.add, operator.mul, torch.mul):
                if node.kwargs.get("alpha", 1) != 1:
                    raise NotImplementedError("Nonunit torch.add alpha")
                record["op"] = "add" if node.target in (operator.add, torch.add) else "mul"
                for value in node.args:
                    if isinstance(value, (float, int)):
                        record["scalar"] = value
            elif node.target is torch.cat:
                record.update(op="cat", axis=node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else 0))
            elif node.target in (torch.relu, F.relu):
                record["op"] = "relu"
            elif node.target in (torch.sigmoid, F.sigmoid):
                record["op"] = "sigmoid"
            elif node.target in (torch.tanh, F.tanh):
                record["op"] = "tanh"
            elif node.target is F.leaky_relu:
                record.update(op="leaky_relu", negative_slope=node.kwargs.get("negative_slope", node.args[1] if len(node.args) > 1 else 0.01))
            else:
                raise NotImplementedError(f"Function is not supported: {node.target}")
        elif node.op == "call_method" and node.target in ("contiguous", "clone"):
            record["op"] = "identity"
        else:
            raise NotImplementedError(f"Graph operation is not supported: {node.op}:{node.target}")
        nodes.append({key: value for key, value in record.items() if value is not None})
    if input_name is None or output_name is None:
        raise ValueError("Graph must have one input and a tensor output")
    result = {"format": "ts-swift-graph-v1", "input": input_name, "output": output_name,
              "input_layout": "NCDHW", "nodes": nodes, "export_torch_version": torch.__version__,
              "warning": "Frozen-network export only. Not proof of TotalSegmentator task or clinical equivalence."}
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_file(weights, str(output / "weights.safetensors"))
    (output / "graph.json").write_text(json.dumps(result, indent=2)+"\n")
    return result
