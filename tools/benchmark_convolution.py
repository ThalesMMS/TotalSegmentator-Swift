#!/usr/bin/env python3
"""Synthetic CPU microbenchmark, not an inference latency estimate for patient volumes."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from torch import nn
from export_torch_graph import export_network
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
from totalsegmentator._native import pack,unpack


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args()
    if not 1<=args.repeats<=20:parser.error('repeats must be between 1 and 20')
    if args.output.exists():parser.error('Refusing to overwrite benchmark report')
    torch.set_num_threads(1);torch.manual_seed(314)
    x=np.random.default_rng(314).normal(size=(1,8,16,16,16))
    net=nn.Sequential(nn.Conv3d(8,16,3,padding=1)).double().eval()
    with torch.no_grad():expected=net(torch.from_numpy(x)).numpy()
    timings={};errors={}
    with tempfile.TemporaryDirectory(prefix='ts-benchmark-') as temporary:
        export_network(net,temporary)
        request=json.dumps({'operation':'predict_graph','data':pack(x),'model_directory':temporary})+'\n'
        for backend in ['reference','blas']:
            elapsed=[];error=0.
            for _ in range(args.repeats):
                start=time.perf_counter()
                process=subprocess.run([str(args.native.resolve())],input=request,text=True,capture_output=True,check=True,
                    env={**os.environ,'TS_SWIFT_CONVOLUTION_BACKEND':backend,'OMP_NUM_THREADS':'1'},timeout=90)
                elapsed.append(time.perf_counter()-start)
                reply=json.loads(process.stdout)
                if not reply.get('ok'):raise RuntimeError(reply.get('error'))
                actual=unpack(reply['result'])
                np.testing.assert_allclose(actual,expected,rtol=3e-12,atol=3e-12)
                error=max(error,float(np.max(np.abs(actual-expected))))
            timings[backend]=elapsed;errors[backend]=error
    medians={k:statistics.median(v) for k,v in timings.items()}
    result={'description':'Synthetic single Conv3D, includes process startup, graph load and JSON transport; excludes Python encoding/decoding',
        'shape':list(x.shape),'output_channels':16,'kernel':[3,3,3],'precision':'float64','machine':platform.machine(),
        'os':platform.system(),'seconds':timings,'median_seconds':medians,'maximum_absolute_error_vs_torch':errors,
        'ratio_reference_over_blas':medians['reference']/medians['blas'],
        'clinical_volume_benchmark':False,'macos_benchmark':False}
    with args.output.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
