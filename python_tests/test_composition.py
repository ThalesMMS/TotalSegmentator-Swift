"""Bundle composition is packaging; predictions are subsequently produced by Swift."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch import nn

from totalsegmentator._native import call, executable, pack, unpack
from test_pipeline import make_bundle
from test_task_orchestration import seal, constant_model
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from compose_task_bundle import compose, FORMAT


def part(path,name,invert=False):
    root,manifest=make_bundle(path,task='part_'+name)
    manifest['labels']={'1':name}
    if invert:
        from export_torch_graph import export_network
        layer=nn.Sequential(nn.Conv3d(1,2,1)).eval()
        with torch.no_grad():
            layer[0].weight[:]=torch.tensor([1.,-1.]).reshape(2,1,1,1,1);layer[0].bias.zero_()
        import shutil
        shutil.rmtree(root/'fold_0');export_network(layer,root/'fold_0')
    seal(root,manifest)
    return root


def spec(a,b):
    return dict(format=FORMAT,task='combined',profile='standard',labels={'5':'positive','7':'negative'},
                parts=[dict(name='one',source=str(a)),dict(name='two',source=str(b))])


def test_compose_two_parts_with_anatomical_id_remap_then_native_inference(tmp_path):
    a=part(tmp_path/'a','positive');b=part(tmp_path/'b','negative',True)
    out=tmp_path/'combined';manifest=compose(spec(a,b),out,executable=executable())
    assert [m['channel_labels'] for m in manifest['models']]==[[0,5],[0,7]]
    x=np.linspace(-1,1,125).reshape(5,5,5)
    result=call('segment',data=pack(x),affine=np.eye(4).tolist(),model_directory=str(out),task='combined')
    np.testing.assert_array_equal(unpack(result['segmentation']['data']),np.where(x>0,5,np.where(x<0,7,0)))
    assert result['provenance']['models_executed']==['one_0','two_0']
    for record in json.loads((out/'composition.json').read_text())['sources']:
        assert len(record['manifest_sha256'])==64
    with pytest.raises(FileExistsError):compose(spec(a,b),out,executable=executable())


def test_compose_with_explicit_coarse_crop_dependency(tmp_path):
    main,manifest=make_bundle(tmp_path/'main',task='main',model=constant_model())
    seal(main,manifest)
    coarse,_=make_bundle(tmp_path/'coarse',task='coarse');seal(coarse)
    specification={'format':FORMAT,'task':'synthetic','parts':[{'name':'main','source':str(main)}],
        'dependencies':[{'name':'crop','source':str(coarse),'use':'crop','labels':[1],'margin_mm':[0,0,0]}]}
    out=tmp_path/'result';compose(specification,out,executable=executable())
    x=np.full((5,6,7),-1.);x[1:3,2:4,3:5]=1
    result=call('segment',data=pack(x),affine=np.eye(4).tolist(),model_directory=str(out),task='synthetic')
    np.testing.assert_array_equal(unpack(result['segmentation']['data']),x>0)
    assert len(result['provenance']['dependencies'])==1


@pytest.mark.parametrize('failure',['bad_format','unknown_field','duplicate_part','missing_anatomy','duplicate_anatomy',
   'ambiguous_ids','geometry_mismatch','bad_hash','unsafe_source_path','escape_symlink','unknown_dependency_label',
   'missing_dependency','invalid_name','unproduced_label'])
def test_composition_refuses_ambiguous_or_invalid_specs_without_partial_output(tmp_path,failure):
    a=part(tmp_path/'a','positive');b=part(tmp_path/'b','negative',True)
    s=spec(a,b)
    if failure=='bad_format':s['format']='no'
    elif failure=='unknown_field':s['guess_weights']=True
    elif failure=='duplicate_part':s['parts'][1]['name']='one'
    elif failure=='missing_anatomy':s['labels'].pop('7')
    elif failure=='duplicate_anatomy':s['labels']['7']='positive'
    elif failure=='ambiguous_ids':s.pop('labels')
    elif failure=='geometry_mismatch':
        m=json.loads((b/'task.json').read_text());m['canonical']=False;seal(b,m)
    elif failure=='bad_hash':(a/'fold_0'/'graph.json').write_text('{}')
    elif failure=='unsafe_source_path':
        m=json.loads((a/'task.json').read_text());m['models'][0]['folds']=['../other'];(a/'task.json').write_text(json.dumps(m))
    elif failure=='escape_symlink':
        f=a/'fold_0'/'weights.safetensors';outside=tmp_path/'weights';outside.write_bytes(f.read_bytes());f.unlink();f.symlink_to(outside)
    elif failure=='unknown_dependency_label':s['dependencies']=[dict(name='crop',source=str(a),use='crop',labels=[999])]
    elif failure=='missing_dependency':s['parts'][0]['cascade_inputs']=[dict(dependency='absent',labels=[1],resampling={'order':0,'order_z':0,'separate_z':'never','anisotropy_threshold':3})]
    elif failure=='invalid_name':s['parts'][0]['name']='../unsafe'
    elif failure=='unproduced_label':s['labels']['19']='unproduced'
    out=tmp_path/'output'
    with pytest.raises((ValueError,FileNotFoundError,NotImplementedError)):
        compose(s,out,executable=executable())
    assert not out.exists()
    assert not list(tmp_path.glob('.ts-compose-*'))


def test_restricted_source_remains_blocked_after_renaming_task(tmp_path):
    a=part(tmp_path/'a','positive');m=json.loads((a/'task.json').read_text());m['requires_license']=True;seal(a,m)
    s={'format':FORMAT,'task':'innocent_name','parts':[dict(name='part',source=str(a))]}
    out=tmp_path/'out';m=compose(s,out,executable=executable())
    assert m['requires_license'] is True
    with pytest.raises(NotImplementedError,match='Licensed-task'):
        call('segment',data=pack(np.ones((4,4,4))),affine=np.eye(4).tolist(),model_directory=str(out),task='innocent_name')


def test_composition_cli_uses_spec_relative_paths(tmp_path):
    part(tmp_path/'a','positive');part(tmp_path/'b','negative',True)
    specification=tmp_path/'compose.json';specification.write_text(json.dumps(spec(Path('a'),Path('b'))))
    out=tmp_path/'out'
    process=subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'tools/compose_task_bundle.py'),
        '--spec',str(specification),'--output',str(out),'--native',str(executable())],capture_output=True,text=True,timeout=30,cwd='/')
    assert process.returncode==0,process.stderr
    assert (out/'task.json').is_file()
