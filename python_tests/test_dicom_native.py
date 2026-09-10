"""Independent byte-level DICOM fixtures. These are not vendor or pydicom interoperability tests."""
import json
import os
from pathlib import Path
import struct
import subprocess
import numpy as np
import pytest
from totalsegmentator._native import call,unpack,executable
from test_pipeline import make_bundle,read_nifti_independent,plan

LONG_VR={'OB','OD','OF','OL','OV','OW','SQ','SV','UC','UN','UR','UT','UV'}
CT='1.2.840.10008.5.1.4.1.1.2'
MR='1.2.840.10008.5.1.4.1.1.4'


def element(tag,vr,value,explicit=True):
    if vr=='US':data=struct.pack('<H',value)
    elif isinstance(value,bytes):data=value
    else:data=str(value).encode('ascii')
    if len(data)%2:data+=b'\0' if vr in {'UI','OB','OW'} else b' '
    header=struct.pack('<HH',*tag)
    if not explicit:return header+struct.pack('<I',len(data))+data
    if vr in LONG_VR:return header+vr.encode()+b'\0\0'+struct.pack('<I',len(data))+data
    return header+vr.encode()+struct.pack('<H',len(data))+data


def frame(pixels,*,z=0,explicit=True,orientation=(1,0,0,0,1,0),position=None,spacing=(2,3),
          allocated=16,stored=16,signed=True,slope=1,intercept=0,modality='CT',updates=None,
          extra=None,transfer_syntax=None):
    pixels=np.asarray(pixels)
    sop=CT if modality=='CT' else MR
    uid=f'1.2.3.4.{z+1}'
    meta={(2,2):('UI',sop),(2,3):('UI',uid),(2,16):('UI',transfer_syntax or ('1.2.840.10008.1.2.1' if explicit else '1.2.840.10008.1.2'))}
    mask=(1<<stored)-1
    raw=(pixels.astype(np.int64)&mask).astype('<u2' if allocated==16 else 'u1').tobytes()
    values={(8,8):('CS','ORIGINAL\\PRIMARY'),(8,22):('UI',sop),(8,24):('UI',uid),(8,96):('CS',modality),
        (0x20,0x0d):('UI','1.2.3.1'),(0x20,0x0e):('UI','1.2.3.2'),(0x20,0x52):('UI','1.2.3.3'),
        (0x20,0x32):('DS','\\'.join(map(str,position or [10,20,30+z*4]))),
        (0x20,0x37):('DS','\\'.join(map(str,orientation))),
        (0x28,2):('US',1),(0x28,4):('CS','MONOCHROME2'),(0x28,8):('IS','1'),
        (0x28,16):('US',pixels.shape[0]),(0x28,17):('US',pixels.shape[1]),
        (0x28,0x30):('DS','\\'.join(map(str,spacing))),
        (0x28,0x100):('US',allocated),(0x28,0x101):('US',stored),(0x28,0x102):('US',stored-1),(0x28,0x103):('US',int(signed)),
        (0x28,0x1052):('DS',intercept),(0x28,0x1053):('DS',slope),
        (0x7fe0,0x10):('OW' if allocated>8 else 'OB',raw)}
    for tag,value in (updates or {}).items():
        if value is None:values.pop(tag,None)
        else:values[tag]=value
    for tag,value in (extra or {}).items():values[tag]=value
    return b'\0'*128+b'DICM'+b''.join(element(k,*v) for k,v in sorted(meta.items()))+b''.join(element(k,*v,explicit=explicit) for k,v in sorted(values.items()))


def series(path,**kwargs):
    path.mkdir(parents=True)
    pixels=np.arange(20).reshape(4,5)-10
    for z in range(3):
        (path/f'{2-z}.dcm').write_bytes(frame(pixels+z,z=z,**kwargs))
    return pixels


@pytest.mark.parametrize('explicit',[False,True])
@pytest.mark.parametrize('signed',[False,True])
@pytest.mark.parametrize('bits',[(8,8),(16,12),(16,16)])
@pytest.mark.parametrize('modality',['CT','MR'])
def test_native_dicom_pixels_sorting_signed_bits_and_rescale(tmp_path,explicit,signed,bits,modality):
    root=tmp_path/'dicom';allocated,stored=bits
    original=series(root,allocated=allocated,stored=stored,signed=signed,explicit=explicit,slope=2,intercept=-100,modality=modality)
    result=call('read_dicom',path=str(root));volume=unpack(result['data'])
    expected=np.stack([original+z for z in range(3)],axis=-1)
    if not signed:expected &= (1<<stored)-1
    expected=expected.transpose(1,0,2)*2-100
    np.testing.assert_array_equal(volume,expected)
    np.testing.assert_array_equal(np.asarray(result['affine']).reshape(4,4),[[-3,0,0,-10],[0,-2,0,-20],[0,0,4,30],[0,0,0,1]])
    assert result['source']['sop_instance_uids']==['1.2.3.4.1','1.2.3.4.2','1.2.3.4.3']


@pytest.mark.parametrize('orientation',[(0,1,0,0,0,1),(1,0,0,0,0,-1),(.6,.8,0,-.8,.6,0)])
def test_oblique_and_reformatted_dicom_geometry(tmp_path,orientation):
    root=tmp_path/'dicom';root.mkdir();x=np.arange(12).reshape(3,4)
    row=np.array(orientation[:3]);col=np.array(orientation[3:]);normal=np.cross(row,col);origin=np.array([10.,-20.,30.])
    for z in [2,0,1]:
        (root/f'{z}.dcm').write_bytes(frame(x+z,z=z,orientation=orientation,position=(origin+normal*z*4).tolist()))
    result=call('read_dicom',path=str(root));a=np.asarray(result['affine']).reshape(4,4)
    expected=np.eye(4);expected[:3,0]=row*3;expected[:3,1]=col*2;expected[:3,2]=normal*4;expected[:3,3]=origin;expected[:2]*=-1
    np.testing.assert_allclose(a,expected,atol=1e-10)
    np.testing.assert_array_equal(unpack(result['data']),np.stack([x+z for z in range(3)],axis=-1).transpose(1,0,2))


@pytest.mark.parametrize('failure',['compressed','big_endian','enhanced','multiframe','rgb','bits','highbit','zero_slope',
 'nonfinite_slope','spacing','cosines','missing_position','series','study','frame','duplicate_uid','coincident','missing_plane',
 'gantry_tilt','localizer','mosaic','modality_lut','real_world','truncated','odd_length','no_preamble','undefined_sequence','non_dicom','symlink'])
def test_unsupported_or_inconsistent_dicom_is_rejected_without_output(tmp_path,failure):
    root=tmp_path/'dicom';pixels=series(root);target=root/'1.dcm';update={};kwargs={}
    if failure=='compressed':kwargs['transfer_syntax']='1.2.840.10008.1.2.4.90'
    elif failure=='big_endian':kwargs['transfer_syntax']='1.2.840.10008.1.2.2'
    elif failure=='enhanced':update[(8,22)]=('UI','1.2.840.10008.5.1.4.1.1.2.1')
    elif failure=='multiframe':update[(0x28,8)]=('IS','2')
    elif failure=='rgb':update[(0x28,2)]=('US',3)
    elif failure=='bits':update[(0x28,0x100)]=('US',32)
    elif failure=='highbit':update[(0x28,0x102)]=('US',16)
    elif failure=='zero_slope':kwargs['slope']=0
    elif failure=='nonfinite_slope':kwargs['slope']='NaN'
    elif failure=='spacing':kwargs['spacing']=[0,1]
    elif failure=='cosines':kwargs['orientation']=[1,1,0,0,1,0]
    elif failure=='missing_position':update[(0x20,0x32)]=None
    elif failure=='series':update[(0x20,0x0e)]=('UI','9.9.9')
    elif failure=='study':update[(0x20,0x0d)]=('UI','9.9.9')
    elif failure=='frame':update[(0x20,0x52)]=('UI','9.9.9')
    elif failure=='duplicate_uid':target.write_bytes((root/'2.dcm').read_bytes())
    elif failure=='coincident':kwargs['position']=[10,20,30]
    elif failure=='missing_plane':kwargs['position']=[10,20,36]
    elif failure=='gantry_tilt':kwargs['position']=[11,20,34]
    elif failure=='localizer':update[(8,8)]=('CS','ORIGINAL\\PRIMARY\\LOCALIZER')
    elif failure=='mosaic':update[(8,8)]=('CS','DERIVED\\MOSAIC')
    elif failure=='modality_lut':kwargs['extra']={(0x28,0x3000):('SQ',b'')}
    elif failure=='real_world':kwargs['extra']={(0x40,0x9096):('SQ',b'')}
    elif failure=='truncated':target.write_bytes(target.read_bytes()[:-1])
    elif failure=='odd_length':target.write_bytes(target.read_bytes()+struct.pack('<HH2sH',0x7777,1,b'LO',1)+b'X')
    elif failure=='no_preamble':target.write_bytes(target.read_bytes()[132:])
    elif failure=='undefined_sequence':target.write_bytes(target.read_bytes()+struct.pack('<HH2sHI',0x7777,1,b'SQ',0,0xffffffff))
    elif failure=='non_dicom':(root/'notes.txt').write_text('not dicom')
    elif failure=='symlink':
        outside=tmp_path/'outside.dcm';outside.write_bytes(target.read_bytes());target.unlink();target.symlink_to(outside)
    if update or kwargs:target.write_bytes(frame(pixels+1,z=1,updates=update,**kwargs))
    output=tmp_path/'invalid.nii.gz'
    with pytest.raises((ValueError,NotImplementedError)):
        call('dicom_to_nifti',path=str(root),output=str(output))
    assert not output.exists()


def test_dicom_native_end_to_end_segmentation_and_source_provenance(tmp_path):
    root=tmp_path/'dicom';pixels=series(root)
    bundle,_=make_bundle(tmp_path/'model',preprocessing=plan(spacing=(4,2,3)))
    output=tmp_path/'seg.nii.gz'
    result=subprocess.run([str(executable()),'segment','-i',str(root),'-o',str(output),'--model',str(bundle),
        '--task','synthetic','--ml'],text=True,capture_output=True,env={**os.environ,'PATH':'/nonexistent'},timeout=30)
    assert result.returncode==0,result.stderr
    seg,affine=read_nifti_independent(output)
    expected=np.stack([pixels+z for z in range(3)],axis=-1).transpose(1,0,2)>0
    np.testing.assert_array_equal(seg,expected)
    report=json.loads((tmp_path/'seg.nii.gz.provenance.json').read_text())
    assert report['sources'][0]['series_instance_uid']=='1.2.3.2'
    assert report['python_runtime'] is False


def test_python_dicom_adapter_uses_native_converter(tmp_path):
    from totalsegmentator.dicom_io import dcm_to_nifti
    root=tmp_path/'dicom';pixels=series(root);path=tmp_path/'out.nii.gz'
    dcm_to_nifti(root,path)
    data,_=read_nifti_independent(path)
    np.testing.assert_array_equal(data,np.stack([pixels+z for z in range(3)],axis=-1).transpose(1,0,2))
    with pytest.raises(ValueError):dcm_to_nifti(root,path)


def test_defined_length_sequence_ignored_without_reading_nested_geometry(tmp_path):
    inner=element((0x20,0x32),'DS','999\\999\\999')
    item=struct.pack('<HHI',0xfffe,0xe000,len(inner))+inner
    root=tmp_path/'dicom';series(root,extra={(8,0x1110):('SQ',item)})
    data=call('read_dicom',path=str(root))
    assert data['affine'][3]==-10


def test_unused_bits_do_not_change_signed_pixels(tmp_path):
    root=tmp_path/'dicom';pixels=series(root,stored=12,signed=True)
    for file in root.iterdir():
        raw=file.read_bytes();arr=np.frombuffer(raw[-40:],dtype='<u2').copy()|0xf000
        file.write_bytes(raw[:-40]+arr.tobytes())
    result=unpack(call('read_dicom',path=str(root))['data'])
    np.testing.assert_array_equal(result,np.stack([pixels+z for z in range(3)],axis=-1).transpose(1,0,2))
