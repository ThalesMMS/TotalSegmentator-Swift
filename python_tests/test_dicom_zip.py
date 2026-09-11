"""DICOM ZIP inputs, independently created with Python zipfile; no Python in native inference."""
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import zipfile

import numpy as np
import pytest

from totalsegmentator._native import call, executable, unpack
from test_dicom_native import frame
from test_pipeline import make_bundle, plan, read_nifti_independent
from test_dicom_export import read_dicom


class NonSeekable(io.BytesIO):
    def seek(self, *args):
        raise OSError('stream')
    def seekable(self):
        return False


def archive(path, method=zipfile.ZIP_DEFLATED, stream=False, name='series'):
    out = NonSeekable() if stream else io.BytesIO()
    base = np.arange(12).reshape(3,4)-6
    with zipfile.ZipFile(out,'w',compression=method) as z:
        z.comment = b'not a patient identifier'
        z.writestr(name+'/', b'')
        for index in range(3):
            z.writestr(f'{name}/{2-index}.dcm',frame(base+index,z=index))
    path.write_bytes(out.getvalue())
    return base


@pytest.mark.parametrize('method',[zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED])
@pytest.mark.parametrize('stream',[False,True])
@pytest.mark.parametrize('name',['series','série'])
def test_zip_dicom_pixels_and_adapter(tmp_path,method,stream,name):
    from totalsegmentator.dicom_io import dcm_to_nifti
    path=tmp_path/'input.zip';base=archive(path,method,stream,name)
    result=call('read_dicom',path=str(path))
    expected=np.stack([base+z for z in range(3)],axis=-1).transpose(1,0,2)
    np.testing.assert_array_equal(unpack(result['data']),expected)
    output=tmp_path/'converted.nii.gz'
    dcm_to_nifti(path,output)
    got,_=read_nifti_independent(output)
    np.testing.assert_array_equal(got,expected)


@pytest.mark.parametrize('format',['nifti','rtstruct','dicom_seg'])
def test_cli_archive_lifetime_and_cleanup_without_python(tmp_path,format):
    inputs=tmp_path/'input.zip';base=archive(inputs,stream=True)
    bundle,_=make_bundle(tmp_path/'model',preprocessing=plan(spacing=(4,2,3)))
    scratch=tmp_path/'scratch';scratch.mkdir()
    output=tmp_path/('seg.nii.gz' if format=='nifti' else 'seg.dcm')
    proc=subprocess.run([str(executable()),'segment','-i',str(inputs),'-o',str(output),
         '--model',str(bundle),'--task','synthetic','--ml','--output-type',format],
         env={**os.environ,'PATH':'/no-python','TMPDIR':str(scratch)},text=True,capture_output=True,timeout=30)
    assert proc.returncode==0,proc.stderr
    assert output.is_file()
    if format=='nifti':
        got,_=read_nifti_independent(output)
        np.testing.assert_array_equal(got,np.stack([base+z for z in range(3)],axis=-1).transpose(1,0,2)>0)
    else:
        assert read_dicom(output)[(8,0x60)][1] == ('RTSTRUCT' if format=='rtstruct' else 'SEG')
    report=json.loads((Path(str(output)+'.provenance.json')).read_text())
    assert report['python_runtime'] is False
    assert report['sources'][0]['archive_sha256']==hashlib.sha256(inputs.read_bytes()).hexdigest()
    assert list(scratch.iterdir())==[]


@pytest.mark.parametrize('name',['../outside.dcm','/absolute.dcm','A/../../outside.dcm','C:/outside.dcm',
    'a\\escape.dcm','folder/./image.dcm','folder//image.dcm','trailing.','trailing ','line\nbreak.dcm'])
def test_zip_paths_are_rejected_before_extraction(tmp_path,name):
    path=tmp_path/'bad.zip'
    with zipfile.ZipFile(path,'w') as z:
        z.writestr(name,frame(np.zeros((2,2))))
    with pytest.raises((ValueError,NotImplementedError,RuntimeError)):
        call('read_dicom',path=str(path))
    assert not (tmp_path/'outside.dcm').exists()


@pytest.mark.parametrize('failure',['symlink','fifo','case_alias','unicode_alias','file_parent','crc','local_name',
    'overlap','encrypted','zip64','trailing','descriptor','deflate_size','declared_bomb','central_count',
    'central_crc','unsupported_compression','missing_dicom'])
def test_zip_corruption_and_ambiguity_are_rejected_and_cleaned(tmp_path,failure):
    path=tmp_path/'bad.zip';archive(path,stream=failure=='descriptor')
    if failure in {'symlink','fifo','case_alias','unicode_alias','file_parent','missing_dicom'}:
        with zipfile.ZipFile(path,'w') as z:
            if failure in {'symlink','fifo'}:
                info=zipfile.ZipInfo('unsafe');info.create_system=3
                info.external_attr=((stat.S_IFLNK if failure=='symlink' else stat.S_IFIFO)|0o600)<<16
                z.writestr(info,b'../secret')
            elif failure=='case_alias':z.writestr('a.dcm',b'x');z.writestr('A.dcm',b'y')
            elif failure=='unicode_alias':z.writestr('é.dcm',b'x');z.writestr('e\u0301.dcm',b'y')
            elif failure=='file_parent':z.writestr('a',b'x');z.writestr('a/child.dcm',b'y')
            else:z.writestr('notes.txt',b'not DICOM')
    elif failure=='unsupported_compression':
        with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_BZIP2) as z:z.writestr('a.dcm',frame(np.zeros((2,2))))
    else:
        data=bytearray(path.read_bytes());central=data.find(b'PK\x01\x02');eocd=data.rfind(b'PK\x05\x06')
        if failure=='crc':
            # Change the CRC in BOTH headers so payload verification, not header consistency, detects it.
            # First record is empty directory: a wrong CRC must still be rejected.
            struct.pack_into('<I',data,14,0x12345678);struct.pack_into('<I',data,central+16,0x12345678)
        elif failure=='central_crc':struct.pack_into('<I',data,central+16,0x12345678)
        elif failure=='local_name':data[30]=ord('X')
        elif failure=='overlap':
            second=central+46+struct.unpack_from('<H',data,central+28)[0]
            struct.pack_into('<I',data,second+42,0)
        elif failure=='encrypted':struct.pack_into('<H',data,central+8,1)
        elif failure=='zip64':struct.pack_into('<I',data,eocd+16,0xffffffff)
        elif failure=='trailing':data+=b'garbage'
        elif failure=='descriptor':
            at=data.find(b'PK\x07\x08');struct.pack_into('<I',data,at+4,999)
        elif failure=='deflate_size':
            second=central+46+struct.unpack_from('<H',data,central+28)[0]
            local=struct.unpack_from('<I',data,second+42)[0]
            struct.pack_into('<I',data,second+24,2);struct.pack_into('<I',data,local+22,2)
        elif failure=='declared_bomb':struct.pack_into('<I',data,central+24,0x7fffffff)
        elif failure=='central_count':struct.pack_into('<H',data,eocd+10,500)
        path.write_bytes(data)
    scratch=tmp_path/'scratch';scratch.mkdir();out=tmp_path/'bad.nii.gz'
    req={'operation':'dicom_to_nifti','path':str(path),'output':str(out)}
    process=subprocess.run([str(executable())],input=json.dumps(req)+'\n',text=True,capture_output=True,
                           env={**os.environ,'TMPDIR':str(scratch)},timeout=10)
    assert process.returncode==0,process.stderr
    response=json.loads(process.stdout)
    assert response['ok'] is False
    assert not out.exists()
    assert list(scratch.iterdir())==[]
