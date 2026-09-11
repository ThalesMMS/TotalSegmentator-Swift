"""Real nibabel interoperability. This module deliberately has no mocks/importorskip."""
import gzip
import importlib
import json
from pathlib import Path
import struct
import numpy as np
import pytest
import nibabel as nib
from nibabel.orientations import axcodes2ornt, ornt_transform, io_orientation, apply_orientation
from scipy.spatial.transform import Rotation
from totalsegmentator._native import call, pack, unpack
from test_pipeline import make_bundle
from test_dicom_export import input_volume, read_dicom, get


@pytest.mark.parametrize('dtype',['uint8','int8','int16','uint16','int32','uint32','float32','float64'])
@pytest.mark.parametrize('endian',['<','>'])
@pytest.mark.parametrize('compressed',[False,True])
def test_read_real_nibabel_scalar_files_and_scaling(tmp_path,dtype,endian,compressed):
    dtype=np.dtype(dtype).newbyteorder(endian)
    data=np.arange(5*6*7).reshape(5,6,7).astype(dtype)
    matrix=np.eye(4);matrix[:3,:3]=Rotation.from_euler('xyz',[12,23,34],degrees=True).as_matrix()@np.diag([.8,1.2,2.5]);matrix[:3,3]=[-10,20,30]
    header=nib.Nifti1Header(endianness=endian);header.set_data_dtype(dtype)
    image=nib.Nifti1Image(data,matrix,header);image.header.set_slope_inter(1.25,-124.)
    path=tmp_path/('input.nii.gz' if compressed else 'input.nii');nib.save(image,path)
    expected=nib.load(path);result=call('read_nifti',path=str(path))
    np.testing.assert_array_equal(unpack(result['data']),expected.get_fdata())
    np.testing.assert_allclose(np.array(result['affine']).reshape(4,4),expected.affine,atol=1e-10)


@pytest.mark.parametrize('forms',['qform','sform','fallback'])
@pytest.mark.parametrize('reflected',[False,True])
def test_real_nibabel_qform_sform_and_centered_fallback(tmp_path,forms,reflected):
    data=np.arange(120,dtype=np.float32).reshape(4,5,6)
    a=np.eye(4);a[:3,:3]=Rotation.from_euler('xyz',[45,72,91],degrees=True).as_matrix()@np.diag([1,2,-3 if reflected else 3]);a[:3,3]=[72,-38,4.25]
    image=nib.Nifti1Image(data,a)
    image.set_sform(a,code=1 if forms=='sform' else 0);image.set_qform(a,code=1 if forms=='qform' else 0)
    path=tmp_path/'form.nii';nib.save(image,path);expected=nib.load(path)
    result=call('read_nifti',path=str(path))
    np.testing.assert_allclose(np.array(result['affine']).reshape(4,4),expected.affine,atol=2e-6)
    np.testing.assert_array_equal(unpack(result['data']),data)


@pytest.mark.parametrize('dtype',['uint8','int8','int16','uint16','int32','uint32','float32','float64'])
def test_native_nifti_write_read_by_real_nibabel_with_xml(tmp_path,dtype):
    data=np.arange(120).reshape(4,5,6).astype(dtype)
    a=np.array([[0,-1.5,0,10],[2,0,0,20],[0,0,3,-30],[0,0,0,1.]])
    mapping={'1':'Lígado & rim','2':'<escaped> 日本 ]]> (test)'}
    path=tmp_path/'native.nii.gz'
    call('write_nifti',path=str(path),data=pack(data),affine=a.tolist(),dtype=dtype,mapping=mapping)
    image=nib.load(path)
    np.testing.assert_array_equal(image.get_fdata(),data);np.testing.assert_array_equal(image.affine,a)
    assert image.header.get_xyzt_units()[0]=='mm' and image.get_data_dtype()==np.dtype(dtype)
    from totalsegmentator.nifti_ext_header import load_multilabel_nifti
    _,decoded=load_multilabel_nifti(image)
    assert decoded=={int(k):v for k,v in mapping.items()}


def test_real_api_image_and_disk_roundtrip_statistics(tmp_path):
    from totalsegmentator.python_api import totalsegmentator
    root,_=make_bundle(tmp_path/'bundle')
    x=np.random.default_rng(63).normal(size=(5,6,7)).astype(np.float32)
    a=np.diag([-1.,1.,1.,1.]);a[:3,3]=[10,20,30]
    out=tmp_path/'out.nii.gz'
    result=totalsegmentator(nib.Nifti1Image(x,a),out,ml=True,task='synthetic',device='cpu',quiet=True,
        native_model_directory=root,statistics=True,statistics_exclude_masks_at_border=False)
    assert isinstance(result,nib.Nifti1Image)
    np.testing.assert_array_equal(result.get_fdata(),x>0)
    np.testing.assert_array_equal(nib.load(out).get_fdata(),x>0)
    np.testing.assert_array_equal(result.affine,a)
    stats=json.loads(Path(str(out)+'.statistics.json').read_text())
    assert stats['foreground']['volume']==int((x>0).sum())


def test_real_nibabel_crop_uncrop_and_orientation_adapters():
    from totalsegmentator.cropping import crop_to_bbox_nifti,undo_crop
    from totalsegmentator.dicom_io import _reorient_to_lps
    x=np.arange(7*8*9,dtype=np.float32).reshape(7,8,9)
    a=np.array([[0,-1.5,0,10],[2,0,0,20],[0,0,3,-30],[0,0,0,1.]])
    image=nib.Nifti1Image(x,a);bounds=[[1,6],[2,7],[3,8]]
    crop=crop_to_bbox_nifti(image,bounds)
    expected=x[1:6,2:7,3:8];np.testing.assert_array_equal(crop.get_fdata(),expected)
    np.testing.assert_allclose(crop.affine[:3,3],(a@np.array([1,2,3,1]))[:3])
    result=undo_crop(crop,image,bounds);expected_out=np.zeros_like(x);expected_out[1:6,2:7,3:8]=expected
    np.testing.assert_array_equal(result.get_fdata(),expected_out)
    target=ornt_transform(io_orientation(a),axcodes2ornt(('L','P','S')))
    np.testing.assert_array_equal(_reorient_to_lps(image),apply_orientation(x,target))


@pytest.mark.parametrize('fmt',['rtstruct','dicom_seg'])
def test_real_nibabel_adapter_exports_native_dicom_without_rt_utils(tmp_path,fmt):
    from totalsegmentator import dicom_io
    root,mask,a=input_volume(tmp_path)
    img=nib.Nifti1Image(mask,a);out=tmp_path/'result.dcm'
    fn=dicom_io.save_mask_as_rtstruct if fmt=='rtstruct' else dicom_io.save_mask_as_dicom_seg
    fn(img,{5:'liver',300:'small_region'},root,out)
    ds=read_dicom(out)
    assert get(ds,(8,96))==('RTSTRUCT' if fmt=='rtstruct' else 'SEG')
    with pytest.raises(ValueError):fn(img,{5:'liver'},root,out)


def test_native_resampling_matches_scipy_through_real_nibabel():
    import totalsegmentator.resampling as r
    # Existing upstream unit tests patch the module's nib property; reload uses the actual dependency here.
    importlib.reload(r)
    data=np.random.default_rng(55).normal(size=(5,6,7)).astype(np.float32)
    a=np.diag([1.,1.5,2.,1.]);image=nib.Nifti1Image(data,a)
    result=r.change_spacing(image,new_spacing=[1.,1.,1.],order=3)
    from scipy.ndimage import zoom
    np.testing.assert_allclose(result.get_fdata(),zoom(image.get_fdata(),[1,1.5,2],order=3,mode='nearest'),atol=1e-8)
    np.testing.assert_allclose(result.header.get_zooms(),[1,1,1])


def test_transport_converts_numpy_metadata_scalars_and_rejects_nan():
    result=call('spacing_plan',affine=np.eye(4),shape=[np.int64(5),6,7],
                spacing=[np.float32(2),np.float64(3),4.],new_spacing=np.array([1,1,1.]))
    assert result['zoom']==[2,3,4]
    with pytest.raises(ValueError):call('spacing_plan',affine=np.eye(4),shape=[5,6,7],
        spacing=[np.float32(float('nan')),1.,1.],new_spacing=[1,1,1])


@pytest.mark.parametrize('fmt',['rtstruct','dicom_seg'])
def test_dicom_inference_export_via_public_api(tmp_path,fmt):
    from totalsegmentator.python_api import totalsegmentator
    from test_dicom_native import series
    from test_pipeline import plan
    source=tmp_path/'input';original=series(source)
    root,_=make_bundle(tmp_path/'model',preprocessing=plan(spacing=(4,2,3)))
    out=tmp_path/'predicted.dcm'
    image=totalsegmentator(source,out,task='synthetic',device='cpu',quiet=True,
                          native_model_directory=root,output_type=fmt)
    expected=np.stack([original+z for z in range(3)],axis=-1).transpose(1,0,2)>0
    np.testing.assert_array_equal(image.get_fdata(),expected)
    ds=read_dicom(out)
    assert get(ds,(8,96))==('RTSTRUCT' if fmt=='rtstruct' else 'SEG')
    report=json.loads(Path(str(out)+'.provenance.json').read_text())
    assert report['output_format']==fmt and report['dicom_export']['python_runtime'] is False
    assert report['sources'][0]['sop_instance_uids']==['1.2.3.4.1','1.2.3.4.2','1.2.3.4.3']


def test_public_api_registry_selection_and_normalized_statistics(tmp_path):
    from totalsegmentator.python_api import totalsegmentator
    from test_task_orchestration import seal,build_registry
    root,manifest=make_bundle(tmp_path/'bundle');seal(root,manifest);build_registry(tmp_path,[Path('bundle')])
    x=np.arange(7*8*9,dtype=np.float32).reshape(7,8,9)-200
    output=tmp_path/'output.nii'
    result=totalsegmentator(nib.Nifti1Image(x,np.eye(4)),output,ml=True,task='synthetic',device='cpu',quiet=True,
        native_model_root=tmp_path,statistics=True,statistics_exclude_masks_at_border=False,statistics_normalized_intensities=True)
    expected=(x-x.min())/(x.max()-x.min())
    stats=json.loads(Path(str(output)+'.statistics.json').read_text())
    assert stats['foreground']['intensity']==pytest.approx(float(expected[x>0].mean()),abs=1e-5)
    np.testing.assert_array_equal(result.get_fdata(),x>0)
