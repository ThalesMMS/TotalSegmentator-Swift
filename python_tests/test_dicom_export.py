"""Independent Part 10 decoder and pixel/contour oracles; no native reader round-trip oracle."""
import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest
from totalsegmentator._native import call, pack, executable
from test_dicom_native import frame, LONG_VR
from test_pipeline import write_nifti


def decode_dataset(raw, start=0, end=None):
    end = len(raw) if end is None else end
    result = {}
    while start < end:
        group, elem = struct.unpack_from('<HH', raw, start)
        vr = raw[start+4:start+6].decode('ascii')
        if vr in LONG_VR:
            assert raw[start+6:start+8] == b'\0\0'
            length = struct.unpack_from('<I', raw, start+8)[0]; begin = start+12
        else:
            length = struct.unpack_from('<H', raw, start+6)[0]; begin = start+8
        stop = begin+length
        assert stop <= end and length % 2 == 0
        assert (group, elem) not in result
        value = raw[begin:stop]
        if vr == 'SQ':
            items = []; cursor = begin
            while cursor < stop:
                assert struct.unpack_from('<HH', raw, cursor) == (0xfffe, 0xe000)
                item_length = struct.unpack_from('<I', raw, cursor+4)[0]
                items.append(decode_dataset(raw, cursor+8, cursor+8+item_length))
                cursor += 8+item_length
            assert cursor == stop
            value = items
        elif vr in {'US','UL'}:
            width = 2 if vr == 'US' else 4
            value = list(struct.unpack('<'+('H' if width == 2 else 'I')*(length//width), value))
        elif vr == 'AT': value = struct.unpack('<HH', value)
        elif vr not in LONG_VR:
            value = value.rstrip(b'\0 ').decode('utf-8')
        result[(group, elem)] = (vr, value)
        start = stop
    assert start == end
    return result


def get(ds, tag): return ds[tag][1]


def read_dicom(path):
    raw = Path(path).read_bytes()
    assert raw[:128] == b'\0'*128 and raw[128:132] == b'DICM'
    ds = decode_dataset(raw, 132)
    assert get(ds, (2, 2)) == get(ds, (8, 22))
    assert get(ds, (2, 3)) == get(ds, (8, 24))
    assert get(ds, (2, 16)) == '1.2.840.10008.1.2.1'
    return ds


def input_volume(tmp_path, masks=None, orientation=(1,0,0,0,1,0), extra=None):
    if masks is None:
        masks = np.zeros((5,4,3),dtype=np.uint16)
        masks[1:4,1:3,:] = 5; masks[0,0,0] = 300
    root = tmp_path/'source'; root.mkdir()
    rows, cols = masks.shape[1], masks.shape[0]
    row = np.array(orientation[:3]); col = np.array(orientation[3:]); normal = np.cross(row,col)
    origin = np.array([10.,20.,30.]); affine = np.eye(4)
    affine[:3,:3] = np.column_stack([row*3,col*2,normal*4]); affine[:3,3] = origin; affine[:2] *= -1
    for z in range(masks.shape[2]):
        (root/f'{z}.dcm').write_bytes(frame(np.zeros((rows,cols),dtype=np.int16),z=z,orientation=orientation,
            position=(origin+normal*z*4).tolist(),extra=extra))
    return root, masks, affine


def export(tmp_path, fmt='rtstruct', masks=None, orientation=(1,0,0,0,1,0), extra=None, mapping=None):
    root, mask, affine = input_volume(tmp_path, masks, orientation, extra)
    output = tmp_path/'result.dcm'
    report = call('write_rtstruct' if fmt == 'rtstruct' else 'write_dicom_seg', data=pack(mask),
        affine=affine.tolist(), mapping=mapping or {'5':'liver','300':'small_region'},
        reference_directory=str(root), output=str(output))
    return read_dicom(output), report, mask, affine, root


def rasterize(loops, shape):
    yy, xx = np.indices(shape); coordinates = np.c_[xx.ravel(), yy.ravel()]
    out = np.zeros(np.prod(shape), dtype=bool)
    for loop in loops:
        # No pixel center lies on a half-integer boundary; no tolerance convention needed.
        inside = np.zeros(len(coordinates), dtype=bool)
        pts = np.asarray(loop)
        for (x1,y1),(x2,y2) in zip(pts,np.roll(pts,-1,axis=0)):
            if y1 == y2: continue
            crossing = (y1 > coordinates[:,1]) != (y2 > coordinates[:,1])
            intersection = x1+(coordinates[:,1]-y1)*(x2-x1)/(y2-y1)
            inside ^= crossing & (coordinates[:,0] < intersection)
        out ^= inside
    return out.reshape(shape)


def test_every_binary_3x3_mask_roundtrips_exactly_through_native_contours():
    # Exhaustive topology coverage (512 inputs), one assertion family rather than inflating pytest counts.
    for bits in range(512):
        mask = np.array([(bits>>i)&1 for i in range(9)]).reshape(3,3)
        loops = call('mask_contours',data=pack(mask))
        np.testing.assert_array_equal(rasterize(loops,mask.shape),mask)
        for polygon in loops:
            assert len(polygon) >= 4 and polygon[0] != polygon[-1]
            assert np.all(np.mod(np.array(polygon)*2,2) == 1)


@pytest.mark.parametrize('pattern',['donut','nested','checkerboard','random','full','one_pixel','empty','long_staircase'])
def test_contour_holes_diagonal_contacts_and_boundaries(pattern):
    m = np.zeros((15,21),dtype=np.uint8)
    if pattern == 'donut': m[1:-1,1:-1]=1;m[3:-3,3:-3]=0
    elif pattern == 'nested': m[1:-1,1:-1]=1;m[3:-3,3:-3]=0;m[5:-5,5:-5]=1
    elif pattern == 'checkerboard': m = np.indices(m.shape).sum(0)%2
    elif pattern == 'random': m = np.random.default_rng(15).integers(0,2,size=m.shape)
    elif pattern == 'full': m[:]=1
    elif pattern == 'one_pixel':m[0,0]=1
    elif pattern == 'long_staircase': m=np.tri(85,89,dtype=np.uint8)
    loops = call('mask_contours',data=pack(m))
    np.testing.assert_array_equal(rasterize(loops,m.shape),m)


@pytest.mark.parametrize('orientation',[(1,0,0,0,1,0),(0,1,0,0,0,1),(.6,.8,0,-.8,.6,0)])
def test_rtstruct_patient_space_and_sop_references_roundtrip(orientation,tmp_path):
    ds, report, masks, affine, _ = export(tmp_path,orientation=orientation)
    assert get(ds,(8,96)) == 'RTSTRUCT'
    assert get(ds,(8,22)) == '1.2.840.10008.5.1.4.1.1.481.3'
    assert get(ds,(0x20,0x0d)) == '1.2.3.1'
    assert get(ds,(0x20,0x52)) == '1.2.3.3'
    assert get(ds,(0x300e,2)) == 'UNAPPROVED'
    assert report['python_runtime'] is False and report['roi_count'] == 2
    assert report['contour_count'] == 4
    refs = get(get(ds,(0x3006,0x10))[0],(0x3006,0x12))
    references = get(get(refs[0],(0x3006,0x14))[0],(0x3006,0x16))
    assert [get(x,(8,0x1155)) for x in references] == ['1.2.3.4.1','1.2.3.4.2','1.2.3.4.3']
    inverse = np.linalg.inv(affine)
    for roi in get(ds,(0x3006,0x39)):
        label = int(get(roi,(0x3006,0x84))); by_slice = {}
        for contour in get(roi,(0x3006,0x40)):
            assert get(contour,(0x3006,0x42)) == 'CLOSEDPLANAR_XOR'
            pts = np.array(list(map(float,get(contour,(0x3006,0x50)).split('\\')))).reshape(-1,3)
            assert len(pts) == int(get(contour,(0x3006,0x46)))
            pts[:,:2] *= -1
            voxels = (np.c_[pts,np.ones(len(pts))]@inverse.T)[:,:3]
            z = int(round(voxels[:,2].mean()))
            assert np.allclose(voxels[:,2],z)
            uid = get(get(contour,(0x3006,0x16))[0],(8,0x1155))
            assert uid == f'1.2.3.4.{z+1}'
            by_slice.setdefault(z,[]).append(voxels[:,:2])
        for z in range(masks.shape[2]):
            np.testing.assert_array_equal(rasterize(by_slice.get(z,[]),masks.shape[:2][::-1]),masks[:,:,z].T==label)


@pytest.mark.parametrize('shape',[(5,3,2),(3,3,3),(1,1,2),(9,7,4),(2,2,2)])
def test_binary_seg_continuous_bitpacking_dimensions_and_codes(tmp_path,shape):
    mask = np.where(np.indices(shape).sum(0)%2,5,300).astype(np.uint16)
    ds, report, mask, _, _ = export(tmp_path,fmt='dicom_seg',masks=mask)
    assert get(ds,(8,96)) == 'SEG'
    assert get(ds,(0x62,1)) == 'BINARY'
    assert get(ds,(0x28,0x100)) == [1] and get(ds,(0x28,0x102)) == [0]
    assert get(ds,(0x62,0x13)) == 'NO'
    assert report['frame_count'] == 2*shape[2]
    assert report['uses_local_terminology'] is True
    org = get(ds,(0x20,0x9221))[0]
    for dimension, pointer, group in zip(get(ds,(0x20,0x9222)),[(0x62,0xb),(0x20,0x32)],[(0x62,0xa),(0x20,0x9113)]):
        assert get(dimension,(0x20,0x9164)) == get(org,(0x20,0x9164))
        assert get(dimension,(0x20,0x9165)) == pointer
        assert get(dimension,(0x20,0x9167)) == group
    pixel = get(ds,(0x7fe0,0x10))
    bits = np.unpackbits(np.frombuffer(pixel,dtype=np.uint8),bitorder='little')
    frames = get(ds,(0x5200,0x9230)); area = shape[0]*shape[1]
    for i, item in enumerate(frames):
        segment_index, z = divmod(i,shape[2]); label = [5,300][segment_index]
        assert get(get(item,(0x62,0xa))[0],(0x62,0xb)) == [label]
        assert get(get(item,(0x20,0x9111))[0],(0x20,0x9157)) == [segment_index+1,z+1]
        np.testing.assert_array_equal(bits[i*area:(i+1)*area].reshape(shape[1],shape[0]),mask[:,:,z].T==label)
        derivation = get(item,(8,0x9124))[0]
        assert get(get(derivation,(8,0x2112))[0],(8,0x1155)) == f'1.2.3.4.{z+1}'
    assert not bits[len(frames)*area:].any()
    assert len(pixel)%2 == 0


def test_rich_terminology_and_color_are_preserved(tmp_path):
    mapping={'5':{'display_name':'Liver','display_color':[221,130,101],
         'category_code':{'value':'123037004','scheme':'SCT','meaning':'Anatomical structure'},
         'property_code':{'value':'10200004','scheme':'SCT','meaning':'Liver'}}}
    ds, report, *_ = export(tmp_path,fmt='dicom_seg',mapping=mapping)
    label = get(ds,(0x62,2))[0]
    assert get(label,(0x62,5)) == 'Liver'
    assert get(get(label,(0x62,0xf))[0],(8,0x100)) == '10200004'
    assert get(get(label,(0x62,0xf))[0],(8,0x102)) == 'SCT'
    assert report['uses_local_terminology'] is False
    assert all(0<=x<=65535 for x in get(label,(0x62,0xd)))


@pytest.mark.parametrize('failure',['translate','spacing','shear','shape','noninteger','nan','negative','overflow','empty','empty_mapping','bad_uid','mixed_patient','existing'])
def test_export_rejects_unsafe_geometry_identity_data_and_overwrite(tmp_path,failure):
    root, mask, affine = input_volume(tmp_path)
    output = tmp_path/'result.dcm'; mapping={'5':'liver','300':'small_region'}
    mask = mask.astype(float)
    if failure=='translate': affine[0,3]+=3
    elif failure=='spacing':affine[0,0]*=2
    elif failure=='shear':affine[0,1]=.5
    elif failure=='shape':mask=mask[:-1]
    elif failure=='noninteger':mask[0,0,0]=.5
    elif failure=='nan':mask[0,0,0]=np.nan
    elif failure=='negative':mask[0,0,0]=-1
    elif failure=='overflow':mask[0,0,0]=65536
    elif failure=='empty':mask[:]=0
    elif failure=='empty_mapping':mapping={}
    elif failure=='bad_uid':
        for f in root.iterdir():f.write_bytes(f.read_bytes().replace(b'1.2.3.3',b'1.2.x.3'))
    elif failure=='mixed_patient':
        f=root/'1.dcm';f.write_bytes(frame(np.zeros((4,5)),z=1,extra={(0x10,0x20):('LO','OTHER_PATIENT')}))
    elif failure=='existing':output.write_bytes(b'KEEP')
    with pytest.raises((ValueError,NotImplementedError)):
        call('write_dicom_seg',data=pack(mask),affine=affine.tolist(),mapping=mapping,reference_directory=str(root),output=str(output))
    if failure=='existing':assert output.read_bytes()==b'KEEP'
    else:assert not output.exists()


def test_equivalent_permutation_flip_geometry_export(tmp_path):
    root, mask, affine = input_volume(tmp_path)
    permutation=[2,0,1]; transposed=mask.transpose(permutation)
    new_affine=affine.copy();new_affine[:3,:3]=affine[:3,permutation]
    transposed=np.flip(transposed,axis=1)
    new_affine[:3,3]+=new_affine[:3,1]*(transposed.shape[1]-1);new_affine[:3,1]*=-1
    result=call('write_dicom_seg',data=pack(transposed),affine=new_affine.tolist(),mapping={'5':'liver'},reference_directory=str(root),output=str(tmp_path/'r.dcm'))
    assert result['segment_count']==1
    ds=read_dicom(tmp_path/'r.dcm');bits=np.unpackbits(np.frombuffer(get(ds,(0x7fe0,0x10)),dtype=np.uint8),bitorder='little')
    expected=(mask==5).transpose(2,1,0).ravel()
    np.testing.assert_array_equal(bits[:len(expected)],expected)


def test_export_cli_runs_without_python_in_path(tmp_path):
    root, mask, affine=input_volume(tmp_path)
    nii=tmp_path/'seg.nii.gz';write_nifti(nii,mask.astype(np.float32),affine)
    labels=tmp_path/'labels.json';labels.write_text(json.dumps({'5':'liver','300':'small_region'}))
    result=subprocess.run([str(executable()),'export-dicom','--input',str(nii),'--reference',str(root),
        '--output',str(tmp_path/'r.dcm'),'--format','dicom_seg','--labels',str(labels)],capture_output=True,text=True,
        env={**os.environ,'PATH':'/no-python'},timeout=15)
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)['python_runtime'] is False


def test_dicom_uids_unique_and_meta_length_correct(tmp_path):
    all_uids=set()
    for n in range(4):
        folder=tmp_path/str(n);folder.mkdir();ds,*_=export(folder)
        for tag in [(8,24),(0x20,0xe)]:
            uid=get(ds,tag)
            assert uid.startswith('2.25.') and len(uid)<=64 and uid not in all_uids
            assert int(uid[5:]).bit_length()<=128
            all_uids.add(uid)
        raw=(folder/'result.dcm').read_bytes();meta_length=get(ds,(2,0))[0]
        assert struct.unpack_from('<H',raw,144+meta_length)[0]==8
