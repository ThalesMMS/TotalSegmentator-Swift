"""New differential tests with independent SciPy/NumPy and binary-format oracles."""
import gzip
import itertools
import json
from pathlib import Path
import struct
import numpy as np
import pytest
from scipy import ndimage
from totalsegmentator._native import call, pack, unpack
from totalsegmentator.cropping import get_bbox_from_mask, crop_to_bbox
from totalsegmentator.postprocessing import keep_largest_blob, remove_small_blobs


@pytest.mark.parametrize("order", range(6))
@pytest.mark.parametrize("shape", [(3,4), (4,5,6), (1,3,5), (4,3,5,2)])
@pytest.mark.parametrize("factor", [0.7, 1.5])
def test_resampling_against_scipy(order, shape, factor):
    rng = np.random.default_rng(2026)
    data = rng.normal(size=shape)
    zoom = [factor]*len(shape)
    if len(shape)==4:
        zoom[-1] = 1
    actual = unpack(call("resample", data=pack(data), zoom=zoom, order=order))
    # Do not apply spline filtering along the nonspatial time/channel axis.
    if len(shape)==4:
        expected = np.stack([ndimage.zoom(data[...,i],zoom[:3],order=order,mode="nearest") for i in range(shape[-1])],axis=-1)
    else:
        expected = ndimage.zoom(data,zoom,order=order,mode="nearest")
    np.testing.assert_allclose(actual,expected,atol=2e-11,rtol=2e-11)


@pytest.mark.parametrize("seed", range(8))
def test_components_largest_and_interval(seed):
    mask = np.random.default_rng(seed).random((7,8,9)) > .7
    labels, number = ndimage.label(mask)
    result = call("components", data=pack(mask))
    np.testing.assert_array_equal(unpack(result["data"]),labels)
    counts = np.bincount(labels.ravel())
    np.testing.assert_array_equal(result["sizes"],counts)
    largest = labels == (np.argmax(counts[1:])+1) if number else mask
    np.testing.assert_array_equal(keep_largest_blob(mask),largest)
    keep = np.where((counts>2)&(counts<=8))[0]
    keep = keep[keep != 0]
    expected = np.isin(labels,keep)
    np.testing.assert_array_equal(remove_small_blobs(mask,[2,8]),expected)


@pytest.mark.parametrize("connectivity", [1,2,3])
def test_connectivity(connectivity):
    mask = np.random.default_rng(100).random((5,6,7)) > .75
    expected,n = ndimage.label(mask,ndimage.generate_binary_structure(3,connectivity))
    result = call("components",data=pack(mask),connectivity=connectivity)
    np.testing.assert_array_equal(unpack(result["data"]),expected)


@pytest.mark.parametrize("operation", ["dilation","erosion","opening","closing"])
@pytest.mark.parametrize("iterations", [1,2,0])
def test_morphology_against_scipy(operation, iterations):
    data = np.random.default_rng(7).random((5,6,7)) > .4
    expected = getattr(ndimage,"binary_"+operation)(data,iterations=iterations)
    actual = unpack(call("morphology",data=pack(data),kind=operation,iterations=iterations))
    np.testing.assert_array_equal(actual,expected)


def test_crop_bbox_empty_and_affine():
    data = np.zeros((7,8,9)); data[2:4,3:6,1:7]=1
    assert get_bbox_from_mask(data,0,1)==[[1,5],[2,7],[0,8]]
    assert get_bbox_from_mask(np.zeros((3,4,5)),0)==[[0,3],[0,4],[0,5]]
    bbox = [[1,5],[2,7],[0,8]]
    np.testing.assert_array_equal(crop_to_bbox(data,bbox),data[1:5,2:7,0:8])
    affine = np.array([[0,-2,0,5],[1,0,.1,6],[0,0,3,7],[0,0,0,1]],float)
    result = call("crop",data=pack(data),affine=affine.tolist(),bounds=bbox)
    expected_affine = affine.copy(); expected_affine[:3,3]=(affine@np.array([1,2,0,1]))[:3]
    np.testing.assert_allclose(np.array(result["affine"]).reshape(4,4),expected_affine)
    restored = call("uncrop",data=result["data"],affine=result["affine"],shape=list(data.shape),reference_affine=affine.tolist(),bounds=bbox)
    np.testing.assert_array_equal(unpack(restored["data"]),data)


@pytest.mark.parametrize("permutation", list(itertools.permutations(range(3))))
@pytest.mark.parametrize("signs", [[1,1,1],[-1,1,-1],[-1,-1,1]])
def test_reorientation_world_coordinate_invariance(permutation,signs):
    original = np.arange(3*4*5).reshape(3,4,5).astype(float)
    affine = np.eye(4)
    affine[:3,:3]=0
    for axis,world in enumerate(permutation):
        affine[world,axis]=signs[axis]*(axis+1)
    affine[:3,3]=[13,-9,25]
    result=call("reorient",data=pack(original),affine=affine.tolist(),target=[1,1,1])
    transformed=unpack(result["data"])
    new_affine=np.array(result["affine"]).reshape(4,4)
    for index in np.ndindex(transformed.shape):
        old=np.argwhere(original==transformed[index])[0]
        np.testing.assert_allclose(new_affine@[*index,1],affine@[*old,1],atol=1e-10)
    assert all(new_affine[i,i]>0 for i in range(3))


def reference_nifti(data,affine,dtype="<f4",slope=1,intercept=0,sform=True):
    codes={"<f4":16,">f4":16,"<i2":4,">i2":4,"<u2":512,"<f8":64}
    endian=dtype[0]
    header=bytearray(352)
    struct.pack_into(endian+"i",header,0,348)
    struct.pack_into(endian+"8h",header,40,data.ndim,*data.shape,*([1]*(7-data.ndim)))
    struct.pack_into(endian+"hh",header,70,codes[dtype],np.dtype(dtype).itemsize*8)
    struct.pack_into(endian+"8f",header,76,1,*np.linalg.norm(affine[:3,:3],axis=0),1,1,1,1)
    struct.pack_into(endian+"3f",header,108,352,slope,intercept)
    struct.pack_into(endian+"h",header,254,1 if sform else 0)
    for row in range(3): struct.pack_into(endian+"4f",header,280+16*row,*affine[row])
    header[344:348]=b"n+1\0"
    return bytes(header)+data.astype(dtype).tobytes(order="F")


@pytest.mark.parametrize("dtype", ["<f4",">f4","<i2",">i2","<u2","<f8"])
@pytest.mark.parametrize("compressed", [False,True])
def test_nifti_read_independent_binary_oracle(tmp_path,dtype,compressed):
    data=np.arange(60).reshape(3,4,5)
    affine=np.array([[0,-2,0,15],[1,0,0,6],[0,0,3,-20],[0,0,0,1]],float)
    payload=reference_nifti(data,affine,dtype,slope=2,intercept=-1024)
    if compressed: payload=gzip.compress(payload)
    path=tmp_path/"input.nii.gz"; path.write_bytes(payload)
    result=call("read_nifti",path=str(path))
    np.testing.assert_array_equal(unpack(result["data"]),data*2-1024)
    np.testing.assert_allclose(np.array(result["affine"]).reshape(4,4),affine)


@pytest.mark.parametrize("dtype", ["uint8","int16","int32","float32","float64","uint16"])
def test_nifti_write_independent_binary_oracle(tmp_path,dtype):
    data=np.arange(60).reshape(3,4,5)
    path=tmp_path/"output.nii.gz"
    call("write_nifti",data=pack(data),affine=np.eye(4).tolist(),path=str(path),dtype=dtype,mapping={"1":"name & <label>","5":"fígado"})
    payload=gzip.decompress(path.read_bytes())
    offset=int(struct.unpack_from("<f",payload,108)[0])
    loaded=np.frombuffer(payload,offset=offset,dtype=np.dtype(dtype).newbyteorder("<")).reshape(data.shape,order="F")
    np.testing.assert_array_equal(loaded,data)
    assert b"name &amp; &lt;label&gt;" in payload[352:offset]
    result=call("read_nifti",path=str(path))
    assert result["mapping"]=={"1":"name & <label>","5":"fígado"}


def test_projection_axial_sagittal_coronal(tmp_path):
    data=np.zeros((4,5,6));data[1,2,3]=1
    descriptions=[("axial",5,4,[0,0,3],[-1,0,0],[0,-1,0]),
                  ("sagittal",5,6,[-1,0,0],[0,0,1],[0,-1,0]),
                  ("coronal",6,4,[0,-2,0],[-1,0,0],[0,0,1])]
    planes=[dict(sop_instance_uid=name,rows=rows,columns=cols,image_position=origin,row_cosine=row,column_cosine=col,row_spacing=1.,column_spacing=1.) for name,rows,cols,origin,row,col in descriptions]
    path=call("roi_manifest",data=pack(data),affine=np.eye(4).tolist(),mapping={"1":"sample_organ"},planes=planes,output=str(tmp_path),source_path="/tmp/example.nii.gz")
    manifest=json.loads(Path(path).read_text())
    assert manifest["viewer_geometry_projection"] and manifest["label_count"]==1
    for item,coordinate in zip(manifest["labels"][0]["slices"],[(2,1),(2,3),(3,1)]):
        array=np.fromfile(item["raw_path"],dtype=np.uint8).reshape(item["rows"],item["columns"])
        assert array.sum()==255 and array[coordinate]==255


def test_projection_ties_use_nearest_even():
    data=np.arange(3).reshape(3,1,1).astype(float)
    plane=dict(rows=1,columns=5,image_position=[0,0,0],row_cosine=[-1,0,0],column_cosine=[0,-1,0],column_spacing=.5,row_spacing=1.)
    sampled=unpack(call("sample_plane",data=pack(data),inverse_affine=np.eye(4).tolist(),plane=plane))
    np.testing.assert_array_equal(sampled,[[0,0,1,2,2]])


@pytest.mark.parametrize("metric",["mean","median"])
def test_basic_statistics_int16_contract(metric):
    data=np.arange(9**3).reshape(9,9,9).astype(float)+.75
    seg=np.zeros_like(data);seg[3:6,3:6,3:6]=5
    affine=np.diag([2.,3.,4.,1.])
    result=call("statistics",data=pack(data),affine=affine.tolist(),segmentation=pack(seg),mapping={"5":"liver","1":"spleen"},exclude_border=True,metric=metric)
    assert result["liver"]["volume"]==27*24
    assert result["liver"]["intensity"]==round(float(getattr(np,metric)(data.astype(np.int16)[seg==5])),5)
    assert result["spleen"]=={"volume":0,"intensity":0}


@pytest.mark.parametrize("payload", [
    {"operation":"not_implemented"},
    {"operation":"read_nifti","path":"/nonexistent/path"},
    {"operation":"resample","data":pack(np.zeros((2,2,2))),"zoom":[-1,1,1]},
    {"operation":"roi_manifest","data":pack(np.zeros((2,2,2))),"planes":[],"mapping":{},"output":"/tmp/no-unused-output"},
    {"operation":"affine_inverse","affine":[[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,1]]},
])
def test_native_errors_are_not_silent_success(payload):
    request=dict(payload)
    operation=request.pop("operation")
    with pytest.raises((ValueError,NotImplementedError)):
        call(operation,**request)


def test_source_size_limit_covers_actual_package():
    root=Path(__file__).resolve().parents[1]
    oversized=[]
    for directory in ["Sources","Tests","adapters","tools","scripts","python_tests"]:
        for path in (root/directory).rglob("*"):
            if path.is_file() and path.suffix in {".swift",".py",".h",".sh"}:
                count=len(path.read_text().splitlines())
                if count>1000: oversized.append((str(path.relative_to(root)),count))
    assert not oversized
