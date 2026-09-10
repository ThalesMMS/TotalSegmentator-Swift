import importlib
import numpy as np
import pytest
from scipy import ndimage
from totalsegmentator._native import call
from totalsegmentator import postprocessing

@pytest.mark.parametrize("dtype",[np.float32,np.uint16,np.bool_])
def test_empty_blob_preserves_identity_and_dtype(dtype):
    data=np.zeros((3,4,5),dtype=dtype)
    assert postprocessing.keep_largest_blob(data) is data
    assert postprocessing.remove_small_blobs(data) is data

@pytest.mark.parametrize("dtype",[np.uint8,np.int16,np.int32])
@pytest.mark.parametrize("order",[0,1,3,5])
def test_integer_resampling_cast_contract(dtype,order):
    from totalsegmentator.resampling import resample_img
    data=np.zeros((4,4,4),dtype=dtype);data[1:3,1:3,1:3]=255
    expected=ndimage.zoom(data,1.7,order=order,mode="nearest")
    np.testing.assert_array_equal(resample_img(data,1.7,order=order),expected)


def test_array_mask_adapter_without_nibabel():
    data=np.arange(125).reshape(5,5,5)
    mask=np.zeros_like(data);mask[2,2,2]=1
    expected=data.copy();expected[~ndimage.binary_dilation(mask)]=0
    result=postprocessing.remove_outside_of_mask(data,mask)
    assert result is data
    np.testing.assert_array_equal(result,expected)


def test_unsupported_full_pipeline_cannot_silently_use_python():
    from totalsegmentator.python_api import totalsegmentator
    with pytest.raises(NotImplementedError,match="Full TotalSegmentator task orchestration"):
        totalsegmentator("input.nii.gz","output")
    assert call("capabilities")["complete_totalsegmentator_replacement"] is False
