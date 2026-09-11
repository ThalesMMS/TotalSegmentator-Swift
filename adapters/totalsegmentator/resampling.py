"""Native resampling adapters. CUDA/MPS arguments never imply native GPU execution.

The historical monkeypatch hooks are kept for backend-selection unit tests only.
Without monkeypatching, numerical resampling is ALWAYS the Swift CPU kernel.
"""
import importlib.util
import sys
import numpy as np
from ._native import call, pack, unpack, UnsupportedOperation
try:
    import nibabel as nib
except ImportError:
    nib = None

cupy_available = False
cucim_available = False
_GPU_RESAMPLING_NOTICES_EMITTED = set()

def _maybe_print_once(key, message):
    if key not in _GPU_RESAMPLING_NOTICES_EMITTED:
        print(message, flush=True)
        _GPU_RESAMPLING_NOTICES_EMITTED.add(key)

def _cupy_cuda_device_count():
    import cupy
    return int(cupy.cuda.runtime.getDeviceCount())

def _cupy_cuda_available():
    try:
        return _cupy_cuda_device_count() > 0
    except (ImportError, AttributeError, TypeError, ValueError, RuntimeError):
        return False

def _cuda_available():
    return cupy_available and cucim_available and _cupy_cuda_available()

def change_spacing_of_affine(affine, zoom=0.5):
    # Data representation conversion only; the legacy diagonal-only transform runs in Swift.
    result = call("legacy_affine_spacing", affine=np.asarray(affine).tolist(), zoom=float(zoom))
    return np.asarray(result).reshape(4,4)

def resample_img(img, zoom=0.5, order=0, nr_cpus=-1):
    array = np.asarray(img)
    factors = [float(zoom)]*min(array.ndim,3) if np.isscalar(zoom) else list(map(float,zoom))
    if array.ndim == 2 and len(factors) == 3:
        factors = factors[:2]
    if array.ndim == 4 and len(factors) == 3:
        factors.append(1.)
    output = unpack(call("resample", data=pack(array), zoom=factors, order=int(order)))
    if array.dtype.kind in "iu":
        # ndimage integer outputs round ties away from zero, not numpy astype truncation.
        output = np.copysign(np.floor(np.abs(output)+0.5), output)
        bounds = np.iinfo(array.dtype)
        output = np.clip(output, bounds.min, bounds.max)
    return output.astype(array.dtype)

def resample_img_cucim(img, zoom=0.5, order=0, nr_cpus=-1):
    raise UnsupportedOperation("No Swift cuCIM backend. Do not report GPU acceleration from a monkeypatched test.")

def resample_img_nnunet(data, mask=None, original_spacing=1.0, target_spacing=2.0, order_data=3, order_seg=0):
    def spacing(value):
        result=[float(value)]*3 if np.isscalar(value) else list(map(float,value))
        if len(result)!=3: raise ValueError('Spacing must contain three values')
        return result
    original=spacing(original_spacing); target=spacing(target_spacing)
    def convert(array, order, segmentation):
        if array is None: return None
        array=np.asarray(array)
        if array.ndim!=3: raise ValueError('nnU-Net array adapter expects XYZ data')
        result=unpack(call('nnunet_resample',data=pack(array[None]),current_spacing=original,
            target_spacing=target,is_segmentation=segmentation,
            settings=dict(order=int(order),order_z=0,separate_z='auto',anisotropy_threshold=3.)))[0]
        return result.astype(array.dtype)
    return convert(data,order_data,False),convert(mask,order_seg,True)

def change_spacing(img_in, new_spacing=1.25, target_shape=None, order=0, nr_cpus=1,
                   nnunet_resample=False, dtype=None, remove_negative=False, force_affine=None):
    data = img_in.get_fdata()
    spacing = list(map(float, img_in.header.get_zooms()[:3]))
    requested = [float(new_spacing)]*3 if np.isscalar(new_spacing) else list(map(float,new_spacing))
    plan = call("spacing_plan", affine=np.asarray(img_in.affine).tolist(), spacing=spacing,
                new_spacing=requested, shape=list(data.shape), target_shape=None if target_shape is None else list(map(int,target_shape)))
    if plan["unchanged"]:
        return img_in
    zoom = plan["zoom"]
    use_mock_gpu = cupy_available and cucim_available and _cuda_available()
    if nnunet_resample:
        if data.ndim!=3: raise ValueError('nnU-Net image adapter requires 3D input')
        _,output=resample_img_nnunet(None,data,spacing,plan['new_spacing'],order_data=order,order_seg=order)
    elif use_mock_gpu and data.ndim != 3:
        _maybe_print_once(f"gpu_skipped_{data.ndim}d_input", f"[TotalSegmentator] GPU resampling skipped for {data.ndim}D input; using CPU resampling for spacing changes.")
        output = resample_img(data, zoom=zoom, order=order, nr_cpus=nr_cpus)
    elif use_mock_gpu:
        _maybe_print_once("gpu_backend_selected", "[TotalSegmentator] Using GPU-accelerated resampling backend: cuCIM (CUDA).")
        try:
            output = resample_img_cucim(data, zoom=zoom, order=order, nr_cpus=nr_cpus)
        except Exception as exc:
            _maybe_print_once("gpu_failed_fallback_notice", f"[TotalSegmentator] GPU resampling failed; falling back to CPU resampling. Reason: {type(exc).__name__}: {exc}")
            output = resample_img(data, zoom=zoom, order=order, nr_cpus=nr_cpus)
    else:
        if cupy_available and not cucim_available and _cupy_cuda_available():
            _maybe_print_once("cuda_detected_cucim_missing_hint", "[TotalSegmentator] CUDA detected, but GPU resampling dependencies are missing. To enable GPU-accelerated resampling, install: pip install cucim cupy-cuda12x")
        torch = sys.modules.get("torch")
        try:
            mps = torch is not None and torch.backends.mps.is_available() and not torch.cuda.is_available()
        except (AttributeError, RuntimeError):
            mps = False
        if mps:
            _maybe_print_once("mps_note", "[TotalSegmentator] MPS device detected; using Swift CPU resampling for spacing changes.")
        output = resample_img(data, zoom=zoom, order=order, nr_cpus=nr_cpus)
    if remove_negative:
        output = unpack(call("remove_negative", data=pack(output)))
    if dtype is not None:
        output = output.astype(dtype)
    if nib is None:
        raise ImportError("nibabel is required for Python image-object interoperability, not for native NIfTI I/O")
    affine = np.asarray(plan["affine"]).reshape(4,4) if force_affine is None else force_affine
    return nib.Nifti1Image(output, affine)
