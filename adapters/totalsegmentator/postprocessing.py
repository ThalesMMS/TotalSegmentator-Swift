from pathlib import Path
import numpy as np
from ._native import call, pack, unpack, image_result, image_args
from .map_to_binary import class_map

def keep_largest_blob(data, debug=False):
    result = call("largest_blob", data=pack(data))
    return data if result["empty_foreground"] else unpack(result).astype(np.uint8)

def remove_small_blobs(img, interval=(10,30), debug=False):
    result = call("remove_small_blobs", data=pack(img), lower=float(interval[0]), upper=float(interval[1]))
    return img if result["empty_foreground"] else unpack(result).astype(np.int32)

def _multi(data, mapping, rois, largest, interval=(10,30)):
    inverse = {v:k for k,v in mapping.items()}
    data[...] = unpack(call("filter_labels", data=pack(data), labels=[int(inverse[roi]) for roi in rois],
                             largest=largest, lower=float(interval[0]), upper=float(interval[1]))).astype(data.dtype)
    return data

def keep_largest_blob_multilabel(data, class_map, rois, debug=False, quiet=False):
    return _multi(data, class_map, rois, True)

def remove_small_blobs_multilabel(data, class_map, rois, interval=(10,30), debug=False, quiet=False):
    return _multi(data, class_map, rois, False, interval)

def remove_outside_of_mask(seg_path, mask_path, addon=1):
    path_input = isinstance(seg_path, (str, Path))
    if path_input or isinstance(mask_path, (str, Path)):
        import nibabel as nib
    image = nib.load(seg_path) if path_input else None
    data = image.get_fdata() if path_input else seg_path
    mask = nib.load(mask_path).get_fdata() if isinstance(mask_path, (str, Path)) else mask_path
    data[...] = unpack(call("outside_mask", data=pack(data), mask=pack(mask), margin=int(addon)))
    if path_input:
        nib.save(nib.Nifti1Image(data.astype(np.uint8), image.affine), seg_path)
    else:
        return data

def extract_skin(ct_img, body_img):
    result = call("skin", data=pack(ct_img.get_fdata()), mask=pack(body_img.get_fdata()))
    return image_result({"data":result, "affine":np.asarray(ct_img.affine).ravel().tolist()}, np.uint8)

def remove_auxiliary_labels(img, task_name):
    auxiliary = class_map.get(task_name+"_auxiliary")
    if auxiliary is None:
        return img
    # Native multilabel removal uses the interval that retains no components.
    result = call("filter_labels", data=pack(img.get_fdata()), labels=list(auxiliary), largest=False, lower=0., upper=0.)
    return image_result({"data":result, "affine":np.asarray(img.affine).ravel().tolist()}, np.uint8)
