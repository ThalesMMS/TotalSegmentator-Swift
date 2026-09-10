from pathlib import Path
import numpy as np
from ._native import call, pack, unpack, image_args, image_result

def get_bbox_from_mask(mask, outside_value=-900, addon=0):
    margins = [addon]*3 if np.isscalar(addon) else list(addon)
    return call("bbox", data=pack(mask), outside=float(outside_value), addon=[int(v) for v in margins])

def crop_to_bbox(image, bbox):
    assert len(image.shape) == 3, "only supports 3d images"
    result = call("crop", data=pack(image), bounds=bbox)
    return unpack(result["data"]).astype(image.dtype)

def crop_to_bbox_nifti(image, bbox, dtype=None):
    assert len(image.shape) == 3, "only supports 3d images"
    result = call("crop", **image_args(image), bounds=bbox)
    return image_result(result, image.dataobj.dtype if dtype is None else dtype)

def crop_to_mask(img_in, mask_img, addon=(0,0,0), dtype=None, verbose=False):
    margins = (np.asarray(addon)/img_in.header.get_zooms()).astype(int).tolist()
    bbox = get_bbox_from_mask(mask_img.get_fdata(), outside_value=0, addon=margins)
    return crop_to_bbox_nifti(img_in, bbox, dtype), bbox

def crop_to_mask_nifti(img_path, mask_path, out_path, addon=(0,0,0), dtype=None, verbose=False):
    import nibabel as nib
    image, bbox = crop_to_mask(nib.load(img_path), nib.load(mask_path), addon, dtype, verbose)
    nib.save(image, out_path)
    return bbox

def undo_crop(img, ref_img, bbox):
    return image_result(call("uncrop", **image_args(img), shape=list(ref_img.shape),
                             reference_affine=np.asarray(ref_img.affine).tolist(), bounds=bbox))

def undo_crop_nifti(img_path, ref_img_path, bbox, out_path):
    import nibabel as nib
    nib.save(undo_crop(nib.load(img_path), nib.load(ref_img_path), bbox), out_path)
