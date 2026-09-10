import json
from pathlib import Path
import numpy as np
from ._native import call, pack, unpack, labels, image_args, UnsupportedOperation

def _sample_plane_labels(data, inverse_affine, plane):
    return unpack(call("sample_plane", data=pack(data), inverse_affine=np.asarray(inverse_affine).tolist(), plane=plane)).astype(np.uint16)

def _sanitize_path_component(value):
    return call("sanitize_path", value="" if value is None else str(value))

def _reorient_to_lps(segmentation_img):
    return unpack(call("reorient", **image_args(segmentation_img), target=[-1,-1,1])["data"])

def generate_projected_volumetric_roi_manifest(segmentation_img, mapping, planes, output_dir,
                                                source_segmentation_path=None, reference_dicom_dir=None):
    import nibabel as nib
    if not isinstance(segmentation_img, nib.Nifti1Image):
        raise TypeError("segmentation_img must be a nibabel.Nifti1Image instance")
    return call("roi_manifest", **image_args(segmentation_img), mapping=labels(mapping), planes=planes,
                output=str(output_dir), source_path=str(source_segmentation_path or ""),
                reference_directory=str(reference_dicom_dir or ""))

def load_volumetric_roi_manifest(manifest_path):
    return json.loads(Path(manifest_path).read_text())

def save_mask_as_rtstruct(*args, **kwargs):
    raise UnsupportedOperation("DICOM RTSTRUCT encoding has not been ported; no fake artifact or Python fallback is generated")

def dcm_to_nifti(input_path, output_path, tmp_dir=None, verbose=False):
    """Native classic CT/MR directory conversion; ZIP/compressed/enhanced inputs fail explicitly."""
    if not isinstance(input_path,(str,Path)) or not Path(input_path).is_dir():
        raise UnsupportedOperation("Native DICOM input must be a directory, not a ZIP, stream or raw dataset")
    call("dicom_to_nifti",path=str(input_path),output=str(output_path))
