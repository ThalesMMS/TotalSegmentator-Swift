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

def _export_dicom(segmentation_img, selected_classes, dcm_reference_file, output_path, operation):
    import nibabel as nib
    if not isinstance(segmentation_img, nib.Nifti1Image):
        raise TypeError("segmentation_img must be a nibabel.Nifti1Image instance")
    return call(operation, **image_args(segmentation_img),
                mapping={str(k): v for k, v in selected_classes.items()},
                reference_directory=str(dcm_reference_file), output=str(output_path))


def save_mask_as_rtstruct(segmentation_img, selected_classes, dcm_reference_file, output_path):
    """Native RTSTRUCT, exact physical-grid validation, XOR contours including holes.

    Does not call Python rt_utils. Its old internal-mocking tests are not proof of this writer.
    Existing files are not overwritten. Clinical host acceptance remains required.
    """
    _export_dicom(segmentation_img, selected_classes, dcm_reference_file, output_path, "write_rtstruct")


def save_mask_as_dicom_seg(segmentation_img, selected_classes, dcm_reference_file, output_path):
    """Native binary SEG with source references and continuous one-bit packing."""
    return _export_dicom(segmentation_img, selected_classes, dcm_reference_file, output_path, "write_dicom_seg")

def dcm_to_nifti(input_path, output_path, tmp_dir=None, verbose=False):
    """Native classic CT/MR directory or ZIP conversion; temporary extraction is private and cleaned up."""
    if not isinstance(input_path,(str,Path)) or not Path(input_path).exists():
        raise UnsupportedOperation("Native DICOM input must be an existing directory or ZIP path; streams are not supported")
    call("dicom_to_nifti",path=str(input_path),output=str(output_path))
