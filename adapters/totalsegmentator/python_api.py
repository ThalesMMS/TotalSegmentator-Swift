"""Original-shaped Python API adapter for the bounded native exported-model pipeline."""
from pathlib import Path
import os
import warnings
import numpy as np
from ._native import UnsupportedOperation, call, pack, unpack, image_args, image_result


def totalsegmentator(input, output=None, ml=False, nr_thr_resamp=1, nr_thr_saving=6,
    fast=False, nora_tag="None", preview=False, task="total", roi_subset=None,
    statistics=False, radiomics=False, crop_path=None, body_seg=False,
    force_split=False, output_type="nifti", quiet=False, verbose=False, test=0,
    skip_saving=False, device="gpu", license_number=None,
    statistics_exclude_masks_at_border=True, no_derived_masks=False,
    v1_order=False, fastest=False, roi_subset_robust=None, stats_aggregation="mean",
    remove_small_blobs=False, statistics_normalized_intensities=False,
    robust_crop=False, higher_order_resampling=False, save_probabilities=None,
    *, native_model_directory=None, native_model_root=None, native_dicom_reference=None):
    """Return a nibabel Nifti1Image produced by Swift, using an explicitly exported bundle.

    This does not auto-download/convert TotalSegmentator weights. Select device='cpu'.
    Unsupported non-default flags raise before running native inference.
    """
    if native_model_directory is not None and native_model_root is not None:
        raise ValueError('Choose either native_model_directory or native_model_root')
    model = native_model_directory
    registry = native_model_root
    if model is None and registry is None:
        model = os.environ.get('TS_SWIFT_MODEL_DIR')
        if not model: registry = os.environ.get('TS_SWIFT_MODEL_ROOT')
    if not model and not registry:
        raise UnsupportedOperation('Full TotalSegmentator task orchestration requires an exported native model bundle. '
            'Set native_model_directory/TS_SWIFT_MODEL_DIR or native_model_root/TS_SWIFT_MODEL_ROOT. No original Python backend will be invoked.')
    unsupported={
        'nora_tag':nora_tag not in ('None',None), 'preview':preview,'radiomics':radiomics,
        'crop_path':crop_path is not None,'body_seg':body_seg,'force_split':force_split,
        'output_type':output_type not in ('nifti','dicom','rtstruct','dicom_seg'),'test':test!=0,'license_number':license_number is not None,
        'v1_order':v1_order,'roi_subset_robust':roi_subset_robust is not None,
        'remove_small_blobs':remove_small_blobs,
        'robust_crop':robust_crop,'higher_order_resampling':higher_order_resampling,'save_probabilities':save_probabilities is not None}
    if any(unsupported.values()):
        raise UnsupportedOperation('Unsupported native API options: '+', '.join(k for k,v in unsupported.items() if v))
    if task in ('body','body_mr') and not no_derived_masks:
        raise UnsupportedOperation('Derived body/skin outputs are not wired into task inference. Use no_derived_masks=True for exported raw labels.')
    if device!='cpu': raise UnsupportedOperation('This native executor supports CPU only; explicitly pass device="cpu"')
    if type(nr_thr_resamp) is not int or type(nr_thr_saving) is not int or min(nr_thr_resamp,nr_thr_saving)<1:
        raise ValueError('Thread counts must be positive integers')
    # Required for the original API return type, not for native file I/O.
    import nibabel as nib
    args={'task':task,'ml':bool(ml),'fast':bool(fast),'fastest':bool(fastest),
          'statistics':bool(statistics),'exclude_border':bool(statistics_exclude_masks_at_border),
          'statistics_metric':stats_aggregation,'device':'cpu',
          'normalized_intensities':bool(statistics_normalized_intensities),
          'output_format':'rtstruct' if output_type=='dicom' else output_type}
    if model is not None: args['model_directory']=str(model)
    else: args['model_root']=str(registry)
    if native_dicom_reference is not None: args['reference_directory']=str(native_dicom_reference)
    if isinstance(input,(str,Path)): args['input']=str(input)
    elif isinstance(input,nib.Nifti1Image): args.update(image_args(input))
    else: raise TypeError('input must be a NIfTI path or nibabel.Nifti1Image')
    if roi_subset is not None: args['roi_subset']=list(roi_subset)
    if output is not None and not skip_saving: args['output']=str(output)
    if not quiet:
        warnings.warn('Experimental native CPU backend: exported-model inference, not full TotalSegmentator parity. '
                      'Thread-count arguments are compatibility hints; BLAS threading is controlled by the system library.',RuntimeWarning,stacklevel=2)
    result=call('segment',**args)
    image=image_result(result['segmentation'],dtype=np.uint16)
    # Attach the same native label XML that is written to disk, using representation conversion only.
    from .nifti_ext_header import add_label_map_to_nifti
    return add_label_map_to_nifti(image,{int(k):v for k,v in result['segmentation']['mapping'].items()})


def predict_preprocessed(data_ncdhw, model_directory, patch_size=None, mirror_axes=(), gaussian=True):
    """Explicit lower-level API: data must already satisfy the model's preprocessing contract."""
    parameters={'data':pack(data_ncdhw),'model_directory':str(model_directory)}
    if patch_size is not None:
        parameters.update(patch_size=list(patch_size),mirror_axes=list(mirror_axes),gaussian=bool(gaussian))
    return unpack(call('predict_graph',**parameters))
