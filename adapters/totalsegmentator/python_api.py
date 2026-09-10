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
    *, native_model_directory=None):
    """Return a nibabel Nifti1Image produced by Swift, using an explicitly exported bundle.

    This does not auto-download/convert TotalSegmentator weights. Select device='cpu'.
    Unsupported non-default flags raise before running native inference.
    """
    model=native_model_directory or os.environ.get('TS_SWIFT_MODEL_DIR')
    if not model:
        raise UnsupportedOperation('Full TotalSegmentator task orchestration requires an exported native model bundle. '
            'Set native_model_directory or TS_SWIFT_MODEL_DIR. No original Python backend will be invoked.')
    unsupported={
        'nora_tag':nora_tag not in ('None',None), 'preview':preview,'radiomics':radiomics,
        'crop_path':crop_path is not None,'body_seg':body_seg,'force_split':force_split,
        'output_type':output_type!='nifti','test':test!=0,'license_number':license_number is not None,
        'v1_order':v1_order,'roi_subset_robust':roi_subset_robust is not None,
        'remove_small_blobs':remove_small_blobs,'statistics_normalized_intensities':statistics_normalized_intensities,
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
    args={'model_directory':str(model),'task':task,'ml':bool(ml),'fast':bool(fast),'fastest':bool(fastest),
          'statistics':bool(statistics),'exclude_border':bool(statistics_exclude_masks_at_border),
          'statistics_metric':stats_aggregation,'device':'cpu'}
    if isinstance(input,(str,Path)): args['input']=str(input)
    elif isinstance(input,nib.Nifti1Image): args.update(image_args(input))
    else: raise TypeError('input must be a NIfTI path or nibabel.Nifti1Image')
    if roi_subset is not None: args['roi_subset']=list(roi_subset)
    if output is not None and not skip_saving: args['output']=str(output)
    if not quiet:
        warnings.warn('Experimental native CPU backend: exported-model inference, not full TotalSegmentator parity. '
                      'Thread-count arguments are compatibility hints; this reference executor is serial.',RuntimeWarning,stacklevel=2)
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
