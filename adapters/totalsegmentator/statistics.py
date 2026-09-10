from pathlib import Path
import json
from .map_to_binary import class_map
from ._native import call, pack, labels, image_args, UnsupportedOperation

def touches_border(mask):
    return call("touches_border", data=pack(mask))

def get_basic_statistics(seg, ct_file, file_out=None, quiet=False, task="total", exclude_masks_at_border=True,
                         roi_subset=None, metric="mean", normalized_intensities=False):
    import nibabel as nib
    image = nib.load(ct_file) if isinstance(ct_file, (Path,str)) else ct_file
    mapping = class_map[task]
    if roi_subset is not None:
        mapping = {k:v for k,v in mapping.items() if v in roi_subset}
    result = call("statistics", **image_args(image), segmentation=pack(seg), mapping=labels(mapping),
                  exclude_border=bool(exclude_masks_at_border), metric=metric, normalize=bool(normalized_intensities))
    if file_out is None:
        return result
    Path(file_out).write_text(json.dumps(result, indent=4))

def get_radiomics_features(*args, **kwargs):
    raise UnsupportedOperation("PyRadiomics feature equivalence is not implemented")
