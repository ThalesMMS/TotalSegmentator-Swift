from ._native import UnsupportedOperation, call, pack, unpack

def totalsegmentator(*args, **kwargs):
    raise UnsupportedOperation(
        "Full TotalSegmentator task orchestration is not implemented. The Swift frozen-network executor "
        "must not be presented as a clinically equivalent TotalSegmentator pipeline. "
        "No original Python backend will be invoked."
    )

def predict_preprocessed(data_ncdhw, model_directory, patch_size=None, mirror_axes=(), gaussian=True):
    """Explicit lower-level API: data must already satisfy the model's preprocessing contract."""
    parameters = {"data":pack(data_ncdhw), "model_directory":str(model_directory)}
    if patch_size is not None:
        parameters.update(patch_size=list(patch_size), mirror_axes=list(mirror_axes), gaussian=bool(gaussian))
    return unpack(call("predict_graph", **parameters))
