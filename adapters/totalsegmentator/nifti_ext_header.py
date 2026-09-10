"""NIfTI-object representation adapters. Label XML and file I/O execute in Swift."""
import base64
from pathlib import Path
import numpy as np
from ._native import call, image_args, image_result, labels, UnsupportedOperation


def add_label_map_to_nifti(img_in, label_map):
    import nibabel as nib
    if label_map is None:
        # Historical automatic naming; unique-value extraction is a representation operation.
        label_map={i+1:f'L{v}' for i,v in enumerate(np.unique(img_in.get_fdata())[1:])}
    elif not isinstance(label_map,dict):
        label_map={i+1:name for i,name in enumerate(label_map)}
    xml=base64.b64decode(call('label_xml',mapping=labels(label_map)))
    img_in.header.extensions.append(nib.nifti1.Nifti1Extension(0,xml))
    return img_in


def load_multilabel_nifti(img_path):
    if isinstance(img_path,(str,Path)):
        result=call('read_nifti',path=str(img_path))
        mapping={int(k):v for k,v in result['mapping'].items()}
        return add_label_map_to_nifti(image_result(result),mapping),mapping
    for extension in img_path.header.extensions:
        content=extension.get_content()
        if b'CaretExtension' in content:
            result=call('parse_label_xml',base64=base64.b64encode(content).decode())
            return img_path,{int(k):v for k,v in result.items()}
    raise ValueError('NIfTI image has no Caret label extension')


def save_multilabel_nifti(img, output_path, label_map, nora_project=None):
    if nora_project is not None:
        raise UnsupportedOperation('Nora integration is not implemented; no shell command will be executed')
    img=add_label_map_to_nifti(img,label_map)
    _,mapping=load_multilabel_nifti(img)
    dtype=np.asarray(img.dataobj).dtype.name
    call('write_nifti',path=str(output_path),mapping=labels(mapping),dtype=dtype,**image_args(img))
