from ._native import call

__all__ = ["class_map", "class_map_5_parts", "class_map_parts_headneck_muscles", "class_map_parts_mr", "commercial_models", "map_taskid_to_partname_ct", "map_taskid_to_partname_headneck_muscles", "map_taskid_to_partname_mr"]
_exports = call("catalog")
for _name in __all__:
    _value = _exports[_name]
    if _name.startswith("map_taskid"):
        _value = {int(k): v for k, v in _value.items()}
    elif _name.startswith("class_map"):
        _value = {task: {int(k): v for k, v in labels.items()} for task, labels in _value.items()}
    globals()[_name] = _value
# Preserve the alias identity in the original Python public contract.
class_map_5_parts["test"] = class_map["test"]
for _left, _right in [("body", "body_mr"), ("face", "face_mr"), ("tissue_types", "tissue_types_mr"), ("liver_segments", "liver_segments_mr"), ("thigh_shoulder_muscles", "thigh_shoulder_muscles_mr")]:
    class_map[_right] = class_map[_left]
del _exports, _name, _value, _left, _right
