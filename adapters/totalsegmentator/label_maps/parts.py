from ..map_to_binary import (class_map_5_parts, class_map_parts_mr, class_map_parts_headneck_muscles, map_taskid_to_partname_ct, map_taskid_to_partname_mr, map_taskid_to_partname_headneck_muscles)
from .._native import call, labels

def _select_labels(source_map, first_label, last_label):
    return {int(k): v for k, v in call("select_labels", mapping=labels(source_map), first=first_label, last=last_label).items()}
