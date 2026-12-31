"""Vehicle perception module (P2: UVH-26 DAMO-YOLO-T adapter and class map)."""

from ivis.perception.class_map import (
    UVH26_TO_CANONICAL,
    build_verified_class_map,
    load_class_names,
    map_uvh26_class,
)
from ivis.perception.damo_yolo_adapter import (
    DEFAULT_INFER_SIZE,
    DEFAULT_MODEL_ID,
    DamoyoloUVH26Detector,
    compute_sha256,
)

__all__ = [
    "DEFAULT_INFER_SIZE",
    "DEFAULT_MODEL_ID",
    "UVH26_TO_CANONICAL",
    "DamoyoloUVH26Detector",
    "build_verified_class_map",
    "compute_sha256",
    "load_class_names",
    "map_uvh26_class",
]
