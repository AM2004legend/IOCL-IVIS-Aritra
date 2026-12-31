"""P2 tests for UVH-26 class mapping and DAMO-YOLO-T CPU vehicle detector."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ivis.domain import CanonicalVehicleClass, FrameRecord, ModelError, VehicleDetector
from ivis.perception import (
    DamoyoloUVH26Detector,
    build_verified_class_map,
    compute_sha256,
    load_class_names,
    map_uvh26_class,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = REPO_ROOT / "weights" / "uvh26_damo_yolo_t"
DAMO_SRC_DIR = REPO_ROOT / "weights" / "damo_yolo_src"
CKPT_PATH = WEIGHTS_DIR / "UVH-26-MV-DAMO-YOLO-T.pth"
CLASSES_PATH = WEIGHTS_DIR / "uvh_classes.txt"
EXPECTED_CKPT_SHA256 = "751776e35dbd1f2ff61241910aaa70b8afee79751b3473275bdfc221ab23f5c6"


def test_uvh26_class_map_all_14_classes() -> None:
    if not CLASSES_PATH.exists():
        pytest.skip("Pinned uvh_classes.txt not present locally.")
    names = load_class_names(CLASSES_PATH)
    assert len(names) == 14
    verified = build_verified_class_map(names)
    assert len(verified) == 14
    assert verified[0] == (0, "Hatchback", CanonicalVehicleClass.PASSENGER_CAR)
    assert verified[4] == (4, "Bus", CanonicalVehicleClass.BUS)
    assert verified[5] == (5, "Truck", CanonicalVehicleClass.TRUCK)
    assert verified[6] == (6, "Three-wheeler", CanonicalVehicleClass.THREE_WHEELER)
    assert verified[7] == (7, "Two-wheeler", CanonicalVehicleClass.TWO_WHEELER)
    assert verified[8] == (8, "LCV", CanonicalVehicleClass.LIGHT_COMMERCIAL)
    assert verified[13] == (13, "Others", CanonicalVehicleClass.OTHER_VEHICLE)


def test_unmapped_class_raises_model_error() -> None:
    with pytest.raises(ModelError, match="Unmapped UVH-26 class label"):
        map_uvh26_class("Spaceship")


def test_real_checkpoint_sha256_and_cpu_smoke_inference() -> None:
    if not (CKPT_PATH.exists() and CLASSES_PATH.exists() and DAMO_SRC_DIR.exists()):
        pytest.skip("Pinned UVH-26 DAMO-YOLO-T files not present locally.")

    assert compute_sha256(CKPT_PATH) == EXPECTED_CKPT_SHA256

    detector = DamoyoloUVH26Detector(
        checkpoint_path=CKPT_PATH,
        class_labels_path=CLASSES_PATH,
        damo_source_dir=DAMO_SRC_DIR,
        expected_sha256=EXPECTED_CKPT_SHA256,
        conf_threshold=0.25,
    )
    assert isinstance(detector, VehicleDetector)
    assert detector.model_id == "vehicle.damo_yolo_t.uvh26.mv.v1"

    blank = np.full((360, 640, 3), 127, dtype=np.uint8)
    frame = FrameRecord(
        session_id="sess-p2-smoke",
        frame_index=0,
        pts=0,
        time_base_num=1,
        time_base_den=1000,
        timestamp_seconds=0.0,
        image_bgr=blank,
    )
    dets_a = detector.detect(frame)
    dets_b = detector.detect(frame)
    assert isinstance(dets_a, list)
    # Deterministic output on identical input
    assert [d.to_dict() for d in dets_a] == [d.to_dict() for d in dets_b]

    for det in dets_a:
        x1, y1, x2, y2 = det.bbox_xyxy
        assert 0.0 <= x1 < x2 <= 640.0
        assert 0.0 <= y1 < y2 <= 360.0
        assert 0.25 <= det.confidence <= 1.0
        assert 0 <= det.class_id < 14
        assert isinstance(det.canonical_vehicle_class, CanonicalVehicleClass)
