"""P3 tests for ByteTrack tracking scenarios, contract rules, and debug overlay."""

from __future__ import annotations

import numpy as np
import pytest

from ivis.domain import CanonicalVehicleClass, Detection, ValidationError, VehicleTracker
from ivis.tracking import (
    ByteTrackTracker,
    compute_id_switches_and_fragmentations,
    compute_iou_matrix,
    draw_tracks,
    summarize_tracks,
)


def _det(
    frame_idx: int,
    t: float,
    x1: float,
    y1: float,
    w: float,
    h: float,
    *,
    conf: float = 0.85,
    cls: CanonicalVehicleClass = CanonicalVehicleClass.PASSENGER_CAR,
    raw: str = "Sedan",
    cid: int = 1,
) -> Detection:
    return Detection(
        frame_index=frame_idx,
        timestamp_seconds=t,
        class_id=cid,
        class_name_raw=raw,
        canonical_vehicle_class=cls,
        confidence=conf,
        bbox_xyxy=(x1, y1, x1 + w, y1 + h),
    )


def test_iou_matrix_basic() -> None:
    iou = compute_iou_matrix([(0, 0, 10, 10)], [(0, 0, 10, 10), (5, 0, 15, 10), (20, 20, 30, 30)])
    assert iou.shape == (1, 3)
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == pytest.approx(50.0 / 150.0)
    assert iou[0, 2] == pytest.approx(0.0)


def test_single_vehicle_stable_id_and_ground_contact() -> None:
    tracker = ByteTrackTracker()
    assert isinstance(tracker, VehicleTracker)

    ids = []
    for f in range(10):
        obs = tracker.update(
            "sess-single", f, f * 0.04, [_det(f, f * 0.04, 100 + f * 8, 200, 80, 50)]
        )
        assert len(obs) == 1
        ids.append(obs[0].track_id)
        x1, _, x2, y2 = obs[0].bbox_xyxy
        assert obs[0].ground_contact_point_xy == pytest.approx((0.5 * (x1 + x2), y2))
    assert len(set(ids)) == 1
    assert ids[0] == 1


def test_low_confidence_and_short_occlusion_recovery() -> None:
    tracker = ByteTrackTracker(track_high_thresh=0.5, track_low_thresh=0.1, track_buffer=5)
    # Frame 0–2: normal high-confidence moving car
    for f in range(3):
        obs = tracker.update("sess-occ", f, f * 0.04, [_det(f, f * 0.04, 100 + f * 5, 200, 80, 50)])
        assert obs[0].track_id == 1

    # Frame 3: low-confidence drop (recovered by ByteTrack Stage 2)
    obs3 = tracker.update("sess-occ", 3, 0.12, [_det(3, 0.12, 115, 200, 80, 50, conf=0.25)])
    assert len(obs3) == 1
    assert obs3[0].track_id == 1

    # Frame 4–5: complete occlusion (empty detections)
    assert tracker.update("sess-occ", 4, 0.16, []) == []
    assert tracker.update("sess-occ", 5, 0.20, []) == []

    # Frame 6: reappears near Kalman-predicted position -> same track ID
    obs6 = tracker.update("sess-occ", 6, 0.24, [_det(6, 0.24, 130, 200, 80, 50, conf=0.9)])
    assert len(obs6) == 1
    assert obs6[0].track_id == 1


def test_crossing_paths_no_duplicate_ids_and_metrics() -> None:
    tracker = ByteTrackTracker()
    all_obs = []
    gt_maps = []
    for f in range(12):
        car_x = 100.0 + f * 12.0
        truck_x = 232.0 - f * 12.0
        dets = [
            _det(f, f * 0.04, car_x, 200, 70, 45, cls=CanonicalVehicleClass.PASSENGER_CAR),
            _det(
                f,
                f * 0.04,
                truck_x,
                205,
                80,
                50,
                cls=CanonicalVehicleClass.TRUCK,
                raw="Truck",
                cid=5,
            ),
        ]
        obs = tracker.update("sess-cross", f, f * 0.04, dets)
        frame_ids = [o.track_id for o in obs]
        # No duplicate track IDs within a frame
        assert len(frame_ids) == len(set(frame_ids))
        all_obs.extend(obs)
        # Map by closest detection x1 for diagnostic metric test
        by_car = min(obs, key=lambda o: abs(o.bbox_xyxy[0] - car_x))
        by_truck = min(obs, key=lambda o: abs(o.bbox_xyxy[0] - truck_x))
        gt_maps.append({"gt_car": by_car.track_id, "gt_truck": by_truck.track_id})

    summary = summarize_tracks(all_obs, gt_maps)
    assert summary.unique_track_ids == 2
    assert summary.total_observations == 24
    id_switches, frags = compute_id_switches_and_fragmentations(gt_maps)
    assert id_switches == 0
    assert frags == 0


def test_multiple_classes_empty_and_session_reset() -> None:
    tracker = ByteTrackTracker()
    assert tracker.update("sess-a", 0, 0.0, []) == []
    obs_a = tracker.update(
        "sess-a",
        1,
        0.04,
        [
            _det(1, 0.04, 10, 10, 60, 40, cls=CanonicalVehicleClass.PASSENGER_CAR),
            _det(
                1,
                0.04,
                200,
                10,
                40,
                60,
                cls=CanonicalVehicleClass.TWO_WHEELER,
                raw="Two-wheeler",
                cid=7,
            ),
        ],
    )
    assert {o.track_id for o in obs_a} == {1, 2}

    # Changing session without reset fails loudly
    with pytest.raises(ValidationError, match="Call reset"):
        tracker.update("sess-b", 0, 0.0, [])

    # Non-monotonic timestamp fails loudly
    with pytest.raises(ValidationError, match="monotonic timestamp"):
        tracker.update("sess-a", 2, 0.01, [])

    # After reset, IDs start fresh at 1
    tracker.reset("sess-b")
    obs_b = tracker.update("sess-b", 0, 0.0, [_det(0, 0.0, 50, 50, 60, 40)])
    assert len(obs_b) == 1
    assert obs_b[0].track_id == 1


def test_draw_tracks_overlay_returns_annotated_copy() -> None:
    tracker = ByteTrackTracker()
    obs = tracker.update("sess-viz", 0, 0.0, [_det(0, 0.0, 40, 50, 80, 50)])
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    trails: dict[int | str, list[tuple[int, int]]] = {}
    annotated = draw_tracks(frame, obs, trails=trails)
    assert annotated.shape == frame.shape
    assert annotated.dtype == frame.dtype
    assert np.array_equal(frame, np.zeros_like(frame))  # original unmodified
    assert np.any(annotated > 0)
    assert 1 in trails and len(trails[1]) == 1
