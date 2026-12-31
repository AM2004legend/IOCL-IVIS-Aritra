"""P5 tests for road-plane homography calibration and experimental static-camera speed."""

from __future__ import annotations

import numpy as np
import pytest

from ivis.domain import (
    CalibrationError,
    CanonicalVehicleClass,
    Direction,
    SpeedProvider,
    SpeedSource,
    TrackObservation,
)
from ivis.speed import (
    MPS_TO_KMH,
    RoadPlaneCalibration,
    StaticVideoSpeedProvider,
    estimate_gate_speed_kmh,
)


def _synthetic_calibration() -> RoadPlaneCalibration:
    # Perspective trapezoid in image space mapped to a 4m x 20m road rectangle
    img_pts = [(420, 200), (860, 200), (1100, 680), (180, 680)]
    world_pts = [(0.0, 20.0), (4.0, 20.0), (4.0, 0.0), (0.0, 0.0)]
    # Held-out validation points generated from the same ground-truth homography
    base = RoadPlaneCalibration("tmp", img_pts, world_pts)
    val_world = [(2.0, 10.0), (1.0, 15.0), (3.0, 5.0)]
    val_img = [base.world_to_image(x, y) for x, y in val_world]
    return RoadPlaneCalibration(
        "cal-synth-01",
        img_pts,
        world_pts,
        validation_image_points_xy=val_img,
        validation_world_points_xy_m=val_world,
        approaching_direction_xy=(0.0, -1.0),
    )


def _obs_from_world(
    cal: RoadPlaneCalibration,
    track_id: int,
    t: float,
    x_m: float,
    y_m: float,
    *,
    frame_idx: int,
    include_contact: bool = True,
) -> TrackObservation:
    u, v = cal.world_to_image(x_m, y_m)
    return TrackObservation(
        session_id="sess-speed",
        track_id=track_id,
        frame_index=frame_idx,
        timestamp_seconds=t,
        canonical_vehicle_class=CanonicalVehicleClass.PASSENGER_CAR,
        bbox_xyxy=(u - 30.0, v - 60.0, u + 30.0, v),
        detection_confidence=0.9,
        ground_contact_point_xy=(u, v) if include_contact else None,
    )


def test_homography_roundtrip_and_heldout_validation() -> None:
    cal = _synthetic_calibration()
    assert cal.reprojection.train_max_m < 1e-4
    assert cal.reprojection.val_max_m is not None and cal.reprojection.val_max_m < 1e-4

    px, py = cal.world_to_image(2.5, 12.0)
    wx, wy = cal.image_to_world(px, py)
    assert np.allclose([wx, wy], [2.5, 12.0], atol=1e-4)


def test_invalid_calibration_rejected() -> None:
    with pytest.raises(CalibrationError, match="at least 4"):
        RoadPlaneCalibration("bad-3", [(0, 0), (1, 0), (1, 1)], [(0, 0), (1, 0), (1, 1)])

    with pytest.raises(CalibrationError, match="collinear"):
        RoadPlaneCalibration(
            "bad-collinear",
            [(0, 0), (10, 0), (20, 0), (30, 0)],
            [(0, 0), (1, 0), (2, 0), (3, 0)],
        )

    with pytest.raises(CalibrationError, match="requires a valid"):
        StaticVideoSpeedProvider(None)


def test_known_speed_approaching_receding_and_outlier_robustness() -> None:
    cal = _synthetic_calibration()
    provider = StaticVideoSpeedProvider(cal, min_observations=3, min_duration_seconds=0.2)
    assert isinstance(provider, SpeedProvider)

    # Track 1: approaching at exactly 10.0 m/s (36.0 km/h) along -Y
    obs_approaching = [
        _obs_from_world(cal, 1, f * 0.1, 2.0, 20.0 - f * 1.0, frame_idx=f) for f in range(8)
    ]
    # Inject one wild outlier jump at frame 4
    obs_approaching[4] = _obs_from_world(cal, 1, 0.4, 2.0, 2.0, frame_idx=4)

    # Track 2: receding at exactly 5.0 m/s (18.0 km/h) along +Y
    obs_receding = [
        _obs_from_world(cal, 2, f * 0.1, 2.5, 2.0 + f * 0.5, frame_idx=f) for f in range(8)
    ]

    # Track 3: missing ground_contact_point_xy -> MUST be skipped (never bbox centre!)
    obs_no_contact = [
        _obs_from_world(cal, 3, f * 0.1, 1.0, 10.0 - f * 1.0, frame_idx=f, include_contact=False)
        for f in range(8)
    ]

    all_obs = obs_approaching + obs_receding + obs_no_contact
    results = provider.get_measurements("sess-speed", all_obs)
    assert len(results) == 2
    by_id = {m.measurement_id: m for m in results}

    m1 = by_id["CAM-sess-speed-T1"]
    assert m1.source_type == SpeedSource.STATIC_HOMOGRAPHY
    assert m1.is_simulated is False
    assert m1.direction == Direction.APPROACHING
    assert m1.speed_kmh == pytest.approx(10.0 * MPS_TO_KMH, abs=0.5)

    m2 = by_id["CAM-sess-speed-T2"]
    assert m2.direction == Direction.RECEDING
    assert m2.speed_kmh == pytest.approx(5.0 * MPS_TO_KMH, abs=0.5)


def test_virtual_gate_cross_check_and_short_track_skipped() -> None:
    assert estimate_gate_speed_kmh(1.0, 2.0, 10.0) == pytest.approx(36.0)
    with pytest.raises(ValueError, match="elapsed time"):
        estimate_gate_speed_kmh(2.0, 2.0, 10.0)

    cal = _synthetic_calibration()
    provider = StaticVideoSpeedProvider(cal, min_observations=3, min_duration_seconds=0.5)
    short = [_obs_from_world(cal, 9, 0.0, 2.0, 10.0, frame_idx=0)]
    assert provider.get_measurements("sess-speed", short) == []
