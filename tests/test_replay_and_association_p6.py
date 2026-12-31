"""P6 tests for sensor replay readers and conservative measurement-to-track association."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ivis.association import ConservativeAssociator
from ivis.domain import (
    AssociationStatus,
    CalibrationError,
    CanonicalVehicleClass,
    Direction,
    MeasurementAssociator,
    SpeedMeasurement,
    SpeedProvider,
    SpeedSource,
    TrackObservation,
    ValidationError,
)
from ivis.speed import (
    FixedRadarReplayProvider,
    HandheldLidarReplayProvider,
    RoadPlaneCalibration,
)


def _track(
    track_id: int,
    t_s: float,
    bbox: tuple[float, float, float, float],
    ground_xy: tuple[float, float] | None = None,
) -> TrackObservation:
    if ground_xy is None:
        ground_xy = (0.5 * (bbox[0] + bbox[2]), bbox[3])
    return TrackObservation(
        session_id="sess-p6",
        track_id=track_id,
        frame_index=int(round(t_s * 25)),
        timestamp_seconds=t_s,
        canonical_vehicle_class=CanonicalVehicleClass.PASSENGER_CAR,
        bbox_xyxy=bbox,
        detection_confidence=0.9,
        ground_contact_point_xy=ground_xy,
    )


def _meas(
    mid: str = "SIM-LIDAR-001",
    *,
    video_time_ms: int = 1000,
    speed_kmh: float = 54.0,
    range_m: float | None = 10.0,
    direction: Direction | None = Direction.APPROACHING,
    target_lock: bool | None = True,
) -> SpeedMeasurement:
    return SpeedMeasurement(
        measurement_id=mid,
        timestamp_utc="2026-12-30T14:32:18.500Z",
        video_time_ms=video_time_ms,
        speed_kmh=speed_kmh,
        range_m=range_m,
        direction=direction,
        source_type=SpeedSource.HANDHELD_LIDAR_REPLAY,
        sensor_id="SIM-SENSOR-01",
        is_simulated=True,
        target_lock_status=target_lock,
    )


def test_replay_jsonl_and_csv_normalization_and_guards(tmp_path: Path) -> None:
    jsonl_file = tmp_path / "lidar.jsonl"
    rec = {
        "schema_version": "1.0",
        "measurement_id": "SIM-LIDAR-00012",
        "timestamp_utc": "2026-12-30T14:32:18.500Z",
        "speed_kmh": 68.4,
        "range_m": 35.2,
        "direction": "approaching",
        "sensor_quality": 0.96,
        "target_lock_status": True,
        "sensor_id": "SIM-SENSOR-01",
        "is_simulated": True,
    }
    jsonl_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    lidar = HandheldLidarReplayProvider(
        jsonl_file,
        video_start_utc="2026-12-30T14:32:17.500Z",
    )
    assert isinstance(lidar, SpeedProvider)
    items = lidar.get_measurements("sess-p6")
    assert len(items) == 1
    assert items[0].is_simulated is True
    assert items[0].source_type == SpeedSource.HANDHELD_LIDAR_REPLAY
    assert items[0].video_time_ms == 1000
    assert items[0].speed_kmh == pytest.approx(68.4)

    # CSV with m/s unit conversion
    csv_file = tmp_path / "radar.csv"
    csv_file.write_text(
        "schema_version,measurement_id,video_time_ms,speed,speed_unit,range_m,direction,"
        "sensor_id,is_simulated\n"
        "1.0,SIM-RADAR-1,2000,10.0,m/s,22.0,receding,SIM-RADAR-01,true\n",
        encoding="utf-8",
    )
    radar = FixedRadarReplayProvider(csv_file)
    ritems = radar.get_measurements("sess-p6")
    assert len(ritems) == 1
    assert ritems[0].speed_kmh == pytest.approx(36.0)
    assert ritems[0].is_simulated is True
    assert ritems[0].direction == Direction.RECEDING

    # Forbidden track_id in replay input must fail loudly
    bad_track = tmp_path / "bad_track.jsonl"
    bad_rec = dict(rec, track_id=7)
    bad_track.write_text(json.dumps(bad_rec) + "\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="track_id"):
        HandheldLidarReplayProvider(bad_track).get_measurements("sess-p6")

    # is_simulated=false must fail loudly
    bad_sim = tmp_path / "bad_sim.jsonl"
    bad_sim.write_text(json.dumps(dict(rec, is_simulated=False)) + "\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="simulated"):
        HandheldLidarReplayProvider(bad_sim).get_measurements("sess-p6")


def test_conservative_association_all_scenarios() -> None:
    assoc = ConservativeAssociator()
    assert isinstance(assoc, MeasurementAssociator)
    cal = {"aim_region_xyxy": (200.0, 200.0, 320.0, 320.0), "time_tolerance_ms": 200.0}

    # 1. Single target in aim region -> CONFIRMED
    t1 = _track(1, 1.0, (220.0, 220.0, 300.0, 300.0))
    res_one = assoc.associate(_meas(), [t1], cal)
    assert res_one.status == AssociationStatus.CONFIRMED
    assert res_one.selected_track_id == 1

    # 2. No target in aim region -> UNCONFIRMED
    t_out = _track(2, 1.0, (50.0, 50.0, 120.0, 120.0))
    res_none = assoc.associate(_meas(), [t_out], cal)
    assert res_none.status == AssociationStatus.UNCONFIRMED
    assert res_none.selected_track_id is None

    # 3. Two targets in aim region -> REVIEW_REQUIRED
    t3 = _track(3, 1.0, (240.0, 230.0, 310.0, 310.0))
    res_two = assoc.associate(_meas(), [t1, t3], cal)
    assert res_two.status == AssociationStatus.REVIEW_REQUIRED
    assert set(res_two.candidate_track_ids) == {1, 3}
    assert res_two.selected_track_id is None

    # 4. Timing offset outside tolerance -> UNCONFIRMED
    res_time = assoc.associate(_meas(video_time_ms=2000), [t1], cal)
    assert res_time.status == AssociationStatus.UNCONFIRMED

    # 5. target_lock_status=False -> UNCONFIRMED
    res_unlock = assoc.associate(_meas(target_lock=False), [t1], cal)
    assert res_unlock.status == AssociationStatus.UNCONFIRMED

    # 6. Direction mismatch -> UNCONFIRMED
    cal_dir = dict(cal, track_directions={1: Direction.RECEDING})
    res_dir = assoc.associate(_meas(direction=Direction.APPROACHING), [t1], cal_dir)
    assert res_dir.status == AssociationStatus.UNCONFIRMED

    # 7. Range mismatch using RoadPlaneCalibration -> UNCONFIRMED
    road_cal = RoadPlaneCalibration(
        "cal-p6",
        [(420, 200), (860, 200), (1100, 680), (180, 680)],
        [(0.0, 20.0), (4.0, 20.0), (4.0, 0.0), (0.0, 0.0)],
    )
    u, v = road_cal.world_to_image(2.0, 10.0)
    t_range = _track(1, 1.0, (u - 30, v - 60, u + 30, v), ground_xy=(u, v))
    cal_range = {
        "boresight_xy": (u, v),
        "boresight_radius_px": 40.0,
        "road_plane_calibration": road_cal,
        "range_tolerance_m": 2.0,
    }
    assert assoc.associate(_meas(range_m=10.2), [t_range], cal_range).status == (
        AssociationStatus.CONFIRMED
    )
    assert assoc.associate(_meas(range_m=25.0), [t_range], cal_range).status == (
        AssociationStatus.UNCONFIRMED
    )

    # 8. Invalid/missing calibration
    assert assoc.associate(_meas(), [t1], None).status == AssociationStatus.UNCONFIRMED
    with pytest.raises(CalibrationError):
        ConservativeAssociator(strict_calibration=True).associate(_meas(), [t1], None)
