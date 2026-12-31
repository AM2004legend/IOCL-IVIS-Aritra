"""P0 tests for canonical domain contracts and validation rules."""

from __future__ import annotations

import json

import pytest

from ivis.domain import (
    AssociationResult,
    AssociationStatus,
    CanonicalVehicleClass,
    Detection,
    Direction,
    FrameRecord,
    OperatingMode,
    PlateObservation,
    ReviewStatus,
    SpeedMeasurement,
    SpeedSource,
    TrackObservation,
    ValidationError,
    VehicleEvent,
)


def test_frame_record_serialization_excludes_image() -> None:
    frame = FrameRecord(
        session_id="sess-001",
        frame_index=0,
        pts=1000,
        time_base_num=1,
        time_base_den=1000,
        timestamp_seconds=1.0,
        image_bgr=[[0, 1, 2]],
    )
    assert frame.is_valid_for_calibrated_speed is True
    data = frame.to_dict()
    assert "image_bgr" not in data
    assert data["timestamp_seconds"] == 1.0


def test_frame_record_fallback_invalid_for_speed() -> None:
    frame = FrameRecord(
        session_id="sess-001",
        frame_index=1,
        pts=None,
        time_base_num=None,
        time_base_den=None,
        timestamp_seconds=0.04,
        timestamp_is_fallback=True,
    )
    assert frame.is_valid_for_calibrated_speed is False


def test_detection_and_track_validation() -> None:
    det = Detection(
        frame_index=2,
        timestamp_seconds=0.08,
        class_id=0,
        class_name_raw="Hatchback",
        canonical_vehicle_class=CanonicalVehicleClass.PASSENGER_CAR,
        confidence=0.87,
        bbox_xyxy=(10.0, 20.0, 110.0, 90.0),
    )
    assert det.to_dict()["bbox_xyxy"] == [10.0, 20.0, 110.0, 90.0]

    with pytest.raises(ValidationError, match="x2 >= x1"):
        Detection(
            frame_index=2,
            timestamp_seconds=0.08,
            class_id=0,
            class_name_raw="Hatchback",
            canonical_vehicle_class=CanonicalVehicleClass.PASSENGER_CAR,
            confidence=0.87,
            bbox_xyxy=(110.0, 20.0, 10.0, 90.0),
        )

    track = TrackObservation(
        session_id="sess-001",
        track_id=7,
        frame_index=2,
        timestamp_seconds=0.08,
        canonical_vehicle_class=CanonicalVehicleClass.PASSENGER_CAR,
        bbox_xyxy=(10.0, 20.0, 110.0, 90.0),
        detection_confidence=0.87,
        ground_contact_point_xy=(60.0, 90.0),
    )
    assert track.to_dict()["ground_contact_point_xy"] == [60.0, 90.0]


def test_plate_observation_preserves_raw_text() -> None:
    obs = PlateObservation(
        session_id="sess-001",
        track_id=7,
        frame_index=2,
        crop_id="crop-001",
        crop_path="data/evidence/crop-001.jpg",
        detector_confidence=0.91,
        ocr_model_id="ocr.awiros.anpr_ocr.v1",
        raw_text="WB 02 AB 1234 ",
        normalized_text="WB02AB1234",
        timestamp_seconds=0.08,
        ocr_confidence=None,
    )
    data = obs.to_dict()
    assert data["raw_text"] == "WB 02 AB 1234 "
    assert data["normalized_text"] == "WB02AB1234"
    assert data["ocr_confidence"] is None


def test_replay_speed_measurement_requires_simulated_flag() -> None:
    with pytest.raises(ValidationError, match="is_simulated=True"):
        SpeedMeasurement(
            measurement_id="SIM-LIDAR-0001",
            speed_kmh=42.5,
            source_type=SpeedSource.HANDHELD_LIDAR_REPLAY,
            is_simulated=False,
            timestamp_utc="2026-12-30T14:32:18.500Z",
        )

    valid = SpeedMeasurement(
        measurement_id="SIM-LIDAR-0001",
        speed_kmh=42.5,
        source_type=SpeedSource.HANDHELD_LIDAR_REPLAY,
        is_simulated=True,
        timestamp_utc="2026-12-30T14:32:18.500Z",
        range_m=35.2,
        direction=Direction.APPROACHING,
        target_lock_status=True,
    )
    assert valid.to_dict()["is_simulated"] is True


def test_association_result_enforces_conservative_selection() -> None:
    confirmed = AssociationResult(
        measurement_id="M1",
        status=AssociationStatus.CONFIRMED,
        candidate_track_ids=(7,),
        selected_track_id=7,
        reason="Single track inside calibrated aim region within time tolerance.",
    )
    assert confirmed.selected_track_id == 7

    with pytest.raises(ValidationError, match="selected_track_id must be None"):
        AssociationResult(
            measurement_id="M2",
            status=AssociationStatus.REVIEW_REQUIRED,
            candidate_track_ids=(7, 8),
            selected_track_id=7,
            reason="Two tracks inside aim region.",
        )


def test_vehicle_event_json_serialization_and_guards() -> None:
    event = VehicleEvent(
        event_id="evt-001",
        session_id="sess-001",
        operating_mode=OperatingMode.STATIC_CAMERA,
        video_source_id="clip-001",
        speed_source=SpeedSource.FIXED_RADAR_REPLAY,
        is_simulated=True,
        association_status=AssociationStatus.CONFIRMED,
        review_status=ReviewStatus.PENDING,
        model_versions={"vehicle_detector": "candidate"},
        created_at="2026-12-31T10:30:00Z",
        speed_kmh=45.0,
        speed_limit_kmh=40.0,
        is_violation=True,
    )
    payload = json.loads(event.to_json())
    assert payload["is_simulated"] is True
    assert payload["speed_source"] == "FIXED_RADAR_REPLAY"
    assert payload["is_violation"] is True
    assert json.loads(payload["model_versions_json"]) == {"vehicle_detector": "candidate"}

    with pytest.raises(ValidationError, match="cannot be True unless association_status"):
        VehicleEvent(
            event_id="evt-002",
            session_id="sess-001",
            operating_mode=OperatingMode.STATIC_CAMERA,
            video_source_id="clip-001",
            speed_source=SpeedSource.FIXED_RADAR_REPLAY,
            is_simulated=True,
            association_status=AssociationStatus.REVIEW_REQUIRED,
            review_status=ReviewStatus.PENDING,
            model_versions={},
            created_at="2026-12-31T10:30:00Z",
            speed_kmh=45.0,
            speed_limit_kmh=40.0,
            is_violation=True,
        )
