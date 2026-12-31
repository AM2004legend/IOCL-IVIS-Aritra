"""P7 tests for SQLite migrations, EvidenceStore, EventService, and exports."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from ivis.domain import (
    AssociationResult,
    AssociationStatus,
    CanonicalVehicleClass,
    Direction,
    EventRepository,
    EvidenceError,
    EvidenceStore,
    IVISSession,
    OperatingMode,
    ReviewStatus,
    SpeedMeasurement,
    SpeedSource,
    StorageError,
)
from ivis.events import EventService, evaluate_violation
from ivis.storage import SCHEMA_VERSION_1, LocalEvidenceStore, SQLiteEventRepository


def _setup(tmp_path: Path) -> tuple[SQLiteEventRepository, LocalEvidenceStore, EventService]:
    repo = SQLiteEventRepository(tmp_path / "ivis.db")
    store = LocalEvidenceStore(tmp_path / "evidence")
    svc = EventService(repo, store)
    repo.save_session(
        IVISSession(
            session_id="sess-p7",
            video_source_id="clip-001",
            operating_mode=OperatingMode.STATIC_CAMERA,
            created_at="2026-12-31T10:50:00Z",
        )
    )
    return repo, store, svc


def test_evidence_store_immutability_and_traversal_guards(tmp_path: Path) -> None:
    store = LocalEvidenceStore(tmp_path / "evidence")
    assert isinstance(store, EvidenceStore)

    rel = store.save_image("sess-p7", "evt-1", "vehicle", b"fake-jpeg-bytes")
    assert store.exists(rel) is True
    assert store.resolve(rel).is_file() is True

    # Identical overwrite refused
    with pytest.raises(EvidenceError, match="overwrite"):
        store.save_image("sess-p7", "evt-1", "vehicle", b"fake-jpeg-bytes")

    # Traversal rejected
    with pytest.raises(EvidenceError, match="Invalid relative"):
        store.resolve("../secret.txt")
    with pytest.raises(EvidenceError, match="Unsafe"):
        store.save_image("../escape", "evt-1", "vehicle", b"x")


def test_sqlite_migrations_crud_orphan_and_duplicate_guards(tmp_path: Path) -> None:
    repo, store, svc = _setup(tmp_path)
    assert isinstance(repo, EventRepository)
    assert repo.migrate() == SCHEMA_VERSION_1

    veh_rel = store.save_image("sess-p7", "evt-1", "vehicle", b"veh-bytes")
    plate_rel = store.save_image("sess-p7", "evt-1", "plate", b"plate-bytes")

    meas = SpeedMeasurement(
        measurement_id="SIM-RADAR-1",
        speed_kmh=52.0,
        source_type=SpeedSource.FIXED_RADAR_REPLAY,
        is_simulated=True,
        timestamp_utc="2026-12-31T10:50:01Z",
        video_time_ms=1000,
        direction=Direction.APPROACHING,
        sensor_id="SIM-01",
    )
    assoc = AssociationResult(
        measurement_id="SIM-RADAR-1",
        status=AssociationStatus.CONFIRMED,
        candidate_track_ids=(3,),
        selected_track_id=3,
        reason="Single candidate in aim region.",
    )
    event = svc.build_and_record_event(
        event_id="evt-1",
        session_id="sess-p7",
        operating_mode=OperatingMode.STATIC_CAMERA,
        video_source_id="clip-001",
        model_versions={"vehicle_detector": "vehicle.damo_yolo_t.uvh26.mv.v1"},
        measurement=meas,
        association=assoc,
        vehicle_class=CanonicalVehicleClass.TRUCK,
        plate_text="WB02AB1234",
        plate_text_raw="WB 02 AB 1234",
        plate_confidence=0.91,
        speed_limit_kmh=40.0,
        evidence_vehicle_image=veh_rel,
        evidence_plate_image=plate_rel,
    )
    assert event.is_simulated is True
    assert event.is_violation is True
    assert event.review_status == ReviewStatus.PENDING

    fetched = repo.get_event("evt-1")
    assert fetched is not None
    assert fetched.plate_text_raw == "WB 02 AB 1234"
    assert fetched.is_simulated is True
    assert fetched.speed_source == SpeedSource.FIXED_RADAR_REPLAY

    # Duplicate event_id rejected
    with pytest.raises(StorageError):
        repo.save_event(event)

    # Orphan event referencing unknown session rejected (FK constraint)
    with pytest.raises(StorageError):
        svc.build_and_record_event(
            event_id="evt-orphan",
            session_id="sess-missing",
            operating_mode=OperatingMode.STATIC_CAMERA,
            video_source_id="clip-x",
            model_versions={},
        )

    # Missing evidence file rejected
    with pytest.raises(EvidenceError, match="does not exist"):
        svc.build_and_record_event(
            event_id="evt-missing-ev",
            session_id="sess-p7",
            operating_mode=OperatingMode.STATIC_CAMERA,
            video_source_id="clip-001",
            model_versions={},
            evidence_vehicle_image="sess-p7/does_not_exist.jpg",
        )

    # Update review status
    repo.update_review_status("evt-1", ReviewStatus.ACCEPTED)
    updated = repo.get_event("evt-1")
    assert updated is not None and updated.review_status == ReviewStatus.ACCEPTED

    # JSON & CSV exports preserve is_simulated & raw OCR
    all_events = repo.list_events("sess-p7")
    json_path = EventService.export_json(all_events, tmp_path / "out.json")
    csv_path = EventService.export_csv(all_events, tmp_path / "out.csv")

    jdata = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(jdata) == 1
    assert jdata[0]["is_simulated"] is True
    assert jdata[0]["plate_text_raw"] == "WB 02 AB 1234"

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["is_simulated"] == "True"
    assert rows[0]["speed_source"] == "FIXED_RADAR_REPLAY"


def test_evaluate_violation_rule() -> None:
    assert evaluate_violation(None, 40.0, AssociationStatus.CONFIRMED) is None
    assert evaluate_violation(50.0, None, AssociationStatus.CONFIRMED) is None
    assert evaluate_violation(50.0, 40.0, AssociationStatus.REVIEW_REQUIRED) is None
    assert evaluate_violation(50.0, 40.0, AssociationStatus.CONFIRMED) is True
    assert evaluate_violation(35.0, 40.0, AssociationStatus.CONFIRMED) is False
