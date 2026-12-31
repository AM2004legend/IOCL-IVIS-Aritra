"""SQLite repository and schema migrations for IVIS V1 events."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from ivis.domain.contracts import IVISSession, VehicleEvent
from ivis.domain.enums import (
    AssociationStatus,
    CanonicalVehicleClass,
    Direction,
    OperatingMode,
    ReviewStatus,
    SpeedSource,
)
from ivis.domain.exceptions import StorageError

SCHEMA_VERSION_1 = 1

_MIGRATION_V1 = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    video_source_id TEXT NOT NULL,
    operating_mode TEXT NOT NULL CHECK (operating_mode IN (
        'STATIC_CAMERA', 'DYNAMIC_HANDHELD_REPLAY'
    )),
    camera_id TEXT,
    site_id TEXT,
    zone_id TEXT,
    calibration_id TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vehicle_events (
    event_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE RESTRICT,
    operating_mode TEXT NOT NULL CHECK (operating_mode IN (
        'STATIC_CAMERA', 'DYNAMIC_HANDHELD_REPLAY'
    )),
    video_source_id TEXT NOT NULL,
    camera_id TEXT,
    site_id TEXT,
    zone_id TEXT,
    track_id TEXT,
    vehicle_class TEXT,
    plate_text TEXT,
    plate_text_raw TEXT,
    plate_confidence REAL,
    speed_kmh REAL,
    speed_source TEXT NOT NULL CHECK (speed_source IN (
        'STATIC_HOMOGRAPHY', 'STATIC_GATE', 'FIXED_RADAR_REPLAY',
        'HANDHELD_LIDAR_REPLAY', 'PHYSICAL_SENSOR', 'NONE'
    )),
    speed_uncertainty_kmh REAL,
    speed_limit_kmh REAL,
    is_violation INTEGER,
    is_simulated INTEGER NOT NULL CHECK (is_simulated IN (0, 1)),
    direction TEXT,
    measurement_timestamp TEXT,
    video_time_ms INTEGER,
    calibration_id TEXT,
    sensor_id TEXT,
    sensor_measurement_id TEXT,
    association_status TEXT NOT NULL CHECK (association_status IN (
        'CONFIRMED', 'REVIEW_REQUIRED', 'UNCONFIRMED', 'NOT_APPLICABLE'
    )),
    evidence_vehicle_image TEXT,
    evidence_plate_image TEXT,
    review_status TEXT NOT NULL CHECK (review_status IN (
        'PENDING', 'ACCEPTED', 'REJECTED', 'NOT_REQUIRED'
    )),
    model_versions_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    CHECK (
        speed_source NOT IN ('FIXED_RADAR_REPLAY', 'HANDHELD_LIDAR_REPLAY')
        OR is_simulated = 1
    )
);

CREATE INDEX IF NOT EXISTS idx_events_session_id ON vehicle_events(session_id);
CREATE INDEX IF NOT EXISTS idx_events_review_status ON vehicle_events(review_status);
CREATE INDEX IF NOT EXISTS idx_events_speed_source ON vehicle_events(speed_source);
"""


class SQLiteEventRepository:
    """SQLite-backed `EventRepository` with foreign keys and CHECK constraints."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.migrate()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.database_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def migrate(self) -> int:
        """Create/migrate schema idempotently and return active schema version."""
        with self._connect() as conn:
            conn.executescript(_MIGRATION_V1)
            row = conn.execute(
                "SELECT MAX(version) AS v FROM schema_migrations;"
            ).fetchone()
            current = int(row["v"]) if row and row["v"] is not None else 0
            if current < SCHEMA_VERSION_1:
                conn.execute(
                    "INSERT INTO schema_migrations (version) VALUES (?);",
                    (SCHEMA_VERSION_1,),
                )
                current = SCHEMA_VERSION_1
            conn.commit()
            return current

    def save_session(self, session: IVISSession) -> None:
        """Persist a processing session record (required before its events)."""
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, video_source_id, operating_mode,
                        camera_id, site_id, zone_id, calibration_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        session.session_id,
                        session.video_source_id,
                        session.operating_mode.value,
                        session.camera_id,
                        session.site_id,
                        session.zone_id,
                        session.calibration_id,
                        session.created_at,
                    ),
                )
                conn.commit()
        except sqlite3.IntegrityError as exc:
            raise StorageError(f"Failed to save session {session.session_id!r}: {exc}") from exc

    def _row_to_event(self, row: sqlite3.Row) -> VehicleEvent:
        track_raw = row["track_id"]
        track_val: int | str | None
        if track_raw is None:
            track_val = None
        else:
            try:
                track_val = int(track_raw)
            except ValueError:
                track_val = str(track_raw)

        return VehicleEvent(
            event_id=row["event_id"],
            session_id=row["session_id"],
            operating_mode=OperatingMode(row["operating_mode"]),
            video_source_id=row["video_source_id"],
            camera_id=row["camera_id"],
            site_id=row["site_id"],
            zone_id=row["zone_id"],
            track_id=track_val,
            vehicle_class=(
                CanonicalVehicleClass(row["vehicle_class"]) if row["vehicle_class"] else None
            ),
            plate_text=row["plate_text"],
            plate_text_raw=row["plate_text_raw"],
            plate_confidence=row["plate_confidence"],
            speed_kmh=row["speed_kmh"],
            speed_source=SpeedSource(row["speed_source"]),
            speed_uncertainty_kmh=row["speed_uncertainty_kmh"],
            speed_limit_kmh=row["speed_limit_kmh"],
            is_violation=(
                bool(row["is_violation"]) if row["is_violation"] is not None else None
            ),
            is_simulated=bool(row["is_simulated"]),
            direction=Direction(row["direction"]) if row["direction"] else None,
            measurement_timestamp=row["measurement_timestamp"],
            video_time_ms=row["video_time_ms"],
            calibration_id=row["calibration_id"],
            sensor_id=row["sensor_id"],
            sensor_measurement_id=row["sensor_measurement_id"],
            association_status=AssociationStatus(row["association_status"]),
            evidence_vehicle_image=row["evidence_vehicle_image"],
            evidence_plate_image=row["evidence_plate_image"],
            review_status=ReviewStatus(row["review_status"]),
            model_versions=json.loads(row["model_versions_json"]),
            created_at=row["created_at"],
        )

    def save_event(self, event: VehicleEvent) -> None:
        """Persist a validated VehicleEvent, rejecting duplicate IDs and orphans."""
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO vehicle_events (
                        event_id, session_id, operating_mode, video_source_id,
                        camera_id, site_id, zone_id, track_id, vehicle_class,
                        plate_text, plate_text_raw, plate_confidence,
                        speed_kmh, speed_source, speed_uncertainty_kmh, speed_limit_kmh,
                        is_violation, is_simulated, direction, measurement_timestamp,
                        video_time_ms, calibration_id, sensor_id, sensor_measurement_id,
                        association_status, evidence_vehicle_image, evidence_plate_image,
                        review_status, model_versions_json, created_at
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    );
                    """,
                    (
                        event.event_id,
                        event.session_id,
                        event.operating_mode.value,
                        event.video_source_id,
                        event.camera_id,
                        event.site_id,
                        event.zone_id,
                        str(event.track_id) if event.track_id is not None else None,
                        event.vehicle_class.value if event.vehicle_class else None,
                        event.plate_text,
                        event.plate_text_raw,
                        event.plate_confidence,
                        event.speed_kmh,
                        event.speed_source.value,
                        event.speed_uncertainty_kmh,
                        event.speed_limit_kmh,
                        int(event.is_violation) if event.is_violation is not None else None,
                        int(event.is_simulated),
                        event.direction.value if event.direction else None,
                        event.measurement_timestamp,
                        event.video_time_ms,
                        event.calibration_id,
                        event.sensor_id,
                        event.sensor_measurement_id,
                        event.association_status.value,
                        event.evidence_vehicle_image,
                        event.evidence_plate_image,
                        event.review_status.value,
                        event.model_versions_json,
                        event.created_at,
                    ),
                )
                conn.commit()
        except sqlite3.IntegrityError as exc:
            raise StorageError(f"Failed to persist event {event.event_id!r}: {exc}") from exc

    def get_event(self, event_id: str) -> VehicleEvent | None:
        """Fetch an event by ID, or None if not found."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM vehicle_events WHERE event_id = ?;",
                (event_id,),
            ).fetchone()
        return self._row_to_event(row) if row is not None else None

    def list_events(self, session_id: str | None = None) -> list[VehicleEvent]:
        """List stored events ordered by created_at and event_id."""
        with self._connect() as conn:
            if session_id is None:
                rows = conn.execute(
                    "SELECT * FROM vehicle_events ORDER BY created_at, event_id;"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM vehicle_events WHERE session_id = ? "
                    "ORDER BY created_at, event_id;",
                    (session_id,),
                ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def update_review_status(self, event_id: str, status: ReviewStatus) -> None:
        """Update human review status for an existing event."""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE vehicle_events SET review_status = ? WHERE event_id = ?;",
                (status.value, event_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                raise StorageError(f"Event {event_id!r} not found for review update.")
