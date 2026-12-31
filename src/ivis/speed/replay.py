"""Simulated CSV/JSONL sensor replay providers for IVIS V1.

Both `FixedRadarReplayProvider` and `HandheldLidarReplayProvider`:
- Require explicit `schema_version == "1.0"`.
- Normalize speeds into `km/h` and ranges into metres.
- Forbid any `track_id` column/field in replay input (association must be computed).
- Enforce `is_simulated=True` on every emitted `SpeedMeasurement`.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from ivis.domain.contracts import SpeedMeasurement, TrackObservation
from ivis.domain.enums import Direction, SpeedSource
from ivis.domain.exceptions import ValidationError

SUPPORTED_SCHEMA_VERSION = "1.0"
_SPEED_TO_KMH = {
    "km/h": 1.0,
    "kmh": 1.0,
    "kph": 1.0,
    "m/s": 3.6,
    "mps": 3.6,
    "mph": 1.609344,
}


def _parse_iso_utc(value: str) -> datetime:
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        raise ValidationError(f"Timestamp must include timezone/UTC offset: {value!r}.")
    return dt


def _parse_bool(value: Any, field_name: str) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in {"true", "1", "yes"}:
        return True
    if lowered in {"false", "0", "no"}:
        return False
    raise ValidationError(f"Invalid boolean for {field_name}: {value!r}.")


def _parse_float(value: Any, field_name: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Invalid numeric value for {field_name}: {value!r}.") from exc


def _normalize_direction(value: Any) -> Direction | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        return Direction(str(value).strip().lower())
    except ValueError as exc:
        raise ValidationError(f"Invalid direction value: {value!r}.") from exc


def _load_raw_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise ValidationError(f"Replay file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict):
                raise ValidationError("Each JSONL replay line must be a JSON object.")
            records.append(item)
        return records
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    raise ValidationError(f"Unsupported replay file format {suffix!r}; expected .csv or .jsonl.")


class _BaseReplayProvider:
    """Shared CSV/JSONL normalization logic for simulated sensor replay."""

    source_type: SpeedSource

    def __init__(
        self,
        path: str | Path,
        *,
        video_start_utc: str | None = None,
        time_offset_ms: int = 0,
        default_speed_unit: str = "km/h",
    ) -> None:
        self.path = Path(path)
        self.video_start_dt = _parse_iso_utc(video_start_utc) if video_start_utc else None
        self.time_offset_ms = int(time_offset_ms)
        unit_key = default_speed_unit.strip().lower()
        if unit_key not in _SPEED_TO_KMH:
            raise ValidationError(f"Unsupported speed unit {default_speed_unit!r}.")
        self.default_speed_unit = unit_key

    def _to_video_time_ms(self, raw: dict[str, Any]) -> int | None:
        if raw.get("video_time_ms") not in (None, ""):
            val = _parse_float(raw["video_time_ms"], "video_time_ms")
            return int(round(val)) + self.time_offset_ms if val is not None else None
        ts_utc = raw.get("timestamp_utc")
        if ts_utc and self.video_start_dt is not None:
            dt = _parse_iso_utc(str(ts_utc))
            return int(round((dt - self.video_start_dt).total_seconds() * 1000.0)) + (
                self.time_offset_ms
            )
        return None

    def _normalize_record(self, raw: dict[str, Any]) -> SpeedMeasurement:
        if "track_id" in raw and raw["track_id"] not in (None, ""):
            raise ValidationError(
                "Simulated replay input must NOT contain `track_id` as a pre-matched answer."
            )
        schema_ver = str(raw.get("schema_version", "")).strip()
        if schema_ver != SUPPORTED_SCHEMA_VERSION:
            raise ValidationError(
                f"Unsupported replay schema_version {schema_ver!r}; "
                f"expected {SUPPORTED_SCHEMA_VERSION!r}."
            )
        sim_flag = _parse_bool(raw.get("is_simulated"), "is_simulated")
        if sim_flag is False:
            raise ValidationError(
                "Replay sensor data MUST remain simulated (is_simulated cannot be false)."
            )

        speed_val = _parse_float(raw.get("speed_kmh"), "speed_kmh")
        if speed_val is None and raw.get("speed") not in (None, ""):
            raw_speed = _parse_float(raw.get("speed"), "speed")
            unit_key = str(raw.get("speed_unit", self.default_speed_unit)).strip().lower()
            if unit_key not in _SPEED_TO_KMH:
                raise ValidationError(f"Unsupported speed_unit {unit_key!r}.")
            speed_val = raw_speed * _SPEED_TO_KMH[unit_key] if raw_speed is not None else None
        if speed_val is None:
            raise ValidationError("Replay record missing speed_kmh (or speed + speed_unit).")

        ts_utc = str(raw["timestamp_utc"]).strip() if raw.get("timestamp_utc") else None
        video_time_ms = self._to_video_time_ms(raw)

        return SpeedMeasurement(
            measurement_id=str(raw["measurement_id"]).strip(),
            timestamp_utc=ts_utc,
            video_time_ms=video_time_ms,
            speed_kmh=round(float(speed_val), 3),
            range_m=_parse_float(raw.get("range_m"), "range_m"),
            direction=_normalize_direction(raw.get("direction")),
            source_type=self.source_type,
            sensor_id=str(raw["sensor_id"]).strip() if raw.get("sensor_id") else None,
            quality=_parse_float(raw.get("sensor_quality"), "sensor_quality"),
            speed_uncertainty_kmh=_parse_float(
                raw.get("speed_uncertainty_kmh"), "speed_uncertainty_kmh"
            ),
            is_simulated=True,
            target_lock_status=_parse_bool(raw.get("target_lock_status"), "target_lock_status"),
        )

    def get_measurements(
        self,
        session_id: str,
        tracks: Sequence[TrackObservation] | None = None,
    ) -> list[SpeedMeasurement]:
        """Load and normalize all simulated measurements from the replay file."""
        del session_id, tracks  # replay files are independent of IVIS track IDs
        return [self._normalize_record(rec) for rec in _load_raw_records(self.path)]


class FixedRadarReplayProvider(_BaseReplayProvider):
    """Reads simulated fixed-radar measurements from CSV/JSONL."""

    source_type = SpeedSource.FIXED_RADAR_REPLAY


class HandheldLidarReplayProvider(_BaseReplayProvider):
    """Reads simulated handheld-LiDAR measurements from CSV/JSONL."""

    source_type = SpeedSource.HANDHELD_LIDAR_REPLAY
