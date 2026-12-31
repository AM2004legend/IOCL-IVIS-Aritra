"""Canonical typed data contracts exchanged across IVIS V1 modules.

All vendor-specific outputs must be translated into these types at adapter
boundaries. Pure stdlib dataclasses keep the domain layer dependency-free.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

from ivis.domain.enums import (
    AssociationStatus,
    CanonicalVehicleClass,
    Direction,
    OperatingMode,
    ReviewStatus,
    SpeedSource,
)
from ivis.domain.exceptions import ValidationError

UNKNOWN_PLATE = "UNKNOWN"

_SIMULATED_SPEED_SOURCES = frozenset(
    {SpeedSource.FIXED_RADAR_REPLAY, SpeedSource.HANDHELD_LIDAR_REPLAY}
)


def _require_non_empty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{field_name} must be a non-empty string.")


def _require_finite(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValidationError(f"{field_name} must be a finite number, got {value!r}.")


def _require_probability(value: float | None, field_name: str) -> None:
    if value is None:
        return
    _require_finite(value, field_name)
    if not (0.0 <= float(value) <= 1.0):
        raise ValidationError(f"{field_name} must be within [0.0, 1.0], got {value!r}.")


def _validate_bbox_xyxy(bbox: tuple[float, float, float, float], field_name: str) -> None:
    if len(bbox) != 4:
        raise ValidationError(f"{field_name} must have 4 coordinates (x1, y1, x2, y2).")
    x1, y1, x2, y2 = bbox
    for coord_name, coord_val in zip(("x1", "y1", "x2", "y2"), bbox, strict=True):
        _require_finite(coord_val, f"{field_name}.{coord_name}")
    if x2 < x1 or y2 < y1:
        raise ValidationError(
            f"{field_name} must satisfy x2 >= x1 and y2 >= y1, got {bbox!r}."
        )


def _json_default(value: Any) -> Any:
    if hasattr(value, "value"):
        return value.value
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def _serialize_dataclass(instance: Any, exclude: set[str] | None = None) -> dict[str, Any]:
    raw = asdict(instance)
    if exclude:
        for key in exclude:
            raw.pop(key, None)
    return {k: (v.value if hasattr(v, "value") else v) for k, v in raw.items()}


@dataclass(frozen=True, slots=True)
class IVISSession:
    """Processing session metadata scoped to one recorded video clip."""

    session_id: str
    video_source_id: str
    operating_mode: OperatingMode
    created_at: str
    camera_id: str | None = None
    site_id: str | None = None
    zone_id: str | None = None
    calibration_id: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.session_id, "session_id")
        _require_non_empty(self.video_source_id, "video_source_id")
        _require_non_empty(self.created_at, "created_at")

    def to_dict(self) -> dict[str, Any]:
        return _serialize_dataclass(self)


@dataclass(frozen=True, slots=True)
class FrameRecord:
    """Decoded video frame carrying trustworthy PTS and time-base metadata.

    `image_bgr` is runtime-only (a NumPy ndarray when produced by PyAV/OpenCV)
    and is intentionally excluded from serialization.
    """

    session_id: str
    frame_index: int
    pts: int | None
    time_base_num: int | None
    time_base_den: int | None
    timestamp_seconds: float | None
    image_bgr: Any = field(default=None, repr=False, compare=False)
    timestamp_is_fallback: bool = False

    def __post_init__(self) -> None:
        _require_non_empty(self.session_id, "session_id")
        if self.frame_index < 0:
            raise ValidationError(f"frame_index must be >= 0, got {self.frame_index}.")
        if self.time_base_den is not None and self.time_base_den <= 0:
            raise ValidationError(f"time_base_den must be > 0, got {self.time_base_den}.")
        if self.timestamp_seconds is not None:
            _require_finite(self.timestamp_seconds, "timestamp_seconds")
            if self.timestamp_seconds < 0.0:
                raise ValidationError(
                    f"timestamp_seconds must be >= 0.0, got {self.timestamp_seconds}."
                )

    @property
    def is_valid_for_calibrated_speed(self) -> bool:
        """True only when frame carries native PTS, valid time base, and no fallback."""
        return (
            not self.timestamp_is_fallback
            and self.pts is not None
            and self.time_base_num is not None
            and self.time_base_den is not None
            and self.timestamp_seconds is not None
        )

    def to_dict(self) -> dict[str, Any]:
        return _serialize_dataclass(self, exclude={"image_bgr"})


@dataclass(frozen=True, slots=True)
class Detection:
    """Normalized vehicle detection in source-frame pixel coordinates."""

    frame_index: int
    timestamp_seconds: float
    class_id: int
    class_name_raw: str
    canonical_vehicle_class: CanonicalVehicleClass
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValidationError(f"frame_index must be >= 0, got {self.frame_index}.")
        _require_finite(self.timestamp_seconds, "timestamp_seconds")
        if self.class_id < 0:
            raise ValidationError(f"class_id must be >= 0, got {self.class_id}.")
        _require_non_empty(self.class_name_raw, "class_name_raw")
        _require_probability(self.confidence, "confidence")
        _validate_bbox_xyxy(self.bbox_xyxy, "bbox_xyxy")

    def to_dict(self) -> dict[str, Any]:
        data = _serialize_dataclass(self)
        data["bbox_xyxy"] = list(self.bbox_xyxy)
        return data


@dataclass(frozen=True, slots=True)
class TrackObservation:
    """Single-frame observation belonging to a session-scoped vehicle track."""

    session_id: str
    track_id: int | str
    frame_index: int
    timestamp_seconds: float
    canonical_vehicle_class: CanonicalVehicleClass
    bbox_xyxy: tuple[float, float, float, float]
    detection_confidence: float
    ground_contact_point_xy: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.session_id, "session_id")
        if isinstance(self.track_id, str):
            _require_non_empty(self.track_id, "track_id")
        elif isinstance(self.track_id, bool) or self.track_id < 0:
            raise ValidationError(f"track_id must be non-negative, got {self.track_id!r}.")
        if self.frame_index < 0:
            raise ValidationError(f"frame_index must be >= 0, got {self.frame_index}.")
        _require_finite(self.timestamp_seconds, "timestamp_seconds")
        _validate_bbox_xyxy(self.bbox_xyxy, "bbox_xyxy")
        _require_probability(self.detection_confidence, "detection_confidence")
        if self.ground_contact_point_xy is not None:
            if len(self.ground_contact_point_xy) != 2:
                raise ValidationError("ground_contact_point_xy must have 2 coordinates (x, y).")
            _require_finite(self.ground_contact_point_xy[0], "ground_contact_point_xy.x")
            _require_finite(self.ground_contact_point_xy[1], "ground_contact_point_xy.y")

    def to_dict(self) -> dict[str, Any]:
        data = _serialize_dataclass(self)
        data["bbox_xyxy"] = list(self.bbox_xyxy)
        if self.ground_contact_point_xy is not None:
            data["ground_contact_point_xy"] = list(self.ground_contact_point_xy)
        return data


@dataclass(frozen=True, slots=True)
class PlateDetectionResult:
    """Normalized output of a plate detector before OCR."""

    frame_index: int
    timestamp_seconds: float
    bbox_xyxy: tuple[float, float, float, float]
    detector_confidence: float
    model_id: str

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValidationError(f"frame_index must be >= 0, got {self.frame_index}.")
        _require_finite(self.timestamp_seconds, "timestamp_seconds")
        _validate_bbox_xyxy(self.bbox_xyxy, "bbox_xyxy")
        _require_probability(self.detector_confidence, "detector_confidence")
        _require_non_empty(self.model_id, "model_id")

    def to_dict(self) -> dict[str, Any]:
        data = _serialize_dataclass(self)
        data["bbox_xyxy"] = list(self.bbox_xyxy)
        return data


@dataclass(frozen=True, slots=True)
class PlateObservation:
    """OCR observation on a single plate crop, preserving raw model output."""

    session_id: str
    track_id: int | str
    frame_index: int
    crop_id: str
    crop_path: str
    detector_confidence: float
    ocr_model_id: str
    raw_text: str
    normalized_text: str
    timestamp_seconds: float
    ocr_confidence: float | None = None
    bbox_in_vehicle_or_frame: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.session_id, "session_id")
        _require_non_empty(self.crop_id, "crop_id")
        _require_non_empty(self.crop_path, "crop_path")
        _require_non_empty(self.ocr_model_id, "ocr_model_id")
        if self.frame_index < 0:
            raise ValidationError(f"frame_index must be >= 0, got {self.frame_index}.")
        _require_probability(self.detector_confidence, "detector_confidence")
        _require_probability(self.ocr_confidence, "ocr_confidence")
        _require_finite(self.timestamp_seconds, "timestamp_seconds")
        if self.bbox_in_vehicle_or_frame is not None:
            _validate_bbox_xyxy(self.bbox_in_vehicle_or_frame, "bbox_in_vehicle_or_frame")

    def to_dict(self) -> dict[str, Any]:
        data = _serialize_dataclass(self)
        if self.bbox_in_vehicle_or_frame is not None:
            data["bbox_in_vehicle_or_frame"] = list(self.bbox_in_vehicle_or_frame)
        return data


@dataclass(frozen=True, slots=True)
class SpeedMeasurement:
    """Normalized speed measurement from camera estimation or sensor replay.

    All speeds are in km/h and distances/ranges in metres.
    """

    measurement_id: str
    speed_kmh: float
    source_type: SpeedSource
    is_simulated: bool
    timestamp_utc: str | None = None
    video_time_ms: int | None = None
    range_m: float | None = None
    direction: Direction | None = None
    sensor_id: str | None = None
    quality: float | None = None
    speed_uncertainty_kmh: float | None = None
    target_lock_status: bool | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.measurement_id, "measurement_id")
        _require_finite(self.speed_kmh, "speed_kmh")
        if self.speed_kmh < 0.0:
            raise ValidationError(f"speed_kmh must be >= 0.0, got {self.speed_kmh}.")
        if self.range_m is not None:
            _require_finite(self.range_m, "range_m")
            if self.range_m < 0.0:
                raise ValidationError(f"range_m must be >= 0.0, got {self.range_m}.")
        if self.speed_uncertainty_kmh is not None:
            _require_finite(self.speed_uncertainty_kmh, "speed_uncertainty_kmh")
            if self.speed_uncertainty_kmh < 0.0:
                raise ValidationError(
                    f"speed_uncertainty_kmh must be >= 0.0, got {self.speed_uncertainty_kmh}."
                )
        if self.source_type == SpeedSource.NONE:
            raise ValidationError("SpeedMeasurement.source_type cannot be NONE.")
        if self.source_type in _SIMULATED_SPEED_SOURCES and not self.is_simulated:
            raise ValidationError(
                f"Replay speed source {self.source_type.value} MUST have is_simulated=True."
            )
        if self.timestamp_utc is None and self.video_time_ms is None:
            raise ValidationError(
                "SpeedMeasurement requires at least one of timestamp_utc or video_time_ms."
            )

    def to_dict(self) -> dict[str, Any]:
        return _serialize_dataclass(self)


@dataclass(frozen=True, slots=True)
class AssociationResult:
    """Output of matching one SpeedMeasurement to tracked vehicles."""

    measurement_id: str
    status: AssociationStatus
    candidate_track_ids: tuple[int | str, ...]
    reason: str
    selected_track_id: int | str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.measurement_id, "measurement_id")
        _require_non_empty(self.reason, "reason")
        if self.status == AssociationStatus.CONFIRMED:
            if len(self.candidate_track_ids) != 1 or self.selected_track_id is None:
                raise ValidationError(
                    "CONFIRMED association must have exactly one candidate and a selected_track_id."
                )
            if self.selected_track_id != self.candidate_track_ids[0]:
                raise ValidationError(
                    "selected_track_id must match the single candidate_track_id."
                )
        elif self.selected_track_id is not None:
            raise ValidationError(
                f"selected_track_id must be None when status is {self.status.value}."
            )

    def to_dict(self) -> dict[str, Any]:
        data = _serialize_dataclass(self)
        data["candidate_track_ids"] = list(self.candidate_track_ids)
        return data


@dataclass(frozen=True, slots=True)
class VehicleEvent:
    """Persistent event record matching docs/DATA_CONTRACTS.md (SQLite schema)."""

    event_id: str
    session_id: str
    operating_mode: OperatingMode
    video_source_id: str
    speed_source: SpeedSource
    is_simulated: bool
    association_status: AssociationStatus
    review_status: ReviewStatus
    model_versions: dict[str, str]
    created_at: str
    camera_id: str | None = None
    site_id: str | None = None
    zone_id: str | None = None
    track_id: int | str | None = None
    vehicle_class: CanonicalVehicleClass | None = None
    plate_text: str | None = None
    plate_text_raw: str | None = None
    plate_confidence: float | None = None
    speed_kmh: float | None = None
    speed_uncertainty_kmh: float | None = None
    speed_limit_kmh: float | None = None
    is_violation: bool | None = None
    direction: Direction | None = None
    measurement_timestamp: str | None = None
    video_time_ms: int | None = None
    calibration_id: str | None = None
    sensor_id: str | None = None
    sensor_measurement_id: str | None = None
    evidence_vehicle_image: str | None = None
    evidence_plate_image: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.event_id, "event_id")
        _require_non_empty(self.session_id, "session_id")
        _require_non_empty(self.video_source_id, "video_source_id")
        _require_non_empty(self.created_at, "created_at")
        _require_probability(self.plate_confidence, "plate_confidence")
        if self.speed_kmh is not None:
            _require_finite(self.speed_kmh, "speed_kmh")
            if self.speed_kmh < 0.0:
                raise ValidationError(f"speed_kmh must be >= 0.0, got {self.speed_kmh}.")
        if self.speed_limit_kmh is not None:
            _require_finite(self.speed_limit_kmh, "speed_limit_kmh")
            if self.speed_limit_kmh <= 0.0:
                raise ValidationError(
                    f"speed_limit_kmh must be > 0.0, got {self.speed_limit_kmh}."
                )
        if self.speed_uncertainty_kmh is not None:
            _require_finite(self.speed_uncertainty_kmh, "speed_uncertainty_kmh")
            if self.speed_uncertainty_kmh < 0.0:
                raise ValidationError(
                    f"speed_uncertainty_kmh must be >= 0.0, got {self.speed_uncertainty_kmh}."
                )
        if self.speed_source in _SIMULATED_SPEED_SOURCES and not self.is_simulated:
            raise ValidationError(
                f"Replay speed source {self.speed_source.value} MUST preserve is_simulated=True."
            )
        if (
            self.speed_kmh is None or self.speed_limit_kmh is None
        ) and self.is_violation is not None:
            raise ValidationError(
                "is_violation must be None when speed_kmh or speed_limit_kmh is missing."
            )
        if (
            self.is_violation is True
            and self.association_status != AssociationStatus.CONFIRMED
        ):
            raise ValidationError(
                "is_violation cannot be True unless association_status is CONFIRMED."
            )

    @property
    def model_versions_json(self) -> str:
        return json.dumps(self.model_versions, sort_keys=True)

    def to_dict(self) -> dict[str, Any]:
        data = _serialize_dataclass(self)
        data["model_versions_json"] = self.model_versions_json
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=_json_default, sort_keys=True)
