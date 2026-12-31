"""Required module-boundary interfaces for IVIS V1.

Downstream code depends on these Protocols rather than concrete adapters so
models, speed providers, and storage backends can be swapped cleanly.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ivis.domain.contracts import (
    AssociationResult,
    Detection,
    FrameRecord,
    PlateDetectionResult,
    PlateObservation,
    SpeedMeasurement,
    TrackObservation,
    VehicleEvent,
)
from ivis.domain.enums import ReviewStatus


@runtime_checkable
class VideoSource(Protocol):
    """Decodes frames from a video source with trustworthy timestamps."""

    def iter_frames(self, session_id: str) -> Iterator[FrameRecord]:
        """Yield normalized FrameRecord items in deterministic frame order."""

    def get_metadata(self) -> dict[str, Any]:
        """Return clip metadata (resolution, codec, frame count estimate, duration)."""


@runtime_checkable
class VehicleDetector(Protocol):
    """Detects vehicles in a frame and returns canonical Detection objects."""

    @property
    def model_id(self) -> str:
        """Registry model identifier."""

    def detect(self, frame: FrameRecord) -> list[Detection]:
        """Run inference on a single frame and return normalized detections."""


@runtime_checkable
class VehicleTracker(Protocol):
    """Assigns session-scoped track IDs from ordered frame detections."""

    def reset(self, session_id: str) -> None:
        """Reset tracker state for a new processing session."""

    def update(
        self,
        session_id: str,
        frame_index: int,
        timestamp_seconds: float,
        detections: Sequence[Detection],
    ) -> list[TrackObservation]:
        """Consume detections for one frame and return active TrackObservation items."""


@runtime_checkable
class PlateDetector(Protocol):
    """Detects registration plates inside a frame or vehicle ROI."""

    @property
    def model_id(self) -> str:
        """Registry model identifier."""

    def detect(
        self,
        frame: FrameRecord,
        roi_xyxy: tuple[float, float, float, float] | None = None,
    ) -> list[PlateDetectionResult]:
        """Return normalized plate bounding boxes in source-frame coordinates."""


@runtime_checkable
class PlateOCR(Protocol):
    """Transcribes a cropped plate image while preserving raw OCR output."""

    @property
    def model_id(self) -> str:
        """Registry model identifier."""

    def read_crop(self, crop_image: Any) -> tuple[str, str, float | None]:
        """Return (raw_text, normalized_text, ocr_confidence_or_none)."""


@runtime_checkable
class SpeedProvider(Protocol):
    """Supplies normalized speed measurements from camera or sensor sources."""

    def get_measurements(
        self,
        session_id: str,
        tracks: Sequence[TrackObservation] | None = None,
    ) -> list[SpeedMeasurement]:
        """Return zero or more normalized SpeedMeasurement objects."""


@runtime_checkable
class MeasurementAssociator(Protocol):
    """Associates a SpeedMeasurement to tracked vehicles conservatively."""

    def associate(
        self,
        measurement: SpeedMeasurement,
        tracks: Sequence[TrackObservation],
        calibration: dict[str, Any] | None = None,
    ) -> AssociationResult:
        """Match measurement to track(s) using time and calibrated geometry."""


@runtime_checkable
class EventRepository(Protocol):
    """Persists and queries validated VehicleEvent records."""

    def save_event(self, event: VehicleEvent) -> None:
        """Persist a new validated VehicleEvent."""

    def get_event(self, event_id: str) -> VehicleEvent | None:
        """Fetch an event by ID, or None if missing."""

    def list_events(self, session_id: str | None = None) -> list[VehicleEvent]:
        """List stored events, optionally filtered by session_id."""

    def update_review_status(self, event_id: str, status: ReviewStatus) -> None:
        """Update human review state for an existing event."""


@runtime_checkable
class EvidenceStore(Protocol):
    """Stores immutable local evidence files without overwriting prior data."""

    def save_image(
        self,
        session_id: str,
        event_id: str,
        kind: str,
        image_bytes: bytes,
        ext: str = ".jpg",
    ) -> str:
        """Persist image bytes and return a unique relative path."""

    def resolve(self, relative_path: str) -> Path:
        """Resolve a stored relative path to an absolute local Path."""

    def exists(self, relative_path: str) -> bool:
        """Return True if the stored relative path exists on disk."""


__all__ = [
    "VideoSource",
    "VehicleDetector",
    "VehicleTracker",
    "PlateDetector",
    "PlateOCR",
    "SpeedProvider",
    "MeasurementAssociator",
    "EventRepository",
    "EvidenceStore",
    "PlateObservation",
]
