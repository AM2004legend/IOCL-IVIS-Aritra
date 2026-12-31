"""Event orchestration, validation, evidence checks, and JSON/CSV export (P7)."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from ivis.domain.contracts import AssociationResult, SpeedMeasurement, VehicleEvent
from ivis.domain.enums import (
    AssociationStatus,
    CanonicalVehicleClass,
    OperatingMode,
    ReviewStatus,
    SpeedSource,
)
from ivis.domain.exceptions import EvidenceError
from ivis.domain.interfaces import EventRepository, EvidenceStore


def evaluate_violation(
    speed_kmh: float | None,
    speed_limit_kmh: float | None,
    association_status: AssociationStatus,
) -> bool | None:
    """Apply conservative violation comparison rule (no invented grace margin).

    - Missing speed or speed limit -> `None`.
    - Exceeds limit but association is NOT `CONFIRMED` -> `None` (review required).
    - Otherwise -> `speed_kmh > speed_limit_kmh`.
    """
    if speed_kmh is None or speed_limit_kmh is None:
        return None
    if association_status != AssociationStatus.CONFIRMED:
        return None
    return bool(speed_kmh > speed_limit_kmh)


class EventService:
    """Validates and persists IVIS vehicle events and exports reports."""

    def __init__(self, repository: EventRepository, evidence_store: EvidenceStore) -> None:
        self.repository = repository
        self.evidence_store = evidence_store

    def _verify_evidence_refs(self, event: VehicleEvent) -> None:
        for label, rel_path in (
            ("evidence_vehicle_image", event.evidence_vehicle_image),
            ("evidence_plate_image", event.evidence_plate_image),
        ):
            if rel_path is not None and not self.evidence_store.exists(rel_path):
                raise EvidenceError(
                    f"Referenced {label} does not exist in evidence store: {rel_path!r}."
                )

    def build_and_record_event(
        self,
        *,
        event_id: str,
        session_id: str,
        operating_mode: OperatingMode,
        video_source_id: str,
        model_versions: dict[str, str],
        measurement: SpeedMeasurement | None = None,
        association: AssociationResult | None = None,
        track_id: int | str | None = None,
        vehicle_class: CanonicalVehicleClass | None = None,
        plate_text: str | None = None,
        plate_text_raw: str | None = None,
        plate_confidence: float | None = None,
        speed_limit_kmh: float | None = None,
        calibration_id: str | None = None,
        camera_id: str | None = None,
        site_id: str | None = None,
        zone_id: str | None = None,
        evidence_vehicle_image: str | None = None,
        evidence_plate_image: str | None = None,
        created_at: str | None = None,
    ) -> VehicleEvent:
        """Assemble, verify evidence, and persist a canonical `VehicleEvent`."""
        assoc_status = (
            association.status if association is not None else AssociationStatus.NOT_APPLICABLE
        )
        resolved_track = (
            association.selected_track_id
            if (association is not None and association.selected_track_id is not None)
            else track_id
        )
        speed_kmh = measurement.speed_kmh if measurement is not None else None
        speed_source = measurement.source_type if measurement is not None else SpeedSource.NONE
        is_simulated = measurement.is_simulated if measurement is not None else False
        is_violation = evaluate_violation(speed_kmh, speed_limit_kmh, assoc_status)

        if assoc_status in {AssociationStatus.REVIEW_REQUIRED, AssociationStatus.UNCONFIRMED}:
            review_status = ReviewStatus.PENDING
        elif is_violation is True:
            review_status = ReviewStatus.PENDING
        else:
            review_status = ReviewStatus.NOT_REQUIRED

        event = VehicleEvent(
            event_id=event_id,
            session_id=session_id,
            operating_mode=operating_mode,
            video_source_id=video_source_id,
            camera_id=camera_id,
            site_id=site_id,
            zone_id=zone_id,
            track_id=resolved_track,
            vehicle_class=vehicle_class,
            plate_text=plate_text,
            plate_text_raw=plate_text_raw,
            plate_confidence=plate_confidence,
            speed_kmh=speed_kmh,
            speed_source=speed_source,
            speed_uncertainty_kmh=(
                measurement.speed_uncertainty_kmh if measurement is not None else None
            ),
            speed_limit_kmh=speed_limit_kmh,
            is_violation=is_violation,
            is_simulated=is_simulated,
            direction=measurement.direction if measurement is not None else None,
            measurement_timestamp=measurement.timestamp_utc if measurement is not None else None,
            video_time_ms=measurement.video_time_ms if measurement is not None else None,
            calibration_id=calibration_id,
            sensor_id=measurement.sensor_id if measurement is not None else None,
            sensor_measurement_id=measurement.measurement_id if measurement is not None else None,
            association_status=assoc_status,
            evidence_vehicle_image=evidence_vehicle_image,
            evidence_plate_image=evidence_plate_image,
            review_status=review_status,
            model_versions=dict(model_versions),
            created_at=created_at or datetime.now(UTC).isoformat(),
        )
        self._verify_evidence_refs(event)
        self.repository.save_event(event)
        return event

    @staticmethod
    def export_json(events: Sequence[VehicleEvent], output_path: str | Path) -> Path:
        """Export events to a JSON array file preserving `is_simulated` and raw OCR."""
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = [event.to_dict() for event in events]
        dest.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return dest

    @staticmethod
    def export_csv(events: Sequence[VehicleEvent], output_path: str | Path) -> Path:
        """Export events to CSV preserving `is_simulated`, source, and review state."""
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not events:
            dest.write_text("", encoding="utf-8")
            return dest
        rows = [event.to_dict() for event in events]
        fieldnames = list(rows[0].keys())
        with dest.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return dest
