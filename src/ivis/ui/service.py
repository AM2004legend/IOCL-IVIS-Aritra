"""Thin application service backing the local Streamlit dashboard (P8).

Keeps UI code decoupled from vendor detector/OCR internals and SQLite details.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ivis.domain.contracts import VehicleEvent
from ivis.domain.enums import AssociationStatus, ReviewStatus, SpeedSource
from ivis.events import EventService
from ivis.storage import LocalEvidenceStore, SQLiteEventRepository


@dataclass(frozen=True, slots=True)
class DashboardKPIs:
    """High-level summary counts for the active filtered event list."""

    total_events: int
    simulated_events: int
    pending_review: int
    confirmed_violations: int
    ambiguous_or_unconfirmed: int


class DashboardService:
    """Service layer called by `ivis.ui.app`."""

    def __init__(self, database_path: str | Path, evidence_dir: str | Path) -> None:
        self.repository = SQLiteEventRepository(database_path)
        self.evidence_store = LocalEvidenceStore(evidence_dir)
        self.event_service = EventService(self.repository, self.evidence_store)

    def list_sessions(self) -> list[str]:
        events = self.repository.list_events()
        return sorted({e.session_id for e in events})

    def query_events(
        self,
        *,
        session_id: str | None = None,
        speed_source: SpeedSource | None = None,
        review_status: ReviewStatus | None = None,
        simulated_only: bool = False,
    ) -> list[VehicleEvent]:
        events = self.repository.list_events(session_id=session_id)
        if speed_source is not None:
            events = [e for e in events if e.speed_source == speed_source]
        if review_status is not None:
            events = [e for e in events if e.review_status == review_status]
        if simulated_only:
            events = [e for e in events if e.is_simulated]
        return events

    @staticmethod
    def compute_kpis(events: list[VehicleEvent]) -> DashboardKPIs:
        return DashboardKPIs(
            total_events=len(events),
            simulated_events=sum(1 for e in events if e.is_simulated),
            pending_review=sum(1 for e in events if e.review_status == ReviewStatus.PENDING),
            confirmed_violations=sum(
                1
                for e in events
                if e.is_violation is True and e.association_status == AssociationStatus.CONFIRMED
            ),
            ambiguous_or_unconfirmed=sum(
                1
                for e in events
                if e.association_status
                in {AssociationStatus.REVIEW_REQUIRED, AssociationStatus.UNCONFIRMED}
            ),
        )

    def set_review_status(self, event_id: str, status: ReviewStatus) -> None:
        self.repository.update_review_status(event_id, status)

    def export_json(self, events: list[VehicleEvent], output_path: str | Path) -> Path:
        return EventService.export_json(events, output_path)

    def export_csv(self, events: list[VehicleEvent], output_path: str | Path) -> Path:
        return EventService.export_csv(events, output_path)

    @staticmethod
    def now_stamp() -> str:
        return datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
