"""Local Streamlit prototype dashboard for IVIS V1 (P8).

Run locally:
    .\.venv\Scripts\streamlit.exe run src/ivis/ui/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from ivis.domain.enums import ReviewStatus, SpeedSource
from ivis.ui.service import DashboardService


def _event_to_row(event) -> dict[str, object]:
    return {
        "event_id": event.event_id,
        "session_id": event.session_id,
        "track_id": event.track_id,
        "vehicle_class": event.vehicle_class.value if event.vehicle_class else "unknown",
        "plate_text": event.plate_text or "UNKNOWN",
        "plate_raw": event.plate_text_raw or "",
        "speed_kmh": event.speed_kmh,
        "speed_source": event.speed_source.value,
        "data_origin": "SIMULATED" if event.is_simulated else "NON_SIMULATED",
        "association": event.association_status.value,
        "violation": event.is_violation,
        "review": event.review_status.value,
    }


def main() -> None:
    st.set_page_config(page_title="IVIS V1 — Prototype Dashboard", layout="wide")
    st.title("IVIS — Industrial Vehicle Intelligence System (V1 Prototype)")
    st.warning(
        "Prototype only — NOT enforcement-grade or certified. "
        "Any radar/LiDAR replay reading is clearly marked SIMULATED."
    )

    with st.sidebar:
        st.header("Local Storage & Filters")
        db_path = st.text_input("SQLite database path", value="data/ivis.db")
        evidence_dir = st.text_input("Evidence directory", value="data/evidence")

    try:
        service = DashboardService(Path(db_path), Path(evidence_dir))
    except Exception as exc:
        st.error(f"Failed to open local storage: {exc}")
        return

    sessions = service.list_sessions()
    with st.sidebar:
        session_choice = st.selectbox("Session", options=["ALL", *sessions], index=0)
        source_choice = st.selectbox(
            "Speed source",
            options=["ALL", *[s.value for s in SpeedSource]],
            index=0,
        )
        review_choice = st.selectbox(
            "Review status",
            options=["ALL", *[r.value for r in ReviewStatus]],
            index=0,
        )
        simulated_only = st.checkbox("Show simulated replay events only", value=False)

    events = service.query_events(
        session_id=None if session_choice == "ALL" else session_choice,
        speed_source=None if source_choice == "ALL" else SpeedSource(source_choice),
        review_status=None if review_choice == "ALL" else ReviewStatus(review_choice),
        simulated_only=simulated_only,
    )
    kpis = service.compute_kpis(events)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total events", kpis.total_events)
    col2.metric("Simulated", kpis.simulated_events)
    col3.metric("Pending review", kpis.pending_review)
    col4.metric("Confirmed > limit", kpis.confirmed_violations)
    col5.metric("Ambiguous / Unconfirmed", kpis.ambiguous_or_unconfirmed)

    if not events:
        st.info(
            "No events found for the current filters. "
            "Process a recorded clip or run a local replay demo to populate SQLite."
        )
        return

    st.subheader("Vehicle Events")
    st.dataframe([_event_to_row(e) for e in events], use_container_width=True, hide_index=True)

    selected_id = st.selectbox("Inspect event", options=[e.event_id for e in events], index=0)
    selected = next(e for e in events if e.event_id == selected_id)

    st.subheader(f"Event Detail: {selected.event_id}")
    if selected.is_simulated:
        st.error("SIMULATED SENSOR REPLAY DATA — NOT A PHYSICAL SENSOR MEASUREMENT")

    left, right = st.columns(2)
    with left:
        st.write("**Vehicle class:**", selected.vehicle_class.value if selected.vehicle_class else "unknown")  # noqa: E501
        st.write("**Track ID (session-scoped):**", selected.track_id)
        st.write("**Plate (normalized):**", selected.plate_text or "UNKNOWN")
        st.write("**Plate (raw OCR):**", selected.plate_text_raw or "—")
        st.write("**Plate confidence:**", selected.plate_confidence)
        st.write("**Speed (km/h):**", selected.speed_kmh)
        st.write("**Speed source:**", selected.speed_source.value)
        st.write("**Uncertainty (km/h):**", selected.speed_uncertainty_kmh)
        st.write("**Association status:**", selected.association_status.value)
        st.write("**Review status:**", selected.review_status.value)
        st.json(selected.model_versions)

        btn1, btn2, btn3 = st.columns(3)
        if btn1.button("Accept"):
            service.set_review_status(selected.event_id, ReviewStatus.ACCEPTED)
            st.rerun()
        if btn2.button("Reject"):
            service.set_review_status(selected.event_id, ReviewStatus.REJECTED)
            st.rerun()
        if btn3.button("Mark Pending"):
            service.set_review_status(selected.event_id, ReviewStatus.PENDING)
            st.rerun()

    with right:
        for label, rel in (
            ("Vehicle evidence", selected.evidence_vehicle_image),
            ("Plate crop evidence", selected.evidence_plate_image),
        ):
            st.write(f"**{label}**")
            if rel and service.evidence_store.exists(rel):
                st.image(str(service.evidence_store.resolve(rel)), caption=rel)
            elif rel:
                st.warning(f"Missing evidence file: {rel}")
            else:
                st.caption("No evidence attached.")

    st.subheader("Export Filtered Events")
    json_bytes = json.dumps([e.to_dict() for e in events], indent=2, sort_keys=True).encode("utf-8")
    st.download_button(
        label="Download JSON report",
        data=json_bytes,
        file_name=f"ivis_events_{service.now_stamp()}.json",
        mime="application/json",
    )


if __name__ == "__main__":
    main()
