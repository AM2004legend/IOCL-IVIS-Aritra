"""P8 end-to-end integration tests: video -> track -> replay -> assoc -> DB -> UI service."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from ivis.association import ConservativeAssociator
from ivis.domain import (
    AssociationStatus,
    CanonicalVehicleClass,
    Detection,
    IVISSession,
    OperatingMode,
    ReviewStatus,
    SpeedSource,
)
from ivis.speed import HandheldLidarReplayProvider
from ivis.tracking import ByteTrackTracker
from ivis.ui import DashboardService
from ivis.video import PyAVVideoSource


def _make_demo_clip(path: Path) -> Path:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.cctx.width = 320
        stream.cctx.height = 240
        stream.cctx.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 25)
        for i in range(6):
            img = np.full((240, 320, 3), 40 + i * 10, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="bgr24")
            frame.pts = i
            frame.time_base = Fraction(1, 25)
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return path


def test_empty_dashboard_state(tmp_path: Path) -> None:
    svc = DashboardService(tmp_path / "empty.db", tmp_path / "evidence")
    assert svc.list_sessions() == []
    events = svc.query_events()
    assert events == []
    kpis = svc.compute_kpis(events)
    assert kpis.total_events == 0
    assert kpis.simulated_events == 0


def test_end_to_end_replay_pipeline_and_dashboard_service(tmp_path: Path) -> None:
    clip = _make_demo_clip(tmp_path / "demo.mp4")
    replay_file = tmp_path / "lidar.jsonl"
    replay_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "measurement_id": "SIM-L-1",
                        "video_time_ms": 80,
                        "speed_kmh": 54.0,
                        "range_m": 18.0,
                        "direction": "approaching",
                        "target_lock_status": True,
                        "sensor_id": "SIM-LIDAR-01",
                        "is_simulated": True,
                    }
                ),
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "measurement_id": "SIM-L-2",
                        "video_time_ms": 120,
                        "speed_kmh": 62.0,
                        "range_m": 17.0,
                        "direction": "approaching",
                        "target_lock_status": True,
                        "sensor_id": "SIM-LIDAR-01",
                        "is_simulated": True,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    video = PyAVVideoSource(clip)
    tracker = ByteTrackTracker()
    lidar = HandheldLidarReplayProvider(replay_file)
    assoc = ConservativeAssociator()
    dash = DashboardService(tmp_path / "ivis.db", tmp_path / "evidence")

    session_id = "sess-e2e-demo"
    dash.repository.save_session(
        IVISSession(
            session_id=session_id,
            video_source_id=clip.name,
            operating_mode=OperatingMode.DYNAMIC_HANDHELD_REPLAY,
            created_at="2026-12-31T10:55:00Z",
        )
    )

    all_tracks = []
    last_frame_img = None
    for frame in video.iter_frames(session_id):
        last_frame_img = frame.image_bgr
        dets = [
            Detection(
                frame_index=frame.frame_index,
                timestamp_seconds=frame.timestamp_seconds or 0.0,
                class_id=5,
                class_name_raw="Truck",
                canonical_vehicle_class=CanonicalVehicleClass.TRUCK,
                confidence=0.92,
                bbox_xyxy=(100.0, 80.0, 190.0, 170.0),
            )
        ]
        # At frame 3 (t=0.12s), add a second vehicle inside the aim region -> ambiguous!
        if frame.frame_index == 3:
            dets.append(
                Detection(
                    frame_index=frame.frame_index,
                    timestamp_seconds=frame.timestamp_seconds or 0.0,
                    class_id=1,
                    class_name_raw="Sedan",
                    canonical_vehicle_class=CanonicalVehicleClass.PASSENGER_CAR,
                    confidence=0.88,
                    bbox_xyxy=(120.0, 90.0, 200.0, 175.0),
                )
            )
        all_tracks.extend(
            tracker.update(
                session_id, frame.frame_index, frame.timestamp_seconds or 0.0, dets
            )
        )

    assert last_frame_img is not None
    ok, buf = cv2.imencode(".jpg", last_frame_img)
    assert ok is True

    cal = {"aim_region_xyxy": (110.0, 85.0, 180.0, 160.0), "time_tolerance_ms": 10.0}
    measurements = lidar.get_measurements(session_id)
    assert len(measurements) == 2

    for idx, meas in enumerate(measurements, 1):
        match = assoc.associate(meas, all_tracks, cal)
        ev_rel = dash.evidence_store.save_image(session_id, f"evt-e2e-{idx}", "vehicle", buf.tobytes())  # noqa: E501
        dash.event_service.build_and_record_event(
            event_id=f"evt-e2e-{idx}",
            session_id=session_id,
            operating_mode=OperatingMode.DYNAMIC_HANDHELD_REPLAY,
            video_source_id=clip.name,
            model_versions={"vehicle_detector": "synthetic_e2e_fixture"},
            measurement=meas,
            association=match,
            vehicle_class=CanonicalVehicleClass.TRUCK,
            plate_text="UNKNOWN",
            plate_text_raw="",
            speed_limit_kmh=40.0,
            evidence_vehicle_image=ev_rel,
        )

    # Verify via DashboardService: ALL replay events remain simulated!
    events = dash.query_events(session_id=session_id)
    assert len(events) == 2
    assert all(e.is_simulated is True for e in events)
    assert all(e.speed_source == SpeedSource.HANDHELD_LIDAR_REPLAY for e in events)

    by_id = {e.event_id: e for e in events}
    assert by_id["evt-e2e-1"].association_status == AssociationStatus.CONFIRMED
    assert by_id["evt-e2e-1"].is_violation is True
    assert by_id["evt-e2e-2"].association_status == AssociationStatus.REVIEW_REQUIRED
    assert by_id["evt-e2e-2"].is_violation is None
    assert by_id["evt-e2e-2"].review_status == ReviewStatus.PENDING

    kpis = dash.compute_kpis(events)
    assert kpis.simulated_events == 2
    assert kpis.confirmed_violations == 1
    assert kpis.ambiguous_or_unconfirmed == 1

    # Human review workflow + export
    dash.set_review_status("evt-e2e-2", ReviewStatus.ACCEPTED)
    refreshed = dash.query_events(session_id=session_id, review_status=ReviewStatus.ACCEPTED)
    assert len(refreshed) == 1 and refreshed[0].event_id == "evt-e2e-2"

    exported_json = dash.export_json(events, tmp_path / "report.json")
    exported_data = json.loads(exported_json.read_text(encoding="utf-8"))
    assert all(row["is_simulated"] is True for row in exported_data)
