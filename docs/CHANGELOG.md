# Changelog

All notable project and model changes are recorded here. Keep entries newest first.

## 2026-12-31 — P9 Release hardening and technical report (PASS)

- Ran full verification suite: `69 passed in 16.18s` (0 warnings) and `ruff check src tests` clean.
- Froze exact environment package versions to `benchmarks/p9_release/requirements-freeze.txt`.
- Published `docs/RELEASE_REPORT.md` documenting verified phases, pinned revisions/SHA256s/licences, CPU baseline metrics, honest open real-data evaluations (P2–P5), known limitations, and reproducible setup/launch commands.

## 2026-12-31 — P8 Streamlit dashboard and E2E integration (PASS)

- Installed `streamlit 1.69.0` via `ui` extra.
- Implemented thin `DashboardService` (`src/ivis/ui/service.py`) and local Streamlit dashboard (`src/ivis/ui/app.py`) with simulation warning banner, filters, KPIs, evidence viewer, review workflow, and JSON export.
- Added `tests/test_e2e_integration_p8.py` covering empty state and full E2E pipeline (`PyAV → ByteTrack → HandheldLidarReplay → ConservativeAssociator → EvidenceStore → SQLite → DashboardService → export`) with `is_simulated=True` preserved end-to-end (`2 passed in 1.35s`, `ruff` clean).

## 2026-12-31 — P7 Events, SQLite and evidence storage (PASS)

- Implemented `src/ivis/storage/evidence.py` (`LocalEvidenceStore` with content-hashed unique relative paths, overwrite refusal, and traversal guards).
- Implemented `src/ivis/storage/sqlite_repo.py` (`SQLiteEventRepository` with schema migration v1, `sessions` + `vehicle_events` tables, foreign keys, CHECK constraints, duplicate ID & orphan prevention).
- Implemented `src/ivis/events/service.py` (`EventService` with conservative `evaluate_violation`, evidence existence verification, JSON/CSV export preserving `is_simulated` and raw OCR).
- Added `tests/test_events_and_storage_p7.py` (`3 passed in 0.43s`, `ruff` clean).

## 2026-12-31 — P6 Fixed radar & handheld LiDAR replay + conservative association (PASS)

- Implemented `src/ivis/speed/replay.py` (`FixedRadarReplayProvider`, `HandheldLidarReplayProvider`) with CSV/JSONL `schema_version="1.0"` validation, unit conversion (`km/h`, `m/s`, `mph`), UTC→`video_time_ms` alignment, forbidden `track_id` guard, and mandatory `is_simulated=True`.
- Implemented `src/ivis/association/associator.py` (`ConservativeAssociator`) enforcing time window, calibrated aim region/boresight, range, direction, and `target_lock_status` gating (0 candidates → `UNCONFIRMED`, 1 → `CONFIRMED`, 2+ → `REVIEW_REQUIRED`).
- Added `tests/test_replay_and_association_p6.py` (`2 passed in 0.59s`, `ruff` clean).

## 2026-12-31 — P5 Static camera speed (experimental; synthetic geometry PASS)

- Implemented `src/ivis/speed/calibration.py` (`RoadPlaneCalibration` with `cv2.findHomography`, non-collinearity/singularity checks, held-out reprojection validation, round-trip transforms).
- Implemented `src/ivis/speed/static_video.py` (`StaticVideoSpeedProvider` using `ground_contact_point_xy` only, MAD-filtered trajectory slope, `m/s → km/h`, direction inference, `estimate_gate_speed_kmh` cross-check).
- Added `tests/test_speed_p5.py` (`4 passed in 0.53s`). Independent real-world ground-truth speed validation remains pending.

## 2026-12-31 — P4 Plate detection and OCR bake-off (harness & provenance ready; real bake-off pending)

- Verified and pinned `Awiros/anpr-ocr` (`eadbc5ae...`, Apache-2.0, `model.safetensors` 149.4 MB), `ankandrew/open-image-models` (`f22000e0...`, MIT code), and `ankandrew/fast-plate-ocr` (`ff341b6c...`, MIT code) in `config/model_registry.json`.
- Implemented `src/ivis/plates/` (`normalization.py`, `temporal_vote.py`, `manifest.py`, `evaluator.py`, `adapters.py`).
- Added `tests/test_plates_p4.py` (`5 passed in 0.31s`).
- Real 200-crop Indian plate bake-off and plate-detector recall eval are NOT RUN yet; no OCR winner is selected.

## 2026-12-31 — P3 ByteTrack static-camera tracking (PASS on contracts/synthetic scenarios)

- Implemented dependency-free pure-NumPy `ByteTrackTracker` in `src/ivis/tracking/bytetrack.py` (8-state constant-velocity Kalman filter, two-stage high/low-confidence IoU matching, LOST track re-activation, session-scoped IDs, monotonic timestamp enforcement, bottom-centre `ground_contact_point_xy`).
- Implemented OpenCV debug overlay (`src/ivis/tracking/overlay.py`) and tracking diagnostics (`src/ivis/tracking/metrics.py`).
- Added `tests/test_tracking_bytetrack.py` covering single vehicle, low-confidence drop, short occlusion recovery, crossing paths (0 ID switches, 0 fragmentations, no duplicate IDs/frame), multi-class, empty frames, session reset, and overlay rendering.
- Verified `53 passed in 15.11s` and fixed 1 line-length lint issue in `tests/test_tracking_bytetrack.py`.

## 2026-12-31 — P2 UVH-26 DAMO-YOLO-T vehicle detection (CPU runtime verified; real-footage eval pending)

- Pinned `iisc-aim/UVH-26` commit `4a22412775adb6f97f22735647afee976b4638a0` (Apache-2.0) and `tinyvision/DAMO-YOLO` commit `319572eef367340267ab6ab8ae253527a71d7c3a` (Apache-2.0).
- Downloaded only needed files (`UVH-26-MV-DAMO-YOLO-T.pth`, `damo_yolo_t.yml`, `uvh_classes.txt`) into gitignored `weights/uvh26_damo_yolo_t/` and recorded SHA256 digests in `config/model_registry.json`.
- Installed CPU-only `torch 2.16.0+cpu`, `torchvision 0.29.2+cpu`, and minimal DAMO runtime deps (`easydict`, `loguru`, `Pillow`, `tabulate`, `tqdm`, `omegaconf`, `psutil`, `thop`).
- Implemented `src/ivis/perception/class_map.py` (14 UVH-26 classes → IVIS canonical classes) and `src/ivis/perception/damo_yolo_adapter.py` (`DamoyoloUVH26Detector` implementing `VehicleDetector`).
- Added `tests/test_perception_damo.py` and verified real checkpoint SHA256, `strict=True` load, deterministic output, bbox bounds, confidence range, and class mapping (`47 passed in 13.55s`, `ruff` clean).
- Recorded CPU baseline in `benchmarks/p2_damo_yolo_t_cpu_baseline/benchmark.json` (load 0.86 s, mean 255.81 ms / 3.91 FPS, p50 233.45 ms, p95 398.71 ms, RSS 298 → 422 MB).
- Note: labelled real road/plant footage evaluation is NOT RUN yet (no clips in `data/raw/`).

## 2026-12-31 — P1 Video ingestion and timestamp correctness (PASS)

- Installed `video` extra: `av 19.1.0`, `numpy 2.6.0`, `opencv-python-headless 5.1.0.95`.
- Implemented `src/ivis/video/timestamps.py` (`compute_timestamp_seconds`, `estimate_fallback_timestamp_seconds`, `validate_monotonic_timestamps`).
- Implemented `src/ivis/video/pyav_source.py` (`PyAVVideoSource` matching `VideoSource` Protocol) preserving native PTS/time base, failing loudly on missing/non-monotonic PTS by default, supporting explicitly flagged fallback mode (`timestamp_is_fallback=True`, invalid for calibrated speed), deterministic `frame_index`, `sample_step`, and metadata extraction.
- Added `tests/test_video_pyav.py` covering CFR MP4, VFR MKV, nonzero `start_pts`, `sample_step`, missing PTS (strict/fallback), non-monotonic PTS, and missing/corrupt clip errors.
- Verified P1 exit gate: `44 passed in 1.13s` (0 warnings), `ruff check src tests` clean.

## 2026-12-31 — P0 Repository baseline and environment (PASS)

- Organized existing specification docs into `docs/` and `config/model_registry.json` to match `AGENTS.md` paths (kept `AGENTS.md` at repo root).
- Created `README.md`, `.gitignore`, `pyproject.toml`, and `configs/default.yaml`.
- Implemented `src/ivis/domain/` (enums, exception hierarchy, validated canonical dataclasses with serialization, and 9 module-boundary `Protocol` interfaces).
- Implemented `src/ivis/config/loader.py` (YAML config and `model_registry.json` validation enforcing CPU-first policy).
- Implemented `src/ivis/observability/logging.py` (structured JSON and text formatters).
- Added stub packages for P1–P8 (`video`, `perception`, `tracking`, `plates`, `speed`, `association`, `events`, `storage`, `ui`).
- Created Python 3.12.6 `.venv` with `PyYAML`, `pytest`, and `ruff`.
- Verified P0 exit gate: `35 passed in 0.36s`, `ruff check src tests` clean.

## 2026-12-31 — Initial specification pack

- Established IVIS V1 software-prototype scope.
- Fixed modular-monolith architecture and CPU-first hardware assumptions.
- Selected UVH-26 DAMO-YOLO-T as initial vehicle-detector candidate.
- Defined ByteTrack for fixed-camera V1 tracking.
- Defined separate plate detector and Awiros-vs-FastPlateOCR bake-off.
- Defined shared speed-provider and sensor-association interfaces.
- Created staged P0–P9 implementation plan with stop/go test gates.
- Created model registry, model switch protocol, architecture and handover docs.
- No implementation or benchmark results are claimed yet.
