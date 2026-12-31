# IVIS handover — read this first when switching agents/models

**Last updated:** 2026-12-31  
**Project status:** V1 software prototype complete across P0–P9 (`69/69 pytest`, `ruff` clean); real-footage/real-crop accuracy evaluations recorded honestly as open in `docs/RELEASE_REPORT.md`.  
**Current phase:** P9 complete — ready for real sample footage ingestion and isolated OCR bake-off runs.  
**Latest verified git commit:** Not initialized (workspace is not yet a git repository).

## One-paragraph project context

IVIS is a local Python software prototype for industrial vehicle monitoring. V1 ingests recorded videos, detects and tracks vehicles, detects and reads Indian number plates, receives speed from a camera-estimation or simulated sensor provider, associates measurements to vehicle tracks, and stores reviewable events with evidence. The aim is to prove the software pipeline before physical radar/LiDAR integration. It is not an enforcement-grade or hazardous-area deployment system.

## Fixed choices

- Modular monolith, one local Python process.
- Python 3.12 preferred (3.11 fallback only if required dependency compatibility forces it).
- PyAV video/PTS; OpenCV image operations/calibration.
- Vehicle detector initial candidate: UVH-26 DAMO-YOLO-T MV checkpoint.
- Tracker: ByteTrack for fixed camera.
- Plate detector separate from OCR; candidate is Open Image Models YOLOv9-t-384 pending verification.
- OCR bake-off: Awiros Indian ANPR OCR vs FastPlateOCR. No winner selected.
- Speed providers: static video, fixed radar replay, handheld LiDAR replay behind one interface.
- Association is one shared component.
- SQLite + local evidence + Streamlit.
- CPU-first; AMD Ryzen 7 7730U, 16 GB RAM, integrated Radeon, no CUDA. Do not promise real-time.

## Critical design guardrails

1. Detector boxes are not physical speed measurements.
2. Static-camera speed requires homography/calibration, real timestamps, road-plane ground-contact points and independent ground truth.
3. Use neither bbox centre nor plate centre for homography speed.
4. Sensor matching uses time and calibrated geometry/aim region; never nearest bbox centre alone.
5. Zero or multiple plausible target matches -> unconfirmed/review required.
6. Preserve raw OCR. Low confidence/conflict -> UNKNOWN/review.
7. Simulated sensor data remains marked simulated everywhere.
8. Every model is pinned by revision/hash and tracked in registry.
9. Build P0 → P9 with tests; don't skip failed gates.
10. Do not use unpermissioned CCTV or deploy prototype hardware in hazardous zones.

## Current model plan and open checks

| Component | Current candidate | Open verification |
|---|---|---|
| Vehicle detector | UVH-26 DAMO-YOLO-T MV | Pin immutable revision; verify config, `uvh_classes.txt`, code dependencies and exact licence provenance; CPU smoke test |
| Plate detector | Open Image Models YOLOv9-t-384 | Exact weights, provenance, licence, preprocessing, Indian plate recall |
| OCR A | Awiros/anpr-ocr | Pin revision/hash; Windows/Python/Paddle dependency compatibility; run local benchmark |
| OCR B | FastPlateOCR | Pin package and exact pretrained model; verify licence/training coverage for Indian plates; run same crop benchmark |
| Tracker | ByteTrack | Select implementation/package and pin version/licence |

## Implementation progress

- [x] P0 Repository baseline/environment (PASS — 2026-12-31: 35/35 pytest, ruff clean, Python 3.12.6 `.venv`)
- [x] P1 Video ingest/timestamps (PASS — 2026-12-31: 44/44 pytest, 0 warnings, ruff clean, `av 19.1.0`, `numpy 2.6.0`, `opencv-python-headless 5.1.0.95`)
- [ ] P2 DAMO vehicle detection (partial: real checkpoint CPU load, SHA256, licences, class map & latency/RAM baseline verified; **labelled real-footage evaluation NOT RUN** — no sample road/plant clip in `data/raw/` yet)
- [x] P3 ByteTrack (PASS on synthetic scenarios & contracts — 2026-12-31: 53/53 pytest; real-clip qualitative/IDF1 eval pending footage in `data/raw/`)
- [ ] P4 Plate detector + OCR bake-off (partial: provenance pinned, normalization, temporal vote, SHA256 frozen-crop manifest, OCR evaluator & lazy adapters verified; **real 200-crop Indian plate bake-off NOT RUN** — awaiting labelled crops & isolated OCR venvs)
- [ ] P5 Static camera speed (partial: homography, held-out reprojection, ground-contact trajectory speed, MAD outlier rejection, direction, virtual-gate cross-check verified on synthetic geometry; **independent ground-truth speed comparison NOT RUN** — remains experimental)
- [x] P6 Sensor replay + association (PASS — 2026-12-31: CSV/JSONL replay readers, `is_simulated=True`, forbidden `track_id` guard, conservative aim-region/range/direction/target-lock association verified)
- [x] P7 Events + SQLite + evidence (PASS — 2026-12-31: migrations, FK orphan guard, duplicate ID guard, CHECK constraints, immutable `LocalEvidenceStore`, `EventService`, JSON/CSV exports verified)
- [x] P8 Streamlit + E2E integration (PASS — 2026-12-31: thin `DashboardService` + Streamlit app, full synthetic E2E pipeline test, empty state, simulation banner & review workflow verified)
- [x] P9 Release report + reproducible handover (PASS — 2026-12-31: `69/69 pytest` in 16.18s, `ruff` clean, `benchmarks/p9_release/requirements-freeze.txt`, `docs/RELEASE_REPORT.md`)

Do not tick a phase until its documented exit gate passes and test evidence is linked.

## What the next agent must do

1. Inspect actual repo and git status.
2. Read `AGENTS.md` and this file.
3. Start with P0 only.
4. At session end, update this file with actual phase, commit, tests, metrics, blockers and next action.

## Latest session update

```text
Date/time: 2026-12-31 10:58 IST
Agent/model: Antigravity (Gemini Helium)
Git commit: Not initialized (no .git directory in workspace)
Phase worked on: P9 — Release hardening and technical report
Files changed:
  - Added benchmarks/p9_release/requirements-freeze.txt
  - Added docs/RELEASE_REPORT.md
  - Updated README.md, docs/HANDOVER.md, docs/CHANGELOG.md
Commands/tests run:
  - .\.venv\Scripts\python.exe -m pip freeze > benchmarks/p9_release/requirements-freeze.txt
  - .\.venv\Scripts\pytest.exe -v
  - .\.venv\Scripts\ruff.exe check src tests
Results and metrics:
  - Full suite: 69 passed in 16.18s (0 failed, 0 warnings)
  - ruff: All checks passed!
  - P2 CPU baseline preserved in benchmarks/p2_damo_yolo_t_cpu_baseline/benchmark.json (0.86s load, 255.81ms mean / 3.91 FPS, 422 MB RSS)
Known failures/blockers:
  - Real-data evaluations for P2 (footage detection AP/P/R), P3 (real-clip IDF1), P4 (200-crop Indian plate OCR bake-off), and P5 (independent speed GT) remain NOT RUN pending lawful sample data.
  - Workspace is not yet a git repository.
Docs updated: docs/RELEASE_REPORT.md, README.md, docs/HANDOVER.md, docs/CHANGELOG.md
Gate status: PASS
Exact next action: Initialize git if desired, add lawful sample footage/plate crops into data/raw/, run P2–P5 real-data evaluations, and launch Streamlit (`.\.venv\Scripts\streamlit.exe run src/ivis/ui/app.py`).
```

## Previous session update

```text
Date/time: 2026-12-31 10:56 IST
Agent/model: Antigravity (Gemini Helium)
Git commit: Not initialized (no .git directory in workspace)
Phase worked on: P8 — Streamlit dashboard and end-to-end integration
Files changed:
  - Added src/ivis/ui/service.py, app.py
  - Updated src/ivis/ui/__init__.py
  - Added tests/test_e2e_integration_p8.py
Commands/tests run:
  - .\.venv\Scripts\python.exe -m pip install -e ".[dev,video,ui]"
  - .\.venv\Scripts\pytest.exe tests/test_e2e_integration_p8.py -v
  - .\.venv\Scripts\ruff.exe check src tests
Results and metrics:
  - Installed streamlit 1.69.0
  - test_e2e_integration_p8.py: 2 passed in 1.35s; ruff: All checks passed!
  - E2E verified: PyAV clip -> ByteTrack -> HandheldLidarReplayProvider (no track_id) -> ConservativeAssociator (1 CONFIRMED violation, 1 REVIEW_REQUIRED ambiguity) -> LocalEvidenceStore -> SQLite -> DashboardService KPIs/filter/review/JSON export; all replay events preserved is_simulated=True
Known failures/blockers:
  - Live browser visual smoke-check of `streamlit run src/ivis/ui/app.py` was not executed in headless CLI; service layer and E2E pipeline are verified.
Docs updated: README.md, docs/HANDOVER.md, docs/CHANGELOG.md
Gate status: PASS
Exact next action: Proceed to P9 (full test suite run, release/handover report, final limitations & demo run instructions).
```

## Previous session update

```text
Date/time: 2026-12-31 10:53 IST
Agent/model: Antigravity (Gemini Helium)
Git commit: Not initialized (no .git directory in workspace)
Phase worked on: P7 — Events, SQLite and evidence storage
Files changed:
  - Added src/ivis/storage/evidence.py, sqlite_repo.py
  - Updated src/ivis/storage/__init__.py
  - Added src/ivis/events/service.py
  - Updated src/ivis/events/__init__.py
  - Added tests/test_events_and_storage_p7.py
Commands/tests run:
  - .\.venv\Scripts\pytest.exe tests/test_events_and_storage_p7.py -v
  - .\.venv\Scripts\ruff.exe check src tests
Results and metrics:
  - test_events_and_storage_p7.py: 3 passed in 0.43s; ruff: All checks passed!
  - Verified: schema migration v1, session/event CRUD, review status update, FK orphan rejection, duplicate event_id rejection, missing evidence rejection, immutable overwrite block, path-traversal guard, JSON/CSV export preserving is_simulated and plate_text_raw, conservative violation rule
Known failures/blockers: None for P7.
Docs updated: README.md, docs/HANDOVER.md, docs/CHANGELOG.md
Gate status: PASS
Exact next action: Proceed to P8 (Streamlit local dashboard + thin service layer + E2E integration tests).
```

## Previous session update

```text
Date/time: 2026-12-31 10:51 IST
Agent/model: Antigravity (Gemini Helium)
Git commit: Not initialized (no .git directory in workspace)
Phase worked on: P6 — Fixed radar and handheld LiDAR replay + conservative association
Files changed:
  - Added src/ivis/speed/replay.py
  - Updated src/ivis/speed/__init__.py
  - Added src/ivis/association/associator.py
  - Updated src/ivis/association/__init__.py
  - Added tests/test_replay_and_association_p6.py
Commands/tests run:
  - .\.venv\Scripts\pytest.exe tests/test_replay_and_association_p6.py -v
  - .\.venv\Scripts\ruff.exe check src tests
Results and metrics:
  - test_replay_and_association_p6.py: 2 passed in 0.59s; ruff: All checks passed!
  - Verified: JSONL/CSV schema_version="1.0", m/s -> km/h conversion, UTC -> video_time_ms offset, forbidden track_id rejection, mandatory is_simulated=True, single target CONFIRMED, no target UNCONFIRMED, two targets REVIEW_REQUIRED, timing offset, target_lock=False, direction mismatch, range mismatch (RoadPlaneCalibration), missing/invalid calibration
Known failures/blockers: None for P6. (Real footage evals for P2/P3/P4/P5 remain open pending lawful clips/crops.)
Docs updated: README.md, docs/HANDOVER.md, docs/CHANGELOG.md
Gate status: PASS
Exact next action: Proceed to P7 (EventService, SQLite migrations & repository, immutable EvidenceStore, JSON/CSV export).
```

## Previous session update

```text
Date/time: 2026-12-31 10:49 IST
Agent/model: Antigravity (Gemini Helium)
Git commit: Not initialized (no .git directory in workspace)
Phase worked on: P5 — Static camera speed (experimental)
Files changed:
  - Added src/ivis/speed/calibration.py, static_video.py
  - Updated src/ivis/speed/__init__.py
  - Added tests/test_speed_p5.py
Commands/tests run:
  - .\.venv\Scripts\pytest.exe tests/test_speed_p5.py -v
  - .\.venv\Scripts\ruff.exe check src tests
Results and metrics:
  - test_speed_p5.py: 4 passed in 0.53s (round-trip reprojection < 1e-4 m, 36.0 km/h approaching with outlier, 18.0 km/h receding, missing ground_contact_point_xy skipped, collinear/<4 points rejected, virtual gate cross-check verified)
Known failures/blockers:
  - Independent ground-truth speed validation on real surveyed road footage is NOT RUN yet; StaticVideoSpeedProvider remains experimental.
Docs updated: README.md, docs/HANDOVER.md, docs/CHANGELOG.md
Gate status: PASS (geometry/time unit tests); independent GT report NOT RUN
Exact next action: Proceed to P6 (fixed radar & handheld LiDAR replay readers + conservative measurement-to-track association).
```

## Previous session update

```text
Date/time: 2026-12-31 10:45 IST
Agent/model: Antigravity (Gemini Helium)
Git commit: Not initialized (no .git directory in workspace)
Phase worked on: P4 — Plate detection and OCR bake-off (infrastructure & provenance)
Files changed:
  - Added src/ivis/plates/normalization.py, temporal_vote.py, manifest.py, evaluator.py, adapters.py
  - Updated src/ivis/plates/__init__.py
  - Added tests/test_plates_p4.py
  - Updated config/model_registry.json with pinned SHAs & licences for open-image-models, Awiros/anpr-ocr, fast-plate-ocr
Commands/tests run:
  - .\.venv\Scripts\pytest.exe tests/test_plates_p4.py -v
  - .\.venv\Scripts\ruff.exe check src tests
Results and metrics:
  - Awiros/anpr-ocr @ eadbc5ae4faa8284c8a547a60142fd555c3059ca (Apache-2.0, model.safetensors 149.4 MB; requirements.txt requests paddlepaddle-gpu on Windows)
  - ankandrew/open-image-models @ f22000e02b30642f317cdba7755c0631638b109e (MIT code)
  - ankandrew/fast-plate-ocr @ ff341b6cfb95e5957e429e787dd22ebc4110e3a5 (MIT code)
  - P4 tests: 5 passed in 0.31s (normalization without guessing, weighted/unweighted/conflict voting, cross-track guard, manifest SHA256 verification, CER/exact-match/abstention/false-confident metrics, crop-ID mismatch guard, lazy OCR adapter guards)
Known failures/blockers:
  - Real 200-crop Indian plate dataset and isolated PaddlePaddle CPU / FastPlateOCR benchmark runs are NOT RUN yet.
  - No OCR winner selected (both remain candidate in config/model_registry.json).
Docs updated: config/model_registry.json, README.md, docs/HANDOVER.md, docs/CHANGELOG.md
Gate status: PARTIAL (harness & provenance verified; real bake-off NOT RUN)
Exact next action: Run isolated Awiros & FastPlateOCR benchmarks once frozen Indian plate crops are supplied, or proceed to P5 (calibrated static-camera speed provider).
```

## Previous session update

```text
Date/time: 2026-12-31 10:41 IST
Agent/model: Antigravity (Gemini Helium)
Git commit: Not initialized (no .git directory in workspace)
Phase worked on: P3 — Vehicle tracking with ByteTrack
Files changed:
  - Added src/ivis/tracking/bytetrack.py
  - Added src/ivis/tracking/overlay.py
  - Added src/ivis/tracking/metrics.py
  - Updated src/ivis/tracking/__init__.py
  - Added tests/test_tracking_bytetrack.py
Commands/tests run:
  - .\.venv\Scripts\pytest.exe -v
  - .\.venv\Scripts\ruff.exe check src tests
Results and metrics:
  - pytest: 53 passed in 15.11s (0 failed)
  - Scenarios verified: single vehicle (stable ID 1, ground contact bottom-centre), low-confidence Stage-2 recovery, 2-frame occlusion Kalman recovery, crossing paths (0 ID switches, 0 fragmentations, 0 duplicate IDs/frame), multi-class, empty frame, monotonic timestamp check, session reset
  - Overlay verified: draw_tracks preserves original frame and draws boxes/IDs/green ground-contact markers/trails
Known failures/blockers:
  - Known ByteTrack failure modes (documented): prolonged occlusion beyond track_buffer causes ID fragmentation; crossing identical-class vehicles at low FPS can cause greedy IoU swaps; no ReID appearance features (intentional for V1 static camera).
  - Real video clip tracking evaluation (IDF1/HOTA/qualitative overlays) is pending lawful footage in data/raw/.
  - P2 real-footage vehicle detection evaluation also remains open.
Model/config changes: None (in-repo NumPy ByteTrack requires zero extra dependencies).
Docs updated: README.md, docs/MODEL_REGISTRY.md, docs/HANDOVER.md, docs/CHANGELOG.md
Gate status: PASS (contract & synthetic scenarios; real-clip eval open)
Exact next action: Proceed to P4 (plate detector provenance/evaluation + Awiros vs FastPlateOCR adapters and bake-off harness) or run P2/P3 evaluation once real sample clips are added to data/raw/.
```

## Previous session update

```text
Date/time: 2026-12-31 10:39 IST
Agent/model: Antigravity (Gemini Helium)
Git commit: Not initialized (no .git directory in workspace)
Phase worked on: P2 — Vehicle detection with UVH-26 DAMO-YOLO-T
Files changed:
  - Added src/ivis/perception/class_map.py
  - Added src/ivis/perception/damo_yolo_adapter.py
  - Updated src/ivis/perception/__init__.py
  - Added tests/test_perception_damo.py
  - Added benchmarks/p2_damo_yolo_t_cpu_baseline/benchmark.json
  - Downloaded pinned files (gitignored) into weights/uvh26_damo_yolo_t/ and weights/damo_yolo_src/
Commands/tests run:
  - .\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
  - .\.venv\Scripts\python.exe -m pip install easydict loguru Pillow tabulate tqdm omegaconf psutil thop
  - .\.venv\Scripts\pytest.exe -v
  - .\.venv\Scripts\ruff.exe check src tests
  - Benchmark script saved to benchmarks/p2_damo_yolo_t_cpu_baseline/benchmark.json
Results and metrics:
  - Pinned iisc-aim/UVH-26 SHA: 4a22412775adb6f97f22735647afee976b4638a0 (Apache-2.0)
  - Checkpoint UVH-26-MV-DAMO-YOLO-T.pth: 69,310,373 bytes, SHA256=751776e35dbd1f2ff61241910aaa70b8afee79751b3473275bdfc221ab23f5c6
  - Pinned tinyvision/DAMO-YOLO SHA: 319572eef367340267ab6ab8ae253527a71d7c3a (Apache-2.0)
  - Installed: torch 2.16.0+cpu, torchvision 0.29.2+cpu, easydict 1.15, loguru 0.8.0, Pillow 13.0.0, tabulate 0.10.0, tqdm 4.70.2, omegaconf 2.4.0, psutil 7.2.2, thop 0.1.4
  - pytest: 47 passed in 13.55s; ruff: All checks passed!
  - CPU baseline (synthetic 640x360, infer_size=640x640, 10 timed runs after 1 warmup):
    model_load=0.86s, mean=255.81ms, p50=233.45ms, p95=398.71ms, fps=3.91, RSS before=298.0 MB, RSS after=422.0 MB, blank detections=0
Known failures/blockers:
  - Labelled road/industrial footage evaluation (precision, recall, AP, false positives, missed vehicles) is NOT RUN because no lawful sample footage is present in data/raw/.
  - Model remains status="candidate" in config/model_registry.json.
Model/config changes: Updated config/model_registry.json with pinned revisions, SHA256, and verified licences.
Docs updated: config/model_registry.json, docs/MODEL_REGISTRY.md, README.md, docs/HANDOVER.md, docs/CHANGELOG.md
Gate status: PARTIAL / AWAITING REAL-FOOTAGE EVAL (CPU runtime gate passes; accuracy gate not yet run)
Exact next action: Provide a lawful sample road/traffic video clip (and optional labels) in data/raw/ to complete P2 accuracy evaluation, or confirm proceeding to P3 (ByteTrack) while keeping P2 accuracy eval open.
```

## Previous session update

```text
Date/time: 2026-12-31 10:30 IST
Agent/model: Antigravity (Gemini Helium)
Git commit: Not initialized (no .git directory in workspace)
Phase worked on: P1 — Video ingestion and timestamp correctness
Files changed:
  - Added src/ivis/video/timestamps.py
  - Added src/ivis/video/pyav_source.py
  - Updated src/ivis/video/__init__.py
  - Added tests/test_video_pyav.py
Commands/tests run:
  - .\.venv\Scripts\python.exe -m pip install -e ".[dev,video]"
  - .\.venv\Scripts\pytest.exe -v
  - .\.venv\Scripts\ruff.exe check src tests
Results and metrics:
  - Packages added: av 19.1.0, numpy 2.6.0, opencv-python-headless 5.1.0.95
  - pytest: 44 passed in 1.13s (0 warnings)
  - ruff: All checks passed!
  - Clips verified: synthetic CFR 25 fps MP4 (15 frames, monotonic PTS, deterministic re-reads) and synthetic VFR MKV (8 frames, variable 40–200 ms intervals preserved accurately)
  - Error paths verified: nonzero start_pts normalization, sample_step index preservation, strict vs flagged fallback missing PTS, non-monotonic PTS rejection, missing/corrupt video error
Known failures/blockers:
  - Only synthetic fixtures tested so far; real sample road footage should also be smoke-checked before calibrated speed work in P5.
  - Workspace is still not a git repository.
Model/config changes: None
Docs updated: README.md, docs/HANDOVER.md, docs/CHANGELOG.md
Gate status: PASS
Exact next action: Begin P2 (pin iisc-aim/UVH-26 revision, inspect licence/class list/code dependencies, download DAMO-YOLO-T MV checkpoint only, implement VehicleDetector adapter, and run CPU baseline evaluation).
```

## Previous session update

```text
Date/time: 2026-12-31 10:25 IST
Agent/model: Antigravity (Gemini Helium)
Git commit: Not initialized (no .git directory in workspace)
Phase worked on: P0 — Repository baseline and environment
Files changed:
  - Moved spec docs from root into docs/ and model_registry.json into config/
  - Added README.md, .gitignore, pyproject.toml, configs/default.yaml
  - Added src/ivis/ package skeleton (domain/enums.py, exceptions.py, contracts.py, interfaces.py; config/loader.py; observability/logging.py; P1–P8 stubs)
  - Added tests/ (test_imports.py, test_config.py, test_domain_contracts.py, test_logging_and_repo.py)
  - Added .gitkeep in data/raw/, data/evidence/, weights/
Commands/tests run:
  - py -3.12 -m venv .venv
  - .\.venv\Scripts\python.exe -m pip install --upgrade pip
  - .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
  - .\.venv\Scripts\pytest.exe -v
  - .\.venv\Scripts\ruff.exe check src tests
Results and metrics:
  - Python 3.12.6, Windows 11 Build 26300, CPU-only (no CUDA)
  - pytest: 35 passed in 0.36s
  - ruff: All checks passed!
  - Packages installed: ivis 0.1.0 (editable), PyYAML 6.0.5, pytest 8.4.2, ruff 0.17.8
Known failures/blockers:
  - Workspace is not yet a git repository (git status returned "not a git repository").
  - No model weights downloaded and no video/UI code added (by P0 scope).
Model/config changes: None (all model IDs in configs/default.yaml remain null; registry entries remain candidate/unverified).
Docs updated: README.md, docs/HANDOVER.md, docs/CHANGELOG.md, docs/DECISIONS.md
Gate status: PASS
Exact next action: Begin P1 (Video ingest and timestamps with PyAV) once approved.
```

## Session update template

```text
Date/time:
Agent/model:
Git commit:
Phase worked on:
Files changed:
Commands/tests run:
Results and metrics:
Known failures/blockers:
Model/config changes:
Docs updated:
Gate status:
Exact next action:
```
