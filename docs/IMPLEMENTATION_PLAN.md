# IVIS implementation plan — staged build with hard gates

**Rule:** One stage at a time. A failed exit gate stops the sequence. Fix and rerun before starting the next stage.

| Phase | Component | Main output | Gate |
|---|---|---|---|
| P0 | Repo/environment/contracts | Stable skeleton and test harness | Clean setup + basic tests pass |
| P1 | Video ingest | PyAV frame iterator with PTS | Timestamp tests pass |
| P2 | DAMO-YOLO-T detection | Normalized vehicle detections | CPU inference + class map + mini evaluation recorded |
| P3 | ByteTrack | Persistent per-session track IDs | Tracking quality and contract tests pass |
| P4 | Plate detection + OCR bake-off | Crops, Awiros/FastPlate results, temporal vote | Same-crop benchmark and plate-detector evaluation complete |
| P5 | Camera speed | Calibrated experimental speed provider | Geometry/time tests and independent reference comparison pass |
| P6 | Radar/LiDAR replay + association | Normalized replay and conservative matching | Multi-target/ambiguous tests pass |
| P7 | Events + SQLite + evidence | Persisted validated events | DB/evidence contract tests pass |
| P8 | Streamlit + integration | End-to-end local prototype | Demo workflow and regressions pass |
| P9 | Release/handover | Reproducible setup and results report | Clean checkout, complete metrics and known limitations |

## P0 — Repository baseline and environment

**Implement:** source layout, configuration loader, domain enums/dataclasses, logging, exception hierarchy, pytest setup, dependency groups, `.gitignore`, initial README.

**Do not:** download model weights, process video, create dashboard or add unnecessary services.

**Tests:** clean environment setup; config validation; import checks; schema serialization; pytest smoke test; git ignores secrets/data/weights.

**Exit gate:** documented setup succeeds on the owner's Windows CPU environment, basic tests pass, and the canonical contracts exist.

## P1 — Video ingest and timestamps

Implement PyAV `VideoSource`. Preserve native PTS/time base and derive seconds as `pts * time_base`. Do not replace missing PTS with guessed FPS timing without marking it as a fallback and invalid for calibrated speed. Support metadata extraction, safe frame iteration, explicit error handling and deterministic frame indices.

**Tests:** monotonic timestamps; correct frame count/index; variable-frame-rate fixture; missing PTS handling; corrupt/unsupported clip error; timestamp unit tests.

**Exit gate:** timing behavior is demonstrated and documented on at least two test clips. Speed estimation cannot begin until this phase passes.

## P2 — DAMO-YOLO-T vehicle detection

Pin `iisc-aim/UVH-26` immutable revision and download only needed files: DAMO-YOLO-T MV checkpoint, config and class list. Inspect the original inference code and dependency requirements before choosing an integration path. Record SHA256 and exact dependency versions. Map UVH classes to IVIS canonical categories explicitly. Use CPU inference.

**Tests:** model load; one-frame smoke inference; image-size/box bounds; confidence range; class mapping; deterministic adapter output schema; CPU latency and RAM measurement; small labelled evaluation.

**Exit gate:** real checkpoint runs on CPU, class map is verified, and a baseline report records dataset/sample provenance, precision/recall or AP where possible, missed/false detections, latency and RAM. If dependency/licensing/runtime issues block it, stop and propose a documented alternative before switching.

## P3 — ByteTrack

Integrate ByteTrack behind `VehicleTracker`. Feed normalized detections in timestamp order. Scope IDs to a session. Preserve per-frame bbox, class and timestamps. Build a visual overlay for debugging.

**Tests:** single vehicle, crossing paths, short occlusion, temporary missed detection, empty detections, multiple classes, reset between sessions; measure ID switches/fragmentation or IDF1 where ground truth is available.

**Exit gate:** tracker output follows the canonical contract and test clips show understandable stable tracks. Document tracker failure modes.

## P4 — Plate detector and OCR bake-off

First evaluate the plate detector. Verify its weight provenance, license, class labels, preprocessing and output dimensions. Plate detection recall is measured separately from OCR.

Create frozen crop dataset: immutable crop ID, crop file hash, ground truth, plate layout (one/two row), source video/session ID, conditions and permission/provenance. Target 200 Indian plate crops, including 50 double-row where feasible; disclose if fewer.

Implement `AwirosOCRAdapter` and `FastPlateOCRAdapter`. FastPlateOCR's exact pretrained model must be chosen based on model hub docs and licence; a global model is only a candidate, not automatically suitable for Indian plates. Awiros currently uses a PaddleOCR/PaddlePaddle-based inference path; verify Python/platform dependency support on Windows and Python version. If the dependencies conflict, evaluate via isolated local environments and normalize output JSONL.

**Metrics:** exact full-plate match; character error rate; one-row/two-row accuracy; abstention/UNKNOWN rate; false confident plate rate; p50/p95 latency; peak RAM; performance by image condition. Compare OCR on the same byte-identical crops. Separately report end-to-end plate detection + OCR performance.

**Exit gate:** both OCR candidate runs are reproducible on the same crop IDs; results are reported with package/model versions; winner decision is evidence-based and recorded in model registry/decision log. If neither meets acceptable accuracy, retain both as experimental and plan data/plate-crop improvements rather than claiming success.

## P5 — Static camera speed

Implement `StaticVideoSpeedProvider`. Calibration uses surveyed road-plane points and a documented coordinate system. Use four or more non-collinear point correspondences to estimate homography; validate with additional held-out points. Compute ground-contact points (tyre/road contact proxy) rather than box centres or plate positions. Estimate trajectory slope over multiple timestamped observations; virtual gates may provide a cross-check.

**Tests:** synthetic known geometry; homography round-trip/reprojection; timestamp units; speed conversion m/s to km/h; direction; missing calibration; invalid camera motion; outlier handling.

Validate against independent speed reference data with uncertainty documented. Do not tune and evaluate on the same clips.

**Exit gate:** geometry/time tests pass and a ground-truth report exists. Provisional targets are reference targets, not mandatory claims. If camera-only results are weak, preserve it as experimental and continue sensor provider work.

## P6 — Fixed radar and handheld LiDAR replay + association

Implement CSV/JSONL readers with explicit schema version and unit validation. Normalize all values into km/h, metres and one documented time basis. Store source type and `is_simulated=true`.

Association uses video/sensor time alignment, field-of-view or crosshair/boresight calibration, range/direction where available and track geometry. The simulated input must not contain an IVIS `track_id` as the matching answer. Ground-truth association may exist in a separate test-label file only.

**Tests:** one target; no target; two targets in aiming region; timing offset; range mismatch; direction mismatch; target lock false; invalid calibration. Confirm ambiguous cases become review-required/unconfirmed.

**Exit gate:** tests prove the conservative association behavior and replay provenance is visible end-to-end.

## P7 — Events, SQLite and evidence

Implement event service, repositories, migrations and evidence store. Validate enums, units, nullable data, `is_simulated`, model versions and association status. Evidence names must not collide. Store relative paths and verify file existence.

**Tests:** database create/migrate; insert/read/update review state; invalid event rejection; duplicate IDs; missing evidence; orphan prevention; JSON/CSV export; source/simulation preservation.

**Exit gate:** complete event schema and evidence workflow pass contract tests.

## P8 — Streamlit and integration

Build a simple local interface: select clip/session, start processing, view output/track overlays, show plate readings and uncertainty, show speed source and simulation marker, filter events, view evidence, mark review decision and export report. Keep UI thin; call application services.

**Tests:** service-level integration test and one manual documented E2E demo using sample data; verify no replay event appears as physical. Include empty/error states.

**Exit gate:** one clean local demo completes and all critical integration tests pass.

## P9 — Release and handover

Run complete test suite from documented setup. Freeze model versions and configs. Generate benchmark report, limitations, known bugs and demo script. Update handover and change log.

**Exit gate:** reproducible from clean checkout; test reports and provenance are complete; claims match evidence.
