# AGENTS.md — IVIS project rules

This file is the top-level instruction contract for every coding agent working in this repository (Antigravity, IDE agents, or future model replacements).

## 1. Read these files first

Before changing code, read in this order:

1. `README.md`
2. `docs/PRD.json`
3. `docs/ARCHITECTURE.md`
4. `docs/IMPLEMENTATION_PLAN.md`
5. `config/model_registry.json`
6. `docs/MODEL_REGISTRY.md`
7. `docs/MODEL_SWITCH_PROTOCOL.md`
8. `docs/HANDOVER.md`
9. `docs/DECISIONS.md`

If repository state conflicts with documentation, inspect git history and tests, then update the documents through a recorded decision. Do not silently choose whichever is convenient.

## 2. Non-negotiable architecture

- **One Python application; modular monolith; single process for V1.**
- **Python 3.12 preferred**, Python 3.11 only when a required dependency cannot be supported on 3.12 and the reason is recorded.
- **PyAV** owns video decoding and trustworthy frame PTS/time-base handling.
- **OpenCV** owns image processing, camera calibration and geometric transforms.
- **DAMO-YOLO-T / UVH-26** is the initial vehicle-detector candidate; not validated until its phase gate passes.
- **ByteTrack** is the V1 static-camera tracker. BoT-SORT is not part of the required V1 pipeline.
- Plate detection is a separate model from vehicle detection.
- **Awiros ANPR OCR and FastPlateOCR are both benchmark candidates.** No winner is assumed. Both must see the same frozen plate-crop set.
- One shared `SpeedProvider` interface supports camera estimation and sensor replay providers.
- One shared event/association engine is used across speed sources and operating modes.
- **SQLite + local evidence files + Streamlit** for V1.
- CPU-first. The developer machine is AMD Ryzen 7 7730U, 16 GB RAM, integrated AMD Radeon, no CUDA. Do not assume NVIDIA/CUDA.

## 3. Do not introduce in V1 without an approved ADR

FastAPI, React, PostgreSQL, Redis, Kafka, Celery, Kubernetes, Docker, cloud object storage, remote inference APIs, microservices, distributed queues, live ONVIF camera ingest, physical sensors or a multi-machine deployment.

A dependency is not forbidden just because it is new; however, it must serve the current phase, be lightweight, have a suitable licence and be recorded in the dependency and decision docs.

## 4. Phase gates — no skipping

Follow `docs/IMPLEMENTATION_PLAN.md` exactly: P0 → P1 → P2 → P3 → P4 → P5 → P6 → P7 → P8 → P9.

- Work on one phase at a time.
- Run its tests and inspect the actual output before moving forward.
- If a gate fails, stop and fix it. Do not build downstream features on top of a broken stage.
- Mocks may test interfaces, but mocks do not count as model validation or phase completion when real model execution is an exit criterion.
- Record exact commands, environment, pass/fail, metrics and limitations.

## 5. Interfaces and contracts

Keep these behind explicit interfaces and normalized types:

- `VideoSource`
- `VehicleDetector`
- `VehicleTracker`
- `PlateDetector`
- `PlateOCR`
- `SpeedProvider`
- `MeasurementAssociator`
- `EventRepository`
- `EvidenceStore`

Downstream modules must consume canonical IVIS objects, not vendor-specific output dictionaries. A model switch should normally change only an adapter and registry entry, not event schemas, storage or UI.

## 6. Accuracy, uncertainty and safety

- Detector boxes are image coordinates, not physical measurements.
- Speed requires measured/calibrated physical distance and elapsed time or an external sensor measurement.
- For homography, use road-plane points; estimate tyre/ground-contact points, not bbox centres or plate centres.
- Camera speed is experimental until validated against independent ground truth.
- Sensor association uses time and calibrated geometry/aim region plus range/direction where available. Never use nearest bbox centre alone.
- Zero or multiple plausible aim-region tracks => `UNCONFIRMED` or `REVIEW_REQUIRED`.
- Preserve raw OCR outputs. Never turn uncertain characters into a confident plate. Use `UNKNOWN` when necessary.
- Every replay sensor measurement must remain `is_simulated=true` in UI, database and export.
- Do not claim enforcement-grade, legal-for-challan or certified performance.

## 7. Model and licence governance

Before any checkpoint is downloaded or selected:

1. Verify repository, exact immutable revision, checkpoint file path and checksum.
2. Verify model architecture/code, preprocessing, labels/class order, input dimensions and output format.
3. Verify code, checkpoint, training dataset and dependency licences separately; repository badge alone is not enough.
4. Record source URL, revision, SHA256, licence evidence, package versions and usage notes in `config/model_registry.json` and `docs/MODEL_REGISTRY.md`.
5. Avoid large dataset downloads; download only required weights/config/class file after disk-space check.

Never overwrite or delete the old model registry entry or historical benchmark report when switching models.

## 8. Model-switch protocol

Follow `docs/MODEL_SWITCH_PROTOCOL.md` for every detector, tracker, plate detector or OCR change. At minimum:

- Add a new registry entry; mark it `candidate` first.
- Keep the old entry and mark it `retired` only after acceptance.
- Add a decision record with reason and benchmark comparison.
- Run adapter tests, stage tests, downstream contract tests and relevant end-to-end regression tests.
- Update `docs/HANDOVER.md`, `docs/CHANGELOG.md`, the model registry and active config.

## 9. Data handling

- V1 uses lawful, permissioned sample footage and synthetic sensor replay.
- No cloud upload of video, plates or sensor readings unless explicitly approved and documented.
- Keep raw data and derived evidence local by default.
- Do not commit private footage, plate images, credentials, `.env`, large weights or proprietary data to Git.
- Include synthetic/fixture test material where possible; keep data provenance clear.

## 10. Code quality

- Prefer readable, typed, small modules and explicit configuration.
- Add unit tests for each component and contract tests at module boundaries.
- Avoid giant notebooks as the product implementation.
- Do not add silent fallbacks that change model, source or speed units.
- Fail loudly with actionable messages when config, checkpoint, timestamps or calibration are invalid.
- Use structured logging; never log secrets or unnecessary personal data.

## 11. Required agent status report

At each phase boundary, report:

- Phase ID/name and scope
- Files changed
- Tests/commands actually run
- Test results and key metrics
- Hardware/software environment
- Failures, limitations and unresolved risks
- Docs updated
- `PASS` or `FAIL` for the exit gate
- Next phase (only if PASS)

Update `docs/HANDOVER.md` before ending a work session. Be honest: “not run” is not “passed.”
