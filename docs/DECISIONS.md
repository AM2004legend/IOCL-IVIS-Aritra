# IVIS Architecture Decision Log

Use this log to keep decisions understandable when the coding agent or base model changes. Append new decisions; do not erase old ones.

## ADR-001 — Modular monolith for V1

- **Status:** Accepted
- **Decision:** One local Python process with modular internal components.
- **Reason:** Single developer, local recorded clips, 16 GB CPU-only laptop, no multi-node or live-stream requirement in V1.
- **Consequences:** No microservices, FastAPI, Redis, Kafka, Kubernetes, Docker or distributed storage in V1. Interfaces still allow future adapters.

## ADR-002 — PyAV + OpenCV split

- **Status:** Accepted
- **Decision:** PyAV for video decoding and timestamps; OpenCV for image processing and geometry.
- **Reason:** Speed calculations require reliable time; image calibration and transforms belong in OpenCV.
- **Consequence:** Keep a timestamp-aware `FrameRecord` contract. Missing PTS must be explicit.

## ADR-003 — UVH-26 DAMO-YOLO-T as initial vehicle-detector candidate

- **Status:** Accepted as candidate; validation pending
- **Decision:** Start with IISc AIM UVH-26 DAMO-YOLO-T MV checkpoint.
- **Reason:** UVH-26 targets Indian traffic and offers multiple vehicle classes and a Tiny DAMO-YOLO variant. This is more context-relevant for evaluation than assuming a generic detector is best.
- **Caveat:** Indian urban traffic is not identical to refinery/industrial footage. Verify the exact checkpoint revision, class list, code/weight licence and runtime. Benchmark on target-like clips.
- **Rollback/alternative:** Keep detector adapter stable; evaluate another UVH-26 model or D-FINE/other detector only after a benchmark-driven decision.

## ADR-004 — ByteTrack for fixed-camera V1

- **Status:** Accepted
- **Decision:** ByteTrack is the V1 static-camera tracker.
- **Reason:** Fixed camera is the V1 scope; maintain track IDs without adding appearance/ReID complexity.
- **Consequence:** BoT-SORT remains a future moving-camera candidate, not part of the first implementation.

## ADR-005 — Awiros vs FastPlateOCR bake-off

- **Status:** Accepted; winner not selected
- **Decision:** Evaluate Awiros Indian ANPR OCR and FastPlateOCR on identical frozen plate crops.
- **Reason:** Need Indian plate accuracy and CPU performance measured locally. Awiros has an Indian-plate-specific model card; FastPlateOCR offers lightweight OCR/ONNX options, but exact pretrained model suitability for Indian plates is not assumed.
- **Consequence:** Keep two adapters and a common output contract. No model winner until benchmark and licence review are complete.

## ADR-006 — Separate plate detector from OCR

- **Status:** Accepted
- **Decision:** Plate detection and text recognition are distinct components and metrics.
- **Reason:** OCR cannot read a plate that was not detected/cropped. Need to distinguish detector recall from OCR-on-crop accuracy.

## ADR-007 — Speed is a separate provider from perception

- **Status:** Accepted
- **Decision:** Vehicle detector/tracker do not measure speed. Use `SpeedProvider` abstraction for camera-calibrated estimate and sensor streams.
- **Reason:** Image-space boxes alone are not physical speed; industrial measurement may need actual sensor.

## ADR-008 — Simulated sensor replay before hardware

- **Status:** Accepted
- **Decision:** V1 uses timestamped radar/LiDAR replay data; physical sensor adapters are future work.
- **Consequence:** Propagate `is_simulated=true` all the way to event/UI/export. Replay validates software flow only.

## ADR-009 — SQLite + local evidence + Streamlit

- **Status:** Accepted
- **Decision:** Use SQLite, local evidence files and Streamlit for V1.
- **Reason:** One local developer machine and prototype workflow.
- **Consequence:** Revisit database/UI only when multi-user or plant-network requirements are established.

## ADR-010 — CPU-first development

- **Status:** Accepted
- **Decision:** CPU-first for AMD Ryzen 7 7730U / 16 GB / no CUDA target.
- **Reason:** CUDA unavailable; performance must be measured on actual laptop.
- **Consequence:** Do not claim real-time. Evaluate ONNX Runtime CPU/OpenVINO after baseline only.

## ADR-011 — Canonical repository layout and dependency-free domain layer (P0)

- **Status:** Accepted
- **Decision:** Move the initial root-level spec docs into `docs/` and `model_registry.json` into `config/` (keeping `AGENTS.md` at root). Implement `src/ivis/domain/` using Python stdlib dataclasses and `Protocol` interfaces, with `PyYAML` as the only runtime dependency in P0 and `pytest`/`ruff` in the `dev` extra.
- **Reason:** All paths in `AGENTS.md` and internal docs reference `docs/...` and `config/model_registry.json`. Keeping the domain layer dependency-free avoids pulling NumPy/OpenCV/PyAV/ML packages into P0 tests and ensures clean inward dependency direction.
- **Consequences:** Optional dependency groups (`video`, `ui`) remain deferred until their respective phases (P1, P8).

## Future decisions

Append ADR-012 onward. For a model switch, use `docs/MODEL_SWITCH_PROTOCOL.md` and preserve all prior records.
