# IVIS processing pipelines and execution contracts

## A. Static camera pipeline

1. Create an `IVISSession` for the clip and camera/calibration profile.
2. Decode each frame with PyAV and produce `FrameRecord`; carry exact PTS/time base.
3. Run vehicle detector adapter (DAMO-YOLO-T candidate) and normalize detections.
4. Run ByteTrack with ordered timestamps; emit per-frame `TrackObservation` records.
5. On selected frames/tracks, call plate detector. Select high-quality crops by size, blur/angle/occlusion heuristics; cap crops per track to avoid waste.
6. In evaluation mode, run both OCR adapters on same crop IDs. In selected mode, use one configured OCR model. Preserve raw results.
7. Temporal aggregator combines OCR results per track. It must not combine across track IDs or across unrelated sessions.
8. Static speed provider uses valid calibration and ground-contact trajectory. If calibration/time is invalid, it returns no measurement plus a reason, not a guessed speed.
9. Event service joins track, plate and speed data using session/track/time contracts.
10. Save evidence and event. Display source, confidence/uncertainty and review state.

## B. Fixed radar replay pipeline

CSV/JSONL replay → schema validation → unit/time normalization → `SpeedMeasurement` → association engine → event service. The event stores replay source and simulated marker.

## C. Handheld LiDAR replay pipeline

LiDAR replay + video session + sensor-to-camera calibration → normalized measurement → aim-region projection at measurement time → candidate track intersection → conservative decision → event service. If time/geometry are insufficient or more than one vehicle is plausible, require review.

## D. OCR bake-off pipeline

Frozen manifest + crop bytes → `AwirosOCRAdapter` and `FastPlateOCRAdapter` → normalized `OCRResult` JSONL → same evaluator → metrics/report. Keep the model outputs unmodified in a raw field. A normalization layer may standardize whitespace/case but not correct characters by guessing.

## E. Model change pipeline

New model candidate → provenance and licence check → new registry entry → adapter integration → fixed benchmark → downstream contract/regression tests → ADR + handover update → promote active only after gate and owner decision.

## Failure handling

Every pipeline stage should produce a structured failure record with session/frame/track/crop/measurement identifiers where available. Do not crash the full session for one unreadable plate or one bad sensor record unless the session-level contract is invalid. Never silently discard failed cases from benchmark metrics.
