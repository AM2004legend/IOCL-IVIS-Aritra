# IVIS testing and benchmarking strategy

## Principles

1. Test every module independently before integration.
2. Use canonical contracts so a model can be swapped without rewriting downstream code.
3. Split evaluation by original clip/session, not adjacent frames, to avoid leakage.
4. Freeze the final test set; do not adjust thresholds against it.
5. Report hardware, software, model revision, exact dataset version and sample counts.
6. A model card number is not an IVIS result. Local benchmarks are required.

## Test layers

| Layer | Examples | Purpose |
|---|---|---|
| Unit | timestamp conversion, coordinate transform, plate normalizer, speed units | Pure logic correctness |
| Adapter contract | detector output, OCR output, speed provider schema | Vendor/model isolation |
| Integration | video → detector → tracker; track → plate; replay → association | Component interaction |
| System/E2E | demo clip → event → evidence → UI | User workflow |
| Performance | FPS, p50/p95 stage latency, peak RAM | Laptop feasibility |
| Regression | frozen clips/crops + prior expected outputs | Detect model or code regressions |

## Stage-specific metrics

### Video
- Frame count, timestamp monotonicity, timestamp gaps, decode errors.
- PTS/time-base correctness. Record whether native PTS exists.

### Vehicle detection
- Precision, recall and mAP where annotations support it.
- False positives and missed vehicle instances.
- Per-class results and confusion matrix.
- Inference time per frame, model load time, peak RAM.
- Test on plant-like viewpoint/vehicle types, not only generic road scenes.

### Tracking
- IDF1/HOTA/MOTA if ground-truth tracks are available.
- ID switches, track fragmentation, track duration and lost-track rate.
- Qualitative overlays for crossing and occlusion scenarios.

### Plate detector
- Plate recall (especially important because OCR cannot recover an undetected plate).
- Precision, IoU-based detection metrics, crop quality and false crops.
- Stratify by plate size, angle, blur, glare and occlusion.

### OCR bake-off
- Full-string exact-match accuracy.
- Character error rate (CER).
- Single-row and double-row exact match separately.
- State/format coverage where labels permit.
- False confident transcription rate; abstention/UNKNOWN rate.
- p50/p95 latency and peak RAM on CPU.
- Same frozen crops, byte hashes, and preprocessing rules for both OCR systems.
- Record model IDs and package versions per prediction.

### Speed
- MAE in km/h, median absolute error, 95th percentile absolute error, signed bias.
- Results grouped by speed band, distance, view angle, vehicle type and clip.
- Ground-truth instrument type, its calibration and uncertainty.
- Report invalid calibration/time frames separately; do not silently drop failures.

### Sensor-to-track association
- Precision/recall and accuracy on labelled, unambiguous scenes.
- Ambiguous scene review rate and unsafe false-confirmation rate.
- Test zero, one and multiple candidates in aim region.

## Provisional project targets

The following are starting targets inherited from the architecture review, not achieved performance or external product requirements:

- Static camera speed: MAE ≤ 2 km/h; 95% within ±4 km/h.
- Full plate exact match ≥ 85% on human-readable annotated samples.
- Wrong plate marked certain ≤ 2%.
- Sensor association ≥ 95% on unambiguous scenes.
- Peak RAM ≤ 6 GB.
- Processing time ≤ 3× source clip duration.

The initial job is to measure a baseline. Report targets missed without manipulating the dataset or metric definitions. Do not claim industrial acceptance or enforcement-grade reliability.

## OCR dataset minimum and labels

Target 200 labelled Indian plate crops, of which at least 50 should be two-row plates if available. For every sample store:

- `crop_id`, image SHA256, source clip/session and timestamp;
- ground-truth plate string verified by a human;
- plate layout (single/double row/other);
- readability flag and reason if unreadable;
- distance/angle/lighting/blur/occlusion labels if known;
- data provenance and permission.

If sample count or two-row count is below target, disclose the shortfall and limit conclusions.

## Benchmark output schema

Each run should emit a machine-readable `benchmark.json` plus CSV/Markdown summary. Include:

- run ID and date;
- git commit;
- machine OS/CPU/RAM/GPU;
- Python and package versions;
- model repo/revision/checkpoint/hash/licence note;
- dataset manifest hash and sample count;
- command and config;
- metrics and failure counts;
- latency and peak RAM;
- known limitations.
