# IVIS Architecture — fixed V1 baseline

## 1. Architectural decision

IVIS V1 is a **single-process modular monolith**. The application is one local Python program with clear modules and interfaces. No network service is required between its internal components.

The architecture intentionally separates perception from measurement:

- Computer vision detects, classifies and tracks vehicles and reads plates.
- A speed provider supplies a speed measurement or a calibrated video-derived estimate.
- An association engine connects that measurement to a tracked vehicle.
- An event engine validates and stores the result.

This prevents model-specific logic from leaking into sensor, database or UI code.

## 2. Logical pipeline

```mermaid
flowchart TD
    A[Recorded clip] --> B[PyAV VideoSource + PTS]
    B --> C[Normalized frames]
    C --> D[VehicleDetector: DAMO-YOLO-T]
    D --> E[VehicleTracker: ByteTrack]
    E --> F[Track observations]
    F --> G[PlateDetector]
    G --> H[Plate crop observations]
    H --> I[OCR adapters: Awiros / FastPlateOCR]
    I --> J[Temporal OCR aggregation]
    F --> K[StaticVideoSpeedProvider]
    L[Fixed radar replay] --> M[SpeedProvider normalizer]
    N[Handheld LiDAR replay] --> M
    K --> O[Normalized speed measurements]
    M --> O
    J --> P[Measurement association + event engine]
    O --> P
    F --> P
    P --> Q[SQLite EventRepository]
    P --> R[Local EvidenceStore]
    Q --> S[Streamlit UI]
    R --> S
```

## 3. Fixed stack

| Layer | V1 technology | Responsibility |
|---|---|---|
| Language/runtime | Python 3.12 (fallback 3.11) | Main application |
| Video ingest | PyAV | Decode frames; preserve PTS/time base |
| Image processing | OpenCV | Crop, resize, annotate, calibrate and transform geometry |
| Vehicle detector | UVH-26 DAMO-YOLO-T | Initial Indian-traffic vehicle detection candidate |
| Tracker | ByteTrack | Track IDs over frames for static camera |
| Plate detector | Dedicated verified detector | Locate plate within vehicle/frame |
| OCR | Awiros + FastPlateOCR adapters | OCR comparison; one selected after benchmark |
| Speed | Shared SpeedProvider abstraction | Camera estimate and replay readings |
| Database | SQLite | Sessions and events |
| Evidence | Local file store | Vehicle/plate crops and processed artifacts |
| UI | Streamlit | Local prototype interface |
| Tests | pytest | Unit, contract, integration and regression tests |

## 4. Module boundaries

Suggested source layout (implementation may refine filenames but must preserve responsibilities):

```text
src/ivis/
  domain/             # Canonical dataclasses/enums and validation
  video/              # PyAV reader, VideoSource
  perception/         # VehicleDetector adapters and normalized detections
  tracking/           # VehicleTracker and ByteTrack adapter
  plates/             # PlateDetector, OCR adapters, temporal voting
  speed/              # SpeedProvider interface and providers
  association/        # Time/spatial sensor-to-track matching
  events/             # Event orchestration, validation, rules
  storage/            # SQLite repositories and EvidenceStore
  ui/                 # Streamlit views/controllers
  config/             # Typed config loading/validation
  observability/      # Logging and timing metrics
```

Keep import dependencies directed inward toward domain contracts. UI must not import vendor model internals. Event and storage code must not know which OCR vendor produced the plate text.

## 5. Required interfaces

### VideoSource

Input: clip path and decode options.
Output: `FrameRecord(session_id, frame_index, pts, time_base_num, time_base_den, timestamp_seconds, image_bgr)`.

### VehicleDetector

Input: frame image and optional ROI/config.
Output: list of normalized `Detection` objects. Adapter-specific tensors/dicts are converted inside the adapter.

### VehicleTracker

Input: timestamped detection list for a frame.
Output: normalized `TrackObservation` list. Track IDs are scoped to a session and are not permanent vehicle identity.

### PlateDetector

Input: frame and candidate vehicle region/track context.
Output: plate bounding boxes and saved/cropped plate image records. Plate detection confidence is distinct from OCR confidence.

### PlateOCR

Input: plate crop.
Output: raw transcription, normalized transcription, optional confidence, model ID and timing. Preserve raw output.

### SpeedProvider

Input: session/time window and required context.
Output: zero or more `SpeedMeasurement` objects with timestamp, km/h, source, simulation flag and uncertainty/quality fields.

### MeasurementAssociator

Input: speed measurement, track observations, calibration and sensor geometry.
Output: candidate track(s), association status and reason. Never silently resolve ambiguity.

### EventRepository / EvidenceStore

Persist validated event metadata and evidence references. Evidence filenames must be unique and deterministic enough for traceability; do not overwrite evidence from a prior event.

## 6. Vehicle detection specifics

Initial candidate: IISc AIM UVH-26 `DAMO-YOLO-T`, majority-voting checkpoint. The repository lists DAMO-T and DAMO-L and gives a UVH-26 class file. The adapter must inspect and pin the exact revision, checkpoint and class list. Build a mapping from UVH classes to IVIS canonical classes (e.g., passenger_car, truck, bus, two_wheeler, other_vehicle) without assuming class order.

The model's Indian traffic training context is a reason to evaluate it, not proof that it will generalize to refinery roads, unusual industrial vehicles or camera viewpoints.

## 7. Tracking

ByteTrack is the fixed-camera V1 tracker. Its purpose is data association across frames, not vehicle recognition or plate reading. Track IDs expire and may fragment; they are session identifiers, not vehicle registration numbers.

BoT-SORT may be evaluated in a future moving-camera phase, but do not add a second V1 pipeline prematurely.

## 8. Plate recognition

Plate recognition is a two-stage design:

1. Plate detector returns a crop.
2. OCR returns character transcription.

Awiros and FastPlateOCR consume identical crop IDs in benchmark mode. Evaluate plate detector recall separately; OCR accuracy on manually cropped perfect plates is not end-to-end ANPR accuracy.

Temporal voting operates only on observations belonging to the same track and compatible time interval. Use confidence weighting only when the OCR model exposes a calibrated/meaningful confidence. Otherwise use documented vote logic and report its limitations. Low-confidence or conflicting results can be `UNKNOWN` / `REVIEW_REQUIRED`.

## 9. Speed providers

- `StaticVideoSpeedProvider`: experimental calibrated estimate using road-plane homography/trajectory or virtual gates. Use the ground-contact point, not bbox centre or plate centre.
- `FixedRadarReplayProvider`: reads simulated fixed-radar measurements from CSV/JSONL.
- `HandheldLidarReplayProvider`: reads simulated handheld-LiDAR measurements plus targeting context.
- Future `PhysicalSensorProvider` implementations must preserve the same normalized measurement contract and must not assume the sensor knows IVIS track IDs.

Camera speed must not be computed from pixel displacement alone. Use PyAV timestamps, physical calibration and independent validation.

## 10. Association rules

Association is a separate component. Use measurement timestamp, video timestamp alignment, known sensor/camera geometry, calibrated aiming region, range/direction and target-lock fields if available. The exact algorithm may initially be conservative.

- Exactly one supported candidate: eligible for `CONFIRMED` only if calibration/temporal gates pass.
- No candidates: `UNCONFIRMED`.
- Multiple candidates or poor geometry/timing: `REVIEW_REQUIRED`.
- Never choose nearest bounding-box centre as the only rule.

## 11. Event and evidence model

The event schema is defined in `docs/DATA_CONTRACTS.md`. Every event records its speed source, simulated status, associated measurement ID, model versions, review state and evidence references. Keep raw OCR alongside normalized plate text.

## 12. Local runtime and performance

The target machine has 16 GB RAM and no CUDA. Load models once per session/process, stream frames, limit retained crops, and measure stage timing. Do not build real-time assumptions into design. Report clip processing time, FPS, peak RAM and model load times.

Evaluate ONNX Runtime CPU/OpenVINO only after a measured baseline. Do not add AMD GPU paths as a V1 dependency.
