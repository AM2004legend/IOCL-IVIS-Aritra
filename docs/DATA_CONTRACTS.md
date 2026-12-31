# IVIS data contracts (V1)

All internal modules exchange canonical records. Vendor-specific output is translated at the adapter boundary.

## Time conventions

- Video timeline: `timestamp_seconds` as floating-point seconds from clip start, derived from `pts * time_base`.
- Sensor wall clock: ISO-8601 UTC timestamp with `Z` or explicit offset.
- When synchronizing sensor and video time, store the mapping/offset and uncertainty explicitly. Do not assume video clip start equals sensor UTC start.
- Speed: km/h. Distance/range: metres. Pixel coordinates: `(x, y)` in source-frame coordinates unless explicitly named otherwise.

## Core records (conceptual)

### FrameRecord

- `session_id: str`
- `frame_index: int`
- `pts: int | None`
- `time_base_num: int | None`
- `time_base_den: int | None`
- `timestamp_seconds: float | None`
- `image_bgr: ndarray` (runtime only; never serialize raw arrays to SQLite)

### Detection

- `frame_index: int`
- `timestamp_seconds: float`
- `class_id: int`
- `class_name_raw: str`
- `canonical_vehicle_class: str`
- `confidence: float` in [0,1]
- `bbox_xyxy: [x1,y1,x2,y2]`

### TrackObservation

- `session_id: str`
- `track_id: str | int` (unique only within session)
- `frame_index: int`
- `timestamp_seconds: float`
- `canonical_vehicle_class: str`
- `bbox_xyxy: [x1,y1,x2,y2]`
- `ground_contact_point_xy: [x,y] | null`
- `detection_confidence: float`

### PlateObservation

- `session_id`, `track_id`, `frame_index`, `crop_id`, `crop_path`
- `detector_confidence`
- `ocr_model_id`
- `raw_text`
- `normalized_text`
- `ocr_confidence: float | null`
- `timestamp_seconds`

Preserve OCR raw text. Normalization may remove spaces or apply documented formatting rules, but must not infer or substitute ambiguous characters.

### SpeedMeasurement

- `measurement_id: str`
- `timestamp_utc: str | null`
- `video_time_ms: int | null`
- `speed_kmh: float`
- `range_m: float | null`
- `direction: approaching | receding | unknown | null`
- `source_type: STATIC_HOMOGRAPHY | STATIC_GATE | FIXED_RADAR_REPLAY | HANDHELD_LIDAR_REPLAY | PHYSICAL_SENSOR`
- `sensor_id: str | null`
- `quality: float | null` (only if sensor/provider defines a meaningful scale)
- `speed_uncertainty_kmh: float | null`
- `is_simulated: bool`
- `target_lock_status: bool | null`

Do not invent quality/confidence semantics. A provider must document the meaning and range.

### VehicleEvent (SQLite persistent form)

Required or nullable fields:

- `event_id`, `session_id`, `created_at`
- `operating_mode`: `STATIC_CAMERA` or `DYNAMIC_HANDHELD_REPLAY`
- `video_source_id`, `camera_id`, `site_id`, `zone_id`
- `track_id`, `vehicle_class`
- `plate_text`, `plate_text_raw`, `plate_confidence`
- `speed_kmh`, `speed_source`, `speed_uncertainty_kmh`, `speed_limit_kmh`, `is_violation`
- `is_simulated`, `direction`, `measurement_timestamp`, `video_time_ms`
- `calibration_id`, `sensor_id`, `sensor_measurement_id`
- `association_status`: `CONFIRMED`, `REVIEW_REQUIRED`, `UNCONFIRMED`, `NOT_APPLICABLE`
- `evidence_vehicle_image`, `evidence_plate_image`
- `review_status`: `PENDING`, `ACCEPTED`, `REJECTED`, `NOT_REQUIRED`
- `model_versions_json`

`is_violation` is nullable when speed or speed limit is missing. The threshold comparison rule must be configured/documented; do not invent a grace margin.

## Sensor replay sample (simulation only)

```json
{
  "schema_version": "1.0",
  "measurement_id": "SIM-LIDAR-00012",
  "timestamp_utc": "2026-12-30T14:32:18.500Z",
  "speed_kmh": 68.4,
  "range_m": 35.2,
  "direction": "approaching",
  "measurement_source": "simulated_lidar",
  "sensor_quality": 0.96,
  "target_lock_status": true,
  "sensor_id": "SIM-SENSOR-01",
  "is_simulated": true
}
```

This sample deliberately has no IVIS `track_id`; association must be computed. In test fixtures, ground-truth track association belongs in a separate expected-results file.

## Violation rule

A violation can only be `true` when there is a valid speed measurement, configured speed limit and accepted rule. If association is not confirmed, mark event for review rather than automatically attributing a violation to a vehicle.
