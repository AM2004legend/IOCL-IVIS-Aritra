"""Conservative sensor-to-track association engine (P6).

Matches a `SpeedMeasurement` to tracked vehicles using:
- Video/sensor timestamp window alignment (`time_tolerance_ms`)
- Calibrated aim region / FOV / boresight geometry (never nearest bbox centre alone!)
- Range gating when both `measurement.range_m` and a `RoadPlaneCalibration` exist
- Direction gating when both measurement and track direction are available
- Target-lock gating for handheld LiDAR readings

Zero candidates -> `UNCONFIRMED`.
One candidate -> `CONFIRMED`.
Multiple candidates -> `REVIEW_REQUIRED`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from ivis.domain.contracts import AssociationResult, SpeedMeasurement, TrackObservation
from ivis.domain.enums import AssociationStatus, Direction
from ivis.domain.exceptions import CalibrationError


def _bbox_intersects_rect(
    bbox: tuple[float, float, float, float],
    rect: tuple[float, float, float, float],
) -> bool:
    ax1, ay1, ax2, ay2 = bbox
    bx1, by1, bx2, by2 = rect
    return ax1 <= bx2 and ax2 >= bx1 and ay1 <= by2 and ay2 >= by1


def _point_near_bbox(
    point: tuple[float, float],
    bbox: tuple[float, float, float, float],
    radius: float,
) -> bool:
    px, py = point
    x1, y1, x2, y2 = bbox
    cx = max(x1, min(px, x2))
    cy = max(y1, min(py, y2))
    return math.hypot(px - cx, py - cy) <= radius


class ConservativeAssociator:
    """Implements IVIS `MeasurementAssociator` with conservative ambiguity handling."""

    def __init__(self, *, strict_calibration: bool = False) -> None:
        self.strict_calibration = strict_calibration

    def _validate_calibration(
        self,
        calibration: dict[str, Any] | None,
    ) -> tuple[bool, str | None]:
        if not calibration or not isinstance(calibration, dict):
            return False, "Missing calibration/aim-region geometry."
        has_rect = "aim_region_xyxy" in calibration and len(calibration["aim_region_xyxy"]) == 4
        has_bore = "boresight_xy" in calibration and len(calibration["boresight_xy"]) == 2
        if not (has_rect or has_bore):
            return False, "Calibration must define aim_region_xyxy or boresight_xy."
        return True, None

    def _in_aim_region(
        self,
        obs: TrackObservation,
        calibration: dict[str, Any],
    ) -> bool:
        if "aim_region_xyxy" in calibration:
            rect = tuple(float(v) for v in calibration["aim_region_xyxy"])
            return _bbox_intersects_rect(obs.bbox_xyxy, rect)  # type: ignore[arg-type]
        bore = tuple(float(v) for v in calibration["boresight_xy"])
        radius = float(calibration.get("boresight_radius_px", 20.0))
        return _point_near_bbox((bore[0], bore[1]), obs.bbox_xyxy, radius)

    def _estimate_track_range_m(
        self,
        obs: TrackObservation,
        calibration: dict[str, Any],
    ) -> float | None:
        road_cal = calibration.get("road_plane_calibration")
        if road_cal is None or obs.ground_contact_point_xy is None:
            return None
        wx, wy = road_cal.image_to_world(*obs.ground_contact_point_xy)
        return float(math.hypot(wx, wy))

    def associate(
        self,
        measurement: SpeedMeasurement,
        tracks: Sequence[TrackObservation],
        calibration: dict[str, Any] | None = None,
    ) -> AssociationResult:
        """Conservatively associate `measurement` with candidate tracks."""
        cal_ok, cal_err = self._validate_calibration(calibration)
        if not cal_ok:
            if self.strict_calibration:
                raise CalibrationError(cal_err or "Invalid calibration.")
            return AssociationResult(
                measurement_id=measurement.measurement_id,
                status=AssociationStatus.UNCONFIRMED,
                candidate_track_ids=(),
                reason=cal_err or "Invalid calibration.",
            )
        assert calibration is not None

        if measurement.target_lock_status is False:
            return AssociationResult(
                measurement_id=measurement.measurement_id,
                status=AssociationStatus.UNCONFIRMED,
                candidate_track_ids=(),
                reason="Sensor reports target_lock_status=False; cannot confirm target.",
            )

        if measurement.video_time_ms is None:
            return AssociationResult(
                measurement_id=measurement.measurement_id,
                status=AssociationStatus.UNCONFIRMED,
                candidate_track_ids=(),
                reason="Measurement lacks aligned video_time_ms.",
            )

        meas_time_s = measurement.video_time_ms / 1000.0
        time_tol_s = float(calibration.get("time_tolerance_ms", 250.0)) / 1000.0
        range_tol_m = float(calibration.get("range_tolerance_m", 5.0))
        track_directions: dict[int | str, Direction] = calibration.get("track_directions", {})

        # Group observations by track_id and pick the observation closest in time within tolerance
        best_by_track: dict[int | str, TrackObservation] = {}
        grouped: dict[int | str, list[TrackObservation]] = defaultdict(list)
        for obs in tracks:
            if abs(obs.timestamp_seconds - meas_time_s) <= time_tol_s:
                grouped[obs.track_id].append(obs)
        for track_id, obs_list in grouped.items():
            best_by_track[track_id] = min(
                obs_list, key=lambda o: abs(o.timestamp_seconds - meas_time_s)
            )

        if not best_by_track:
            return AssociationResult(
                measurement_id=measurement.measurement_id,
                status=AssociationStatus.UNCONFIRMED,
                candidate_track_ids=(),
                reason="No vehicle tracks within calibrated time tolerance.",
            )

        candidates: list[int | str] = []
        for track_id, obs in sorted(best_by_track.items(), key=lambda item: str(item[0])):
            if not self._in_aim_region(obs, calibration):
                continue

            # Optional range gate
            if measurement.range_m is not None:
                est_range = self._estimate_track_range_m(obs, calibration)
                if est_range is not None and abs(est_range - measurement.range_m) > range_tol_m:
                    continue

            # Optional direction gate
            if measurement.direction in {Direction.APPROACHING, Direction.RECEDING}:
                track_dir = track_directions.get(track_id)
                if track_dir in {Direction.APPROACHING, Direction.RECEDING}:
                    if track_dir != measurement.direction:
                        continue

            candidates.append(track_id)

        if len(candidates) == 0:
            return AssociationResult(
                measurement_id=measurement.measurement_id,
                status=AssociationStatus.UNCONFIRMED,
                candidate_track_ids=(),
                reason="No track matched calibrated aim region, range, and direction gates.",
            )
        if len(candidates) == 1:
            selected = candidates[0]
            return AssociationResult(
                measurement_id=measurement.measurement_id,
                status=AssociationStatus.CONFIRMED,
                candidate_track_ids=(selected,),
                selected_track_id=selected,
                reason="Single track satisfied time, aim-region, range, and direction gates.",
            )
        return AssociationResult(
            measurement_id=measurement.measurement_id,
            status=AssociationStatus.REVIEW_REQUIRED,
            candidate_track_ids=tuple(candidates),
            reason=f"Ambiguous association: {len(candidates)} plausible tracks in aim region.",
        )
