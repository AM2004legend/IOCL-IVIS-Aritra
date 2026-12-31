"""Experimental static-camera speed provider using road-plane homography.

Uses ONLY `ground_contact_point_xy` (tyre/road-plane contact proxy) and real
timestamped `TrackObservation` trajectories. Never uses bounding-box centres or
plate centres as the physical speed point.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from ivis.domain.contracts import SpeedMeasurement, TrackObservation
from ivis.domain.enums import Direction, SpeedSource
from ivis.domain.exceptions import CalibrationError
from ivis.speed.calibration import RoadPlaneCalibration

MPS_TO_KMH = 3.6


def estimate_gate_speed_kmh(
    t1_seconds: float,
    t2_seconds: float,
    gate_distance_m: float,
) -> float:
    """Virtual-gate cross-check: distance (m) / elapsed time (s) * 3.6."""
    if gate_distance_m <= 0.0:
        raise ValueError(f"gate_distance_m must be > 0, got {gate_distance_m}.")
    dt = t2_seconds - t1_seconds
    if dt <= 0.0:
        raise ValueError(f"Gate crossing elapsed time must be > 0, got {dt}.")
    return float((gate_distance_m / dt) * MPS_TO_KMH)


class StaticVideoSpeedProvider:
    """Experimental `SpeedProvider` estimating speed from calibrated road geometry."""

    def __init__(
        self,
        calibration: RoadPlaneCalibration | None,
        *,
        min_observations: int = 3,
        min_duration_seconds: float = 0.20,
        max_plausible_speed_kmh: float = 200.0,
        outlier_mad_scale: float = 3.5,
    ) -> None:
        if calibration is None:
            raise CalibrationError(
                "StaticVideoSpeedProvider requires a valid RoadPlaneCalibration."
            )
        if min_observations < 2:
            raise ValueError("min_observations must be >= 2.")
        if min_duration_seconds <= 0.0:
            raise ValueError("min_duration_seconds must be > 0.")
        self.calibration = calibration
        self.min_observations = int(min_observations)
        self.min_duration_seconds = float(min_duration_seconds)
        self.max_plausible_speed_kmh = float(max_plausible_speed_kmh)
        self.outlier_mad_scale = float(outlier_mad_scale)

    def _infer_direction(self, velocity_xy: np.ndarray) -> Direction:
        if self.calibration.approaching_direction_xy is None:
            return Direction.UNKNOWN
        norm = float(np.linalg.norm(velocity_xy))
        if norm <= 1e-6:
            return Direction.UNKNOWN
        cos_sim = float(np.dot(velocity_xy / norm, self.calibration.approaching_direction_xy))
        if cos_sim > 0.25:
            return Direction.APPROACHING
        if cos_sim < -0.25:
            return Direction.RECEDING
        return Direction.UNKNOWN

    def _robust_velocity_xy(
        self,
        times: np.ndarray,
        world_pts: np.ndarray,
    ) -> tuple[np.ndarray, float] | None:
        """Compute outlier-resistant velocity (vx, vy) m/s and spread estimate (km/h)."""
        step_dt = np.diff(times)
        valid = step_dt > 1e-6
        if not np.any(valid):
            return None
        step_vel = np.diff(world_pts, axis=0)[valid] / step_dt[valid, None]
        step_speeds = np.linalg.norm(step_vel, axis=1)

        # MAD-based outlier rejection on instantaneous step speeds
        med_speed = float(np.median(step_speeds))
        mad = float(np.median(np.abs(step_speeds - med_speed)))
        if mad > 1e-6:
            inlier_mask = np.abs(step_speeds - med_speed) <= (self.outlier_mad_scale * 1.4826 * mad)
            if np.any(inlier_mask):
                step_vel = step_vel[inlier_mask]
                step_speeds = step_speeds[inlier_mask]

        vx = float(np.median(step_vel[:, 0]))
        vy = float(np.median(step_vel[:, 1]))
        uncertainty_kmh = float(np.std(step_speeds) * MPS_TO_KMH) if len(step_speeds) > 1 else 0.0
        return np.array([vx, vy], dtype=np.float64), uncertainty_kmh

    def get_measurements(
        self,
        session_id: str,
        tracks: Sequence[TrackObservation] | None = None,
    ) -> list[SpeedMeasurement]:
        """Estimate experimental speed measurements per track in `session_id`."""
        if not tracks:
            return []

        by_track: dict[int | str, list[TrackObservation]] = defaultdict(list)
        for obs in tracks:
            if obs.session_id != session_id:
                continue
            if obs.ground_contact_point_xy is None:
                continue
            by_track[obs.track_id].append(obs)

        measurements: list[SpeedMeasurement] = []
        for track_id, obs_list in sorted(by_track.items(), key=lambda item: str(item[0])):
            obs_list.sort(key=lambda o: o.timestamp_seconds)
            if len(obs_list) < self.min_observations:
                continue
            duration = obs_list[-1].timestamp_seconds - obs_list[0].timestamp_seconds
            if duration < self.min_duration_seconds:
                continue

            times = np.asarray([o.timestamp_seconds for o in obs_list], dtype=np.float64)
            world_pts = np.asarray(
                [
                    self.calibration.image_to_world(*o.ground_contact_point_xy)  # type: ignore[misc]
                    for o in obs_list
                ],
                dtype=np.float64,
            )
            vel_res = self._robust_velocity_xy(times, world_pts)
            if vel_res is None:
                continue
            vel_xy, uncertainty_kmh = vel_res
            speed_kmh = float(np.linalg.norm(vel_xy) * MPS_TO_KMH)
            if speed_kmh > self.max_plausible_speed_kmh:
                continue

            mid_time_s = float(
                0.5 * (obs_list[0].timestamp_seconds + obs_list[-1].timestamp_seconds)
            )
            mean_range_m = float(np.mean(np.linalg.norm(world_pts, axis=1)))
            measurements.append(
                SpeedMeasurement(
                    measurement_id=f"CAM-{session_id}-T{track_id}",
                    timestamp_utc=None,
                    video_time_ms=int(round(mid_time_s * 1000.0)),
                    speed_kmh=round(speed_kmh, 3),
                    range_m=round(mean_range_m, 3),
                    direction=self._infer_direction(vel_xy),
                    source_type=SpeedSource.STATIC_HOMOGRAPHY,
                    sensor_id=self.calibration.calibration_id,
                    quality=None,
                    speed_uncertainty_kmh=round(uncertainty_kmh, 3),
                    is_simulated=False,
                    target_lock_status=None,
                )
            )
        return measurements
