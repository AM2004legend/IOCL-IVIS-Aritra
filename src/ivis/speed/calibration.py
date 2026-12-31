"""Surveyed road-plane homography calibration for static-camera speed estimation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ivis.domain.exceptions import CalibrationError


@dataclass(frozen=True, slots=True)
class ReprojectionReport:
    """Reprojection accuracy diagnostics in world metres."""

    train_mae_m: float
    train_max_m: float
    val_mae_m: float | None
    val_max_m: float | None


class RoadPlaneCalibration:
    """Image-pixel to surveyed road-plane (metres) homography model.

    Requires at least 4 non-collinear point correspondences. Optional held-out
    validation points are strongly recommended to detect overfitting or bad
    geometry before estimating vehicle speed.
    """

    def __init__(
        self,
        calibration_id: str,
        image_points_xy: Sequence[tuple[float, float]],
        world_points_xy_m: Sequence[tuple[float, float]],
        *,
        validation_image_points_xy: Sequence[tuple[float, float]] | None = None,
        validation_world_points_xy_m: Sequence[tuple[float, float]] | None = None,
        approaching_direction_xy: tuple[float, float] | None = None,
        max_reprojection_error_m: float = 0.50,
    ) -> None:
        if not calibration_id.strip():
            raise CalibrationError("calibration_id must be a non-empty string.")
        if len(image_points_xy) < 4 or len(world_points_xy_m) < 4:
            raise CalibrationError(
                "Road-plane homography requires at least 4 point correspondences."
            )
        if len(image_points_xy) != len(world_points_xy_m):
            raise CalibrationError(
                "image_points_xy and world_points_xy_m must have equal length."
            )

        src = np.asarray(image_points_xy, dtype=np.float64)
        dst = np.asarray(world_points_xy_m, dtype=np.float64)

        if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
            raise CalibrationError("Calibration points must all be finite numbers.")
        if self._is_collinear(src) or self._is_collinear(dst):
            raise CalibrationError("Calibration points are collinear; homography is ill-posed.")

        homography, _ = cv2.findHomography(src, dst, method=0)
        if homography is None or not np.all(np.isfinite(homography)):
            raise CalibrationError("Failed to compute valid homography matrix.")
        if abs(float(np.linalg.det(homography))) < 1e-12:
            raise CalibrationError("Computed homography matrix is singular/degenerate.")

        self.calibration_id = calibration_id
        self.homography: np.ndarray = homography
        self.inv_homography: np.ndarray = np.linalg.inv(homography)
        self.approaching_direction_xy: np.ndarray | None = None
        if approaching_direction_xy is not None:
            vec = np.asarray(approaching_direction_xy, dtype=np.float64)
            norm = float(np.linalg.norm(vec))
            if norm <= 1e-9:
                raise CalibrationError("approaching_direction_xy must be non-zero.")
            self.approaching_direction_xy = vec / norm

        train_errors = self._point_errors_m(src, dst)
        val_mae: float | None = None
        val_max: float | None = None
        if validation_image_points_xy is not None or validation_world_points_xy_m is not None:
            if (
                validation_image_points_xy is None
                or validation_world_points_xy_m is None
                or len(validation_image_points_xy) != len(validation_world_points_xy_m)
                or len(validation_image_points_xy) == 0
            ):
                raise CalibrationError(
                    "Validation image and world points must both be non-empty and equal length."
                )
            v_src = np.asarray(validation_image_points_xy, dtype=np.float64)
            v_dst = np.asarray(validation_world_points_xy_m, dtype=np.float64)
            val_errors = self._point_errors_m(v_src, v_dst)
            val_mae = float(np.mean(val_errors))
            val_max = float(np.max(val_errors))

        self.reprojection = ReprojectionReport(
            train_mae_m=float(np.mean(train_errors)),
            train_max_m=float(np.max(train_errors)),
            val_mae_m=val_mae,
            val_max_m=val_max,
        )

        check_max = val_max if val_max is not None else self.reprojection.train_max_m
        if check_max > max_reprojection_error_m:
            raise CalibrationError(
                f"Calibration {calibration_id!r} reprojection error {check_max:.3f} m "
                f"exceeds limit {max_reprojection_error_m:.3f} m."
            )

    @staticmethod
    def _is_collinear(points: np.ndarray, tol: float = 1e-6) -> bool:
        centered = points - np.mean(points, axis=0)
        _, svals, _ = np.linalg.svd(centered, full_matrices=False)
        if len(svals) < 2 or svals[0] <= 1e-9:
            return True
        return bool((svals[1] / svals[0]) < tol)

    def _point_errors_m(self, src_px: np.ndarray, expected_m: np.ndarray) -> np.ndarray:
        projected = np.asarray(
            [self.image_to_world(float(x), float(y)) for x, y in src_px],
            dtype=np.float64,
        )
        return np.linalg.norm(projected - expected_m, axis=1)

    def image_to_world(self, x_px: float, y_px: float) -> tuple[float, float]:
        """Project a road-plane pixel coordinate `(x, y)` to world metres `(X, Y)`."""
        vec = self.homography @ np.array([x_px, y_px, 1.0], dtype=np.float64)
        if abs(float(vec[2])) < 1e-9:
            raise CalibrationError(f"Point ({x_px}, {y_px}) projects near horizon (w ~ 0).")
        return (float(vec[0] / vec[2]), float(vec[1] / vec[2]))

    def world_to_image(self, x_m: float, y_m: float) -> tuple[float, float]:
        """Project a road-plane world coordinate `(X, Y)` metres back to pixel `(x, y)`."""
        vec = self.inv_homography @ np.array([x_m, y_m, 1.0], dtype=np.float64)
        if abs(float(vec[2])) < 1e-9:
            raise CalibrationError(f"World point ({x_m}, {y_m}) projects near singularity.")
        return (float(vec[0] / vec[2]), float(vec[1] / vec[2]))
