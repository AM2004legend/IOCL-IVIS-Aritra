"""ByteTrack-style static-camera vehicle tracker behind `VehicleTracker`.

Implements the core two-stage ByteTrack association strategy in pure NumPy
(no external C++ `lap` or CUDA dependencies required on Windows CPU):
1. Constant-velocity Kalman prediction in (cx, cy, a, h) space.
2. Stage 1: match active/lost tracks with high-confidence detections by IoU.
3. Stage 2: match remaining active tracks with low-confidence detections by IoU.
4. Stage 3: start new session-scoped tracks from unmatched high-confidence dets.

Track IDs are scoped to a single processing session and are NOT permanent
vehicle identities.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from ivis.domain.contracts import Detection, TrackObservation
from ivis.domain.enums import CanonicalVehicleClass
from ivis.domain.exceptions import ValidationError


class _TrackState(StrEnum):
    TRACKED = "TRACKED"
    LOST = "LOST"
    REMOVED = "REMOVED"


def _xyxy_to_xyah(bbox: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    w = max(1e-3, x2 - x1)
    h = max(1e-3, y2 - y1)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return np.array([cx, cy, w / h, h], dtype=np.float64)


def _xyah_to_xyxy(state: np.ndarray) -> tuple[float, float, float, float]:
    cx, cy, a, h = float(state[0]), float(state[1]), float(state[2]), float(state[3])
    h = max(1e-3, h)
    w = max(1e-3, a * h)
    return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)


def compute_iou_matrix(
    boxes_a: Sequence[tuple[float, float, float, float]],
    boxes_b: Sequence[tuple[float, float, float, float]],
) -> np.ndarray:
    """Compute pairwise IoU matrix of shape (len(boxes_a), len(boxes_b))."""
    n_a, n_b = len(boxes_a), len(boxes_b)
    if n_a == 0 or n_b == 0:
        return np.zeros((n_a, n_b), dtype=np.float64)

    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def _linear_assignment(
    cost_matrix: np.ndarray,
    max_cost: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Deterministic greedy-optimal matching bounded by `max_cost`.

    For small-to-medium frame object counts, sorting all valid candidate pairs
    by ascending cost ensures deterministic, duplicate-free assignment with
    zero external dependencies.
    """
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    candidates: list[tuple[float, int, int]] = []
    for r in range(n_rows):
        for c in range(n_cols):
            val = float(cost_matrix[r, c])
            if val <= max_cost:
                candidates.append((val, r, c))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    matched_rows: set[int] = set()
    matched_cols: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _, r, c in candidates:
        if r in matched_rows or c in matched_cols:
            continue
        matched_rows.add(r)
        matched_cols.add(c)
        matches.append((r, c))

    unmatched_rows = [r for r in range(n_rows) if r not in matched_rows]
    unmatched_cols = [c for c in range(n_cols) if c not in matched_cols]
    return matches, unmatched_rows, unmatched_cols


class _ConstantVelocityKalman:
    """Minimal 8-state Kalman filter (cx, cy, a, h, vx, vy, va, vh)."""

    def __init__(self, measurement: np.ndarray) -> None:
        self.mean = np.zeros(8, dtype=np.float64)
        self.mean[:4] = measurement
        self.cov = np.diag([10.0, 10.0, 1e-2, 10.0, 1e4, 1e4, 1e-1, 1e4])
        self._F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self._F[i, i + 4] = 1.0
        self._H = np.eye(4, 8, dtype=np.float64)
        self._Q = np.diag([1.0, 1.0, 1e-4, 1.0, 1e-1, 1e-1, 1e-5, 1e-1])
        self._R = np.diag([4.0, 4.0, 1e-2, 4.0])

    def predict(self) -> np.ndarray:
        self.mean = self._F @ self.mean
        self.cov = self._F @ self.cov @ self._F.T + self._Q
        # Keep height strictly positive
        self.mean[3] = max(1e-3, self.mean[3])
        return self.mean

    def update(self, measurement: np.ndarray) -> np.ndarray:
        S = self._H @ self.cov @ self._H.T + self._R
        K = self.cov @ self._H.T @ np.linalg.inv(S)
        residual = measurement - (self._H @ self.mean)
        self.mean = self.mean + K @ residual
        self.mean[3] = max(1e-3, self.mean[3])
        identity = np.eye(8, dtype=np.float64)
        self.cov = (identity - K @ self._H) @ self.cov
        return self.mean


@dataclass
class _STrack:
    track_id: int
    kalman: _ConstantVelocityKalman
    canonical_class: CanonicalVehicleClass
    score: float
    last_frame_index: int
    last_timestamp: float
    last_bbox_xyxy: tuple[float, float, float, float]
    state: _TrackState = _TrackState.TRACKED
    hits: int = 1
    missed_frames: int = 0

    @property
    def predicted_bbox(self) -> tuple[float, float, float, float]:
        return _xyah_to_xyxy(self.kalman.mean[:4])


class ByteTrackTracker:
    """Fixed-camera ByteTrack tracker conforming to IVIS `VehicleTracker`.

    Parameters:
        track_high_thresh: Minimum confidence for Stage 1 matching and new tracks.
        track_low_thresh: Minimum confidence for Stage 2 recovery matching.
        match_iou_thresh: Minimum IoU required to associate a track and detection.
        lost_iou_thresh: Minimum IoU required to re-activate a LOST track.
        track_buffer: Maximum missed frames before a LOST track is purged.
    """

    def __init__(
        self,
        *,
        track_high_thresh: float = 0.50,
        track_low_thresh: float = 0.10,
        match_iou_thresh: float = 0.25,
        lost_iou_thresh: float = 0.20,
        track_buffer: int = 30,
    ) -> None:
        if not (0.0 <= track_low_thresh <= track_high_thresh <= 1.0):
            raise ValidationError(
                "Thresholds must satisfy 0.0 <= track_low_thresh <= track_high_thresh <= 1.0."
            )
        if not (0.0 < match_iou_thresh <= 1.0):
            raise ValidationError("match_iou_thresh must be in (0.0, 1.0].")
        if not (0.0 < lost_iou_thresh <= 1.0):
            raise ValidationError("lost_iou_thresh must be in (0.0, 1.0].")
        if track_buffer < 0:
            raise ValidationError("track_buffer must be >= 0.")

        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.match_iou_thresh = float(match_iou_thresh)
        self.lost_iou_thresh = float(lost_iou_thresh)
        self.track_buffer = int(track_buffer)

        self._session_id: str | None = None
        self._next_track_id: int = 1
        self._last_timestamp: float | None = None
        self._tracks: list[_STrack] = []

    def reset(self, session_id: str) -> None:
        """Reset tracker state and ID counter for a new session."""
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValidationError("session_id must be a non-empty string.")
        self._session_id = session_id
        self._next_track_id = 1
        self._last_timestamp = None
        self._tracks.clear()

    def _ground_contact_point(
        self,
        bbox_xyxy: tuple[float, float, float, float],
    ) -> tuple[float, float]:
        """Bottom-centre road-plane contact proxy (never bbox centre)."""
        x1, _, x2, y2 = bbox_xyxy
        return (0.5 * (x1 + x2), y2)

    def _match_pool(
        self,
        tracks: list[_STrack],
        dets: list[Detection],
        iou_thresh: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        iou = compute_iou_matrix(
            [t.predicted_bbox for t in tracks],
            [d.bbox_xyxy for d in dets],
        )
        cost = 1.0 - iou
        return _linear_assignment(cost, max_cost=1.0 - iou_thresh)

    def _apply_match(
        self,
        track: _STrack,
        det: Detection,
        frame_index: int,
        timestamp_seconds: float,
    ) -> None:
        track.kalman.update(_xyxy_to_xyah(det.bbox_xyxy))
        track.canonical_class = det.canonical_vehicle_class
        track.score = det.confidence
        track.last_frame_index = frame_index
        track.last_timestamp = timestamp_seconds
        track.last_bbox_xyxy = det.bbox_xyxy
        track.state = _TrackState.TRACKED
        track.hits += 1
        track.missed_frames = 0

    def update(
        self,
        session_id: str,
        frame_index: int,
        timestamp_seconds: float,
        detections: Sequence[Detection],
    ) -> list[TrackObservation]:
        """Update tracker with ordered detections for one frame."""
        if self._session_id is None:
            self.reset(session_id)
        elif session_id != self._session_id:
            raise ValidationError(
                f"Tracker active for session {self._session_id!r}, got {session_id!r}. "
                "Call reset(new_session_id) between sessions."
            )
        if frame_index < 0:
            raise ValidationError(f"frame_index must be >= 0, got {frame_index}.")
        if self._last_timestamp is not None and timestamp_seconds < self._last_timestamp:
            raise ValidationError(
                f"Detections must arrive in monotonic timestamp order: "
                f"{timestamp_seconds:.6f}s < {self._last_timestamp:.6f}s."
            )
        self._last_timestamp = timestamp_seconds

        # Predict all existing non-removed tracks forward one step
        active_tracks = [t for t in self._tracks if t.state == _TrackState.TRACKED]
        lost_tracks = [t for t in self._tracks if t.state == _TrackState.LOST]
        for track in active_tracks + lost_tracks:
            track.kalman.predict()

        high_dets = [d for d in detections if d.confidence >= self.track_high_thresh]
        low_dets = [
            d for d in detections if self.track_low_thresh <= d.confidence < self.track_high_thresh
        ]

        # Stage 1: Active tracks <-> high-confidence detections
        matches_1, unmatched_active_idx, unmatched_high_idx = self._match_pool(
            active_tracks, high_dets, self.match_iou_thresh
        )
        matched_this_frame: list[_STrack] = []
        for t_idx, d_idx in matches_1:
            track = active_tracks[t_idx]
            self._apply_match(track, high_dets[d_idx], frame_index, timestamp_seconds)
            matched_this_frame.append(track)

        # Stage 2: Remaining active tracks <-> low-confidence detections
        rem_active = [active_tracks[i] for i in unmatched_active_idx]
        matches_2, still_unmatched_active_idx, _ = self._match_pool(
            rem_active, low_dets, self.match_iou_thresh
        )
        for t_idx, d_idx in matches_2:
            track = rem_active[t_idx]
            self._apply_match(track, low_dets[d_idx], frame_index, timestamp_seconds)
            matched_this_frame.append(track)

        # Mark still-unmatched active tracks as LOST
        for i in still_unmatched_active_idx:
            track = rem_active[i]
            track.state = _TrackState.LOST
            track.missed_frames += 1

        # Stage 3: LOST tracks <-> remaining high-confidence detections (re-activation)
        rem_high = [high_dets[i] for i in unmatched_high_idx]
        matches_3, unmatched_lost_idx, new_det_idx = self._match_pool(
            lost_tracks, rem_high, self.lost_iou_thresh
        )
        for t_idx, d_idx in matches_3:
            track = lost_tracks[t_idx]
            self._apply_match(track, rem_high[d_idx], frame_index, timestamp_seconds)
            matched_this_frame.append(track)

        for i in unmatched_lost_idx:
            lost_tracks[i].missed_frames += 1

        # Start new tracks from unmatched high-confidence detections
        for i in new_det_idx:
            det = rem_high[i]
            track = _STrack(
                track_id=self._next_track_id,
                kalman=_ConstantVelocityKalman(_xyxy_to_xyah(det.bbox_xyxy)),
                canonical_class=det.canonical_vehicle_class,
                score=det.confidence,
                last_frame_index=frame_index,
                last_timestamp=timestamp_seconds,
                last_bbox_xyxy=det.bbox_xyxy,
                state=_TrackState.TRACKED,
            )
            self._next_track_id += 1
            self._tracks.append(track)
            matched_this_frame.append(track)

        # Purge expired LOST tracks
        self._tracks = [
            t
            for t in self._tracks
            if not (t.state == _TrackState.LOST and t.missed_frames > self.track_buffer)
        ]

        # Deterministic ordering & guaranteed unique track IDs per frame
        matched_this_frame.sort(key=lambda t: t.track_id)
        return [
            TrackObservation(
                session_id=session_id,
                track_id=track.track_id,
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                canonical_vehicle_class=track.canonical_class,
                bbox_xyxy=track.last_bbox_xyxy,
                detection_confidence=track.score,
                ground_contact_point_xy=self._ground_contact_point(track.last_bbox_xyxy),
            )
            for track in matched_this_frame
        ]
