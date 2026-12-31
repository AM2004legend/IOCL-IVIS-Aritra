"""OpenCV debug overlay for visualizing tracked vehicles and contact points."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from ivis.domain.contracts import TrackObservation


def _color_for_track(track_id: int | str) -> tuple[int, int, int]:
    seed = hash(track_id) & 0xFFFFFF
    b = 80 + (seed & 0x7F)
    g = 80 + ((seed >> 7) & 0x7F)
    r = 80 + ((seed >> 14) & 0x7F)
    return (b, g, r)


def draw_tracks(
    image_bgr: np.ndarray,
    tracks: Sequence[TrackObservation],
    *,
    trails: dict[int | str, list[tuple[int, int]]] | None = None,
) -> np.ndarray:
    """Return a copy of `image_bgr` annotated with track boxes and contact points."""
    canvas = image_bgr.copy()
    for obs in tracks:
        color = _color_for_track(obs.track_id)
        x1, y1, x2, y2 = (int(round(v)) for v in obs.bbox_xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"ID {obs.track_id} | {obs.canonical_vehicle_class.value}"
        cv2.putText(
            canvas,
            label,
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )
        if obs.ground_contact_point_xy is not None:
            gx, gy = (int(round(v)) for v in obs.ground_contact_point_xy)
            cv2.circle(canvas, (gx, gy), 4, (0, 255, 0), -1)
            if trails is not None:
                pts = trails.setdefault(obs.track_id, [])
                pts.append((gx, gy))
                if len(pts) > 1:
                    cv2.polylines(
                        canvas,
                        [np.asarray(pts, dtype=np.int32)],
                        isClosed=False,
                        color=color,
                        thickness=2,
                    )
    return canvas
