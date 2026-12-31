"""Vehicle tracking module (P3: ByteTrack adapter, overlay, and metrics)."""

from ivis.tracking.bytetrack import ByteTrackTracker, compute_iou_matrix
from ivis.tracking.metrics import (
    TrackingSummary,
    compute_id_switches_and_fragmentations,
    summarize_tracks,
)
from ivis.tracking.overlay import draw_tracks

__all__ = [
    "ByteTrackTracker",
    "TrackingSummary",
    "compute_id_switches_and_fragmentations",
    "compute_iou_matrix",
    "draw_tracks",
    "summarize_tracks",
]
