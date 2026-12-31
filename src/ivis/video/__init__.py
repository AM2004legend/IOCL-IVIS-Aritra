"""Video ingest module (P1: PyAV VideoSource with native PTS/time base)."""

from ivis.video.pyav_source import PyAVVideoSource
from ivis.video.timestamps import (
    compute_timestamp_seconds,
    estimate_fallback_timestamp_seconds,
    validate_monotonic_timestamps,
)

__all__ = [
    "PyAVVideoSource",
    "compute_timestamp_seconds",
    "estimate_fallback_timestamp_seconds",
    "validate_monotonic_timestamps",
]
