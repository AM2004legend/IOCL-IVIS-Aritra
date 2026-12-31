"""Timestamp conversion and validation helpers for video ingest.

All calibrated speed calculations require trustworthy timestamps derived from
native frame presentation timestamps (`pts * time_base`). Guessed FPS values
must never be silently substituted.
"""

from __future__ import annotations

from collections.abc import Sequence

from ivis.domain.exceptions import TimestampError


def compute_timestamp_seconds(
    pts: int | None,
    time_base_num: int | None,
    time_base_den: int | None,
    origin_pts: int = 0,
) -> float:
    """Convert native PTS and rational time base to elapsed seconds.

    Args:
        pts: Native frame presentation timestamp.
        time_base_num: Numerator of stream time base.
        time_base_den: Denominator of stream time base (> 0).
        origin_pts: Reference PTS subtracted so clip timeline starts at 0.0 s.

    Returns:
        Elapsed timestamp in seconds as a float.

    Raises:
        TimestampError: If PTS or time base is missing, invalid, or yields a
            negative elapsed timestamp.
    """
    if pts is None:
        raise TimestampError("Frame is missing native PTS.")
    if time_base_num is None or time_base_den is None:
        raise TimestampError("Stream is missing time_base numerator or denominator.")
    if time_base_den <= 0:
        raise TimestampError(f"Invalid time_base denominator: {time_base_den} (must be > 0).")
    if time_base_num <= 0:
        raise TimestampError(f"Invalid time_base numerator: {time_base_num} (must be > 0).")

    delta_pts = int(pts) - int(origin_pts)
    seconds = delta_pts * (int(time_base_num) / int(time_base_den))
    if seconds < 0.0:
        raise TimestampError(
            f"Computed negative timestamp {seconds:.6f}s (pts={pts}, origin_pts={origin_pts}, "
            f"time_base={time_base_num}/{time_base_den})."
        )
    return float(seconds)


def estimate_fallback_timestamp_seconds(
    frame_index: int,
    fallback_fps: float | None,
) -> float | None:
    """Return an explicitly flagged fallback timestamp estimate, or None.

    Fallback estimates are invalid for calibrated speed measurements and MUST
    be paired with `timestamp_is_fallback=True` on `FrameRecord`.
    """
    if frame_index < 0:
        raise TimestampError(f"frame_index must be >= 0, got {frame_index}.")
    if fallback_fps is None or fallback_fps <= 0.0:
        return None
    return float(frame_index) / float(fallback_fps)


def validate_monotonic_timestamps(
    timestamps: Sequence[float],
    allow_equal: bool = False,
) -> None:
    """Validate that a sequence of frame timestamps never moves backward."""
    for idx in range(1, len(timestamps)):
        prev_t = timestamps[idx - 1]
        curr_t = timestamps[idx]
        if allow_equal:
            if curr_t < prev_t:
                raise TimestampError(
                    f"Non-monotonic timestamp at index {idx}: {curr_t:.6f}s < {prev_t:.6f}s."
                )
        else:
            if curr_t <= prev_t:
                raise TimestampError(
                    f"Non-increasing timestamp at index {idx}: {curr_t:.6f}s <= {prev_t:.6f}s."
                )
