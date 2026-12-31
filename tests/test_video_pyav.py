"""P1 tests for PyAV VideoSource, PTS/time-base math, CFR/VFR clips, and error paths."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import av
import numpy as np
import pytest

from ivis.domain import TimestampError, VideoError, VideoSource
from ivis.video import (
    PyAVVideoSource,
    compute_timestamp_seconds,
    estimate_fallback_timestamp_seconds,
    validate_monotonic_timestamps,
)


def _write_synthetic_video(
    output_path: Path,
    pts_list: list[int],
    time_base: Fraction,
    width: int = 160,
    height: int = 120,
    fps_hint: int = 25,
) -> Path:
    """Create a tiny deterministic synthetic MP4 clip with explicit PTS values."""
    with av.open(str(output_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps_hint)
        stream.cctx.width = width
        stream.cctx.height = height
        stream.cctx.pix_fmt = "yuv420p"
        stream.time_base = time_base

        for idx, pts in enumerate(pts_list):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :, 0] = (idx * 20) % 256
            img[:, :, 1] = (idx * 35) % 256
            img[:, :, 2] = 120
            frame = av.VideoFrame.from_ndarray(img, format="bgr24")
            frame.pts = pts
            frame.time_base = time_base
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return output_path


def test_compute_timestamp_seconds_unit() -> None:
    assert compute_timestamp_seconds(0, 1, 1000) == pytest.approx(0.0)
    assert compute_timestamp_seconds(500, 1, 1000) == pytest.approx(0.5)
    assert compute_timestamp_seconds(1250, 1, 1000, origin_pts=250) == pytest.approx(1.0)
    assert compute_timestamp_seconds(90000, 1, 90000) == pytest.approx(1.0)

    with pytest.raises(TimestampError, match="missing native PTS"):
        compute_timestamp_seconds(None, 1, 1000)
    with pytest.raises(TimestampError, match="denominator"):
        compute_timestamp_seconds(10, 1, 0)
    with pytest.raises(TimestampError, match="numerator"):
        compute_timestamp_seconds(10, -1, 1000)
    with pytest.raises(TimestampError, match="negative timestamp"):
        compute_timestamp_seconds(10, 1, 1000, origin_pts=20)


def test_estimate_fallback_and_monotonic_helpers() -> None:
    assert estimate_fallback_timestamp_seconds(10, 25.0) == pytest.approx(0.4)
    assert estimate_fallback_timestamp_seconds(10, None) is None
    assert estimate_fallback_timestamp_seconds(10, 0.0) is None

    validate_monotonic_timestamps([0.0, 0.04, 0.08, 0.20])
    with pytest.raises(TimestampError, match="Non-increasing"):
        validate_monotonic_timestamps([0.0, 0.04, 0.04])
    validate_monotonic_timestamps([0.0, 0.04, 0.04], allow_equal=True)
    with pytest.raises(TimestampError, match="Non-monotonic"):
        validate_monotonic_timestamps([0.0, 0.08, 0.04], allow_equal=True)


def test_cfr_clip_metadata_and_monotonic_frames(tmp_path: Path) -> None:
    tb = Fraction(1, 25)
    pts_list = list(range(15))
    clip = _write_synthetic_video(tmp_path / "cfr_25fps.mp4", pts_list, tb, fps_hint=25)

    source = PyAVVideoSource(clip)
    assert isinstance(source, VideoSource)

    meta = source.get_metadata()
    assert meta["width"] == 160
    assert meta["height"] == 120
    assert meta["codec"] == "mpeg4"
    assert meta["time_base_num"] is not None
    assert meta["time_base_den"] is not None

    frames_run1 = list(source.iter_frames("sess-cfr"))
    frames_run2 = list(source.iter_frames("sess-cfr"))

    assert len(frames_run1) == 15
    assert [f.frame_index for f in frames_run1] == list(range(15))
    assert [f.frame_index for f in frames_run2] == list(range(15))

    ts1 = [f.timestamp_seconds for f in frames_run1]
    ts2 = [f.timestamp_seconds for f in frames_run2]
    assert ts1 == ts2
    assert all(t is not None for t in ts1)
    validate_monotonic_timestamps([t for t in ts1 if t is not None])
    assert ts1[0] == pytest.approx(0.0, abs=1e-6)
    assert ts1[-1] == pytest.approx(14 / 25, abs=0.05)

    for frame in frames_run1:
        assert frame.is_valid_for_calibrated_speed is True
        assert frame.timestamp_is_fallback is False
        assert frame.image_bgr.shape == (120, 160, 3)
        assert frame.image_bgr.dtype == np.uint8


def test_vfr_clip_preserves_variable_pts_intervals(tmp_path: Path) -> None:
    # Variable frame durations in milliseconds: 40, 120, 40, 200, 80, 160, 40
    tb = Fraction(1, 1000)
    pts_list = [0, 40, 160, 200, 400, 480, 640, 680]
    clip = _write_synthetic_video(tmp_path / "vfr_test.mkv", pts_list, tb, fps_hint=25)

    source = PyAVVideoSource(clip)
    frames = list(source.iter_frames("sess-vfr"))

    assert len(frames) == len(pts_list)
    timestamps = [f.timestamp_seconds for f in frames]
    assert all(t is not None for t in timestamps)
    expected = [p / 1000.0 for p in pts_list]
    for got, exp in zip(timestamps, expected, strict=True):
        assert got == pytest.approx(exp, abs=0.015)

    # Confirm intervals are truly variable (not constant 1/25 = 0.04s)
    deltas = [timestamps[i] - timestamps[i - 1] for i in range(1, len(timestamps))]
    assert max(deltas) > 3.0 * min(deltas)


def test_nonzero_start_pts_normalizes_elapsed_seconds(tmp_path: Path) -> None:
    tb = Fraction(1, 1000)
    pts_list = [5000, 5040, 5080, 5120]
    clip = _write_synthetic_video(tmp_path / "offset_pts.mkv", pts_list, tb, fps_hint=25)

    source = PyAVVideoSource(clip, normalize_to_zero=True)
    frames = list(source.iter_frames("sess-offset"))
    assert len(frames) == 4
    assert frames[0].timestamp_seconds == pytest.approx(0.0, abs=0.01)
    assert frames[-1].timestamp_seconds == pytest.approx(0.12, abs=0.015)
    assert frames[0].pts is not None and frames[0].pts >= 0


def test_sample_step_preserves_original_frame_indices(tmp_path: Path) -> None:
    tb = Fraction(1, 25)
    pts_list = list(range(10))
    clip = _write_synthetic_video(tmp_path / "step.mp4", pts_list, tb, fps_hint=25)

    source = PyAVVideoSource(clip, sample_step=3, max_frames=3)
    frames = list(source.iter_frames("sess-step"))
    assert [f.frame_index for f in frames] == [0, 3, 6]


def test_missing_pts_strict_and_fallback_modes() -> None:
    fake_frame = SimpleNamespace(
        pts=None,
        to_ndarray=lambda format="bgr24": np.zeros((16, 16, 3), dtype=np.uint8),
    )
    fake_stream = SimpleNamespace(
        time_base=Fraction(1, 1000),
        average_rate=Fraction(25, 1),
        guessed_rate=None,
        base_rate=None,
        start_time=None,
        duration=None,
        frames=1,
        codec_context=SimpleNamespace(name="fake", width=16, height=16, pix_fmt="yuv420p"),
    )

    class _FakeContainer:
        streams = SimpleNamespace(video=[fake_stream])
        duration = None

        def decode(self, _stream):
            yield fake_frame

        def close(self) -> None:
            pass

    source_strict = PyAVVideoSource(Path(__file__), allow_missing_pts_fallback=False)
    with patch("ivis.video.pyav_source.av.open", return_value=_FakeContainer()):
        with pytest.raises(TimestampError, match="missing native PTS"):
            list(source_strict.iter_frames("sess-missing-strict"))

    source_fallback = PyAVVideoSource(Path(__file__), allow_missing_pts_fallback=True)
    with patch("ivis.video.pyav_source.av.open", return_value=_FakeContainer()):
        frames = list(source_fallback.iter_frames("sess-missing-fb"))
    assert len(frames) == 1
    assert frames[0].pts is None
    assert frames[0].timestamp_is_fallback is True
    assert frames[0].is_valid_for_calibrated_speed is False
    assert frames[0].timestamp_seconds == pytest.approx(0.0)


def test_non_monotonic_pts_raises_timestamp_error() -> None:
    fake_frames = [
        SimpleNamespace(pts=100, to_ndarray=lambda format="bgr24": np.zeros((8, 8, 3), np.uint8)),
        SimpleNamespace(pts=80, to_ndarray=lambda format="bgr24": np.zeros((8, 8, 3), np.uint8)),
    ]
    fake_stream = SimpleNamespace(
        time_base=Fraction(1, 1000),
        average_rate=Fraction(25, 1),
        guessed_rate=None,
        base_rate=None,
        start_time=100,
        duration=None,
        frames=2,
        codec_context=SimpleNamespace(name="fake", width=8, height=8, pix_fmt="yuv420p"),
    )

    class _FakeContainer:
        streams = SimpleNamespace(video=[fake_stream])
        duration = None

        def decode(self, _stream):
            yield from fake_frames

        def close(self) -> None:
            pass

    source = PyAVVideoSource(Path(__file__), strict_monotonic=True)
    with patch("ivis.video.pyav_source.av.open", return_value=_FakeContainer()):
        with pytest.raises(TimestampError, match="Non-monotonic PTS"):
            list(source.iter_frames("sess-nonmono"))


def test_missing_and_corrupt_video_errors(tmp_path: Path) -> None:
    with pytest.raises(VideoError, match="not found"):
        PyAVVideoSource(tmp_path / "nope.mp4").get_metadata()

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a real video file at all 1234567890")
    with pytest.raises(VideoError, match="Failed to open"):
        list(PyAVVideoSource(corrupt).iter_frames("sess-corrupt"))
