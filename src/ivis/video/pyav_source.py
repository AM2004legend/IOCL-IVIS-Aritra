"""PyAV-backed VideoSource implementation preserving native PTS/time base."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import av
from av.error import FFmpegError

from ivis.domain.contracts import FrameRecord
from ivis.domain.exceptions import TimestampError, VideoError
from ivis.observability import get_logger
from ivis.video.timestamps import compute_timestamp_seconds, estimate_fallback_timestamp_seconds

logger = get_logger("video.pyav")


class PyAVVideoSource:
    """Decodes recorded video clips through PyAV with trustworthy timestamps.

    Parameters:
        path: Local path to the recorded video clip.
        stream_index: Index of the video stream inside the container (default 0).
        normalize_to_zero: Subtract the first valid PTS (or stream start_time)
            so `timestamp_seconds` begins at 0.0 while preserving native `pts`.
        allow_missing_pts_fallback: If False (default), raise `TimestampError`
            when a frame lacks PTS. If True, emit a `FrameRecord` with
            `timestamp_is_fallback=True` (invalid for calibrated speed).
        strict_monotonic: If True (default), raise `TimestampError` when a
            decoded frame's PTS regresses or repeats relative to the previous frame.
        sample_step: Decode and yield every Nth frame while keeping original
            `frame_index` values deterministic (default 1 = every frame).
        max_frames: Optional cap on yielded frames (useful for smoke tests).
    """

    def __init__(
        self,
        path: str | Path,
        *,
        stream_index: int = 0,
        normalize_to_zero: bool = True,
        allow_missing_pts_fallback: bool = False,
        strict_monotonic: bool = True,
        sample_step: int = 1,
        max_frames: int | None = None,
    ) -> None:
        self.path = Path(path)
        self.stream_index = stream_index
        self.normalize_to_zero = normalize_to_zero
        self.allow_missing_pts_fallback = allow_missing_pts_fallback
        self.strict_monotonic = strict_monotonic
        if sample_step < 1:
            raise VideoError(f"sample_step must be >= 1, got {sample_step}.")
        if max_frames is not None and max_frames < 1:
            raise VideoError(f"max_frames must be >= 1 when set, got {max_frames}.")
        self.sample_step = sample_step
        self.max_frames = max_frames

    def _open_container(self) -> tuple[av.container.InputContainer, Any]:
        if not self.path.exists():
            raise VideoError(f"Video file not found: {self.path}")
        if not self.path.is_file():
            raise VideoError(f"Video path is not a file: {self.path}")
        try:
            container = av.open(str(self.path))
        except (FFmpegError, OSError, ValueError) as exc:
            raise VideoError(f"Failed to open video clip {self.path}: {exc}") from exc

        video_streams = list(container.streams.video)
        if not video_streams:
            container.close()
            raise VideoError(f"No video stream found in clip: {self.path}")
        if self.stream_index < 0 or self.stream_index >= len(video_streams):
            container.close()
            raise VideoError(
                f"Video stream_index {self.stream_index} out of range "
                f"(found {len(video_streams)} stream(s)) in {self.path}."
            )
        return container, video_streams[self.stream_index]

    @staticmethod
    def _extract_time_base(stream: Any) -> tuple[int | None, int | None]:
        tb = getattr(stream, "time_base", None)
        if tb is None:
            return None, None
        return int(tb.numerator), int(tb.denominator)

    @staticmethod
    def _extract_rate(stream: Any) -> float | None:
        for attr in ("average_rate", "guessed_rate", "base_rate"):
            rate = getattr(stream, attr, None)
            if rate is not None:
                try:
                    value = float(rate)
                except (TypeError, ValueError, ZeroDivisionError):
                    continue
                if value > 0.0:
                    return value
        return None

    def get_metadata(self) -> dict[str, Any]:
        """Extract clip metadata without decoding all frames."""
        container, stream = self._open_container()
        try:
            tb_num, tb_den = self._extract_time_base(stream)
            duration_seconds: float | None = None
            if stream.duration is not None and tb_num is not None and tb_den is not None:
                duration_seconds = float(stream.duration) * (tb_num / tb_den)
            elif container.duration is not None:
                duration_seconds = float(container.duration) / float(av.time_base)

            codec_ctx = stream.codec_context
            return {
                "path": str(self.path),
                "stream_index": self.stream_index,
                "codec": codec_ctx.name if codec_ctx else None,
                "width": int(codec_ctx.width) if codec_ctx else None,
                "height": int(codec_ctx.height) if codec_ctx else None,
                "pixel_format": codec_ctx.pix_fmt if codec_ctx else None,
                "frame_count_estimate": int(stream.frames) if stream.frames else None,
                "duration_seconds": duration_seconds,
                "average_rate": self._extract_rate(stream),
                "time_base_num": tb_num,
                "time_base_den": tb_den,
                "start_time_pts": int(stream.start_time) if stream.start_time is not None else None,
            }
        finally:
            container.close()

    def iter_frames(self, session_id: str) -> Iterator[FrameRecord]:
        """Yield canonical FrameRecord objects in deterministic frame order."""
        if not isinstance(session_id, str) or not session_id.strip():
            raise VideoError("session_id must be a non-empty string.")

        container, stream = self._open_container()
        try:
            tb_num, tb_den = self._extract_time_base(stream)
            fallback_fps = self._extract_rate(stream)
            origin_pts: int | None = None
            if self.normalize_to_zero and stream.start_time is not None:
                origin_pts = int(stream.start_time)

            last_pts: int | None = None
            yielded = 0
            decoded_index = 0

            try:
                for raw_frame in container.decode(stream):
                    frame_pts = int(raw_frame.pts) if raw_frame.pts is not None else None
                    frame_is_fallback = False
                    timestamp_seconds: float | None

                    if frame_pts is None:
                        if not self.allow_missing_pts_fallback:
                            raise TimestampError(
                                f"Frame {decoded_index} in {self.path} is missing native PTS. "
                                "Set allow_missing_pts_fallback=True to emit flagged fallback "
                                "frames (invalid for calibrated speed)."
                            )
                        frame_is_fallback = True
                        timestamp_seconds = estimate_fallback_timestamp_seconds(
                            decoded_index, fallback_fps
                        )
                    else:
                        if self.strict_monotonic and last_pts is not None and frame_pts <= last_pts:
                            raise TimestampError(
                                f"Non-monotonic PTS at frame {decoded_index} in {self.path}: "
                                f"pts={frame_pts} <= previous pts={last_pts}."
                            )
                        if self.normalize_to_zero and origin_pts is None:
                            origin_pts = frame_pts
                        ref_origin = (
                            origin_pts
                            if (self.normalize_to_zero and origin_pts is not None)
                            else 0
                        )
                        timestamp_seconds = compute_timestamp_seconds(
                            frame_pts,
                            tb_num,
                            tb_den,
                            origin_pts=ref_origin,
                        )
                        last_pts = frame_pts

                    if decoded_index % self.sample_step == 0:
                        image_bgr = raw_frame.to_ndarray(format="bgr24")
                        yield FrameRecord(
                            session_id=session_id,
                            frame_index=decoded_index,
                            pts=frame_pts,
                            time_base_num=tb_num,
                            time_base_den=tb_den,
                            timestamp_seconds=timestamp_seconds,
                            image_bgr=image_bgr,
                            timestamp_is_fallback=frame_is_fallback,
                        )
                        yielded += 1
                        if self.max_frames is not None and yielded >= self.max_frames:
                            break

                    decoded_index += 1
            except (TimestampError, VideoError):
                raise
            except (FFmpegError, OSError, ValueError) as exc:
                raise VideoError(
                    f"Decode failure at frame {decoded_index} in {self.path}: {exc}"
                ) from exc

            logger.info(
                "Finished decoding clip",
                extra={
                    "session_id": session_id,
                    "path": str(self.path),
                    "decoded_frames": decoded_index,
                    "yielded_frames": yielded,
                },
            )
        finally:
            container.close()
