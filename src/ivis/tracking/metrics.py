"""Deterministic tracking quality metrics (ID switches & fragmentation)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ivis.domain.contracts import TrackObservation


@dataclass(frozen=True, slots=True)
class TrackingSummary:
    """Basic per-sequence tracking diagnostics."""

    unique_track_ids: int
    total_observations: int
    id_switches: int
    fragmentations: int


def compute_id_switches_and_fragmentations(
    frames_gt_to_pred: Sequence[dict[str, int | str | None]],
) -> tuple[int, int]:
    """Compute ID switches and fragmentations from per-frame GT→predicted maps.

    Each element of `frames_gt_to_pred` maps a ground-truth object ID to the
    predicted `track_id` matched in that frame (or `None` if missed).
    """
    last_pred_id: dict[str, int | str] = {}
    was_missing: dict[str, bool] = {}
    id_switches = 0
    fragmentations = 0

    for frame_map in frames_gt_to_pred:
        for gt_id, pred_id in frame_map.items():
            if pred_id is None:
                if gt_id in last_pred_id:
                    was_missing[gt_id] = True
                continue
            if gt_id in last_pred_id:
                if pred_id != last_pred_id[gt_id]:
                    id_switches += 1
                elif was_missing.get(gt_id, False):
                    fragmentations += 1
            last_pred_id[gt_id] = pred_id
            was_missing[gt_id] = False

    return id_switches, fragmentations


def summarize_tracks(
    observations: Sequence[TrackObservation],
    frames_gt_to_pred: Sequence[dict[str, int | str | None]] | None = None,
) -> TrackingSummary:
    """Summarize track counts and optional GT-based ID switches/fragmentations."""
    unique_ids = {obs.track_id for obs in observations}
    id_switches = 0
    fragmentations = 0
    if frames_gt_to_pred is not None:
        id_switches, fragmentations = compute_id_switches_and_fragmentations(frames_gt_to_pred)
    return TrackingSummary(
        unique_track_ids=len(unique_ids),
        total_observations=len(observations),
        id_switches=id_switches,
        fragmentations=fragmentations,
    )
