"""Per-track temporal voting over normalized `PlateObservation` records."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from ivis.domain.contracts import UNKNOWN_PLATE, PlateObservation
from ivis.domain.exceptions import ValidationError


@dataclass(frozen=True, slots=True)
class TemporalPlateResult:
    """Aggregated plate reading for a single `(session_id, track_id)`."""

    session_id: str
    track_id: int | str
    plate_text: str
    representative_raw_text: str | None
    confidence: float | None
    vote_count: int
    total_observations: int
    used_confidence_weighting: bool
    is_conflicted: bool
    reason: str


def aggregate_track_plates(
    observations: Sequence[PlateObservation],
    *,
    min_confidence: float = 0.0,
    min_votes: int = 1,
    ambiguity_margin: float = 0.0,
) -> TemporalPlateResult:
    """Aggregate OCR observations belonging to ONE `(session_id, track_id)`.

    - Raises `ValidationError` if observations span multiple sessions or tracks.
    - Uses confidence weighting ONLY when every non-UNKNOWN observation carries
      a meaningful `ocr_confidence`. Otherwise uses unweighted majority vote.
    - Abstains to `UNKNOWN` on empty input, insufficient votes, or tied/ambiguous
      top candidates.
    """
    if not observations:
        raise ValidationError("Cannot aggregate an empty sequence of PlateObservation records.")

    session_id = observations[0].session_id
    track_id = observations[0].track_id
    for obs in observations[1:]:
        if obs.session_id != session_id or obs.track_id != track_id:
            raise ValidationError(
                "Temporal OCR voting must not combine observations across tracks or sessions."
            )

    eligible = [
        obs
        for obs in observations
        if obs.normalized_text and obs.normalized_text != UNKNOWN_PLATE
        and (obs.ocr_confidence is None or obs.ocr_confidence >= min_confidence)
    ]

    if not eligible:
        return TemporalPlateResult(
            session_id=session_id,
            track_id=track_id,
            plate_text=UNKNOWN_PLATE,
            representative_raw_text=None,
            confidence=None,
            vote_count=0,
            total_observations=len(observations),
            used_confidence_weighting=False,
            is_conflicted=False,
            reason="No eligible non-UNKNOWN plate observations.",
        )

    use_weights = all(obs.ocr_confidence is not None for obs in eligible)
    scores: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    best_raw: dict[str, tuple[float, str]] = {}

    for obs in eligible:
        weight = float(obs.ocr_confidence) if use_weights and obs.ocr_confidence is not None else 1.0  # noqa: E501
        text = obs.normalized_text
        scores[text] += weight
        counts[text] += 1
        prev = best_raw.get(text)
        if prev is None or weight > prev[0]:
            best_raw[text] = (weight, obs.raw_text)

    ranked = sorted(scores.items(), key=lambda item: (-item[1], -counts[item[0]], item[0]))
    top_text, top_score = ranked[0]
    top_count = counts[top_text]

    if top_count < min_votes:
        return TemporalPlateResult(
            session_id=session_id,
            track_id=track_id,
            plate_text=UNKNOWN_PLATE,
            representative_raw_text=best_raw[top_text][1],
            confidence=None,
            vote_count=top_count,
            total_observations=len(observations),
            used_confidence_weighting=use_weights,
            is_conflicted=False,
            reason=f"Top candidate {top_text!r} has {top_count} vote(s) < min_votes={min_votes}.",
        )

    if len(ranked) > 1:
        second_text, second_score = ranked[1]
        if (top_score - second_score) <= ambiguity_margin:
            return TemporalPlateResult(
                session_id=session_id,
                track_id=track_id,
                plate_text=UNKNOWN_PLATE,
                representative_raw_text=best_raw[top_text][1],
                confidence=None,
                vote_count=top_count,
                total_observations=len(observations),
                used_confidence_weighting=use_weights,
                is_conflicted=True,
                reason=(
                    f"Ambiguous conflict between {top_text!r} ({top_score:.3f}) "
                    f"and {second_text!r} ({second_score:.3f})."
                ),
            )

    agg_confidence: float | None = None
    if use_weights:
        agg_confidence = round(top_score / float(top_count), 6)

    return TemporalPlateResult(
        session_id=session_id,
        track_id=track_id,
        plate_text=top_text,
        representative_raw_text=best_raw[top_text][1],
        confidence=agg_confidence,
        vote_count=top_count,
        total_observations=len(observations),
        used_confidence_weighting=use_weights,
        is_conflicted=False,
        reason="Selected unique top candidate from temporal voting.",
    )
