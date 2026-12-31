"""Fair same-crop OCR bake-off evaluator (Awiros vs FastPlateOCR)."""

from __future__ import annotations

import json
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from ivis.domain.contracts import UNKNOWN_PLATE
from ivis.domain.enums import PlateLayout
from ivis.domain.exceptions import ValidationError
from ivis.plates.manifest import PlateCropSample
from ivis.plates.normalization import normalize_plate_text


@dataclass(frozen=True, slots=True)
class OCRPrediction:
    """Normalized JSONL output emitted by an OCR benchmark runner."""

    crop_id: str
    model_id: str
    raw_text: str
    normalized_text: str
    confidence: float | None
    latency_ms: float
    peak_ram_mb: float | None = None
    package_versions: dict[str, str] | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


@dataclass(frozen=True, slots=True)
class OCRMetrics:
    """Evaluation summary computed against a frozen crop manifest."""

    model_id: str
    sample_count: int
    readable_count: int
    exact_match_rate: float
    cer: float
    single_row_exact_match: float | None
    double_row_exact_match: float | None
    abstention_rate: float
    false_confident_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    peak_ram_mb: float | None


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact character-level Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, 1):
        curr = [i]
        for j, ch_b in enumerate(b, 1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def evaluate_ocr_predictions(
    samples: Sequence[PlateCropSample],
    predictions: Sequence[OCRPrediction],
    *,
    confident_threshold: float = 0.80,
) -> OCRMetrics:
    """Evaluate one model's predictions on a frozen crop manifest.

    Fails loudly if the prediction `crop_id` set does not match the manifest
    so two OCR candidates are always compared on identical crops.
    """
    if not samples:
        raise ValidationError("Cannot evaluate OCR against an empty crop manifest.")
    if not predictions:
        raise ValidationError("Predictions sequence is empty.")

    sample_ids = {s.crop_id for s in samples}
    pred_map: dict[str, OCRPrediction] = {}
    model_ids = set()
    for pred in predictions:
        if pred.crop_id in pred_map:
            raise ValidationError(f"Duplicate prediction for crop_id={pred.crop_id!r}.")
        pred_map[pred.crop_id] = pred
        model_ids.add(pred.model_id)

    if len(model_ids) != 1:
        raise ValidationError(f"Expected predictions for exactly 1 model_id, got {model_ids}.")
    if set(pred_map.keys()) != sample_ids:
        missing = sorted(sample_ids - set(pred_map.keys()))
        extra = sorted(set(pred_map.keys()) - sample_ids)
        raise ValidationError(
            f"Prediction crop_ids do not match manifest (missing={missing[:5]}, extra={extra[:5]})."
        )

    exact_hits = 0
    readable_count = 0
    total_edits = 0
    total_gt_chars = 0
    abstentions = 0
    false_confident = 0

    single_hits = single_total = 0
    double_hits = double_total = 0

    latencies: list[float] = []
    ram_values: list[float] = []

    for sample in samples:
        pred = pred_map[sample.crop_id]
        latencies.append(float(pred.latency_ms))
        if pred.peak_ram_mb is not None:
            ram_values.append(float(pred.peak_ram_mb))

        norm_pred = pred.normalized_text
        if norm_pred == UNKNOWN_PLATE:
            abstentions += 1

        if not sample.readable:
            continue
        readable_count += 1
        norm_gt = normalize_plate_text(sample.ground_truth)
        is_exact = norm_pred == norm_gt
        if is_exact:
            exact_hits += 1
        elif norm_pred != UNKNOWN_PLATE and (
            pred.confidence is None or pred.confidence >= confident_threshold
        ):
            false_confident += 1

        pred_for_cer = "" if norm_pred == UNKNOWN_PLATE else norm_pred
        total_edits += levenshtein_distance(norm_gt, pred_for_cer)
        total_gt_chars += len(norm_gt)

        if sample.plate_layout == PlateLayout.SINGLE_ROW:
            single_total += 1
            if is_exact:
                single_hits += 1
        elif sample.plate_layout == PlateLayout.DOUBLE_ROW:
            double_total += 1
            if is_exact:
                double_hits += 1

    lat_sorted = sorted(latencies)
    p50 = float(statistics.median(lat_sorted))
    p95 = float(lat_sorted[min(len(lat_sorted) - 1, int(round(0.95 * (len(lat_sorted) - 1))))])

    return OCRMetrics(
        model_id=next(iter(model_ids)),
        sample_count=len(samples),
        readable_count=readable_count,
        exact_match_rate=exact_hits / readable_count if readable_count else 0.0,
        cer=total_edits / total_gt_chars if total_gt_chars else 0.0,
        single_row_exact_match=(single_hits / single_total) if single_total else None,
        double_row_exact_match=(double_hits / double_total) if double_total else None,
        abstention_rate=abstentions / len(samples),
        false_confident_rate=false_confident / readable_count if readable_count else 0.0,
        p50_latency_ms=round(p50, 3),
        p95_latency_ms=round(p95, 3),
        peak_ram_mb=round(max(ram_values), 2) if ram_values else None,
    )


def load_ocr_predictions(path: str | Path) -> list[OCRPrediction]:
    """Read normalized OCR predictions from a JSONL file."""
    pred_path = Path(path)
    if not pred_path.exists():
        raise ValidationError(f"OCR predictions file not found: {pred_path}")
    preds: list[OCRPrediction] = []
    for line in pred_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        raw = json.loads(stripped)
        preds.append(
            OCRPrediction(
                crop_id=str(raw["crop_id"]),
                model_id=str(raw["model_id"]),
                raw_text=str(raw["raw_text"]),
                normalized_text=str(raw["normalized_text"]),
                confidence=(
                    float(raw["confidence"]) if raw.get("confidence") is not None else None
                ),
                latency_ms=float(raw["latency_ms"]),
                peak_ram_mb=(
                    float(raw["peak_ram_mb"]) if raw.get("peak_ram_mb") is not None else None
                ),
                package_versions=raw.get("package_versions"),
            )
        )
    return preds
