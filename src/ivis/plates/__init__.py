"""Plate detection, OCR adapters, frozen manifest, voting, and bake-off evaluator (P4)."""

from ivis.plates.adapters import AwirosOCRAdapter, FastPlateOCRAdapter
from ivis.plates.evaluator import (
    OCRMetrics,
    OCRPrediction,
    evaluate_ocr_predictions,
    levenshtein_distance,
    load_ocr_predictions,
)
from ivis.plates.manifest import (
    PlateCropSample,
    load_crop_manifest,
    sha256_file,
    verify_crop_manifest,
    write_crop_manifest,
)
from ivis.plates.normalization import is_plausible_indian_plate, normalize_plate_text
from ivis.plates.temporal_vote import TemporalPlateResult, aggregate_track_plates

__all__ = [
    "AwirosOCRAdapter",
    "FastPlateOCRAdapter",
    "OCRMetrics",
    "OCRPrediction",
    "PlateCropSample",
    "TemporalPlateResult",
    "aggregate_track_plates",
    "evaluate_ocr_predictions",
    "is_plausible_indian_plate",
    "levenshtein_distance",
    "load_crop_manifest",
    "load_ocr_predictions",
    "normalize_plate_text",
    "sha256_file",
    "verify_crop_manifest",
    "write_crop_manifest",
]
