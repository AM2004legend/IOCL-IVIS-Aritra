"""Safe registration plate text normalization without character guessing.

Preserves raw OCR text verbatim elsewhere on `PlateObservation`. Normalization
only trims outer whitespace, uppercases, and removes explicit separators
(spaces, hyphens, dots). Ambiguous characters (e.g. O vs 0, I vs 1) are NEVER
rewritten automatically.
"""

from __future__ import annotations

import re

from ivis.domain.contracts import UNKNOWN_PLATE

_SEPARATORS_RE = re.compile(r"[\s\-\._]+")
_ALNUM_RE = re.compile(r"^[A-Z0-9]+$")
# Standard Indian plate pattern (informational only; never used to rewrite text):
# e.g. WB02AB1234, DL3CAA1234, MH12DE1433, 22BH1234AA
_INDIAN_STANDARD_RE = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}$")
_INDIAN_BH_RE = re.compile(r"^\d{2}BH\d{4}[A-Z]{1,2}$")


def normalize_plate_text(
    raw_text: str | None,
    *,
    ocr_confidence: float | None = None,
    min_confidence: float | None = None,
) -> str:
    """Normalize raw OCR output safely, returning `UNKNOWN` when uncertain.

    Never substitutes look-alike characters (O/0, I/1, S/5, B/8).
    """
    if raw_text is None:
        return UNKNOWN_PLATE
    if (
        min_confidence is not None
        and ocr_confidence is not None
        and ocr_confidence < min_confidence
    ):
        return UNKNOWN_PLATE

    cleaned = _SEPARATORS_RE.sub("", raw_text.strip().upper())
    if not cleaned or not _ALNUM_RE.match(cleaned):
        return UNKNOWN_PLATE
    return cleaned


def is_plausible_indian_plate(normalized_text: str) -> bool:
    """Informational check for standard/BH Indian registration formats."""
    if not normalized_text or normalized_text == UNKNOWN_PLATE:
        return False
    return bool(
        _INDIAN_STANDARD_RE.match(normalized_text) or _INDIAN_BH_RE.match(normalized_text)
    )
