"""Frozen plate-crop dataset manifest schema and SHA256 verification."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ivis.domain.enums import PlateLayout
from ivis.domain.exceptions import ValidationError


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA256 digest of a crop image file."""
    file_path = Path(path)
    if not file_path.exists():
        raise ValidationError(f"Crop file not found: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class PlateCropSample:
    """Single immutable labelled plate crop entry for fair OCR bake-offs."""

    crop_id: str
    crop_path: str
    image_sha256: str
    ground_truth: str
    plate_layout: PlateLayout
    source_session_id: str
    readable: bool = True
    conditions: dict[str, str] = field(default_factory=dict)
    provenance: str = "unspecified"

    def __post_init__(self) -> None:
        if not self.crop_id.strip():
            raise ValidationError("crop_id must be non-empty.")
        if not self.crop_path.strip():
            raise ValidationError("crop_path must be non-empty.")
        if len(self.image_sha256.strip()) != 64:
            raise ValidationError(f"image_sha256 must be a 64-char hex digest: {self.crop_id}")
        if not self.source_session_id.strip():
            raise ValidationError("source_session_id must be non-empty.")

    def to_json(self) -> str:
        raw = asdict(self)
        raw["plate_layout"] = self.plate_layout.value
        return json.dumps(raw, sort_keys=True)


def write_crop_manifest(path: str | Path, samples: Sequence[PlateCropSample]) -> None:
    """Write a frozen JSONL manifest, rejecting duplicate crop IDs."""
    seen: set[str] = set()
    lines: list[str] = []
    for sample in samples:
        if sample.crop_id in seen:
            raise ValidationError(f"Duplicate crop_id in manifest: {sample.crop_id!r}.")
        seen.add(sample.crop_id)
        lines.append(sample.to_json())
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_crop_manifest(path: str | Path) -> list[PlateCropSample]:
    """Load and validate a frozen JSONL crop manifest."""
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise ValidationError(f"Crop manifest not found: {manifest_path}")
    samples: list[PlateCropSample] = []
    seen: set[str] = set()
    for line_no, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        raw = json.loads(stripped)
        crop_id = str(raw["crop_id"])
        if crop_id in seen:
            raise ValidationError(
                f"Duplicate crop_id {crop_id!r} at line {line_no} of {manifest_path}."
            )
        seen.add(crop_id)
        samples.append(
            PlateCropSample(
                crop_id=crop_id,
                crop_path=str(raw["crop_path"]),
                image_sha256=str(raw["image_sha256"]),
                ground_truth=str(raw["ground_truth"]),
                plate_layout=PlateLayout(raw.get("plate_layout", PlateLayout.UNKNOWN.value)),
                source_session_id=str(raw["source_session_id"]),
                readable=bool(raw.get("readable", True)),
                conditions=dict(raw.get("conditions", {})),
                provenance=str(raw.get("provenance", "unspecified")),
            )
        )
    return samples


def verify_crop_manifest(samples: Sequence[PlateCropSample], base_dir: str | Path) -> None:
    """Verify every crop exists and matches its frozen SHA256 byte hash."""
    root = Path(base_dir)
    for sample in samples:
        full_path = root / sample.crop_path
        actual = sha256_file(full_path)
        if actual.lower() != sample.image_sha256.lower():
            raise ValidationError(
                f"Crop hash mismatch for {sample.crop_id}: "
                f"expected {sample.image_sha256}, got {actual}."
            )
