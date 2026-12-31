"""P4 tests for plate normalization, temporal voting, manifest, evaluator, and OCR adapters."""

from __future__ import annotations

from pathlib import Path

import pytest

from ivis.domain import (
    UNKNOWN_PLATE,
    ModelError,
    PlateLayout,
    PlateObservation,
    PlateOCR,
    ValidationError,
)
from ivis.plates import (
    AwirosOCRAdapter,
    FastPlateOCRAdapter,
    OCRPrediction,
    PlateCropSample,
    aggregate_track_plates,
    evaluate_ocr_predictions,
    is_plausible_indian_plate,
    levenshtein_distance,
    load_crop_manifest,
    normalize_plate_text,
    sha256_file,
    verify_crop_manifest,
    write_crop_manifest,
)


def _obs(
    raw: str,
    conf: float | None = 0.9,
    *,
    session_id: str = "sess-1",
    track_id: int = 1,
    frame_idx: int = 0,
) -> PlateObservation:
    norm = normalize_plate_text(raw, ocr_confidence=conf, min_confidence=0.0)
    return PlateObservation(
        session_id=session_id,
        track_id=track_id,
        frame_index=frame_idx,
        crop_id=f"c-{frame_idx}",
        crop_path=f"crops/c-{frame_idx}.jpg",
        detector_confidence=0.95,
        ocr_model_id="ocr.test.v1",
        raw_text=raw,
        normalized_text=norm,
        timestamp_seconds=frame_idx * 0.04,
        ocr_confidence=conf,
    )


def test_normalize_plate_never_guesses_characters() -> None:
    assert normalize_plate_text("wb 02-ab 1234 ") == "WB02AB1234"
    # Does NOT rewrite O to 0 or I to 1
    assert normalize_plate_text("WB O2 AB I234") == "WBO2ABI234"
    assert normalize_plate_text("   ") == UNKNOWN_PLATE
    assert normalize_plate_text("WB??1234") == UNKNOWN_PLATE
    low_conf = normalize_plate_text("WB02AB1234", ocr_confidence=0.4, min_confidence=0.5)
    assert low_conf == UNKNOWN_PLATE
    assert is_plausible_indian_plate("WB02AB1234") is True
    assert is_plausible_indian_plate("22BH1234AA") is True
    assert is_plausible_indian_plate(UNKNOWN_PLATE) is False


def test_temporal_voting_weighted_unweighted_and_conflict() -> None:
    # Confidence-weighted consensus
    res = aggregate_track_plates(
        [
            _obs("WB 02 AB 1234", 0.92, frame_idx=1),
            _obs("WB02AB1234", 0.88, frame_idx=2),
            _obs("WB02AB1235", 0.45, frame_idx=3),
        ]
    )
    assert res.plate_text == "WB02AB1234"
    assert res.used_confidence_weighting is True
    assert res.vote_count == 2
    assert res.is_conflicted is False

    # Unweighted fallback when ocr_confidence is None
    res_uw = aggregate_track_plates(
        [
            _obs("MH12DE1433", None, frame_idx=1),
            _obs("MH12DE1433", None, frame_idx=2),
            _obs("MH12DE1438", None, frame_idx=3),
        ]
    )
    assert res_uw.plate_text == "MH12DE1433"
    assert res_uw.used_confidence_weighting is False
    assert res_uw.confidence is None

    # Tied / conflicting votes abstain to UNKNOWN
    res_tie = aggregate_track_plates(
        [
            _obs("DL01AB1111", 0.9, frame_idx=1),
            _obs("DL01AB1112", 0.9, frame_idx=2),
        ]
    )
    assert res_tie.plate_text == UNKNOWN_PLATE
    assert res_tie.is_conflicted is True

    # Cross-track mixing fails loudly
    with pytest.raises(ValidationError, match="across tracks or sessions"):
        aggregate_track_plates([_obs("WB02AB1234", track_id=1), _obs("WB02AB1234", track_id=2)])


def test_frozen_crop_manifest_roundtrip_and_hash_verify(tmp_path: Path) -> None:
    crop_file = tmp_path / "crop_001.bin"
    crop_file.write_bytes(b"synthetic-plate-bytes-123")
    digest = sha256_file(crop_file)

    sample = PlateCropSample(
        crop_id="CROP-0001",
        crop_path="crop_001.bin",
        image_sha256=digest,
        ground_truth="WB02AB1234",
        plate_layout=PlateLayout.SINGLE_ROW,
        source_session_id="sess-fixture",
    )
    manifest_path = tmp_path / "manifest.jsonl"
    write_crop_manifest(manifest_path, [sample])
    loaded = load_crop_manifest(manifest_path)
    assert len(loaded) == 1
    assert loaded[0].image_sha256 == digest
    verify_crop_manifest(loaded, tmp_path)

    # Tampered bytes must fail loudly
    crop_file.write_bytes(b"tampered-bytes")
    with pytest.raises(ValidationError, match="Crop hash mismatch"):
        verify_crop_manifest(loaded, tmp_path)


def test_ocr_evaluator_same_crop_metrics_and_mismatch_guard() -> None:
    assert levenshtein_distance("WB02AB1234", "WB02AB1235") == 1
    samples = [
        PlateCropSample(
            crop_id="C1",
            crop_path="c1.jpg",
            image_sha256="a" * 64,
            ground_truth="WB02AB1234",
            plate_layout=PlateLayout.SINGLE_ROW,
            source_session_id="s1",
        ),
        PlateCropSample(
            crop_id="C2",
            crop_path="c2.jpg",
            image_sha256="b" * 64,
            ground_truth="MH12DE1433",
            plate_layout=PlateLayout.DOUBLE_ROW,
            source_session_id="s1",
        ),
        PlateCropSample(
            crop_id="C3",
            crop_path="c3.jpg",
            image_sha256="c" * 64,
            ground_truth="DL01CA9999",
            plate_layout=PlateLayout.SINGLE_ROW,
            source_session_id="s1",
        ),
    ]
    preds = [
        OCRPrediction("C1", "ocr.m1", "WB 02 AB 1234", "WB02AB1234", 0.95, 10.0, 200.0),
        OCRPrediction("C2", "ocr.m1", "MH12DE1438", "MH12DE1438", 0.85, 12.0, 210.0),
        OCRPrediction("C3", "ocr.m1", "", UNKNOWN_PLATE, 0.20, 11.0, 205.0),
    ]
    metrics = evaluate_ocr_predictions(samples, preds, confident_threshold=0.80)
    assert metrics.exact_match_rate == pytest.approx(1.0 / 3.0)
    assert metrics.single_row_exact_match == pytest.approx(0.5)
    assert metrics.double_row_exact_match == pytest.approx(0.0)
    assert metrics.abstention_rate == pytest.approx(1.0 / 3.0)
    assert metrics.false_confident_rate == pytest.approx(1.0 / 3.0)
    assert metrics.p50_latency_ms == pytest.approx(11.0)
    assert metrics.peak_ram_mb == pytest.approx(210.0)

    # Mismatched crop IDs must fail loudly
    with pytest.raises(ValidationError, match="do not match manifest"):
        evaluate_ocr_predictions(samples, preds[:2])


def test_ocr_adapters_conform_and_fail_loudly_without_runtime() -> None:
    awiros = AwirosOCRAdapter()
    fpo = FastPlateOCRAdapter()
    assert isinstance(awiros, PlateOCR)
    assert isinstance(fpo, PlateOCR)

    with pytest.raises(ModelError):
        awiros.read_crop(None)
    with pytest.raises(ModelError):
        fpo.read_crop(None)
