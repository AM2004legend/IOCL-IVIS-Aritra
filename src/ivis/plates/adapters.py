"""OCR adapters conforming to IVIS `PlateOCR` interface.

Both Awiros/anpr-ocr (PaddlePaddle CPU) and FastPlateOCR (ONNX Runtime CPU)
are bake-off candidates. Because Awiros requires PaddlePaddle (which may conflict
with the main venv on Windows Python 3.12), adapters import optional runtimes
lazily and fail loudly with actionable `ModelError` messages when absent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ivis.domain.exceptions import ModelError
from ivis.plates.normalization import normalize_plate_text


class AwirosOCRAdapter:
    """Adapter for `Awiros/anpr-ocr` (Apache-2.0, PP-OCRv5-derived)."""

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        model_id: str = "ocr.awiros.anpr_ocr.v1",
        min_confidence: float = 0.0,
    ) -> None:
        self._model_id = model_id
        self.model_path = Path(model_path) if model_path is not None else None
        self.min_confidence = float(min_confidence)
        self._engine: Any = None

    @property
    def model_id(self) -> str:
        return self._model_id

    def _ensure_loaded(self) -> None:
        if self._engine is not None:
            return
        try:
            import paddle  # noqa: F401
        except ImportError as exc:
            raise ModelError(
                "AwirosOCRAdapter requires PaddlePaddle CPU in an isolated environment "
                "(Awiros upstream requirements.txt specifies paddlepaddle-gpu on Windows). "
                "Run Awiros in its dedicated benchmark venv and emit OCRPrediction JSONL."
            ) from exc
        if self.model_path is None or not self.model_path.exists():
            raise ModelError(f"Awiros model checkpoint not found: {self.model_path}")
        raise ModelError(
            "Awiros live inference wiring awaits verified CPU PaddlePaddle environment "
            "and frozen 200-crop Indian plate dataset."
        )

    def read_crop(self, crop_image: Any) -> tuple[str, str, float | None]:
        self._ensure_loaded()
        raise ModelError("AwirosOCRAdapter.read_crop is not active yet.")


class FastPlateOCRAdapter:
    """Adapter for `fast-plate-ocr` (MIT code; ONNX Runtime CPU option)."""

    def __init__(
        self,
        *,
        pretrained_model_name: str | None = None,
        model_id: str = "ocr.fast_plate_ocr.candidate",
        min_confidence: float = 0.0,
    ) -> None:
        self._model_id = model_id
        self.pretrained_model_name = pretrained_model_name
        self.min_confidence = float(min_confidence)
        self._engine: Any = None

    @property
    def model_id(self) -> str:
        return self._model_id

    def _ensure_loaded(self) -> None:
        if self._engine is not None:
            return
        try:
            from fast_plate_ocr import LicensePlateRecognizer
        except ImportError as exc:
            raise ModelError(
                "FastPlateOCRAdapter requires `fast-plate-ocr` and `onnxruntime`. "
                "Install only after selecting and verifying a pretrained model for Indian plates."
            ) from exc
        if not self.pretrained_model_name:
            raise ModelError(
                "FastPlateOCRAdapter requires an explicit pretrained_model_name "
                "(do not assume a global model is suitable for Indian plates)."
            )
        self._engine = LicensePlateRecognizer(self.pretrained_model_name)

    def read_crop(self, crop_image: Any) -> tuple[str, str, float | None]:
        self._ensure_loaded()
        raw_out = self._engine.run(crop_image)
        raw_text = raw_out[0] if isinstance(raw_out, (list, tuple)) and raw_out else str(raw_out)
        normalized = normalize_plate_text(
            str(raw_text),
            ocr_confidence=None,
            min_confidence=self.min_confidence,
        )
        return str(raw_text), normalized, None
