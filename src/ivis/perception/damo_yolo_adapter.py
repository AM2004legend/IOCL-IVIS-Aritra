"""UVH-26 DAMO-YOLO-T vehicle detector adapter (CPU-only V1 candidate).

Wraps the pinned `tinyvision/DAMO-YOLO` TinyNAS-L20 architecture and the
pinned `iisc-aim/UVH-26` majority-voting checkpoint behind IVIS's canonical
`VehicleDetector` interface.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ivis.domain.contracts import Detection, FrameRecord
from ivis.domain.exceptions import ModelError, ValidationError
from ivis.observability import get_logger
from ivis.perception.class_map import build_verified_class_map, load_class_names

logger = get_logger("perception.damo_yolo")

DEFAULT_MODEL_ID = "vehicle.damo_yolo_t.uvh26.mv.v1"
DEFAULT_INFER_SIZE = (640, 640)


def compute_sha256(path: str | Path) -> str:
    """Compute hex SHA256 digest for a local file."""
    file_path = Path(path)
    if not file_path.exists():
        raise ModelError(f"File not found for SHA256 check: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DamoyoloUVH26Detector:
    """CPU-first adapter for UVH-26 DAMO-YOLO-T vehicle detection.

    Parameters:
        checkpoint_path: Path to `UVH-26-MV-DAMO-YOLO-T.pth`.
        class_labels_path: Path to `uvh_classes.txt` from the same pinned revision.
        damo_source_dir: Path to extracted `tinyvision/DAMO-YOLO` source directory
            containing `damo/` and `configs/damoyolo_tinynasL20_T.py`.
        base_config_path: Optional override path for `damoyolo_tinynasL20_T.py`.
        expected_sha256: Optional SHA256 digest checked before loading weights.
        conf_threshold: Confidence threshold in `[0.0, 1.0]`.
        iou_threshold: NMS IoU threshold in `[0.0, 1.0]`.
        infer_size: `(height, width)` tuple expected by DAMO-YOLO (default `(640, 640)`).
        model_id: Registry identifier recorded on outputs/events.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        class_labels_path: str | Path,
        damo_source_dir: str | Path,
        *,
        base_config_path: str | Path | None = None,
        expected_sha256: str | None = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.70,
        infer_size: tuple[int, int] = DEFAULT_INFER_SIZE,
        model_id: str = DEFAULT_MODEL_ID,
    ) -> None:
        self._model_id = model_id
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.class_labels_path = Path(class_labels_path).resolve()
        self.damo_source_dir = Path(damo_source_dir).resolve()
        self.base_config_path = (
            Path(base_config_path).resolve()
            if base_config_path is not None
            else (self.damo_source_dir / "configs" / "damoyolo_tinynasL20_T.py").resolve()
        )
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.infer_size = (int(infer_size[0]), int(infer_size[1]))

        if not (0.0 <= self.conf_threshold <= 1.0):
            raise ModelError(f"conf_threshold must be in [0, 1], got {self.conf_threshold}.")
        if not (0.0 <= self.iou_threshold <= 1.0):
            raise ModelError(f"iou_threshold must be in [0, 1], got {self.iou_threshold}.")
        if not self.checkpoint_path.exists():
            raise ModelError(f"Checkpoint not found: {self.checkpoint_path}")
        if not self.damo_source_dir.exists():
            raise ModelError(f"DAMO-YOLO source directory not found: {self.damo_source_dir}")
        if not self.base_config_path.exists():
            raise ModelError(f"DAMO-YOLO base config not found: {self.base_config_path}")

        if expected_sha256 is not None:
            actual_sha = compute_sha256(self.checkpoint_path)
            if actual_sha.lower() != expected_sha256.lower():
                raise ModelError(
                    f"Checkpoint SHA256 mismatch for {self.checkpoint_path}: "
                    f"expected {expected_sha256}, got {actual_sha}."
                )

        self.class_names = load_class_names(self.class_labels_path)
        self.verified_class_map = build_verified_class_map(self.class_names)
        self._class_lookup = {
            cid: (raw, canon) for cid, raw, canon in self.verified_class_map
        }

        self._torch: Any = None
        self._transform_img: Any = None
        self._image_list_cls: Any = None
        self._config: Any = None
        self._model: Any = None
        self._load_model()

    @property
    def model_id(self) -> str:
        return self._model_id

    def _load_model(self) -> None:
        source_str = str(self.damo_source_dir)
        if source_str not in sys.path:
            sys.path.insert(0, source_str)

        try:
            import torch
            from damo.base_models.core.ops import RepConv
            from damo.config.base import parse_config
            from damo.detectors.detector import build_local_model
            from damo.structures.image_list import ImageList
            from damo.utils.demo_utils import transform_img
        except ImportError as exc:
            raise ModelError(
                f"Missing dependency required to load DAMO-YOLO-T: {exc}"
            ) from exc

        prev_cwd = Path.cwd()
        try:
            # TinyNAS config reads './damo/base_models/backbones/nas_backbones/...'
            # relative to cwd, so temporarily switch into damo_source_dir.
            os.chdir(self.damo_source_dir)
            config = parse_config(str(self.base_config_path))
            config.dataset.class_names = list(self.class_names)
            config.dataset.size_divisibility = 0
            config.model.head.num_classes = len(self.class_names)
            config.model.head.nms_conf_thre = self.conf_threshold
            config.model.head.nms_iou_thre = self.iou_threshold

            model = build_local_model(config, "cpu")
            ckpt = torch.load(
                str(self.checkpoint_path),
                map_location="cpu",
                weights_only=False,
            )
            if not isinstance(ckpt, dict) or "model" not in ckpt:
                raise ModelError(
                    f"Unexpected checkpoint structure in {self.checkpoint_path}; "
                    "expected dict containing 'model' key."
                )
            model.load_state_dict(ckpt["model"], strict=True)
            for layer in model.modules():
                if isinstance(layer, RepConv):
                    layer.switch_to_deploy()
            model.eval()
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(f"Failed to load UVH-26 DAMO-YOLO-T model: {exc}") from exc
        finally:
            os.chdir(prev_cwd)

        self._torch = torch
        self._transform_img = transform_img
        self._image_list_cls = ImageList
        self._config = config
        self._model = model
        logger.info(
            "Loaded UVH-26 DAMO-YOLO-T on CPU",
            extra={
                "model_id": self._model_id,
                "num_classes": len(self.class_names),
                "infer_size": list(self.infer_size),
                "conf_threshold": self.conf_threshold,
            },
        )

    def _preprocess(self, image_bgr: np.ndarray) -> tuple[Any, tuple[int, int]]:
        origin_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        oh, ow = origin_rgb.shape[:2]
        img = self._transform_img(
            origin_rgb,
            0,
            **self._config.test.augment.transform,
            infer_size=list(self.infer_size),
        )
        tensors = img.tensors
        n, c, h, w = tensors.shape
        target_h, target_w = self.infer_size
        if n != 1 or h > target_h or w > target_w:
            raise ModelError(
                f"Unexpected preprocessed tensor shape {tuple(tensors.shape)} "
                f"for target infer_size={self.infer_size}."
            )
        padded = self._torch.zeros((n, c, target_h, target_w), dtype=tensors.dtype)
        padded[:, :c, :h, :w].copy_(tensors)
        image_list = self._image_list_cls(
            padded,
            [tensors.shape[-2:]],
            [padded.shape[-2:]],
        )
        return image_list.to("cpu"), (ow, oh)

    def detect(self, frame: FrameRecord) -> list[Detection]:
        """Run CPU inference on a single FrameRecord and return canonical Detections."""
        if frame.image_bgr is None:
            raise ValidationError(f"Frame {frame.frame_index} has image_bgr=None.")
        if frame.timestamp_seconds is None:
            raise ValidationError(f"Frame {frame.frame_index} has timestamp_seconds=None.")

        image_bgr = frame.image_bgr
        if not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValidationError("frame.image_bgr must be a 3-channel HxWx3 NumPy array.")

        frame_h, frame_w = image_bgr.shape[:2]
        image_list, origin_shape = self._preprocess(image_bgr)
        with self._torch.no_grad():
            preds = self._model(image_list)

        if not preds:
            return []
        output = preds[0]
        if len(output) == 0:
            return []
        output = output.resize(origin_shape)

        bboxes = output.bbox.cpu().detach().numpy()
        scores = output.get_field("scores").cpu().detach().numpy()
        labels = output.get_field("labels").cpu().detach().numpy()

        detections: list[Detection] = []
        for idx in range(len(bboxes)):
            score = float(scores[idx])
            if score < self.conf_threshold:
                continue
            score = max(0.0, min(1.0, score))
            class_id = int(labels[idx])
            if class_id not in self._class_lookup:
                raise ModelError(
                    f"Detector emitted unexpected class_id={class_id} "
                    f"(expected 0..{len(self.class_names) - 1})."
                )
            raw_name, canonical = self._class_lookup[class_id]
            x1, y1, x2, y2 = (float(v) for v in bboxes[idx])
            x1 = max(0.0, min(float(frame_w), x1))
            y1 = max(0.0, min(float(frame_h), y1))
            x2 = max(0.0, min(float(frame_w), x2))
            y2 = max(0.0, min(float(frame_h), y2))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                Detection(
                    frame_index=frame.frame_index,
                    timestamp_seconds=frame.timestamp_seconds,
                    class_id=class_id,
                    class_name_raw=raw_name,
                    canonical_vehicle_class=canonical,
                    confidence=score,
                    bbox_xyxy=(x1, y1, x2, y2),
                )
            )

        detections.sort(key=lambda d: (-d.confidence, d.class_id, d.bbox_xyxy))
        return detections
