"""P0 tests for configuration and model registry validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ivis.config import load_config, load_model_registry
from ivis.domain.enums import ModelStatus, OperatingMode
from ivis.domain.exceptions import ConfigError

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_default_config_loads() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    assert cfg.app_name == "IVIS"
    assert cfg.runtime.device == "cpu"
    assert cfg.runtime.operating_mode == OperatingMode.STATIC_CAMERA
    assert cfg.paths.model_registry_path == Path("config/model_registry.json")
    assert cfg.models["vehicle_detector"] is None
    assert cfg.models["plate_detector"] is None
    assert cfg.models["plate_ocr"] is None


def test_model_registry_loads() -> None:
    registry = load_model_registry(REPO_ROOT / "config" / "model_registry.json")
    assert registry.schema_version == "1.0.0"
    assert len(registry.models) >= 4
    damo = registry.get("vehicle.damo_yolo_t.uvh26.mv.v1")
    assert damo.component == "vehicle_detector"
    assert damo.status == ModelStatus.CANDIDATE
    ocr_models = registry.by_component("plate_ocr")
    assert len(ocr_models) == 2


def test_load_config_rejects_cuda(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        """
app:
  name: IVIS
  environment: local
paths:
  data_dir: data
  evidence_dir: data/evidence
  database_path: data/ivis.db
  weights_dir: weights
  model_registry_path: config/model_registry.json
runtime:
  device: cuda
  log_level: INFO
  log_format: text
  operating_mode: STATIC_CAMERA
models: {}
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="CPU-first"):
        load_config(bad)


def test_load_config_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "does_not_exist.yaml")


def test_load_model_registry_rejects_duplicate_ids(tmp_path: Path) -> None:
    bad = tmp_path / "registry.json"
    entry = {
        "model_id": "dup.model.v1",
        "component": "vehicle_detector",
        "provider": "test",
        "repository_url": "https://example.com",
        "revision": "abc123",
        "checkpoint_path": "model.pth",
        "status": "candidate",
        "output_schema_version": "ivis.detection.v1",
    }
    bad.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "updated_at": "2026-12-31",
                "models": [entry, entry],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="Duplicate model_id"):
        load_model_registry(bad)
