"""Typed configuration and model-registry loader/validator for IVIS."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ivis.domain.enums import ModelStatus, OperatingMode
from ivis.domain.exceptions import ConfigError

_REQUIRED_TOP_KEYS = ("app", "paths", "runtime", "models")
_REQUIRED_MODEL_FIELDS = (
    "model_id",
    "component",
    "provider",
    "repository_url",
    "revision",
    "checkpoint_path",
    "status",
    "output_schema_version",
)
_ALLOWED_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


@dataclass(frozen=True, slots=True)
class ModelRegistryEntry:
    """Validated entry loaded from config/model_registry.json."""

    model_id: str
    component: str
    provider: str
    repository_url: str
    revision: str
    checkpoint_path: str
    status: ModelStatus
    output_schema_version: str
    checkpoint_sha256: str | None = None
    notes: str | None = None


@dataclass(frozen=True, slots=True)
class ModelRegistry:
    """Container for all model entries recorded in config/model_registry.json."""

    schema_version: str
    updated_at: str
    models: tuple[ModelRegistryEntry, ...]

    def get(self, model_id: str) -> ModelRegistryEntry:
        for entry in self.models:
            if entry.model_id == model_id:
                return entry
        raise ConfigError(f"Model ID {model_id!r} not found in model registry.")

    def by_component(self, component: str) -> list[ModelRegistryEntry]:
        return [entry for entry in self.models if entry.component == component]


@dataclass(frozen=True, slots=True)
class PathsConfig:
    """Local filesystem paths for data, evidence, database, and model registry."""

    data_dir: Path
    evidence_dir: Path
    database_path: Path
    weights_dir: Path
    model_registry_path: Path


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Runtime execution policy (CPU-first for V1)."""

    device: str
    log_level: str
    log_format: str
    operating_mode: OperatingMode
    speed_limit_kmh: float | None = None


@dataclass(frozen=True, slots=True)
class IVISConfig:
    """Root validated IVIS application configuration."""

    app_name: str
    environment: str
    paths: PathsConfig
    runtime: RuntimeConfig
    models: dict[str, str | None] = field(default_factory=dict)


def load_model_registry(path: str | Path) -> ModelRegistry:
    """Load and validate config/model_registry.json."""
    registry_path = Path(path)
    if not registry_path.exists():
        raise ConfigError(f"Model registry file not found: {registry_path}")
    try:
        raw = json.loads(registry_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in model registry {registry_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError("Model registry root must be a JSON object.")
    schema_version = raw.get("schema_version")
    updated_at = raw.get("updated_at")
    raw_models = raw.get("models")
    if not isinstance(schema_version, str) or not schema_version.strip():
        raise ConfigError("Model registry missing valid 'schema_version'.")
    if not isinstance(updated_at, str) or not updated_at.strip():
        raise ConfigError("Model registry missing valid 'updated_at'.")
    if not isinstance(raw_models, list) or not raw_models:
        raise ConfigError("Model registry 'models' must be a non-empty list.")

    entries: list[ModelRegistryEntry] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_models):
        if not isinstance(item, dict):
            raise ConfigError(f"Model registry entry #{idx} must be a JSON object.")
        for key in _REQUIRED_MODEL_FIELDS:
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ConfigError(
                    f"Model registry entry #{idx} missing required non-empty string {key!r}."
                )
        model_id = item["model_id"].strip()
        if model_id in seen_ids:
            raise ConfigError(f"Duplicate model_id in model registry: {model_id!r}.")
        seen_ids.add(model_id)
        try:
            status = ModelStatus(item["status"].strip())
        except ValueError as exc:
            raise ConfigError(
                f"Model {model_id!r} has invalid status {item['status']!r}."
            ) from exc

        entries.append(
            ModelRegistryEntry(
                model_id=model_id,
                component=item["component"].strip(),
                provider=item["provider"].strip(),
                repository_url=item["repository_url"].strip(),
                revision=item["revision"].strip(),
                checkpoint_path=item["checkpoint_path"].strip(),
                status=status,
                output_schema_version=item["output_schema_version"].strip(),
                checkpoint_sha256=item.get("checkpoint_sha256"),
                notes=item.get("notes"),
            )
        )

    return ModelRegistry(
        schema_version=schema_version.strip(),
        updated_at=updated_at.strip(),
        models=tuple(entries),
    )


def _require_section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    section = raw.get(name)
    if not isinstance(section, dict):
        raise ConfigError(f"Configuration section {name!r} must be a mapping.")
    return section


def _require_str(section: dict[str, Any], key: str, section_name: str) -> str:
    value = section.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(
            f"Configuration key '{section_name}.{key}' must be a non-empty string."
        )
    return value.strip()


def load_config(path: str | Path) -> IVISConfig:
    """Load and validate a YAML configuration file for IVIS."""
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Configuration file not found: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in configuration {config_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError("Configuration root must be a YAML mapping.")
    missing = [key for key in _REQUIRED_TOP_KEYS if key not in raw]
    if missing:
        raise ConfigError(f"Configuration missing required sections: {', '.join(missing)}.")

    app_sec = _require_section(raw, "app")
    paths_sec = _require_section(raw, "paths")
    runtime_sec = _require_section(raw, "runtime")
    models_sec = _require_section(raw, "models")

    device = _require_str(runtime_sec, "device", "runtime").lower()
    if device != "cpu":
        raise ConfigError(
            f"IVIS V1 is CPU-first (no CUDA on target hardware). Got runtime.device={device!r}."
        )

    log_level = _require_str(runtime_sec, "log_level", "runtime").upper()
    if log_level not in _ALLOWED_LOG_LEVELS:
        allowed = sorted(_ALLOWED_LOG_LEVELS)
        raise ConfigError(f"Invalid runtime.log_level {log_level!r}; expected one of {allowed}.")

    log_format = _require_str(runtime_sec, "log_format", "runtime").lower()
    if log_format not in {"json", "text"}:
        raise ConfigError(
            f"Invalid runtime.log_format {log_format!r}; expected 'json' or 'text'."
        )

    raw_mode = _require_str(runtime_sec, "operating_mode", "runtime")
    try:
        operating_mode = OperatingMode(raw_mode)
    except ValueError as exc:
        raise ConfigError(f"Invalid runtime.operating_mode {raw_mode!r}.") from exc

    speed_limit_raw = runtime_sec.get("speed_limit_kmh")
    speed_limit_kmh: float | None
    if speed_limit_raw is None:
        speed_limit_kmh = None
    elif isinstance(speed_limit_raw, bool) or not isinstance(speed_limit_raw, (int, float)):
        raise ConfigError("runtime.speed_limit_kmh must be a positive number or null.")
    elif float(speed_limit_raw) <= 0.0:
        raise ConfigError("runtime.speed_limit_kmh must be > 0 when specified.")
    else:
        speed_limit_kmh = float(speed_limit_raw)

    models_map: dict[str, str | None] = {}
    for key, val in models_sec.items():
        if val is not None and (not isinstance(val, str) or not val.strip()):
            raise ConfigError(f"models.{key} must be a non-empty model_id string or null.")
        models_map[str(key)] = val.strip() if isinstance(val, str) else None

    return IVISConfig(
        app_name=_require_str(app_sec, "name", "app"),
        environment=_require_str(app_sec, "environment", "app"),
        paths=PathsConfig(
            data_dir=Path(_require_str(paths_sec, "data_dir", "paths")),
            evidence_dir=Path(_require_str(paths_sec, "evidence_dir", "paths")),
            database_path=Path(_require_str(paths_sec, "database_path", "paths")),
            weights_dir=Path(_require_str(paths_sec, "weights_dir", "paths")),
            model_registry_path=Path(_require_str(paths_sec, "model_registry_path", "paths")),
        ),
        runtime=RuntimeConfig(
            device=device,
            log_level=log_level,
            log_format=log_format,
            operating_mode=operating_mode,
            speed_limit_kmh=speed_limit_kmh,
        ),
        models=models_map,
    )
