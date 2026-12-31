"""P0 tests for structured logging and repository safety ignores."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from ivis.observability import JsonFormatter, configure_logging, get_logger

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_json_formatter_emits_valid_json() -> None:
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="ivis.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="hello %s",
        args=("ivis",),
        exc_info=None,
    )
    record.session_id = "sess-001"
    parsed = json.loads(formatter.format(record))
    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "ivis.test"
    assert parsed["msg"] == "hello ivis"
    assert parsed["session_id"] == "sess-001"


def test_configure_logging_idempotent() -> None:
    logger = configure_logging(level="DEBUG", log_format="text")
    assert len(logger.handlers) == 1
    logger = configure_logging(level="INFO", log_format="json")
    assert len(logger.handlers) == 1
    child = get_logger("config")
    assert child.name == "ivis.config"


def test_gitignore_excludes_sensitive_and_large_artifacts() -> None:
    content = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (
        ".env",
        ".venv/",
        "data/raw/*",
        "data/evidence/*",
        "data/*.db",
        "weights/*",
        "*.pth",
        "*.safetensors",
        "*.onnx",
        "*.mp4",
    ):
        assert pattern in content, f".gitignore missing required pattern: {pattern}"
