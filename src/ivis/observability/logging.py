"""Structured logging setup for IVIS.

Never log secrets, credentials, or unnecessary personal data (e.g., raw plate
images or bulk personal registration data).
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

_STANDARD_ATTRS = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys())


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    """Readable local console formatter."""

    def __init__(self) -> None:
        super().__init__(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )


def configure_logging(level: str = "INFO", log_format: str = "json") -> logging.Logger:
    """Configure the root `ivis` logger cleanly and idempotently."""
    logger = logging.getLogger("ivis")
    logger.setLevel(level.upper())
    logger.propagate = False
    logger.handlers.clear()

    handler = logging.StreamHandler(sys.stderr)
    if log_format.lower() == "json":
        handler.setFormatter(JsonFormatter())
    elif log_format.lower() == "text":
        handler.setFormatter(TextFormatter())
    else:
        raise ValueError(f"Unsupported log_format {log_format!r}; expected 'json' or 'text'.")
    logger.addHandler(handler)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the `ivis` namespace."""
    if name == "ivis" or name.startswith("ivis."):
        return logging.getLogger(name)
    return logging.getLogger(f"ivis.{name}")
