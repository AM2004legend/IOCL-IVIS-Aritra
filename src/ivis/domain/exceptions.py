"""IVIS exception hierarchy.

Modules should fail loudly with actionable messages rather than silently
falling back to guessed timestamps, models, or speed units.
"""

from __future__ import annotations


class IVISError(Exception):
    """Base exception for all IVIS errors."""


class ConfigError(IVISError):
    """Raised when configuration or model registry validation fails."""


class ValidationError(IVISError):
    """Raised when a canonical data contract fails validation."""


class VideoError(IVISError):
    """Raised when video opening, metadata extraction, or decoding fails."""


class TimestampError(VideoError):
    """Raised when frame PTS or time-base values are missing or invalid."""


class ModelError(IVISError):
    """Raised when model loading, provenance verification, or inference fails."""


class CalibrationError(IVISError):
    """Raised when camera or sensor calibration data is missing or invalid."""


class AssociationError(IVISError):
    """Raised when measurement-to-track association cannot execute safely."""


class StorageError(IVISError):
    """Raised when database or repository operations fail."""


class EvidenceError(StorageError):
    """Raised when evidence file storage or verification fails."""
