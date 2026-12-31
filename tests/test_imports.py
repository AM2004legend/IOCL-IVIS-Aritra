"""P0 smoke tests for package structure and canonical imports."""

from __future__ import annotations

import importlib

import pytest

MODULES = [
    "ivis",
    "ivis.domain",
    "ivis.domain.enums",
    "ivis.domain.exceptions",
    "ivis.domain.contracts",
    "ivis.domain.interfaces",
    "ivis.config",
    "ivis.config.loader",
    "ivis.observability",
    "ivis.observability.logging",
    "ivis.video",
    "ivis.perception",
    "ivis.tracking",
    "ivis.plates",
    "ivis.speed",
    "ivis.association",
    "ivis.events",
    "ivis.storage",
    "ivis.ui",
]


@pytest.mark.parametrize("module_name", MODULES)
def test_module_imports(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module is not None


def test_required_interfaces_exist() -> None:
    from ivis import domain

    required = [
        "VideoSource",
        "VehicleDetector",
        "VehicleTracker",
        "PlateDetector",
        "PlateOCR",
        "SpeedProvider",
        "MeasurementAssociator",
        "EventRepository",
        "EvidenceStore",
    ]
    for name in required:
        assert hasattr(domain, name), f"Missing required interface: {name}"
