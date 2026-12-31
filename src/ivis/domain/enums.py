"""Canonical enumerations for IVIS V1 contracts."""

from __future__ import annotations

from enum import StrEnum


class OperatingMode(StrEnum):
    """Supported IVIS processing modes."""

    STATIC_CAMERA = "STATIC_CAMERA"
    DYNAMIC_HANDHELD_REPLAY = "DYNAMIC_HANDHELD_REPLAY"


class SpeedSource(StrEnum):
    """Origin of a speed measurement attached to an event."""

    STATIC_HOMOGRAPHY = "STATIC_HOMOGRAPHY"
    STATIC_GATE = "STATIC_GATE"
    FIXED_RADAR_REPLAY = "FIXED_RADAR_REPLAY"
    HANDHELD_LIDAR_REPLAY = "HANDHELD_LIDAR_REPLAY"
    PHYSICAL_SENSOR = "PHYSICAL_SENSOR"
    NONE = "NONE"


class AssociationStatus(StrEnum):
    """Outcome of matching a speed measurement to vehicle track(s)."""

    CONFIRMED = "CONFIRMED"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    UNCONFIRMED = "UNCONFIRMED"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class ReviewStatus(StrEnum):
    """Human review state of a vehicle event."""

    PENDING = "PENDING"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    NOT_REQUIRED = "NOT_REQUIRED"


class Direction(StrEnum):
    """Relative vehicle travel direction observed by a sensor or camera."""

    APPROACHING = "approaching"
    RECEDING = "receding"
    UNKNOWN = "unknown"


class CanonicalVehicleClass(StrEnum):
    """IVIS canonical vehicle classes independent of any detector's label order."""

    PASSENGER_CAR = "passenger_car"
    TRUCK = "truck"
    BUS = "bus"
    TWO_WHEELER = "two_wheeler"
    THREE_WHEELER = "three_wheeler"
    LIGHT_COMMERCIAL = "light_commercial"
    OTHER_VEHICLE = "other_vehicle"
    UNKNOWN = "unknown"


class ModelStatus(StrEnum):
    """Lifecycle status of an entry in config/model_registry.json."""

    CANDIDATE = "candidate"
    ACTIVE = "active"
    RETIRED = "retired"
    BLOCKED = "blocked"
    UNVERIFIED = "unverified"


class PlateLayout(StrEnum):
    """Registration plate row layout used for OCR stratification."""

    SINGLE_ROW = "single_row"
    DOUBLE_ROW = "double_row"
    OTHER = "other"
    UNKNOWN = "unknown"
