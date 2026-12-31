"""Explicit class mapping from UVH-26 raw labels to IVIS canonical vehicle classes.

Raw model labels and 0-indexed class IDs are always preserved on `Detection`.
Never silently map unknown or unexpected labels.
"""

from __future__ import annotations

from pathlib import Path

from ivis.domain.enums import CanonicalVehicleClass
from ivis.domain.exceptions import ModelError

# Keys are normalized lowercase strings from iisc-aim/UVH-26 uvh_classes.txt
# (pinned revision 4a22412775adb6f97f22735647afee976b4638a0).
UVH26_TO_CANONICAL: dict[str, CanonicalVehicleClass] = {
    "hatchback": CanonicalVehicleClass.PASSENGER_CAR,
    "sedan": CanonicalVehicleClass.PASSENGER_CAR,
    "suv": CanonicalVehicleClass.PASSENGER_CAR,
    "muv": CanonicalVehicleClass.PASSENGER_CAR,
    "bus": CanonicalVehicleClass.BUS,
    "truck": CanonicalVehicleClass.TRUCK,
    "three-wheeler": CanonicalVehicleClass.THREE_WHEELER,
    "two-wheeler": CanonicalVehicleClass.TWO_WHEELER,
    "lcv": CanonicalVehicleClass.LIGHT_COMMERCIAL,
    "mini-bus": CanonicalVehicleClass.BUS,
    "tempo-traveller": CanonicalVehicleClass.BUS,
    "bicycle": CanonicalVehicleClass.TWO_WHEELER,
    "van": CanonicalVehicleClass.LIGHT_COMMERCIAL,
    "vans": CanonicalVehicleClass.LIGHT_COMMERCIAL,
    "others": CanonicalVehicleClass.OTHER_VEHICLE,
}


def load_class_names(path: str | Path) -> list[str]:
    """Load non-empty ordered class names from a text file (e.g. uvh_classes.txt)."""
    class_path = Path(path)
    if not class_path.exists():
        raise ModelError(f"Class labels file not found: {class_path}")
    names = [line.strip() for line in class_path.read_text(encoding="utf-8").splitlines()]
    names = [name for name in names if name]
    if not names:
        raise ModelError(f"Class labels file is empty: {class_path}")
    return names


def map_uvh26_class(raw_name: str) -> CanonicalVehicleClass:
    """Map a single UVH-26 class label to its IVIS canonical vehicle class.

    Raises:
        ModelError: If the raw label is not in the verified UVH-26 map.
    """
    key = raw_name.strip().lower()
    if key not in UVH26_TO_CANONICAL:
        raise ModelError(
            f"Unmapped UVH-26 class label {raw_name!r}. Update UVH26_TO_CANONICAL explicitly."
        )
    return UVH26_TO_CANONICAL[key]


def build_verified_class_map(
    class_names: list[str],
) -> list[tuple[int, str, CanonicalVehicleClass]]:
    """Verify every class label in order and return (class_id, raw_name, canonical_class)."""
    return [(idx, name, map_uvh26_class(name)) for idx, name in enumerate(class_names)]
