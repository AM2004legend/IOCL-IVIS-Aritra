"""Immutable local filesystem evidence store for IVIS V1."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from ivis.domain.exceptions import EvidenceError

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _sanitize_segment(value: str, label: str) -> str:
    cleaned = value.strip()
    if not cleaned or not _SAFE_SEGMENT_RE.match(cleaned) or ".." in cleaned:
        raise EvidenceError(f"Unsafe {label} segment for evidence path: {value!r}.")
    return cleaned


class LocalEvidenceStore:
    """Stores evidence images under a local root with unique relative paths.

    Never silently overwrites an existing evidence file and blocks directory
    traversal outside `root_dir`.
    """

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def save_image(
        self,
        session_id: str,
        event_id: str,
        kind: str,
        image_bytes: bytes,
        ext: str = ".jpg",
    ) -> str:
        """Persist `image_bytes` and return a unique POSIX relative path."""
        if not image_bytes:
            raise EvidenceError("Cannot store empty evidence image bytes.")
        safe_session = _sanitize_segment(session_id, "session_id")
        safe_event = _sanitize_segment(event_id, "event_id")
        safe_kind = _sanitize_segment(kind, "kind")
        norm_ext = ext if ext.startswith(".") else f".{ext}"
        if not re.match(r"^\.[A-Za-z0-9]+$", norm_ext):
            raise EvidenceError(f"Invalid evidence file extension: {ext!r}.")

        digest = hashlib.sha256(image_bytes).hexdigest()[:12]
        rel_path = Path(safe_session) / f"{safe_event}_{safe_kind}_{digest}{norm_ext}"
        dest = (self.root_dir / rel_path).resolve()
        if not str(dest).startswith(str(self.root_dir)):
            raise EvidenceError(f"Resolved evidence path escapes root_dir: {dest}")

        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise EvidenceError(f"Refusing to overwrite existing evidence file: {rel_path}")
        dest.write_bytes(image_bytes)
        return rel_path.as_posix()

    def resolve(self, relative_path: str) -> Path:
        """Resolve a stored relative path safely within `root_dir`."""
        rel = Path(relative_path)
        if rel.is_absolute() or ".." in rel.parts:
            raise EvidenceError(f"Invalid relative evidence path: {relative_path!r}.")
        resolved = (self.root_dir / rel).resolve()
        if not str(resolved).startswith(str(self.root_dir)):
            raise EvidenceError(f"Evidence path escapes root_dir: {relative_path!r}.")
        return resolved

    def exists(self, relative_path: str) -> bool:
        """Return True iff the safely resolved evidence path exists as a file."""
        return self.resolve(relative_path).is_file()
