"""Versioned coordinate cache; legacy pickle files are never loaded."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

SCHEMA = 1
MAX_CACHE_BYTES = 32 * 1024 * 1024


def cache_key(frame_paths, *, bbox_shift, version, detector_fingerprint):
    # Hash the actual bytes read by the detector, in their processing order.
    h = hashlib.sha256()
    h.update(json.dumps([SCHEMA, len(frame_paths), int(bbox_shift), str(version),
                         detector_fingerprint]).encode("utf-8"))
    for path in frame_paths:
        frame_hash = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                frame_hash.update(block)
        h.update(frame_hash.digest())
    return h.hexdigest()


def _validate(coords, frames):
    if not isinstance(coords, list) or len(coords) != len(frames):
        raise ValueError("coordinate/frame count differs")
    normalized = []
    for box, frame in zip(coords, frames):
        if frame is None or not isinstance(box, (tuple, list)) or len(box) != 4:
            raise ValueError("invalid frame or bounding box")
        if any(type(v) is bool or not isinstance(v, (int, float)) or int(v) != v for v in box):
            raise ValueError("non-integer bounding box")
        x1, y1, x2, y2 = (int(v) for v in box)
        h, w = frame.shape[:2]
        if (x1, y1, x2, y2) != (0, 0, 0, 0) and not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError("bounding box outside its frame")
        normalized.append((x1, y1, x2, y2))
    return normalized


def read_coords(path, key, frames):
    path = Path(path)
    try:
        if path.stat().st_size > MAX_CACHE_BYTES:
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema") != SCHEMA or payload.get("key") != key:
            return None
        return _validate(payload["coords"], frames)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return None


def write_coords(path, key, coords, frames):
    # Convert NumPy scalar values without requiring NumPy in the cache module.
    coords = [[v.item() if hasattr(v, "item") else v for v in row] for row in coords]
    normalized = _validate(coords, frames)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            json.dump({"schema": SCHEMA, "key": key, "coords": normalized}, stream)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
