"""Resolve recorded experiment digests to the sources shipped with this release."""
import hashlib
import json
from pathlib import Path

_MAP = json.loads(Path(__file__).with_name("source_map.json").read_bytes())


def checked_source(folder, name, recorded_digest):
    """Check the release copy while retaining the original experiment manifest."""
    entry = _MAP.get(recorded_digest)
    if entry is not None:
        name, expected = entry["file"], entry["sha256"]
    else:
        expected = recorded_digest
    path = folder / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected source digest for {path}")
    return path
