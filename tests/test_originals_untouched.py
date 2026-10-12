"""Fails if any file inside the original codebases differs from the recorded manifest."""
import json

from manifest import MANIFEST_PATH, build_manifest


def test_original_folders_unchanged():
    recorded = json.loads(MANIFEST_PATH.read_text())
    current = build_manifest()
    added = sorted(set(current) - set(recorded))
    removed = sorted(set(recorded) - set(current))
    changed = sorted(k for k in set(current) & set(recorded) if current[k] != recorded[k])
    assert not (added or removed or changed), f"added={added} removed={removed} changed={changed}"
