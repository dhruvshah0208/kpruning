"""
Fingerprint of every file in the original folders, used to prove they are never modified.

Files <= 50 MB are hashed with SHA-256. Larger files (multi-GB result pickles, which may be
cloud placeholders on OneDrive) are fingerprinted by size + mtime so they are never read.
Finder-managed .DS_Store files are excluded.
"""
import hashlib
import json
import sys
from pathlib import Path

from load_originals import ORIGINAL_ROOTS, COMBINED_ROOT  # noqa: E402

MANIFEST_PATH = Path(__file__).with_name("originals_manifest.json")
HASH_LIMIT = 50 * 1024 * 1024


def fingerprint(path):
    st = path.stat()
    if st.st_size > HASH_LIMIT:
        return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"size": st.st_size, "sha256": h.hexdigest()}


def build_manifest():
    out = {}
    for root in ORIGINAL_ROOTS:
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.name != ".DS_Store":
                out[str(p.relative_to(COMBINED_ROOT))] = fingerprint(p)
    return out


if __name__ == "__main__":
    if MANIFEST_PATH.exists() and "--force" not in sys.argv:
        sys.exit(f"{MANIFEST_PATH} exists; refusing to overwrite (use --force).")
    manifest = build_manifest()
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    print(f"Wrote {len(manifest)} entries to {MANIFEST_PATH}")
