"""Download the twelve weight files of the submitted pipeline from the Hugging Face Hub into weights/
and check every file against the SHA-256 hash in weights/MANIFEST.json.

The repository is public, no login is needed.

Usage: python scripts/download_weights.py [--dest weights] [--repo omkar334/solar-filament-segmentation]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "omkar334/solar-filament-segmentation"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(ROOT / "weights"))
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download

    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "weights" / "MANIFEST.json").read_text())
    bad = []
    for name, meta in manifest.items():
        target = dest / name
        if target.exists() and target.stat().st_size == meta["bytes"] and sha256(target) == meta["sha256"]:
            print(f"ok (already there)  {name}")
            continue
        src = hf_hub_download(repo_id=a.repo, filename=name)
        shutil.copyfile(src, target)
        good = target.stat().st_size == meta["bytes"] and sha256(target) == meta["sha256"]
        print(("ok  " if good else "HASH MISMATCH  ") + name)
        if not good:
            bad.append(name)
    if bad:
        print("failed:", ", ".join(bad), file=sys.stderr)
        return 1
    print(f"{len(manifest)} files in {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
