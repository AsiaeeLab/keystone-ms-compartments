#!/usr/bin/env python3
"""Verify compact inputs or fetch pinned public source files."""
import os
import sys
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def check(data_dir):
    manifest = json.loads((data_dir / "data_manifest_sha256.json").read_text())
    expected = set(manifest["tables"])
    present = {p.name for p in data_dir.glob("*.tsv")}
    if len(expected) != 7 or present != expected:
        raise ValueError(f"Unexpected table inventory: {sorted(present ^ expected)}")
    for name, meta in manifest["tables"].items():
        path = data_dir / name
        if path.stat().st_size != meta["bytes"] or sha256(path) != meta["sha256"]:
            raise ValueError(f"Bundled input failed verification: {name}")
    print(f"Verified {len(expected)} bundled input tables.")


def fetch(asset, raw_dir):
    target = raw_dir / asset["file"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == asset["bytes"] and sha256(target) == asset["sha256"]:
        return
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".download-", delete=False) as out:
        partial = Path(out.name)
        try:
            with urlopen(asset["source"], timeout=90) as stream:
                shutil.copyfileobj(stream, out)
            out.close()
            if partial.stat().st_size != asset["bytes"] or sha256(partial) != asset["sha256"]:
                raise ValueError(f"Public source failed checksum: {target.name}")
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=os.environ.get("MSC_DATA_DIR") or
                        os.environ.get("DATA_DIR") or ROOT / "data")
    parser.add_argument("--raw-dir", type=Path, default=os.environ.get("MSC_RAW_DIR") or
                        ROOT.parent / "ms-compartments-public-data")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--download-raw", action="store_true")
    args = parser.parse_args()
    if not args.download_raw:
        check(args.data_dir)
        return
    assets = json.loads((ROOT / "scripts/public_sources.json").read_text())
    enabled = os.getenv("AUTO_DOWNLOAD_PUBLIC_DATA") == "1"
    if enabled and args.raw_dir.resolve().is_relative_to(ROOT):
        parser.error("Choose a raw-data directory outside the compact deposit")
    for asset in assets:
        print(asset["file"], asset["bytes"], asset["source"], sep="\t")
        if enabled:
            fetch(asset, args.raw_dir)
    print(f"{len(assets)} sources, {sum(a['bytes'] for a in assets):,} bytes. " +
          ("Source checksums verified." if enabled else "Listing only. Set AUTO_DOWNLOAD_PUBLIC_DATA=1 to fetch."))


if __name__ == "__main__":
    main()

