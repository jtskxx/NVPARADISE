#!/usr/bin/env python3
"""Validate or prepare the pinned, NVParadise-maintained CMP driver sources."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nvparadise.cmp_driver import load_source, prepare_source, profile_source
from nvparadise.cmp_profiles import CMP_BY_KEY
from nvparadise.files import sha256_file
from tools.build_executable import BUILD_INPUTS, stage_cmpunlocker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "refresh", "prepare"))
    parser.add_argument("--version", default="610.57.04")
    parser.add_argument("--profile", choices=tuple(CMP_BY_KEY), default="cmp170hx")
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    if args.destination is not None:
        args.destination = args.destination.resolve()
    if args.action == "refresh":
        # Deliberate maintainer action after reviewing local patch/source edits.
        # NVIDIA archive hashes remain pinned; this never fetches or trusts new inputs.
        path = ROOT / "driver/manifest.json"
        spec = json.loads(path.read_text())
        spec["files"] = {
            p.relative_to(ROOT / "driver").as_posix(): sha256_file(p)
            for p in sorted((ROOT / "driver").rglob("*"))
            if p.is_file() and p != path
        }
        path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    spec = load_source(ROOT)
    for profile in CMP_BY_KEY:
        profile_source(spec, profile)
    for version, record in spec["sources"].items():
        path = BUILD_INPUTS / "nvidia" / record["file"]
        if sha256_file(path) != record["sha256"]:
            raise SystemExit(f"NVIDIA source checksum mismatch: {version}")
    if args.action == "prepare":
        if args.destination is None or args.destination.exists():
            parser.error("prepare requires a new --destination directory")
        stage_cmpunlocker(args.destination / "bundle")
        source = prepare_source(
            args.destination / "bundle/nvparadise/_cmpunlocker",
            args.destination / "source",
            args.version,
            args.profile,
        )
        print(source)
    else:
        print(
            f"Validated NVParadise driver release {spec['release']}: "
            + ", ".join(spec["sources"])
        )


if __name__ == "__main__":
    main()
