"""Inspects LoveDA directory layout, verifies mask label mapping, and creates saved tile splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.data.loveda import create_or_load_splits, inspect_loveda_root


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect LoveDA masks & save deterministic tile-level splits.")
    from attn_rs_lab.paths import DEFAULT_DATA_ROOT, DEFAULT_SPLIT_FILE

    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--split-file", type=str, default=str(DEFAULT_SPLIT_FILE))
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--split-seed", type=int, default=42)
    args = p.parse_args()

    info = inspect_loveda_root(Path(args.data_root))
    print("=== LoveDA Inspection ===")
    print(json.dumps(info, indent=2, ensure_ascii=False))
    if not info.get("train_exists") or not info.get("val_exists"):
        print("\n[ACTION REQUIRED] Both LoveDA Train and Val folders must be extracted before creating splits.")
        print("Download official Train.zip & Val.zip from https://zenodo.org/records/5706578")
        print(f"and extract into: {args.data_root}")
        sys.exit(1)

    train_total = info.get("train_total", 0)
    val_total = info.get("val_total", 0)
    if train_total != 2522 or val_total != 1669:
        print(
            f"\n[WARNING] Tile counts ({train_total} train, {val_total} val) differ from "
            "official LoveDA counts (2522 train, 1669 val). Verify your extraction!"
        )

    splits = create_or_load_splits(
        Path(args.data_root),
        Path(args.split_file),
        val_ratio=args.val_ratio,
        split_seed=args.split_seed,
        require_official_val=True,
    )
    print(f"\n=== Saved/Loaded Split Manifest: {args.split_file} ===")
    print("Granularity:", splits["split_granularity"])
    print("Counts:", json.dumps(splits["counts"], indent=2))


if __name__ == "__main__":
    main()
