"""Paired factorial analysis script for A, B, C, D runs.

Computes:
  - C - A (gate gain under Full FT)
  - D - B (gate gain under QKVO-LoRA)
  - (D - B) - (C - A) (2x2 interaction effect)
  - B - A (LoRA vs Full FT under standard attention)
with tile-level paired bootstrap 95% confidence intervals across:
  - overall mIoU, urban mIoU, rural mIoU, urban-minus-rural interaction, road IoU, and Boundary F1.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.metrics.segmentation import (
    bf1_from_counts,
    miou_from_cm,
    paired_factorial_bootstrap_full,
)


def load_tile_payload(run_dir: Path, npz_name: str = "best_val_inner_tile_cms.npz") -> Tuple[Dict[str, np.ndarray], list]:
    p = run_dir / npz_name
    if not p.is_file():
        raise FileNotFoundError(f"Missing per-tile metrics file: {p}")
    raw = np.load(p, allow_pickle=False)
    payload = {k: raw[k] for k in raw.files}
    tile_ids = payload["tile_ids"].tolist()
    # Backward compatibility: infer domains from tile_ids ('urban_xxx' / 'rural_xxx') if missing
    if "tile_domains" not in payload:
        payload["tile_domains"] = np.array(
            ["Urban" if tid.lower().startswith("urban") else "Rural" for tid in tile_ids]
        )
    return payload, tile_ids


def _summarize_point(payload: Dict[str, np.ndarray]) -> Dict[str, float]:
    cms = payload["tile_cms"]
    m, per_cls = miou_from_cm(cms.sum(axis=0))
    domains = np.asarray(payload["tile_domains"])
    urb_m, _ = miou_from_cm(cms[domains == "Urban"].sum(axis=0))
    rur_m, _ = miou_from_cm(cms[domains == "Rural"].sum(axis=0))
    res = {
        "mIoU": round(m * 100.0, 4),
        "urban_mIoU": round(urb_m * 100.0, 4),
        "rural_mIoU": round(rur_m * 100.0, 4),
        "road_IoU": round(float(per_cls[2]) * 100.0, 4),
    }
    if "tile_pred_matched" in payload:
        bf1, _ = bf1_from_counts(
            payload["tile_pred_matched"].sum(axis=0),
            payload["tile_pred_total"].sum(axis=0),
            payload["tile_gt_matched"].sum(axis=0),
            payload["tile_gt_total"].sum(axis=0),
        )
        res["boundary_F1"] = round(bf1 * 100.0, 4)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired 2x2 factorial evaluation across A/B/C/D.")
    parser.add_argument("--run-a", type=str, required=True)
    parser.add_argument("--run-b", type=str, required=True)
    parser.add_argument("--run-c", type=str, required=True)
    parser.add_argument("--run-d", type=str, required=True)
    parser.add_argument("--npz-name", type=str, default="best_val_inner_tile_cms.npz")
    parser.add_argument("--n-boot", type=int, default=2000)
    from attn_rs_lab.paths import DEFAULT_LOGS_DIR

    parser.add_argument("--out", type=str, default=str(DEFAULT_LOGS_DIR / "paired_2x2_report.json"))
    args = parser.parse_args()

    pa, ids_a = load_tile_payload(Path(args.run_a), args.npz_name)
    pb, ids_b = load_tile_payload(Path(args.run_b), args.npz_name)
    pc, ids_c = load_tile_payload(Path(args.run_c), args.npz_name)
    pd, ids_d = load_tile_payload(Path(args.run_d), args.npz_name)

    assert ids_a == ids_b == ids_c == ids_d, "Tile IDs/ordering mismatch across A/B/C/D!"

    point_metrics = {
        "A": _summarize_point(pa),
        "B": _summarize_point(pb),
        "C": _summarize_point(pc),
        "D": _summarize_point(pd),
    }
    boot = paired_factorial_bootstrap_full(pa, pb, pc, pd, n_boot=args.n_boot, seed=42)
    report = {
        "num_tiles": len(ids_a),
        "npz_name": args.npz_name,
        "point_metrics": point_metrics,
        "paired_bootstrap": boot,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
