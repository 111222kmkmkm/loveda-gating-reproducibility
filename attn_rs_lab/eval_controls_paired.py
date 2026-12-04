"""Paired tile-level bootstrap evaluator for the capacity & granularity controls:
  - D - B_matched (elementwise gate + r=8 LoRA vs capacity-matched r=56 LoRA)
  - D_HEAD - B    (headwise gate + r=8 LoRA vs standard r=8 LoRA)
  - D_HEAD - D    (headwise gate vs elementwise gate, 64x smaller gate)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.eval_paired import _summarize_point, load_tile_payload
from attn_rs_lab.metrics.segmentation import bf1_from_counts, miou_from_cm


def paired_diff_bootstrap(
    lhs: Dict[str, np.ndarray],
    rhs: Dict[str, np.ndarray],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    n_tiles = lhs["tile_cms"].shape[0]
    assert rhs["tile_cms"].shape == lhs["tile_cms"].shape

    def _pack(pt: float, samples: np.ndarray) -> Dict[str, float]:
        lo, hi = np.percentile(samples, [2.5, 97.5])
        return {
            "point": round(float(pt), 4),
            "ci95_low": round(float(lo), 4),
            "ci95_high": round(float(hi), 4),
            "std": round(float(samples.std()), 4),
        }

    def _miou(d: Dict[str, np.ndarray], idx: np.ndarray) -> float:
        m, _ = miou_from_cm(d["tile_cms"][idx].sum(axis=0))
        return m * 100.0

    def _road(d: Dict[str, np.ndarray], idx: np.ndarray) -> float:
        _, per = miou_from_cm(d["tile_cms"][idx].sum(axis=0))
        return float(per[2]) * 100.0

    def _bf1(d: Dict[str, np.ndarray], idx: np.ndarray) -> float:
        mbf1, _ = bf1_from_counts(
            d["tile_pred_matched"][idx].sum(axis=0),
            d["tile_pred_total"][idx].sum(axis=0),
            d["tile_gt_matched"][idx].sum(axis=0),
            d["tile_gt_total"][idx].sum(axis=0),
        )
        return mbf1 * 100.0

    def _run(metric_fn, tile_indices: np.ndarray, rng_seed: int) -> Dict[str, float]:
        m = len(tile_indices)
        pt = metric_fn(lhs, tile_indices) - metric_fn(rhs, tile_indices)
        rng = np.random.default_rng(rng_seed)
        boots = np.empty(n_boot, dtype=np.float64)
        for i in range(n_boot):
            idx = tile_indices[rng.integers(0, m, size=m)]
            boots[i] = metric_fn(lhs, idx) - metric_fn(rhs, idx)
        return _pack(pt, boots)

    all_idx = np.arange(n_tiles)
    domains = np.asarray(lhs["tile_domains"])
    urb_idx = np.where(domains == "Urban")[0]
    rur_idx = np.where(domains == "Rural")[0]

    return {
        "boundary_F1": _run(_bf1, all_idx, seed),
        "road_IoU": _run(_road, all_idx, seed + 1),
        "overall_mIoU": _run(_miou, all_idx, seed + 2),
        "urban_mIoU": _run(_miou, urb_idx, seed + 3),
        "rural_mIoU": _run(_miou, rur_idx, seed + 4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Paired bootstrap for D vs B_matched and D_HEAD vs B/D.")
    p.add_argument("--run-b", type=str, required=True)
    p.add_argument("--run-d", type=str, required=True)
    p.add_argument("--run-b-matched", type=str, required=True)
    p.add_argument("--run-d-head", type=str, required=True)
    p.add_argument("--npz-name", type=str, default="final_val_inner_tile_cms.npz")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()

    pb, ids_b = load_tile_payload(Path(args.run_b), args.npz_name)
    pd, ids_d = load_tile_payload(Path(args.run_d), args.npz_name)
    pbm, ids_bm = load_tile_payload(Path(args.run_b_matched), args.npz_name)
    pdh, ids_dh = load_tile_payload(Path(args.run_d_head), args.npz_name)
    assert ids_b == ids_d == ids_bm == ids_dh, "Tile ID ordering mismatch!"

    report = {
        "num_tiles": len(ids_b),
        "npz_name": args.npz_name,
        "point_metrics": {
            "B": _summarize_point(pb),
            "B_matched_r56": _summarize_point(pbm),
            "D_HEAD": _summarize_point(pdh),
            "D": _summarize_point(pd),
        },
        "paired_diffs": {
            "D_minus_B_matched": paired_diff_bootstrap(pd, pbm, n_boot=args.n_boot, seed=42),
            "D_HEAD_minus_B": paired_diff_bootstrap(pdh, pb, n_boot=args.n_boot, seed=42),
            "D_HEAD_minus_D": paired_diff_bootstrap(pdh, pd, n_boot=args.n_boot, seed=42),
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
