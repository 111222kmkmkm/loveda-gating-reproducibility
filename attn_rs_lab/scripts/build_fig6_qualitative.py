"""Build qualitative Fig. 6 (main 5-column LR boundary comparison) and Supplementary Fig. S1 (7-column full comparison).

Strict 4-rule protocol:
  1. Deterministic 4-tile selection on seed=42 strictly from frozen official Val .npz files
     BEFORE opening any RGB or mask image:
       - Eligible tiles: valid_pixel_ratio >= 0.80 AND (Road or Building GT boundary > 0)
       - Ranked separately within Urban and Rural by per-tile macro Boundary F1 diff:
         delta_BF1 = BF1(B_matched@1.5e-4) - BF1(B_matched@5e-4)
       - Unique tiles closest to P50 and P90 (tie-break: ascending tile_id; no duplicates)
       - Persists `fig6_selected_tiles.json` (including co-reported seed=1024 diffs) BEFORE image I/O.
  2. Deterministic re-inference using frozen Ep-50 seed=42 checkpoints (sliding_window_predict,
     window_size=448, stride=288, bfloat16) for A, B, D, B_matched@5e-4, B_matched@1.5e-4.
  3. Exact verification gate: every recomputed confusion matrix and per-class boundary match count
     (pred_matched, pred_total, gt_matched, gt_total) MUST match the frozen official Val .npz!
  4. Boundary error maps reuse the exact same valid-region 4-neighbor extraction and 5x5 square
     Chebyshev (L_inf <= 2 px) matching function from `attn_rs_lab/metrics/segmentation.py`,
     explicitly marking unmatched predicted boundaries (FP) and unmatched GT boundaries (FN).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.data.loveda import (
    CLASS_NAMES,
    IGNORE_INDEX,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CLASSES,
    remap_loveda_mask,
)
from attn_rs_lab.metrics.segmentation import (
    bf1_from_counts,
    extract_class_boundary_valid_only,
    fast_confusion_matrix,
    tile_boundary_f1_counts,
)
from attn_rs_lab.models.seg_model import Dinov2SegModel, preset_config
from attn_rs_lab.paths import DEFAULT_DATA_ROOT, DEFAULT_LOGS_DIR, DEFAULT_PROJECT_ROOT
from attn_rs_lab.train import sliding_window_predict


# Colorblind-considerate 7-class LoveDA palette (RGB 0..255)
LOVEDA_PALETTE = np.array(
    [
        [232, 232, 232],  # 0: Background (light gray)
        [214, 79, 59],    # 1: Building (terracotta red)
        [244, 200, 66],   # 2: Road (bright ochre yellow)
        [56, 138, 206],   # 3: Water (blue)
        [168, 128, 96],   # 4: Barren (earth brown)
        [46, 139, 87],    # 5: Forest (deep green)
        [156, 204, 101],  # 6: Agriculture (light olive green)
    ],
    dtype=np.uint8,
)
NODATA_COLOR = np.array([35, 35, 35], dtype=np.uint8)  # dark charcoal for ignore_index=255


def _load_npz(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


def _per_tile_macro_bf1_pct(npz: Dict[str, np.ndarray]) -> np.ndarray:
    n = npz["tile_ids"].shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        if int(npz["tile_gt_total"][i].sum()) == 0 and int(npz["tile_pred_total"][i].sum()) == 0:
            out[i] = np.nan
            continue
        bf1, _ = bf1_from_counts(
            npz["tile_pred_matched"][i],
            npz["tile_pred_total"][i],
            npz["tile_gt_matched"][i],
            npz["tile_gt_total"][i],
        )
        out[i] = bf1 * 100.0
    return out


def select_four_tiles_from_frozen_npz(official_dir: Path) -> dict:
    """Rule 1 & 2: Deterministically select Urban/Rural P50 & P90 tiles from seed=42 frozen .npz BEFORE reading images."""
    z5_42 = _load_npz(official_dir / "B_matched_alr5e4_s42_official_val_tiles.npz")
    z15_42 = _load_npz(official_dir / "B_matched_alr15e4_s42_official_val_tiles.npz")
    z5_10 = _load_npz(official_dir / "B_matched_alr5e4_s1024_official_val_tiles.npz")
    z15_10 = _load_npz(official_dir / "B_matched_alr15e4_s1024_official_val_tiles.npz")

    tids = z5_42["tile_ids"].tolist()
    assert tids == z15_42["tile_ids"].tolist() == z5_10["tile_ids"].tolist() == z15_10["tile_ids"].tolist()
    assert len(tids) == 1669
    domains = z5_42["tile_domains"].tolist()

    # Valid pixel ratio from frozen tile confusion matrices (1024x1024 = 1,048,576 px)
    valid_px_5 = z5_42["tile_cms"].sum(axis=(1, 2))
    valid_px_15 = z15_42["tile_cms"].sum(axis=(1, 2))
    assert np.array_equal(valid_px_5, valid_px_15), "Valid pixel counts differ between 5e-4 and 1.5e-4 .npz!"
    valid_ratio = valid_px_5.astype(np.float64) / float(1024 * 1024)

    # GT boundary presence for Building (idx 1) or Road (idx 2)
    gt_bldg = z5_42["tile_gt_total"][:, 1]
    gt_road = z5_42["tile_gt_total"][:, 2]
    assert np.array_equal(gt_bldg, z15_42["tile_gt_total"][:, 1])
    assert np.array_equal(gt_road, z15_42["tile_gt_total"][:, 2])

    bf1_5_42 = _per_tile_macro_bf1_pct(z5_42)
    bf1_15_42 = _per_tile_macro_bf1_pct(z15_42)
    delta_42 = bf1_15_42 - bf1_5_42

    bf1_5_10 = _per_tile_macro_bf1_pct(z5_10)
    bf1_15_10 = _per_tile_macro_bf1_pct(z15_10)
    delta_10 = bf1_15_10 - bf1_5_10

    selected: List[dict] = []
    domain_stats: Dict[str, dict] = {}

    for dom in ("Urban", "Rural"):
        eligible_idx = [
            i
            for i in range(len(tids))
            if domains[i] == dom
            and valid_ratio[i] >= 0.80
            and (gt_bldg[i] > 0 or gt_road[i] > 0)
            and np.isfinite(delta_42[i])
        ]
        assert len(eligible_idx) >= 2, f"Not enough eligible tiles in {dom}: {len(eligible_idx)}"
        elig_deltas = np.array([delta_42[i] for i in eligible_idx], dtype=np.float64)
        q50_val = float(np.percentile(elig_deltas, 50))
        q90_val = float(np.percentile(elig_deltas, 90))
        domain_stats[dom] = {
            "eligible_count": len(eligible_idx),
            "p50_target_delta_bf1": round(q50_val, 4),
            "p90_target_delta_bf1": round(q90_val, 4),
            "min_delta_bf1": round(float(elig_deltas.min()), 4),
            "max_delta_bf1": round(float(elig_deltas.max()), 4),
        }

        chosen_in_dom: set = set()
        for q_label, q_target in (("P50", q50_val), ("P90", q90_val)):
            candidates = [i for i in eligible_idx if i not in chosen_in_dom]
            # Closest to target quantile; tie-break by ascending tile_id
            best_i = min(candidates, key=lambda idx: (abs(delta_42[idx] - q_target), tids[idx]))
            chosen_in_dom.add(best_i)
            selected.append(
                {
                    "tile_index": int(best_i),
                    "tile_id": tids[best_i],
                    "domain": dom,
                    "quantile_role": q_label,
                    "target_quantile_delta_bf1_s42": round(q_target, 4),
                    "valid_pixel_ratio": round(float(valid_ratio[best_i]), 6),
                    "gt_building_boundary_px": int(gt_bldg[best_i]),
                    "gt_road_boundary_px": int(gt_road[best_i]),
                    "seed42_bf1_5e4": round(float(bf1_5_42[best_i]), 4),
                    "seed42_bf1_15e4": round(float(bf1_15_42[best_i]), 4),
                    "seed42_delta_bf1": round(float(delta_42[best_i]), 4),
                    "seed1024_bf1_5e4": round(float(bf1_5_10[best_i]), 4),
                    "seed1024_bf1_15e4": round(float(bf1_15_10[best_i]), 4),
                    "seed1024_delta_bf1": round(float(delta_10[best_i]), 4),
                    "seed42_per_class_5e4": _tile_per_class_metrics_pct(z5_42, best_i),
                    "seed42_per_class_15e4": _tile_per_class_metrics_pct(z15_42, best_i),
                }
            )

    return {
        "selection_rule": {
            "seed_for_ranking": 42,
            "eligibility": "valid_pixel_ratio >= 0.80 AND (gt_building_boundary_px > 0 OR gt_road_boundary_px > 0)",
            "ranking_metric": "per-tile macro Boundary F1 diff: BF1(B_matched@1.5e-4) - BF1(B_matched@5e-4) (pp)",
            "quantiles": ["P50", "P90"],
            "tie_breaker": "ascending tile_id, unique within domain",
            "note": "Per-tile BF1 diffs need not average to Table 3 dataset-level BF1 diff because Table 3 sums per-class counts across all 1,669 tiles before computing per-class F1.",
        },
        "domain_eligibility_summary": domain_stats,
        "selected_tiles": selected,
    }


def compute_boundary_error_masks(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
    tol_px: int = 2,
) -> Dict[str, np.ndarray]:
    """Exact same valid-region 4-neighbor + 5x5 Chebyshev<=2px matching as tile_boundary_f1_counts.

    Returns pixel masks (bool HxW) plus exact per-class counts to cross-verify against frozen .npz.
    """
    valid = target != ignore_index
    struct = np.ones((2 * tol_px + 1, 2 * tol_px + 1), dtype=bool)

    matched_mask = np.zeros_like(valid, dtype=bool)
    fp_mask = np.zeros_like(valid, dtype=bool)
    fn_mask = np.zeros_like(valid, dtype=bool)

    pred_matched = np.zeros(num_classes, dtype=np.int64)
    pred_total = np.zeros(num_classes, dtype=np.int64)
    gt_matched = np.zeros(num_classes, dtype=np.int64)
    gt_total = np.zeros(num_classes, dtype=np.int64)

    for c in range(num_classes):
        gt_b = extract_class_boundary_valid_only(target, c, valid)
        pr_b = extract_class_boundary_valid_only(pred, c, valid)
        gt_n = int(gt_b.sum())
        pr_n = int(pr_b.sum())
        gt_total[c] = gt_n
        pred_total[c] = pr_n

        if gt_n > 0 and pr_n > 0:
            gt_dil = binary_dilation(gt_b, structure=struct)
            pr_dil = binary_dilation(pr_b, structure=struct)
            pr_hit = pr_b & gt_dil
            gt_hit = gt_b & pr_dil
            pred_matched[c] = int(pr_hit.sum())
            gt_matched[c] = int(gt_hit.sum())
            matched_mask |= pr_hit | gt_hit
            fp_mask |= pr_b & (~gt_dil)
            fn_mask |= gt_b & (~pr_dil)
        elif pr_n > 0:
            fp_mask |= pr_b
        elif gt_n > 0:
            fn_mask |= gt_b

    return {
        "matched": matched_mask,
        "fp": fp_mask,
        "fn": fn_mask,
        "pred_matched": pred_matched,
        "pred_total": pred_total,
        "gt_matched": gt_matched,
        "gt_total": gt_total,
    }


def _select_deterministic_roi_window(target: np.ndarray, roi_size: int = 384, step: int = 32) -> Tuple[int, int, int, int]:
    """Deterministically pick the roi_size x roi_size window with highest Road + Building valid GT boundary pixels."""
    valid = target != IGNORE_INDEX
    bldg_b = extract_class_boundary_valid_only(target, 1, valid)
    road_b = extract_class_boundary_valid_only(target, 2, valid)
    focus = (bldg_b | road_b).astype(np.int32)
    h, w = target.shape
    best_score = -1
    best_box = (0, 0, roi_size, roi_size)
    for y in range(0, h - roi_size + 1, step):
        for x in range(0, w - roi_size + 1, step):
            # Prefer high Road+Building boundary density with >= 90% valid pixels in the ROI
            if valid[y : y + roi_size, x : x + roi_size].mean() < 0.85:
                continue
            sc = int(focus[y : y + roi_size, x : x + roi_size].sum())
            if sc > best_score:
                best_score = sc
                best_box = (y, x, y + roi_size, x + roi_size)
    # Fallback if no window had >= 85% valid pixels
    if best_score < 0:
        for y in range(0, h - roi_size + 1, step):
            for x in range(0, w - roi_size + 1, step):
                sc = int(focus[y : y + roi_size, x : x + roi_size].sum())
                if sc > best_score:
                    best_score = sc
                    best_box = (y, x, y + roi_size, x + roi_size)
    return best_box


def _colorize_mask(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    rgb = np.empty((h, w, 3), dtype=np.uint8)
    valid = mask != IGNORE_INDEX
    rgb[~valid] = NODATA_COLOR
    rgb[valid] = LOVEDA_PALETTE[mask[valid]]
    return rgb


def _render_boundary_error_overlay(rgb: np.ndarray, err: Dict[str, np.ndarray], target: np.ndarray) -> np.ndarray:
    """Render FP (bright red) and FN (bright blue) unmatched boundary pixels over desaturated RGB."""
    gray = np.dot(rgb.astype(np.float32), [0.299, 0.587, 0.114])
    # Lighten grayscale slightly so colored boundary errors pop crisply in print
    base = np.clip(gray * 0.55 + 115.0, 0, 255).astype(np.uint8)
    canvas = np.stack([base, base, base], axis=-1)
    canvas[target == IGNORE_INDEX] = NODATA_COLOR

    # Dilate 1 px visually ONLY for crisp visibility? NO — draw exact boundary pixels (thickened via 3x3 cross
    # ONLY if needed? Keep exact 1-px or 3x3 cross clearly noted — at 384x384 crop, 1-px is sharp AND 3x3 cross
    # makes 1-px lines legible in print; let's keep exact 1-px for matched gray and exact 1-px + tiny 1px outline?
    # Better: exact 1-px pixels at 384x384 on high-DPI 300 DPI are ~2.2 printed dots wide — completely legible & exact!).
    # Wait: draw matched first (subtle dark green), then FN (blue), then FP (red), and overlap FP&FN (magenta).
    matched = err["matched"]
    fn = err["fn"]
    fp = err["fp"]
    both = fp & fn

    canvas[matched] = np.array([75, 165, 110], dtype=np.uint8)     # matched boundary (muted green)
    canvas[fn & (~fp)] = np.array([0, 102, 220], dtype=np.uint8)    # unmatched GT boundary = FN (vivid blue)
    canvas[fp & (~fn)] = np.array([220, 30, 30], dtype=np.uint8)    # unmatched Pred boundary = FP (vivid red)
    canvas[both] = np.array([170, 0, 200], dtype=np.uint8)          # pixel is both FP (one class) & FN (another) (magenta)
    return canvas


def _tile_per_class_metrics_pct(npz: Dict[str, np.ndarray], idx: int) -> Dict[str, Dict[str, Optional[float]]]:
    """Compute per-class IoU (%) and Boundary F1 (%) for a single tile strictly from frozen .npz counts."""
    cm = npz["tile_cms"][idx].astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = tp + fp + fn

    pm = npz["tile_pred_matched"][idx].astype(np.float64)
    pt = npz["tile_pred_total"][idx].astype(np.float64)
    gm = npz["tile_gt_matched"][idx].astype(np.float64)
    gt = npz["tile_gt_total"][idx].astype(np.float64)

    out: Dict[str, Dict[str, Optional[float]]] = {}
    for c, cname in enumerate(CLASS_NAMES):
        iou_val: Optional[float] = round(float(tp[c] / denom[c] * 100.0), 4) if denom[c] > 0 else None
        if pt[c] == 0 and gt[c] == 0:
            bf1_val: Optional[float] = None
        else:
            p = pm[c] / pt[c] if pt[c] > 0 else 0.0
            r = gm[c] / gt[c] if gt[c] > 0 else 0.0
            bf1_val = round(float(2.0 * p * r / (p + r) * 100.0), 4) if (p + r) > 0 else 0.0
        if iou_val is not None or bf1_val is not None:
            out[cname] = {"iou_pct": iou_val, "bf1_pct": bf1_val}
    return out


def _resolve_run_dir(manifest_entry: dict, project_root: Path, runs_dir: Path) -> Path:
    """Resolve a checkpoint run directory portably from --runs-dir / --project-root without mutating the audit manifest."""
    candidates: List[Path] = []
    for key in ("run_dir", "run_dir_resolved"):
        raw = str(manifest_entry.get(key, "")).strip()
        if not raw:
            continue
        parts = [p for p in re.split(r"[\\/]+", raw) if p]
        lower_parts = [p.lower() for p in parts]
        # Primary portable resolution: relative subpath after 'runs/' under caller's --runs-dir
        if "runs" in lower_parts:
            r_idx = len(lower_parts) - 1 - lower_parts[::-1].index("runs")
            rel_parts = parts[r_idx + 1 :]
            if rel_parts:
                candidates.append(runs_dir.joinpath(*rel_parts))
                candidates.append(project_root / "runs" / Path(*rel_parts))
        # Secondary portable resolution: relative path directly under project_root or leaf dir under runs_dir
        raw_p = Path(raw)
        if not raw_p.is_absolute():
            candidates.append(project_root / raw_p)
            candidates.append(runs_dir / raw_p)
        if parts:
            candidates.append(runs_dir / parts[-1])
        # Final fallback: archived absolute path as recorded on the original machine
        candidates.append(raw_p)

    seen: set = set()
    unique_candidates: List[Path] = []
    for cand in candidates:
        key_s = str(cand)
        if key_s not in seen:
            seen.add(key_s)
            unique_candidates.append(cand)
            if (cand / "last_checkpoint.pt").is_file():
                return cand

    tried = "\n  - ".join(str(c / "last_checkpoint.pt") for c in unique_candidates)
    raise FileNotFoundError(
        f"Cannot locate last_checkpoint.pt for model '{manifest_entry.get('name')}'. Tried:\n  - {tried}"
    )


def _load_frozen_model(
    manifest_entry: dict, device: torch.device, project_root: Path, runs_dir: Path
) -> Tuple[Dinov2SegModel, Path]:
    run_dir = _resolve_run_dir(manifest_entry, project_root=project_root, runs_dir=runs_dir)
    ckpt_path = run_dir / "last_checkpoint.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = preset_config(
        manifest_entry["preset"],
        lora_rank=int(manifest_entry["lora_rank"]),
        lora_alpha=float(manifest_entry["lora_alpha"]),
        gate_init_bias=float(manifest_entry["gate_init_bias"]),
        gate_rank=int(manifest_entry["gate_rank"]),
        head_init_seed=int(manifest_entry["seed"]),
        lora_init_seed=int(manifest_entry["seed"]),
    )
    model = Dinov2SegModel(cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, ckpt_path


def _resolve_val_tile_paths(data_root: Path, tile_id: str) -> Tuple[Path, Path]:
    """Resolve official LoveDA Val RGB/mask PNGs directly from --data-root without needing Train/ or a host-bound split JSON."""
    if "_" not in tile_id:
        raise ValueError(f"Unexpected LoveDA tile_id format (expected '<domain>_<stem>'): {tile_id!r}")
    domain_prefix, stem = tile_id.split("_", 1)
    domain_map = {"urban": "Urban", "rural": "Rural"}
    if domain_prefix.lower() not in domain_map:
        raise ValueError(f"Unsupported LoveDA domain prefix in tile_id {tile_id!r}")
    domain = domain_map[domain_prefix.lower()]

    data_root = Path(data_root).resolve()
    val_roots = [
        data_root / "Val",
        data_root / "Val" / "Val",
        data_root,
    ]
    checked: List[str] = []
    for vr in val_roots:
        img_p = vr / domain / "images_png" / f"{stem}.png"
        mask_p = vr / domain / "masks_png" / f"{stem}.png"
        checked.append(str(img_p))
        if img_p.is_file() and mask_p.is_file():
            return img_p, mask_p
    raise FileNotFoundError(
        f"Could not find LoveDA official Val image/mask pair for {tile_id!r} under --data-root={data_root}. "
        f"Expected <data-root>/Val/{domain}/{{images_png,masks_png}}/{stem}.png (checked: {checked})."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Fig. 6 (main 5-column LR qualitative comparison) & Fig. S1 (7-column).")
    parser.add_argument("--project-root", type=str, default=str(DEFAULT_PROJECT_ROOT))
    parser.add_argument("--runs-dir", type=str, default="", help="Override runs directory for portable checkpoint loading (default: <project-root>/runs).")
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT), help="Directory containing LoveDA official Val/ (Train/ is not required).")
    parser.add_argument("--split-file", type=str, default="", help="Deprecated/unused: selected tile IDs are resolved directly from --data-root/Val.")
    parser.add_argument("--official-dir", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--roi-size", type=int, default=384)
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    runs_dir = Path(args.runs_dir).resolve() if args.runs_dir else (project_root / "runs")
    official_dir = Path(args.official_dir).resolve() if args.official_dir else (project_root / "logs" / "official_val_blind_final_v1")
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (project_root / "paper_artifacts_v1")
    out_dir.mkdir(parents=True, exist_ok=True)

    # PHASE 1: Select 4 unique tiles strictly from frozen .npz BEFORE loading any RGB/mask image
    sel_payload = select_four_tiles_from_frozen_npz(official_dir)
    sel_path = out_dir / "fig6_selected_tiles.json"
    sel_path.write_text(json.dumps(sel_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Phase 1] Selected 4 tiles saved to {sel_path} (BEFORE reading any image):")
    for t in sel_payload["selected_tiles"]:
        print(
            f"  {t['domain']:5s} {t['quantile_role']} | {t['tile_id']:12s} | valid={t['valid_pixel_ratio']*100:.1f}% | "
            f"s42: {t['seed42_bf1_5e4']:.2f} -> {t['seed42_bf1_15e4']:.2f} (Δ={t['seed42_delta_bf1']:+.2f} pp) | "
            f"s1024 Δ={t['seed1024_delta_bf1']:+.2f} pp"
        )

    # PHASE 2: Resolve the 4 selected tiles directly from --data-root/Val (no Train/ or host-bound split JSON needed)
    data_root = Path(args.data_root).resolve()
    tiles_data: List[dict] = []
    for t in sel_payload["selected_tiles"]:
        img_path, mask_path = _resolve_val_tile_paths(data_root, t["tile_id"])
        rgb = np.array(Image.open(img_path).convert("RGB"))
        target = remap_loveda_mask(np.array(Image.open(mask_path)))
        img_f = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        img_t = torch.from_numpy(img_f.transpose(2, 0, 1)).unsqueeze(0)
        roi_box = _select_deterministic_roi_window(target, roi_size=args.roi_size, step=32)
        t["roi_box_y0_x0_y1_x1"] = list(roi_box)
        tiles_data.append({"meta": t, "rgb": rgb, "target": target, "img_t": img_t, "roi": roi_box})

    # Re-persist selection JSON with exact deterministic ROI window coordinates
    sel_path.write_text(json.dumps(sel_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    audited_manifest = json.loads((official_dir / "locked_manifest_audited.json").read_text(encoding="utf-8"))
    entry_by_name = {m["name"]: m for m in audited_manifest["verified_models"]}

    model_names = [
        "B_matched_alr5e4_s42",
        "B_matched_alr15e4_s42",
        "A_s42",
        "B_s42",
        "D_s42",
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    preds_by_model: Dict[str, List[np.ndarray]] = {m: [] for m in model_names}
    errs_by_model: Dict[str, List[Dict[str, np.ndarray]]] = {m: [] for m in model_names}
    verification_log: Dict[str, List[dict]] = {m: [] for m in model_names}

    for mname in model_names:
        frozen_npz = _load_npz(official_dir / f"{mname}_official_val_tiles.npz")
        model, resolved_ckpt = _load_frozen_model(
            entry_by_name[mname], device=device, project_root=project_root, runs_dir=runs_dir
        )
        for td in tiles_data:
            idx = td["meta"]["tile_index"]
            assert frozen_npz["tile_ids"][idx] == td["meta"]["tile_id"]
            with torch.inference_mode():
                pred_t = sliding_window_predict(
                    model, td["img_t"].to(device), window_size=448, stride=288, amp_dtype=amp_dtype
                )
            pred_np = pred_t.cpu().numpy().astype(np.uint8)
            cm = fast_confusion_matrix(pred_np, td["target"], NUM_CLASSES, IGNORE_INDEX)
            err = compute_boundary_error_masks(pred_np, td["target"], NUM_CLASSES, IGNORE_INDEX, tol_px=2)

            # Also cross-check compute_boundary_error_masks against tile_boundary_f1_counts directly
            bf1_ref = tile_boundary_f1_counts(pred_np, td["target"], NUM_CLASSES, IGNORE_INDEX, tol_px=2)
            for k in ("pred_matched", "pred_total", "gt_matched", "gt_total"):
                assert np.array_equal(err[k], bf1_ref[k]), f"Boundary error mask count mismatch on {k}"

            # STRICT RULE 4 GATE: Compare recomputed cm & per-class boundary counts against frozen .npz!
            cm_diff = int(np.abs(cm - frozen_npz["tile_cms"][idx]).sum())
            pm_diff = int(np.abs(err["pred_matched"] - frozen_npz["tile_pred_matched"][idx]).sum())
            pt_diff = int(np.abs(err["pred_total"] - frozen_npz["tile_pred_total"][idx]).sum())
            gm_diff = int(np.abs(err["gt_matched"] - frozen_npz["tile_gt_matched"][idx]).sum())
            gt_diff = int(np.abs(err["gt_total"] - frozen_npz["tile_gt_total"][idx]).sum())
            if any(x != 0 for x in (cm_diff, pm_diff, pt_diff, gm_diff, gt_diff)):
                raise AssertionError(
                    f"[RULE 4 FAIL] Re-inference mismatch vs frozen .npz for {mname} on {td['meta']['tile_id']}: "
                    f"cm_diff={cm_diff}, pm={pm_diff}, pt={pt_diff}, gm={gm_diff}, gt={gt_diff}"
                )

            bf1_val, _ = bf1_from_counts(err["pred_matched"], err["pred_total"], err["gt_matched"], err["gt_total"])
            y0_r, x0_r, y1_r, x1_r = td["roi"]
            verification_log[mname].append(
                {
                    "tile_id": td["meta"]["tile_id"],
                    "exact_npz_match": True,
                    "per_tile_bf1_pct": round(bf1_val * 100.0, 4),
                    "matched_boundary_px": int(err["matched"].sum()),
                    "fp_boundary_px": int(err["fp"].sum()),
                    "fn_boundary_px": int(err["fn"].sum()),
                    "roi_matched_boundary_px": int(err["matched"][y0_r:y1_r, x0_r:x1_r].sum()),
                    "roi_fp_boundary_px": int(err["fp"][y0_r:y1_r, x0_r:x1_r].sum()),
                    "roi_fn_boundary_px": int(err["fn"][y0_r:y1_r, x0_r:x1_r].sum()),
                }
            )
            preds_by_model[mname].append(pred_np)
            errs_by_model[mname].append(err)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[Phase 2 PASS] {mname:24s}: 4/4 tiles reproduced archived confusion matrices & boundary counts ({resolved_ckpt.parent.name})")

    sel_payload["reinference_verification"] = verification_log
    sel_path.write_text(json.dumps(sel_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # PHASE 3A: Main Fig. 5 (4 rows x 5 logical columns; native 9.6x8.0 in canvas for >=7 pt print labels,
    # enlarged paired exact 1-px boundary error panels, M/FP/FN moved to Supplementary Table S4)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.2})
    fig = plt.figure(figsize=(9.6, 8.0))
    # Give enlarged area (~41% of page width) to the paired 5e-4 vs 1.5e-4 exact 1-px error maps!
    outer_gs = fig.add_gridspec(4, 5, width_ratios=[0.90, 0.90, 0.90, 0.90, 2.50], wspace=0.055, hspace=0.10)

    col_titles = [
        "Full RGB\n(+ ROI)",
        "Ground Truth\n(ROI)",
        "LoRA 5e-4\nPred (ROI)",
        "LoRA 1.5e-4\nPred (ROI)",
        "",
    ]

    for r_i, td in enumerate(tiles_data):
        m = td["meta"]
        y0, x0, y1, x1 = td["roi"]
        rgb_full = td["rgb"]
        gt_roi = _colorize_mask(td["target"][y0:y1, x0:x1])
        p5_roi = _colorize_mask(preds_by_model["B_matched_alr5e4_s42"][r_i][y0:y1, x0:x1])
        p15_roi = _colorize_mask(preds_by_model["B_matched_alr15e4_s42"][r_i][y0:y1, x0:x1])

        e5_full = _render_boundary_error_overlay(rgb_full, errs_by_model["B_matched_alr5e4_s42"][r_i], td["target"])
        e15_full = _render_boundary_error_overlay(rgb_full, errs_by_model["B_matched_alr15e4_s42"][r_i], td["target"])
        e5_roi = e5_full[y0:y1, x0:x1]
        e15_roi = e15_full[y0:y1, x0:x1]

        # Col 0: Full RGB with yellow ROI box
        ax0 = fig.add_subplot(outer_gs[r_i, 0])
        ax0.imshow(rgb_full)
        rect = mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.8, edgecolor="#FFEB3B", facecolor="none")
        ax0.add_patch(rect)
        ax0.set_xticks([]); ax0.set_yticks([])
        row_lbl = (
            f"{m['domain']} {m['quantile_role']}\n"
            f"{m['tile_id']}\n"
            f"s42: {m['seed42_delta_bf1']:+.2f} pp\n"
            f"s1024: {m['seed1024_delta_bf1']:+.2f} pp"
        )
        ax0.set_ylabel(row_lbl, fontsize=9.8, fontweight="bold", labelpad=5)

        # Col 1: GT ROI
        ax1 = fig.add_subplot(outer_gs[r_i, 1])
        ax1.imshow(gt_roi)
        ax1.set_xticks([]); ax1.set_yticks([])

        # Col 2: 5e-4 Prediction ROI (clean, no tiny overlay clutter)
        ax2 = fig.add_subplot(outer_gs[r_i, 2])
        ax2.imshow(p5_roi)
        ax2.set_xticks([]); ax2.set_yticks([])

        # Col 3: 1.5e-4 Prediction ROI
        ax3 = fig.add_subplot(outer_gs[r_i, 3])
        ax3.imshow(p15_roi)
        ax3.set_xticks([]); ax3.set_yticks([])

        # Col 4: Enlarged side-by-side exact un-dilated 1-px Chebyshev<=2px boundary error maps
        sub_gs = outer_gs[r_i, 4].subgridspec(1, 2, wspace=0.04)
        ax4a = fig.add_subplot(sub_gs[0, 0])
        ax4b = fig.add_subplot(sub_gs[0, 1])
        ax4a.imshow(e5_roi); ax4a.set_xticks([]); ax4a.set_yticks([])
        ax4b.imshow(e15_roi); ax4b.set_xticks([]); ax4b.set_yticks([])

        if r_i == 0:
            ax0.set_title(col_titles[0], fontsize=10.2, fontweight="bold", pad=6)
            ax1.set_title(col_titles[1], fontsize=10.2, fontweight="bold", pad=6)
            ax2.set_title(col_titles[2], fontsize=10.2, fontweight="bold", pad=6)
            ax3.set_title(col_titles[3], fontsize=10.2, fontweight="bold", pad=6)
            ax4a.set_title("5e-4 Errors\n(2 px tol.)", fontsize=10.2, fontweight="bold", pad=6)
            ax4b.set_title("1.5e-4 Errors\n(2 px tol.)", fontsize=10.2, fontweight="bold", pad=6)

    # Bottom unified legend with >= 9.8 pt native fonts (~7.0+ pt in compiled PDF)
    class_patches = [
        mpatches.Patch(facecolor=LOVEDA_PALETTE[c] / 255.0, edgecolor="#444444", linewidth=0.6, label=CLASS_NAMES[c])
        for c in range(NUM_CLASSES)
    ] + [mpatches.Patch(facecolor=NODATA_COLOR / 255.0, edgecolor="#444444", linewidth=0.6, label="No-Data")]

    err_patches = [
        mpatches.Patch(facecolor=np.array([220, 30, 30]) / 255.0, label="Unmatched Pred (FP)"),
        mpatches.Patch(facecolor=np.array([0, 102, 220]) / 255.0, label="Unmatched GT (FN)"),
        mpatches.Patch(facecolor=np.array([170, 0, 200]) / 255.0, label="FP & FN (swap)"),
        mpatches.Patch(facecolor=np.array([75, 165, 110]) / 255.0, label="Matched (≤2 px)"),
    ]

    fig.legend(
        handles=class_patches, loc="lower center", ncol=4, fontsize=9.8, frameon=True,
        title="Land-Cover Classes", title_fontsize=10.0, bbox_to_anchor=(0.51, 0.048),
    )
    fig.legend(
        handles=err_patches, loc="lower center", ncol=4, fontsize=9.8, frameon=True,
        title="Exact 1-px Boundary Errors (4-neighbor, 5×5 Chebyshev ≤ 2 px)", title_fontsize=10.0,
        bbox_to_anchor=(0.51, -0.048),
    )
    fig.subplots_adjust(left=0.115, right=0.99, top=0.93, bottom=0.155)

    f6_png = out_dir / "fig6_qualitative_lr_comparison.png"
    f6_pdf = out_dir / "fig6_qualitative_lr_comparison.pdf"
    fig.savefig(f6_png, dpi=300, bbox_inches="tight")
    fig.savefig(f6_pdf, bbox_inches="tight")
    plt.close(fig)

    # PHASE 3B: Supplementary Fig. S1 (7 columns; native 9.6x6.2 in canvas with >=7 pt print labels,
    # per-model BF1 scores moved cleanly to Supplementary Table S4 to avoid tiny 3-4 pt overlays!)
    fig_s, axes_s = plt.subplots(4, 7, figsize=(9.6, 6.2))
    s_titles = [
        "Full RGB\n(+ ROI)",
        "Ground\nTruth",
        "A\n(Full FT)",
        "B\n(LoRA r=8)",
        "D\n(r=8+G1)",
        "B_m\n(5e-4)",
        "B_m\n(1.5e-4)",
    ]
    s_models = ["A_s42", "B_s42", "D_s42", "B_matched_alr5e4_s42", "B_matched_alr15e4_s42"]

    for r_i, td in enumerate(tiles_data):
        m = td["meta"]
        y0, x0, y1, x1 = td["roi"]
        axes_s[r_i, 0].imshow(td["rgb"])
        axes_s[r_i, 0].add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, lw=1.6, ec="#FFEB3B", fc="none"))
        axes_s[r_i, 0].set_ylabel(
            f"{m['domain']} {m['quantile_role']}\n{m['tile_id']}", fontsize=9.8, fontweight="bold", labelpad=5
        )
        axes_s[r_i, 1].imshow(_colorize_mask(td["target"][y0:y1, x0:x1]))
        for c_off, mn in enumerate(s_models, start=2):
            ax = axes_s[r_i, c_off]
            ax.imshow(_colorize_mask(preds_by_model[mn][r_i][y0:y1, x0:x1]))
        for c_i in range(7):
            axes_s[r_i, c_i].set_xticks([]); axes_s[r_i, c_i].set_yticks([])
            if r_i == 0:
                axes_s[r_i, c_i].set_title(s_titles[c_i], fontsize=10.0, fontweight="bold", pad=6)

    fig_s.legend(
        handles=class_patches, loc="lower center", ncol=4, fontsize=9.8, frameon=True,
        title="Land-Cover Classes", title_fontsize=10.0, bbox_to_anchor=(0.51, -0.02),
    )
    fig_s.subplots_adjust(left=0.095, right=0.99, top=0.90, bottom=0.13, wspace=0.05, hspace=0.08)

    fs1_png = out_dir / "figS1_qualitative_all5_models.png"
    fs1_pdf = out_dir / "figS1_qualitative_all5_models.pdf"
    fig_s.savefig(fs1_png, dpi=300, bbox_inches="tight")
    fig_s.savefig(fs1_pdf, bbox_inches="tight")
    plt.close(fig_s)

    print("=== FIG. 6 & SUPPLEMENTARY FIG. S1 GENERATED & 20/20 EXACT .NPZ VERIFIED ===")
    print(f"  Selection metadata : {sel_path}")
    print(f"  Main Fig. 6        : {f6_png} | {f6_pdf}")
    print(f"  Supp. Fig. S1      : {fs1_png} | {fs1_pdf}")


if __name__ == "__main__":
    main()
