"""Segmentation metrics with per-tile confusion matrices, Boundary F1, and paired bootstrap.

Handles LoveDA's ignore_index=255 (raw 0 = No-Data) strictly:
- Confusion matrix ignores all pixels where target == 255.
- Boundary F1 extracts internal/class boundaries only within the valid mask
  (target != 255) so No-Data borders never inflate or penalize boundary precision/recall.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_dilation

from ..data.loveda import CLASS_NAMES, IGNORE_INDEX, NUM_CLASSES


def fast_confusion_matrix(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
) -> np.ndarray:
    valid = (target != ignore_index) & (target >= 0) & (target < num_classes)
    p = pred[valid].astype(np.int64)
    t = target[valid].astype(np.int64)
    idx = t * num_classes + p
    cm = np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    return cm


def miou_from_cm(cm: np.ndarray) -> Tuple[float, np.ndarray]:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1.0), np.nan)
    miou = float(np.nanmean(iou))
    return miou, iou


def extract_class_boundary_valid_only(
    label_map: np.ndarray,
    class_id: int,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Extracts 4-connected inter-class boundary pixels strictly inside valid_mask.

    A pixel (y, x) is a boundary pixel of `class_id` if and only if:
      1. valid_mask[y, x] is True and label_map[y, x] == class_id, AND
      2. At least one in-bounds 4-neighbor (ny, nx) has valid_mask[ny, nx] == True
         AND label_map[ny, nx] != class_id.

    Consequently, neither the image border nor transitions into No-Data (valid_mask == False)
    ever create spurious boundary pixels.
    """
    is_cls = valid_mask & (label_map == class_id)
    if not is_cls.any():
        return np.zeros_like(valid_mask, dtype=bool)

    other_valid = valid_mask & (label_map != class_id)
    if not other_valid.any():
        return np.zeros_like(valid_mask, dtype=bool)

    has_other_neighbor = np.zeros_like(valid_mask, dtype=bool)
    # Up neighbor (y-1, x)
    has_other_neighbor[1:, :] |= other_valid[:-1, :]
    # Down neighbor (y+1, x)
    has_other_neighbor[:-1, :] |= other_valid[1:, :]
    # Left neighbor (y, x-1)
    has_other_neighbor[:, 1:] |= other_valid[:, :-1]
    # Right neighbor (y, x+1)
    has_other_neighbor[:, :-1] |= other_valid[:, 1:]

    return is_cls & has_other_neighbor


def tile_boundary_f1_counts(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
    tol_px: int = 2,
) -> Dict[str, np.ndarray]:
    """Returns per-class boundary match counts for one tile so counts aggregate cleanly.

    At LoveDA's 0.3 m/pixel GSD, tol_px=2 corresponds to a 0.6 m ground tolerance.
    Both GT and predicted boundaries are extracted strictly on valid-to-valid inter-class
    transitions inside `target != ignore_index`, excluding image borders and No-Data edges.
    """
    valid = target != ignore_index
    struct = np.ones((2 * tol_px + 1, 2 * tol_px + 1), dtype=bool)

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
            pred_matched[c] = int((pr_b & gt_dil).sum())
            gt_matched[c] = int((gt_b & pr_dil).sum())

    return {
        "pred_matched": pred_matched,
        "pred_total": pred_total,
        "gt_matched": gt_matched,
        "gt_total": gt_total,
    }


def bf1_from_counts(
    pred_matched: np.ndarray,
    pred_total: np.ndarray,
    gt_matched: np.ndarray,
    gt_total: np.ndarray,
) -> Tuple[float, np.ndarray]:
    prec = np.where(pred_total > 0, pred_matched / np.maximum(pred_total, 1), np.nan)
    rec = np.where(gt_total > 0, gt_matched / np.maximum(gt_total, 1), np.nan)
    denom = prec + rec
    f1 = np.where(denom > 0, 2.0 * prec * rec / np.maximum(denom, 1e-12), 0.0)
    # Classes absent in both gt and pred stay nan
    absent = (pred_total == 0) & (gt_total == 0)
    f1 = np.where(absent, np.nan, f1)
    return float(np.nanmean(f1)), f1


def summarize_metrics(
    cm: np.ndarray,
    bf1_counts: Dict[str, np.ndarray],
    class_names: Sequence[str] = CLASS_NAMES,
) -> Dict[str, object]:
    miou, per_class_iou = miou_from_cm(cm)
    mbf1, per_class_bf1 = bf1_from_counts(
        bf1_counts["pred_matched"],
        bf1_counts["pred_total"],
        bf1_counts["gt_matched"],
        bf1_counts["gt_total"],
    )
    return {
        "mIoU": round(miou * 100.0, 4),
        "road_IoU": round(float(per_class_iou[2]) * 100.0, 4),
        "building_IoU": round(float(per_class_iou[1]) * 100.0, 4),
        "boundary_F1": round(mbf1 * 100.0, 4),
        "per_class_IoU": {
            name: round(float(val) * 100.0, 4) for name, val in zip(class_names, per_class_iou)
        },
        "per_class_BF1": {
            name: round(float(val) * 100.0, 4) for name, val in zip(class_names, per_class_bf1)
        },
    }


def paired_factorial_bootstrap(
    cms_a: np.ndarray,
    cms_b: np.ndarray,
    cms_c: np.ndarray,
    cms_d: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Tile-level paired bootstrap for C-A, D-B, and interaction (D-B)-(C-A) in mIoU points.

    Args:
        cms_*: arrays of shape [N_tiles, num_classes, num_classes] aligned by tile order.
    """
    n_tiles = cms_a.shape[0]
    assert cms_b.shape == cms_a.shape == cms_c.shape == cms_d.shape

    def _calc(idx: np.ndarray) -> Tuple[float, float, float, float]:
        ma, _ = miou_from_cm(cms_a[idx].sum(axis=0))
        mb, _ = miou_from_cm(cms_b[idx].sum(axis=0))
        mc, _ = miou_from_cm(cms_c[idx].sum(axis=0))
        md, _ = miou_from_cm(cms_d[idx].sum(axis=0))
        ca = (mc - ma) * 100.0
        db = (md - mb) * 100.0
        inter = db - ca
        return ca, db, inter, (mb - ma) * 100.0

    full_idx = np.arange(n_tiles)
    pt_ca, pt_db, pt_inter, pt_ba = _calc(full_idx)

    rng = np.random.default_rng(seed)
    boot_ca = np.empty(n_boot, dtype=np.float64)
    boot_db = np.empty(n_boot, dtype=np.float64)
    boot_inter = np.empty(n_boot, dtype=np.float64)
    boot_ba = np.empty(n_boot, dtype=np.float64)

    for i in range(n_boot):
        idx = rng.integers(0, n_tiles, size=n_tiles)
        boot_ca[i], boot_db[i], boot_inter[i], boot_ba[i] = _calc(idx)

    def _pack(pt: float, samples: np.ndarray) -> Dict[str, float]:
        lo, hi = np.percentile(samples, [2.5, 97.5])
        return {
            "point": round(float(pt), 4),
            "ci95_low": round(float(lo), 4),
            "ci95_high": round(float(hi), 4),
            "std": round(float(samples.std()), 4),
        }

    return {
        "gate_gain_full_ft_C_minus_A": _pack(pt_ca, boot_ca),
        "gate_gain_lora_D_minus_B": _pack(pt_db, boot_db),
        "interaction_DB_minus_CA": _pack(pt_inter, boot_inter),
        "lora_vs_full_B_minus_A": _pack(pt_ba, boot_ba),
    }


def paired_factorial_bootstrap_full(
    data_a: Dict[str, np.ndarray],
    data_b: Dict[str, np.ndarray],
    data_c: Dict[str, np.ndarray],
    data_d: Dict[str, np.ndarray],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    """Computes paired tile-level bootstrap for overall/urban/rural mIoU, road IoU, and Boundary F1.

    Each `data_*` dict must contain `tile_cms` [N, C, C]. Optionally contains:
      - `tile_domains`: [N] array of 'Urban' / 'Rural'
      - `tile_pred_matched`, `tile_pred_total`, `tile_gt_matched`, `tile_gt_total`: [N, C]
    """
    cms_a, cms_b, cms_c, cms_d = (
        data_a["tile_cms"],
        data_b["tile_cms"],
        data_c["tile_cms"],
        data_d["tile_cms"],
    )
    n_tiles = cms_a.shape[0]
    assert cms_b.shape == cms_a.shape == cms_c.shape == cms_d.shape

    def _pack(pt: float, samples: np.ndarray) -> Dict[str, float]:
        lo, hi = np.percentile(samples, [2.5, 97.5])
        return {
            "point": round(float(pt), 4),
            "ci95_low": round(float(lo), 4),
            "ci95_high": round(float(hi), 4),
            "std": round(float(samples.std()), 4),
        }

    def _bootstrap_metric(metric_fn, tile_indices: np.ndarray, rng_seed: int) -> Dict[str, Dict[str, float]]:
        m = len(tile_indices)
        pt_a = metric_fn(data_a, tile_indices)
        pt_b = metric_fn(data_b, tile_indices)
        pt_c = metric_fn(data_c, tile_indices)
        pt_d = metric_fn(data_d, tile_indices)

        pt_ca = pt_c - pt_a
        pt_db = pt_d - pt_b
        pt_inter = pt_db - pt_ca
        pt_ba = pt_b - pt_a

        rng = np.random.default_rng(rng_seed)
        b_ca = np.empty(n_boot, dtype=np.float64)
        b_db = np.empty(n_boot, dtype=np.float64)
        b_inter = np.empty(n_boot, dtype=np.float64)
        b_ba = np.empty(n_boot, dtype=np.float64)

        for i in range(n_boot):
            idx = tile_indices[rng.integers(0, m, size=m)]
            va = metric_fn(data_a, idx)
            vb = metric_fn(data_b, idx)
            vc = metric_fn(data_c, idx)
            vd = metric_fn(data_d, idx)
            ca = vc - va
            db = vd - vb
            b_ca[i] = ca
            b_db[i] = db
            b_inter[i] = db - ca
            b_ba[i] = vb - va

        return {
            "gate_gain_full_ft_C_minus_A": _pack(pt_ca, b_ca),
            "gate_gain_lora_D_minus_B": _pack(pt_db, b_db),
            "interaction_DB_minus_CA": _pack(pt_inter, b_inter),
            "lora_vs_full_B_minus_A": _pack(pt_ba, b_ba),
        }

    def _miou_pts(d: Dict[str, np.ndarray], idx: np.ndarray) -> float:
        m, _ = miou_from_cm(d["tile_cms"][idx].sum(axis=0))
        return m * 100.0

    def _road_pts(d: Dict[str, np.ndarray], idx: np.ndarray) -> float:
        _, per = miou_from_cm(d["tile_cms"][idx].sum(axis=0))
        return float(per[2]) * 100.0

    def _bf1_pts(d: Dict[str, np.ndarray], idx: np.ndarray) -> float:
        mbf1, _ = bf1_from_counts(
            d["tile_pred_matched"][idx].sum(axis=0),
            d["tile_pred_total"][idx].sum(axis=0),
            d["tile_gt_matched"][idx].sum(axis=0),
            d["tile_gt_total"][idx].sum(axis=0),
        )
        return mbf1 * 100.0

    all_idx = np.arange(n_tiles)
    out: Dict[str, object] = {
        "overall_mIoU": _bootstrap_metric(_miou_pts, all_idx, seed),
        "road_IoU": _bootstrap_metric(_road_pts, all_idx, seed + 1),
    }

    if "tile_pred_matched" in data_a and "tile_pred_matched" in data_d:
        out["boundary_F1"] = _bootstrap_metric(_bf1_pts, all_idx, seed + 2)

    if "tile_domains" in data_a:
        domains = np.asarray(data_a["tile_domains"])
        urb_idx = np.where(domains == "Urban")[0]
        rur_idx = np.where(domains == "Rural")[0]
        if len(urb_idx) > 0:
            out["urban_mIoU"] = _bootstrap_metric(_miou_pts, urb_idx, seed + 3)
        if len(rur_idx) > 0:
            out["rural_mIoU"] = _bootstrap_metric(_miou_pts, rur_idx, seed + 4)
        if len(urb_idx) > 0 and len(rur_idx) > 0:
            # Stratified paired bootstrap for (Urban interaction) - (Rural interaction)
            pt_u = (_miou_pts(data_d, urb_idx) - _miou_pts(data_b, urb_idx)) - (
                _miou_pts(data_c, urb_idx) - _miou_pts(data_a, urb_idx)
            )
            pt_r = (_miou_pts(data_d, rur_idx) - _miou_pts(data_b, rur_idx)) - (
                _miou_pts(data_c, rur_idx) - _miou_pts(data_a, rur_idx)
            )
            rng = np.random.default_rng(seed + 5)
            diffs = np.empty(n_boot, dtype=np.float64)
            for i in range(n_boot):
                ui = urb_idx[rng.integers(0, len(urb_idx), size=len(urb_idx))]
                ri = rur_idx[rng.integers(0, len(rur_idx), size=len(rur_idx))]
                iu = (_miou_pts(data_d, ui) - _miou_pts(data_b, ui)) - (
                    _miou_pts(data_c, ui) - _miou_pts(data_a, ui)
                )
                ir = (_miou_pts(data_d, ri) - _miou_pts(data_b, ri)) - (
                    _miou_pts(data_c, ri) - _miou_pts(data_a, ri)
                )
                diffs[i] = iu - ir
            out["urban_minus_rural_interaction"] = _pack(pt_u - pt_r, diffs)

    return out
