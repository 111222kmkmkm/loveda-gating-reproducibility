"""Unit tests for LoveDA mask remapping, valid-only Boundary F1, paired bootstrap, and split guards."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.data.loveda import IGNORE_INDEX, NUM_CLASSES, create_or_load_splits, remap_loveda_mask
from attn_rs_lab.metrics.segmentation import (
    bf1_from_counts,
    extract_class_boundary_valid_only,
    fast_confusion_matrix,
    miou_from_cm,
    paired_factorial_bootstrap,
    paired_factorial_bootstrap_full,
    tile_boundary_f1_counts,
)


def test_mask_remapping() -> None:
    raw = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.uint8)
    mapped = remap_loveda_mask(raw)
    expected = np.array([[255, 0, 1, 2], [3, 4, 5, 6]], dtype=np.uint8)
    assert np.array_equal(mapped, expected), f"Mismatch: {mapped}"

    try:
        remap_loveda_mask(np.array([[8]], dtype=np.uint8))
        raise AssertionError("Expected ValueError for invalid LoveDA class 8")
    except ValueError:
        pass


def test_boundary_zero_for_homogeneous_region_in_nodata_and_frame() -> None:
    # Counterexample 1: 32x32 with central 24x24 pure Road surrounded by No-Data -> 0 boundaries!
    target = np.full((32, 32), IGNORE_INDEX, dtype=np.uint8)
    target[4:28, 4:28] = 2  # Road only
    pred = target.copy()
    pred[target == IGNORE_INDEX] = 5  # arbitrary predictions inside No-Data

    valid = target != IGNORE_INDEX
    road_b = extract_class_boundary_valid_only(target, 2, valid)
    assert int(road_b.sum()) == 0, f"Expected 0 boundary pixels on No-Data border, got {int(road_b.sum())}"

    counts = tile_boundary_f1_counts(pred, target, NUM_CLASSES, IGNORE_INDEX, tol_px=2)
    assert int(counts["gt_total"].sum()) == 0, f"Expected 0 GT boundary pixels, got {counts['gt_total']}"
    assert int(counts["pred_total"].sum()) == 0, f"Expected 0 Pred boundary pixels, got {counts['pred_total']}"

    # Counterexample 2: Full 32x32 pure Road touching image frame -> still 0 inter-class boundaries!
    full_road = np.full((32, 32), 2, dtype=np.uint8)
    counts_frame = tile_boundary_f1_counts(full_road, full_road, NUM_CLASSES, IGNORE_INDEX, tol_px=2)
    assert int(counts_frame["gt_total"].sum()) == 0, f"Image frame leaked into boundary: {counts_frame['gt_total']}"


def test_boundary_f1_drops_when_road_boundary_shifts() -> None:
    # Real inter-class boundary: Background (0) with a Road (2) stripe at cols 12..17 inside valid [2:30, 2:30]
    target = np.full((32, 32), IGNORE_INDEX, dtype=np.uint8)
    target[2:30, 2:30] = 0
    target[2:30, 12:18] = 2

    # Exact match (even with garbage inside No-Data) -> BF1 = 1.0
    pred_exact = target.copy()
    pred_exact[target == IGNORE_INDEX] = 4
    c_exact = tile_boundary_f1_counts(pred_exact, target, NUM_CLASSES, IGNORE_INDEX, tol_px=2)
    assert c_exact["gt_total"][2] > 0, "Real road boundary must be non-empty"
    bf1_exact, per_exact = bf1_from_counts(**c_exact)
    assert abs(bf1_exact - 1.0) < 1e-12 and abs(per_exact[2] - 1.0) < 1e-12

    # Shift road by 1 px (within tol_px=2) -> BF1 stays 1.0
    pred_shift1 = np.zeros_like(target)
    pred_shift1[2:30, 13:19] = 2
    c_s1 = tile_boundary_f1_counts(pred_shift1, target, NUM_CLASSES, IGNORE_INDEX, tol_px=2)
    bf1_s1, per_s1 = bf1_from_counts(**c_s1)
    assert abs(per_s1[2] - 1.0) < 1e-12

    # Shift road by 4 px (outside tol_px=2) -> Road BF1 must drop strictly!
    pred_shift4 = np.zeros_like(target)
    pred_shift4[2:30, 16:22] = 2
    c_s4 = tile_boundary_f1_counts(pred_shift4, target, NUM_CLASSES, IGNORE_INDEX, tol_px=2)
    bf1_s4, per_s4 = bf1_from_counts(**c_s4)
    assert per_s4[2] < 0.6 and bf1_s4 < bf1_exact, f"Expected BF1 drop on 4px shift, got {per_s4[2]}"


def test_metrics_ignore_nodata() -> None:
    target = np.full((32, 32), IGNORE_INDEX, dtype=np.uint8)
    target[4:28, 4:28] = 0
    target[10:20, 10:20] = 2
    pred = target.copy()
    pred[target == IGNORE_INDEX] = 5

    cm = fast_confusion_matrix(pred, target, NUM_CLASSES, IGNORE_INDEX)
    miou, per_cls = miou_from_cm(cm)
    assert abs(miou - 1.0) < 1e-12 and abs(per_cls[2] - 1.0) < 1e-12


def test_paired_bootstrap_exact_interaction() -> None:
    def make_cm(acc_ratio: float) -> np.ndarray:
        cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        tp = int(round(100 * acc_ratio))
        fp_fn = 100 - tp
        for c in range(NUM_CLASSES):
            cm[c, c] = tp
            cm[c, (c + 1) % NUM_CLASSES] = fp_fn
        return cm

    cms_a = np.stack([make_cm(0.6) for _ in range(10)], axis=0)
    cms_b = np.stack([make_cm(0.6) for _ in range(10)], axis=0)
    cms_c = np.stack([make_cm(0.7) for _ in range(10)], axis=0)
    cms_d = np.stack([make_cm(0.9) for _ in range(10)], axis=0)

    res = paired_factorial_bootstrap(cms_a, cms_b, cms_c, cms_d, n_boot=200, seed=0)
    ca = res["gate_gain_full_ft_C_minus_A"]["point"]
    db = res["gate_gain_lora_D_minus_B"]["point"]
    inter = res["interaction_DB_minus_CA"]["point"]
    assert abs(inter - (db - ca)) < 1e-3 and inter > 15.0

    # Also test full paired bootstrap including domains + BF1 counts
    def make_payload(cms: np.ndarray, bf1_match: int) -> dict:
        n = cms.shape[0]
        return {
            "tile_cms": cms,
            "tile_domains": np.array(["Urban" if i < n // 2 else "Rural" for i in range(n)]),
            "tile_pred_matched": np.full((n, NUM_CLASSES), bf1_match, dtype=np.int64),
            "tile_pred_total": np.full((n, NUM_CLASSES), 100, dtype=np.int64),
            "tile_gt_matched": np.full((n, NUM_CLASSES), bf1_match, dtype=np.int64),
            "tile_gt_total": np.full((n, NUM_CLASSES), 100, dtype=np.int64),
        }

    full = paired_factorial_bootstrap_full(
        make_payload(cms_a, 20),
        make_payload(cms_b, 20),
        make_payload(cms_c, 22),
        make_payload(cms_d, 30),
        n_boot=200,
        seed=0,
    )
    assert abs(full["boundary_F1"]["interaction_DB_minus_CA"]["point"] - 8.0) < 1e-3
    assert "urban_mIoU" in full and "rural_mIoU" in full and "urban_minus_rural_interaction" in full


def test_split_requires_val_and_is_disjoint() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="loveda_split_test_"))
    try:
        # Create dummy Train only
        for dom in ("Urban", "Rural"):
            (tmp / "Train" / dom / "images_png").mkdir(parents=True)
            (tmp / "Train" / dom / "masks_png").mkdir(parents=True)
            for i in range(6):
                Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(
                    tmp / "Train" / dom / "images_png" / f"{i}.png"
                )
                Image.fromarray(np.ones((16, 16), dtype=np.uint8)).save(
                    tmp / "Train" / dom / "masks_png" / f"{i}.png"
                )

        split_file = tmp / "split.json"
        # Must fail when Val is missing
        try:
            create_or_load_splits(tmp, split_file, val_ratio=0.2, split_seed=42, require_official_val=True)
            raise AssertionError("Expected FileNotFoundError when Val directory is missing")
        except FileNotFoundError:
            pass

        # Now add Val and verify creation + disjointness + reload validation
        for dom in ("Urban", "Rural"):
            (tmp / "Val" / dom / "images_png").mkdir(parents=True)
            (tmp / "Val" / dom / "masks_png").mkdir(parents=True)
            for i in range(4):
                Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(
                    tmp / "Val" / dom / "images_png" / f"{100 + i}.png"
                )
                Image.fromarray(np.ones((16, 16), dtype=np.uint8)).save(
                    tmp / "Val" / dom / "masks_png" / f"{100 + i}.png"
                )

        splits = create_or_load_splits(tmp, split_file, val_ratio=0.2, split_seed=42, require_official_val=True)
        assert splits["counts"]["train_total"] == 12
        assert splits["counts"]["official_val_locked"] == 8
        # Reloading with identical params must pass
        reloaded = create_or_load_splits(tmp, split_file, val_ratio=0.2, split_seed=42, require_official_val=True)
        assert reloaded["counts"] == splits["counts"]

        # Reloading with conflicting data_root, split_seed, or val_ratio must raise ValueError
        other_root = Path(tempfile.mkdtemp(prefix="loveda_other_root_"))
        try:
            for kwargs in (
                dict(data_root=other_root, val_ratio=0.2, split_seed=42),
                dict(data_root=tmp, val_ratio=0.2, split_seed=7),
                dict(data_root=tmp, val_ratio=0.4, split_seed=42),
            ):
                try:
                    create_or_load_splits(
                        kwargs["data_root"],
                        split_file,
                        val_ratio=kwargs["val_ratio"],
                        split_seed=kwargs["split_seed"],
                        require_official_val=True,
                    )
                    raise AssertionError(f"Expected ValueError for conflicting reload args: {kwargs}")
                except ValueError:
                    pass
        finally:
            shutil.rmtree(other_root, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_mask_remapping()
    test_boundary_zero_for_homogeneous_region_in_nodata_and_frame()
    test_boundary_f1_drops_when_road_boundary_shifts()
    test_metrics_ignore_nodata()
    test_paired_bootstrap_exact_interaction()
    test_split_requires_val_and_is_disjoint()
    print("ALL 6 UNIT TESTS PASSED!")
