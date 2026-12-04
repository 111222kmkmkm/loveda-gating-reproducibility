"""Build verified first-stage manuscript deliverables in exact order:
  Table 3 -> Fig. 3 -> Table 2 -> Fig. 2

Design guarantees:
  - Zero hardcoded machine-specific absolute paths (all paths derive from --project-root).
  - Single source of truth: aggregates all numbers from immutable official Val JSON,
    frozen per-tile .npz files (strictly for supplementary D-C factorial simple effect),
    and val_inner Ep-50 JSON/.npz files -> validates exact algebraic & point identities ->
    writes `verified_numbers.json` -> reloads `verified_numbers.json` from disk and drives
    ALL tables and figures exclusively from that single verified JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.eval_controls_paired import paired_diff_bootstrap


LOCKED_N_BOOT = 2000
LOCKED_BOOT_SEED = 42
METRICS_5 = ("boundary_F1", "road_IoU", "overall_mIoU", "urban_mIoU", "rural_mIoU")
METRIC_TO_POINT_KEY = {
    "boundary_F1": "boundary_F1",
    "road_IoU": "road_IoU",
    "overall_mIoU": "mIoU",
    "urban_mIoU": "urban_mIoU",
    "rural_mIoU": "rural_mIoU",
}


def _load_npz_dict(path: Path) -> Dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen .npz file: {path}")
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


def _extract_factorial_block(fac: dict, contrast_key: str) -> Dict[str, dict]:
    return {m: fac[m][contrast_key] for m in METRICS_5}


def _compute_d_minus_c_from_npz(
    path_d: Path, path_c: Path, expected_tiles: int, n_boot: int = 2000, boot_seed: int = 42
) -> Dict[str, dict]:
    pd = _load_npz_dict(path_d)
    pc = _load_npz_dict(path_c)
    if len(pd["tile_ids"]) != expected_tiles or len(pc["tile_ids"]) != expected_tiles:
        raise ValueError(
            f"Expected {expected_tiles} tiles in D/C .npz, got {len(pd['tile_ids'])} and {len(pc['tile_ids'])}"
        )
    if pd["tile_ids"].tolist() != pc["tile_ids"].tolist():
        raise ValueError(f"Tile ID order mismatch between {path_d} and {path_c}")
    return paired_diff_bootstrap(pd, pc, n_boot=n_boot, seed=boot_seed)


def _assert_close(a: float, b: float, tol: float, label: str) -> None:
    if not math.isclose(a, b, rel_tol=0.0, abs_tol=tol):
        raise AssertionError(f"Verification failed for {label}: {a:.6f} != {b:.6f} (tol={tol})")


def build_verified_numbers(
    project_root: Path,
    official_dir: Path,
    runs_dir: Path,
    logs_dir: Path,
) -> dict:
    """Aggregate, compute supplementary D-C from frozen .npz, run strict assertions, and return dict."""
    n_boot = LOCKED_N_BOOT
    off_summary_path = official_dir / "official_val_blind_summary.json"
    off_manifest_path = official_dir / "locked_manifest_audited.json"
    c_vs_d_path = logs_dir / "diagnostics_c_vs_d_reliance_v1" / "c_vs_d_reliance_summary.json"
    ladder_path = logs_dir / "diagnostics_6dof_ladder_v1" / "ladder_6dof_summary.json"

    off_summary = json.loads(off_summary_path.read_text(encoding="utf-8"))
    off_manifest = json.loads(off_manifest_path.read_text(encoding="utf-8"))
    c_vs_d_raw = json.loads(c_vs_d_path.read_text(encoding="utf-8"))
    ladder_raw = json.loads(ladder_path.read_text(encoding="utf-8"))

    assert off_summary["num_tiles"] == 1669, f"Expected 1669 official Val tiles, got {off_summary['num_tiles']}"
    assert len(off_summary["point_metrics"]) == 15, f"Expected 15 models, got {len(off_summary['point_metrics'])}"
    assert len(off_manifest["verified_models"]) == 15

    # Map model metadata & param_audit from audited manifest
    meta_by_name = {m["name"]: m for m in off_manifest["verified_models"]}
    full_d_gate_params = int(meta_by_name["D_s42"]["param_audit"]["gate_trainable"])
    assert full_d_gate_params == 1_774_080

    models_15: List[dict] = []
    for m in off_manifest["verified_models"]:
        name = m["name"]
        pm = off_summary["point_metrics"][name]
        pa = m["param_audit"]
        gate_p = int(pa.get("gate_trainable", 0))
        models_15.append(
            {
                "name": name,
                "role": m["role"],
                "preset": m["preset"],
                "seed": int(m["seed"]),
                "lora_rank": int(m["lora_rank"]),
                "lora_alpha": float(m["lora_alpha"]),
                "gate_rank": int(m["gate_rank"]),
                "adapter_lr": float(m["adapter_lr"]),
                "head_lr": float(m["head_lr"]),
                "reporting_category": m["reporting_category"],
                "trainable_params": int(pa["trainable_params"]),
                "backbone_trainable": int(pa["backbone_base_trainable"]),
                "lora_trainable": int(pa["lora_trainable"]),
                "gate_trainable": gate_p,
                "head_trainable": int(pa["head_trainable"]),
                "gate_ratio_vs_D": round(gate_p / full_d_gate_params, 6) if gate_p > 0 else 0.0,
                "gate_inv_ratio_vs_D": round(full_d_gate_params / gate_p, 2) if gate_p > 0 else None,
                "official_val_metrics": {
                    "mIoU": float(pm["mIoU"]),
                    "urban_mIoU": float(pm["urban_mIoU"]),
                    "rural_mIoU": float(pm["rural_mIoU"]),
                    "road_IoU": float(pm["road_IoU"]),
                    "boundary_F1": float(pm["boundary_F1"]),
                },
            }
        )

    # Assemble official Val paired comparisons (locked JSON + supplementary D-C from frozen .npz)
    official_paired: Dict[str, dict] = {}
    for seed in (42, 1024):
        skey = f"seed{seed}"
        sp = off_summary["paired_comparisons"][skey]
        fac = sp["factorial_2x2"]
        pw = sp["pairwise_vs_B_and_D"]
        lr_blk = sp["fixed_r56_lr_effect"]

        d_minus_c = _compute_d_minus_c_from_npz(
            official_dir / f"D_s{seed}_official_val_tiles.npz",
            official_dir / f"C_s{seed}_official_val_tiles.npz",
            expected_tiles=1669,
            n_boot=n_boot,
            boot_seed=42,
        )

        # Verify D-C and B-A against unrounded point_metrics
        pm_all = off_summary["point_metrics"]
        for m in METRICS_5:
            pk = METRIC_TO_POINT_KEY[m]
            _assert_close(
                d_minus_c[m]["point"],
                pm_all[f"D_s{seed}"][pk] - pm_all[f"C_s{seed}"][pk],
                tol=2e-3,
                label=f"official_val seed{seed} D-C {m}",
            )
            _assert_close(
                fac[m]["lora_vs_full_B_minus_A"]["point"],
                pm_all[f"B_s{seed}"][pk] - pm_all[f"A_s{seed}"][pk],
                tol=2e-3,
                label=f"official_val seed{seed} B-A {m}",
            )

        lr_key = f"B_matched_alr15e4_s{seed}_minus_B_matched_alr5e4_s{seed}"
        d_bm5_key = f"D_s{seed}_minus_B_matched_alr5e4_s{seed}"
        d_bm15_key = f"D_s{seed}_minus_B_matched_alr15e4_s{seed}"
        bm15_b_key = f"B_matched_alr15e4_s{seed}_minus_B_s{seed}"
        bm5_b_key = f"B_matched_alr5e4_s{seed}_minus_B_s{seed}"

        # Verify exact algebraic identity: (D - BM5) - (BM15 - BM5) == (D - BM15)
        for m in METRICS_5:
            lhs = pw[d_bm5_key][m]["point"] - lr_blk[lr_key][m]["point"]
            rhs = pw[d_bm15_key][m]["point"]
            _assert_close(lhs, rhs, tol=2e-3, label=f"official_val seed{seed} algebraic identity {m}")

        block = {
            "locked_primary": {
                "D_minus_B": _extract_factorial_block(fac, "gate_gain_lora_D_minus_B"),
                "C_minus_A": _extract_factorial_block(fac, "gate_gain_full_ft_C_minus_A"),
                "interaction_DB_minus_CA": _extract_factorial_block(fac, "interaction_DB_minus_CA"),
                "B_minus_A": _extract_factorial_block(fac, "lora_vs_full_B_minus_A"),
                "B_matched_alr15e4_minus_B_matched_alr5e4": lr_blk[lr_key],
                "D_minus_B_matched_alr5e4": pw[d_bm5_key],
                "D_minus_B_matched_alr15e4": pw[d_bm15_key],
                "B_matched_alr15e4_minus_B": pw[bm15_b_key],
                "B_matched_alr5e4_minus_B": pw[bm5_b_key],
            },
            "supplementary_post_lock_from_frozen_npz": {
                "D_minus_C": d_minus_c,
            },
        }
        if seed == 42:
            sec_blk = sp["secondary_recipe_comparisons_unselected"]
            block["secondary_seed42_unselected"] = {
                "D_minus_D_HEAD": pw["D_s42_minus_D_HEAD_s42"],
                "D_minus_D_MODE_k6": pw["D_s42_minus_D_MODE_k6_s42"],
                "D_minus_D_MODE_k16": pw["D_s42_minus_D_MODE_k16_s42"],
                "D_MODE_k16_minus_D_HEAD": sec_blk["D_MODE_k16_s42_minus_D_HEAD_s42"],
            }
        official_paired[skey] = block

    # Explicit sanity check on exact unrounded D-C mIoU values
    _assert_close(
        official_paired["seed42"]["supplementary_post_lock_from_frozen_npz"]["D_minus_C"]["overall_mIoU"]["point"],
        2.7883,
        tol=1e-3,
        label="official_val seed42 D-C mIoU",
    )
    _assert_close(
        official_paired["seed1024"]["supplementary_post_lock_from_frozen_npz"]["D_minus_C"]["overall_mIoU"]["point"],
        3.4969,
        tol=1e-3,
        label="official_val seed1024 D-C mIoU",
    )

    # Assemble val_inner (378 tiles, Ep 50) paired comparisons for Fig. 2
    val_inner_paired: Dict[str, dict] = {}
    for seed in (42, 1024):
        skey = f"seed{seed}"
        p2x2 = json.loads((runs_dir / f"pilot_seed{seed}_ep50_v1" / "paired_2x2_val_inner_final.json").read_text(encoding="utf-8"))
        plr = json.loads(
            (runs_dir / f"controls_seed{seed}_bmatched_lr15e4_ep50_v1" / f"paired_b_matched_lr_seed{seed}_val_inner_final.json").read_text(encoding="utf-8")
        )
        pctrl_name = "paired_controls_val_inner_final.json" if seed == 42 else f"paired_b_matched_seed{seed}_val_inner_final.json"
        pctrl = json.loads((runs_dir / f"controls_seed{seed}_ep50_v1" / pctrl_name).read_text(encoding="utf-8"))

        vi_d_minus_c = _compute_d_minus_c_from_npz(
            runs_dir / f"pilot_seed{seed}_ep50_v1" / f"D_seed{seed}_r8_b3.0" / "final_val_inner_tile_cms.npz",
            runs_dir / f"pilot_seed{seed}_ep50_v1" / f"C_seed{seed}_r8_b3.0" / "final_val_inner_tile_cms.npz",
            expected_tiles=378,
            n_boot=n_boot,
            boot_seed=42,
        )

        # Verify algebraic identity on val_inner too
        for m in METRICS_5:
            lhs = pctrl["paired_diffs"]["D_minus_B_matched"][m]["point"] - plr["paired_diffs"]["B_matched_tuned_minus_B_matched_5e4"][m]["point"]
            rhs = plr["paired_diffs"]["D_minus_B_matched_tuned"][m]["point"]
            _assert_close(lhs, rhs, tol=2e-3, label=f"val_inner seed{seed} algebraic identity {m}")

        fac_vi = p2x2["paired_bootstrap"]
        val_inner_paired[skey] = {
            "D_minus_B": _extract_factorial_block(fac_vi, "gate_gain_lora_D_minus_B"),
            "C_minus_A": _extract_factorial_block(fac_vi, "gate_gain_full_ft_C_minus_A"),
            "interaction_DB_minus_CA": _extract_factorial_block(fac_vi, "interaction_DB_minus_CA"),
            "B_minus_A": _extract_factorial_block(fac_vi, "lora_vs_full_B_minus_A"),
            "D_minus_C": vi_d_minus_c,
            "B_matched_alr15e4_minus_B_matched_alr5e4": plr["paired_diffs"]["B_matched_tuned_minus_B_matched_5e4"],
            "D_minus_B_matched_alr5e4": pctrl["paired_diffs"]["D_minus_B_matched"],
            "D_minus_B_matched_alr15e4": plr["paired_diffs"]["D_minus_B_matched_tuned"],
            "B_matched_alr15e4_minus_B": plr["paired_diffs"]["B_matched_tuned_minus_B_r8"],
        }

    # Assemble val_inner mechanistic diagnostics (C vs D strict FP32 static replacement + 6-DOF ladder summary)
    mechanistic_val_inner: Dict[str, dict] = {}
    for seed in (42, 1024):
        skey = f"seed{seed}"
        cs = c_vs_d_raw["results"][skey]
        pr = cs["paired_reliance_strict_fp32_matched"]
        sp_c = cs["train_inner_gate_spatial_stats"]["C"]
        sp_d = cs["train_inner_gate_spatial_stats"]["D"]
        # Verify exact DiD identity: (D - D_k0) - (C - C_k0) == DiD
        _assert_close(
            pr["D_minus_D_k0_BF1_road_mIoU"]["boundary_F1"]["point"]
            - pr["C_minus_C_k0_BF1_road_mIoU"]["boundary_F1"]["point"],
            pr["DiD_D_drop_minus_C_drop"]["boundary_F1"]["point"],
            tol=2e-3,
            label=f"mechanistic {skey} DiD BF1",
        )
        # Verify Law of Total Variance for patch sigmoid stats
        _assert_close(
            sp_d["mean_12L_within_image_spatial_var_sigmoid"] + sp_d["mean_12L_between_image_var_sigmoid"],
            sp_d["mean_12L_total_patch_var_sigmoid"],
            tol=1e-5,
            label=f"mechanistic {skey} D total sigmoid variance",
        )
        var_ratio_d_over_c = (
            sp_d["mean_12L_within_image_spatial_var_sigmoid"] / sp_c["mean_12L_within_image_spatial_var_sigmoid"]
        )
        within_share_d = (
            sp_d["mean_12L_within_image_spatial_var_sigmoid"] / sp_d["mean_12L_total_patch_var_sigmoid"]
        )

        ls = ladder_raw["results"][skey]
        lp_lad = ls["paired_comparisons"]
        agg_lad = ls["aggregate_mechanism_stats"]

        mechanistic_val_inner[skey] = {
            "c_vs_d_static_k0_strict_fp32": {
                "C_drop_dyn_minus_k0": pr["C_minus_C_k0_BF1_road_mIoU"],
                "D_drop_dyn_minus_k0": pr["D_minus_D_k0_BF1_road_mIoU"],
                "DiD_D_drop_minus_C_drop": pr["DiD_D_drop_minus_C_drop"],
                "spatial_sigmoid_within_var_C": sp_c["mean_12L_within_image_spatial_var_sigmoid"],
                "spatial_sigmoid_within_var_D": sp_d["mean_12L_within_image_spatial_var_sigmoid"],
                "spatial_sigmoid_between_var_C": sp_c["mean_12L_between_image_var_sigmoid"],
                "spatial_sigmoid_between_var_D": sp_d["mean_12L_between_image_var_sigmoid"],
                "within_var_ratio_D_over_C": round(var_ratio_d_over_c, 4),
                "within_var_pct_higher_D_over_C": round((var_ratio_d_over_c - 1.0) * 100.0, 2),
                "within_var_share_of_total_D_pct": round(within_share_d * 100.0, 2),
            },
            "ladder_6dof_strict_fp32": {
                "step2_minus_step1_BF1": lp_lad["STEP2_minus_STEP1_perhead1d_minus_headmean"]["boundary_F1"],
                "step3_minus_step2_BF1": lp_lad["STEP3_minus_STEP2_perheadtop6_minus_perhead1d"]["boundary_F1"],
                "step4_minus_step3_BF1": lp_lad["STEP4_minus_STEP3_globalpca6_minus_perheadtop6"]["boundary_F1"],
                "captured_var_ratio_12L": agg_lad["mean_captured_var_ratio_12L"],
                "intra_head_uniform_over_top1_var_ratio_mean": agg_lad["intra_head_uniform_over_top1_var_ratio_72heads"]["mean"],
            },
        }

    # Assemble val_inner lightweight gate paired diffs on seed=42 (strictly traced to original JSONs)
    pctrl_42_path = runs_dir / "controls_seed42_ep50_v1" / "paired_controls_val_inner_final.json"
    pdmode_42_path = runs_dir / "d_mode_seed42_ep50_v1" / "paired_d_mode_seed42_val_inner_final.json"
    pctrl_42 = json.loads(pctrl_42_path.read_text(encoding="utf-8"))
    pdmode_42 = json.loads(pdmode_42_path.read_text(encoding="utf-8"))

    def _negate_diff_block(blk: Dict[str, dict]) -> Dict[str, dict]:
        out = {}
        for m in METRICS_5:
            d = blk[m]
            out[m] = {
                "point": round(-d["point"], 4),
                "ci95_low": round(-d["ci95_high"], 4),
                "ci95_high": round(-d["ci95_low"], 4),
                "std": d["std"],
            }
        return out

    val_inner_lightweight_seed42 = {
        "D_minus_D_HEAD": _negate_diff_block(pctrl_42["paired_diffs"]["D_HEAD_minus_D"]),
        "D_minus_D_MODE_k6": pdmode_42["paired_diffs"]["D_minus_D_MODE_k6"],
        "D_minus_D_MODE_k16": pdmode_42["paired_diffs"]["D_minus_D_MODE_k16"],
        "D_MODE_k16_minus_D_HEAD": pdmode_42["paired_diffs"]["D_MODE_k16_minus_D_HEAD"],
    }

    return {
        "meta": {
            "official_val_num_tiles": 1669,
            "val_inner_num_tiles": 378,
            "n_boot": LOCKED_N_BOOT,
            "boot_seed": LOCKED_BOOT_SEED,
            "sources": {
                "official_val_summary": str(off_summary_path.relative_to(project_root)),
                "official_val_manifest": str(off_manifest_path.relative_to(project_root)),
                "c_vs_d_reliance_summary": str(c_vs_d_path.relative_to(project_root)),
                "ladder_6dof_summary": str(ladder_path.relative_to(project_root)),
                "val_inner_controls_seed42": str(pctrl_42_path.relative_to(project_root)),
                "val_inner_d_mode_seed42": str(pdmode_42_path.relative_to(project_root)),
                "official_val_supplementary_D_minus_C": "Computed post-lock from frozen D_s{42,1024}_official_val_tiles.npz and C_s{42,1024}_official_val_tiles.npz via paired_diff_bootstrap(n_boot=2000, seed=42).",
                "val_inner_supplementary_D_minus_C": "Computed from saved Ep-50 final_val_inner_tile_cms.npz via paired_diff_bootstrap(n_boot=2000, seed=42).",
            },
        },
        "models_15": models_15,
        "official_val_paired": official_paired,
        "val_inner_paired": val_inner_paired,
        "val_inner_lightweight_seed42": val_inner_lightweight_seed42,
        "mechanistic_val_inner": mechanistic_val_inner,
    }


def _fmt_diff_md(d: dict) -> str:
    return f"{d['point']:+.2f} [{d['ci95_low']:+.2f}, {d['ci95_high']:+.2f}]"


def _verify_latex_table_hygiene(tex_text: str, expected_cols: int, label: str) -> None:
    """Verify no unescaped '&' in multicolumn headers and exact column alignment tabs in data rows."""
    in_tabular = False
    for lineno, raw_line in enumerate(tex_text.splitlines(), start=1):
        line = raw_line.strip()
        if r"\begin{tabular}" in line:
            in_tabular = True
            continue
        if r"\end{tabular}" in line:
            in_tabular = False
            continue
        if not in_tabular:
            continue
        if not line or line.startswith((r"\toprule", r"\midrule", r"\bottomrule")):
            continue
        # Count unescaped '&' (not preceded by backslash)
        unescaped_amps = len(re.findall(r"(?<!\\)&", line))
        if line.startswith(r"\multicolumn"):
            if unescaped_amps != 0:
                raise AssertionError(
                    f"[{label}] Line {lineno} has {unescaped_amps} unescaped '&' inside \\multicolumn: {line}"
                )
        else:
            if unescaped_amps != expected_cols - 1:
                raise AssertionError(
                    f"[{label}] Line {lineno} expected {expected_cols - 1} unescaped '&', found {unescaped_amps}: {line}"
                )
        # Also verify no unescaped '%' inside tabular
        unescaped_pct = len(re.findall(r"(?<!\\)%", line))
        if unescaped_pct != 0:
            raise AssertionError(f"[{label}] Line {lineno} has unescaped '%': {line}")


def _fmt_diff_tex(d: dict) -> str:
    def _s(v: float) -> str:
        s = f"{v:+.2f}"
        return s.replace("-", "$-$") if v < 0 else s

    return f"{_s(d['point'])} [{_s(d['ci95_low'])}, {_s(d['ci95_high'])}]"


# ---------------------------------------------------------------------------
# Deliverable 1: Table 3 (Paired Comparisons on Held-Out LoveDA Official Val)
# ---------------------------------------------------------------------------
def generate_table3(verified: dict, out_dir: Path) -> Tuple[Path, Path]:
    off = verified["official_val_paired"]
    rows_spec = [
        # (section_label, contrast_label, tex_label, block_key, contrast_key, seeds)
        ("A. 2x2 Factorial Adaptation Contrasts", "D − B (Gating under LoRA r=8)", r"$D - B$ (Gating, LoRA $r{=}8$)", "locked_primary", "D_minus_B", (42, 1024)),
        ("A. 2x2 Factorial Adaptation Contrasts", "C − A (Gating under Full FT)", r"$C - A$ (Gating, Full FT)", "locked_primary", "C_minus_A", (42, 1024)),
        ("A. 2x2 Factorial Adaptation Contrasts", "(D − B) − (C − A) (2×2 Interaction)", r"$(D-B)-(C-A)$ (Interaction)", "locked_primary", "interaction_DB_minus_CA", (42, 1024)),
        ("A. 2x2 Factorial Adaptation Contrasts", "B − A (LoRA r=8 vs. Full FT, std. attn.)", r"$B - A$ (LoRA vs. Full FT, std.)", "locked_primary", "B_minus_A", (42, 1024)),
        ("A. 2x2 Factorial Adaptation Contrasts", "D − C† (LoRA r=8 vs. Full FT, gated attn.)", r"$D - C^{\dagger}$ (LoRA vs. Full FT, gated)", "supplementary_post_lock_from_frozen_npz", "D_minus_C", (42, 1024)),
        ("B. Fixed High-Rank (r=56) Pure Learning-Rate Effect", "B_matched(1.5e-4) − B_matched(5e-4)", r"$B_{\mathrm{m}}(1.5{\times}10^{-4}) - B_{\mathrm{m}}(5{\times}10^{-4})$", "locked_primary", "B_matched_alr15e4_minus_B_matched_alr5e4", (42, 1024)),
        ("C. Equal-Budget & High-Rank Recipe Comparisons", "D − B_matched(5e-4) (unified LR)", r"$D - B_{\mathrm{m}}(5{\times}10^{-4})$", "locked_primary", "D_minus_B_matched_alr5e4", (42, 1024)),
        ("C. Equal-Budget & High-Rank Recipe Comparisons", "D − B_matched(1.5e-4) (tuned high-rank LR)", r"$D - B_{\mathrm{m}}(1.5{\times}10^{-4})$", "locked_primary", "D_minus_B_matched_alr15e4", (42, 1024)),
        ("C. Equal-Budget & High-Rank Recipe Comparisons", "B_matched(5e-4) − B (unified r=56 vs. r=8)", r"$B_{\mathrm{m}}(5{\times}10^{-4}) - B$", "locked_primary", "B_matched_alr5e4_minus_B", (42, 1024)),
        ("C. Equal-Budget & High-Rank Recipe Comparisons", "B_matched(1.5e-4) − B (tuned r=56 vs. r=8)", r"$B_{\mathrm{m}}(1.5{\times}10^{-4}) - B$", "locked_primary", "B_matched_alr15e4_minus_B", (42, 1024)),
        ("D. Secondary Lightweight Gate Controls (Seed 42 Only, Unselected on val_inner)", "D − D_HEAD (gate params 1/64.0)", r"$D - D_{\mathrm{HEAD}}$", "secondary_seed42_unselected", "D_minus_D_HEAD", (42,)),
        ("D. Secondary Lightweight Gate Controls (Seed 42 Only, Unselected on val_inner)", "D − D_MODE_k6 (gate params 1/29.6)", r"$D - D_{\mathrm{MODE},k6}$", "secondary_seed42_unselected", "D_minus_D_MODE_k6", (42,)),
        ("D. Secondary Lightweight Gate Controls (Seed 42 Only, Unselected on val_inner)", "D − D_MODE_k16 (gate params 1/11.7)", r"$D - D_{\mathrm{MODE},k16}$", "secondary_seed42_unselected", "D_minus_D_MODE_k16", (42,)),
        ("D. Secondary Lightweight Gate Controls (Seed 42 Only, Unselected on val_inner)", "D_MODE_k16 − D_HEAD‡ (recipe contrast)", r"$D_{\mathrm{MODE},k16} - D_{\mathrm{HEAD}}^{\ddagger}$", "secondary_seed42_unselected", "D_MODE_k16_minus_D_HEAD", (42,)),
    ]

    # Markdown output
    md_lines = [
        "# Table 3 · Paired Tile-Level Comparisons on the Held-Out LoveDA Official Validation Set (1,669 Tiles)",
        "",
        "> Values are paired differences in percentage points (`pp`) with 2,000-resample tile-level bootstrap 95% confidence intervals (`seed=42`). All numbers are loaded directly from `verified_numbers.json`.",
        "",
        "| Contrast | Seed | Boundary F1 | Road IoU | Overall mIoU | Urban mIoU | Rural mIoU |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    cur_sec = None
    for sec, label, _, blk_key, c_key, seeds in rows_spec:
        if sec != cur_sec:
            md_lines.append(f"| **{sec}** | | | | | | |")
            cur_sec = sec
        for idx, sd in enumerate(seeds):
            d = off[f"seed{sd}"][blk_key][c_key]
            lbl = label if idx == 0 else ""
            md_lines.append(
                f"| {lbl} | {sd} | {_fmt_diff_md(d['boundary_F1'])} | {_fmt_diff_md(d['road_IoU'])} | "
                f"{_fmt_diff_md(d['overall_mIoU'])} | {_fmt_diff_md(d['urban_mIoU'])} | {_fmt_diff_md(d['rural_mIoU'])} |"
            )
    md_lines.extend(
        [
            "",
            "**Notes:**",
            "- Panels A (except `D − C`†), B, and C report contrasts locked in the evaluation manifest prior to accessing the official LoveDA validation set.",
            "- † `D − C` (LoRA vs. Full FT under gated attention) was not emitted by the original summary JSON and is computed post-lock from the same frozen per-tile predictions (`D_s{42,1024}_official_val_tiles.npz` and `C_s{42,1024}_official_val_tiles.npz`) using the identical 2,000-resample paired tile bootstrap (`seed=42`) to present both simple effects of the 2×2 factorial design without re-running inference.",
            "- ‡ `D_MODE_k16 − D_HEAD` is a secondary `seed=42` lightweight recipe comparison (models differ simultaneously in gate granularity, parameter count, and static bias; not attributable solely to cross-head sharing).",
            "- Gate parameter fractions (`1/64.0`, `1/29.6`, `1/11.7`) denote gate-only trainable parameters relative to full channel-wise gating `D` (`1,774,080` gate parameters), not full-model compression ratios.",
        ]
    )
    md_path = out_dir / "table3_paired_comparisons.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # LaTeX (elsarticle / booktabs) output — Main Table 3 focuses on BF1, Road IoU, Overall mIoU for full >= 8.0 pt print legibility;
    # full Urban/Rural paired CIs live in Supplementary Table S5!
    tex_lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Paired tile-level differences (pp) and 2,000-resample 95\% bootstrap confidence intervals on the held-out LoveDA official validation set (1,669 tiles; fixed Epoch-50 checkpoints). Accompanying Urban and Rural mIoU paired intervals are provided in Supplementary Table~S5.}",
        r"\label{tab:official_val_paired}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{lcccc}",
        r"\toprule",
        r"Contrast & Seed & Boundary F1 & Road IoU & Overall mIoU \\",
        r"\midrule",
    ]
    cur_sec = None
    for sec, _, tex_lbl, blk_key, c_key, seeds in rows_spec:
        if sec != cur_sec:
            if cur_sec is not None:
                tex_lines.append(r"\midrule")
            sec_tex = sec.replace("&", r"\&").replace("_", r"\_").replace("2x2", r"$2{\times}2$")
            tex_lines.append(rf"\multicolumn{{5}}{{l}}{{\textbf{{{sec_tex}}}}} \\")
            cur_sec = sec
        for idx, sd in enumerate(seeds):
            d = off[f"seed{sd}"][blk_key][c_key]
            lbl = tex_lbl if idx == 0 else ""
            tex_lines.append(
                f"{lbl} & {sd} & {_fmt_diff_tex(d['boundary_F1'])} & {_fmt_diff_tex(d['road_IoU'])} & "
                f"{_fmt_diff_tex(d['overall_mIoU'])} \\\\"
            )
    tex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}}",
            r"\begin{minipage}{\textwidth}\vspace{3pt}\footnotesize",
            r"Panels~A (except $D-C^{\dagger}$), B, and C report contrasts locked prior to accessing the official validation set. "
            r"$^{\dagger}$Supplementary simple effect computed post-lock from the same frozen per-tile prediction summaries (\texttt{.npz}) via the identical 2,000-resample paired bootstrap (\texttt{seed=42}) for factorial completeness, without re-running inference. "
            r"$^{\ddagger}$Secondary \texttt{seed=42} recipe contrast (differs simultaneously in gate granularity, parameter count, and static bias). "
            r"$B_{\mathrm{m}}$ denotes equal-budget high-rank LoRA ($r{=}56, \alpha{=}112$). Companion Urban and Rural mIoU paired intervals are reported in Supplementary Table~S5.",
            r"\end{minipage}",
            r"\end{table*}",
        ]
    )
    tex_text = "\n".join(tex_lines) + "\n"
    _verify_latex_table_hygiene(tex_text, expected_cols=5, label="Table 3")
    tex_path = out_dir / "table3_paired_comparisons.tex"
    tex_path.write_text(tex_text, encoding="utf-8")
    return md_path, tex_path


# ---------------------------------------------------------------------------
# Deliverable 2: Fig. 3 (Same-Set Rank Reversal + Narrow-CI Seed Sign Flips)
# ---------------------------------------------------------------------------
def generate_fig3(verified: dict, out_dir: Path) -> Tuple[Path, Path]:
    off = verified["official_val_paired"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.2,
            "axes.titlesize": 11.0,
            "axes.labelsize": 10.2,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "legend.fontsize": 9.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    c42 = "#0072B2"    # Okabe-Ito blue
    c1024 = "#D55E00"  # Okabe-Ito vermilion

    # Native 9.4 x 4.45 in canvas (scale ~0.70x -> all labels >= 7.0 pt in main.pdf)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.45), gridspec_kw={"width_ratios": [1.0, 1.18]})

    # --- Panel (a): Same-set BF1 rank reversal ---
    ax1.axhline(0.0, color="#444444", linestyle="--", linewidth=1.2, zorder=1)
    ax1.axhspan(0.0, 1.14, color="#E8F4F8", alpha=0.35, zorder=0)
    ax1.axhspan(-0.76, 0.0, color="#FDF0E8", alpha=0.35, zorder=0)

    offsets = {42: -0.045, 1024: 0.045}
    colors = {42: c42, 1024: c1024}
    markers = {42: "o", 1024: "s"}

    for sd in (42, 1024):
        lp = off[f"seed{sd}"]["locked_primary"]
        d5 = lp["D_minus_B_matched_alr5e4"]["boundary_F1"]
        d15 = lp["D_minus_B_matched_alr15e4"]["boundary_F1"]
        dlr = lp["B_matched_alr15e4_minus_B_matched_alr5e4"]["boundary_F1"]["point"]

        xs = [0.0 + offsets[sd], 1.0 + offsets[sd]]
        ys = [d5["point"], d15["point"]]
        yerr_lo = [d5["point"] - d5["ci95_low"], d15["point"] - d15["ci95_low"]]
        yerr_hi = [d5["ci95_high"] - d5["point"], d15["ci95_high"] - d15["point"]]

        ax1.plot(xs, ys, color=colors[sd], linewidth=2.3, zorder=3)
        ax1.errorbar(
            xs,
            ys,
            yerr=[yerr_lo, yerr_hi],
            fmt=markers[sd],
            color=colors[sd],
            markersize=6.8,
            capsize=4,
            elinewidth=1.7,
            markeredgecolor="white",
            markeredgewidth=0.7,
            zorder=4,
        )

        if sd == 42:
            ax1.text(xs[0] - 0.05, ys[0] + 0.02, f"{ys[0]:+.2f}", color=colors[sd], ha="right", va="center", fontweight="bold", fontsize=9.8)
            ax1.text(xs[1] - 0.05, ys[1] - 0.02, f"{ys[1]:+.2f}", color=colors[sd], ha="right", va="top", fontweight="bold", fontsize=9.8)
            ax1.annotate(
                f"s42 baseline\n{dlr:+.2f} pp",
                xy=(0.45, 0.24),
                xytext=(0.66, 0.72),
                color=colors[sd],
                fontsize=9.6,
                fontweight="bold",
                ha="left",
                va="center",
                bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor=colors[sd], alpha=0.95, lw=1.0),
                arrowprops=dict(arrowstyle="->", color=colors[sd], lw=1.2, connectionstyle="arc3,rad=-0.14"),
            )
        else:
            ax1.text(xs[0] + 0.06, ys[0] + 0.06, f"{ys[0]:+.2f}", color=colors[sd], ha="left", va="bottom", fontweight="bold", fontsize=9.8)
            ax1.text(xs[1] + 0.06, ys[1] - 0.01, f"{ys[1]:+.2f}", color=colors[sd], ha="left", va="center", fontweight="bold", fontsize=9.8)
            ax1.annotate(
                f"s1024 baseline\n{dlr:+.2f} pp",
                xy=(0.55, 0.12),
                xytext=(-0.27, -0.44),
                color=colors[sd],
                fontsize=9.6,
                fontweight="bold",
                ha="left",
                va="center",
                bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor=colors[sd], alpha=0.95, lw=1.0),
                arrowprops=dict(arrowstyle="->", color=colors[sd], lw=1.2, connectionstyle="arc3,rad=0.16"),
            )

    ax1.text(-0.30, 1.05, "Gated D higher", fontsize=9.6, color="#2B5B6C", style="italic", va="top")
    ax1.text(-0.30, -0.71, "High-rank LoRA higher", fontsize=9.6, color="#7A3E1D", style="italic", va="bottom")

    ax1.set_xticks([0.0, 1.0])
    ax1.set_xticklabels(["B_m (LR 5e-4)\nD fixed", "B_m (LR 1.5e-4)\nD fixed"])
    ax1.set_xlim(-0.34, 1.38)
    ax1.set_ylim(-0.76, 1.12)
    ax1.set_ylabel("BF1 diff: D − B_m (pp)")
    ax1.set_title("(a) Same-Set BF1 Rank Reversal", fontweight="bold", pad=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # --- Panel (b): Narrow 1,669-tile 95% CIs with opposite signs across seeds ---
    ax2.axvline(0.0, color="#444444", linestyle="--", linewidth=1.2, zorder=1)
    flip_specs = [
        ("2×2 BF1\nInteraction", "interaction_DB_minus_CA", "boundary_F1"),
        ("D − B_m(1.5e-4)\nOverall mIoU", "D_minus_B_matched_alr15e4", "overall_mIoU"),
        ("D − B_m(1.5e-4)\nRoad IoU", "D_minus_B_matched_alr15e4", "road_IoU"),
    ]
    y_centers = np.array([2.0, 1.0, 0.0])
    y_off = {42: 0.18, 1024: -0.18}

    for row_i, (_, c_key, m_key) in enumerate(flip_specs):
        yc = y_centers[row_i]
        if row_i % 2 == 1:
            ax2.axhspan(yc - 0.44, yc + 0.44, color="#F4F6F8", alpha=0.65, zorder=0)
        for sd in (42, 1024):
            d = off[f"seed{sd}"]["locked_primary"][c_key][m_key]
            y = yc + y_off[sd]
            x = d["point"]
            xerr = [[x - d["ci95_low"]], [d["ci95_high"] - x]]
            ax2.errorbar(
                x,
                y,
                xerr=xerr,
                fmt=markers[sd],
                color=colors[sd],
                markersize=6.8,
                capsize=4,
                elinewidth=1.9,
                markeredgecolor="white",
                markeredgewidth=0.7,
                zorder=4,
            )
            txt = f"{x:+.2f}"
            if x >= 0:
                ax2.text(d["ci95_high"] + 0.10, y, txt, color=colors[sd], va="center", ha="left", fontsize=9.8, fontweight="bold")
            else:
                ax2.text(d["ci95_low"] - 0.10, y, txt, color=colors[sd], va="center", ha="right", fontsize=9.8, fontweight="bold")

    ax2.set_yticks(y_centers)
    ax2.set_yticklabels([s[0] for s in flip_specs])
    ax2.set_xlim(-1.95, 2.20)
    ax2.set_ylim(-0.55, 2.55)
    ax2.set_xlabel("Paired diff on 1,669 Val tiles (pp, 95% CI)")
    ax2.set_title("(b) Opposite-Sign Seed Flips", fontweight="bold", pad=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    handles = [
        Line2D([0], [0], color=c42, marker="o", lw=2.0, markersize=6.8, label="Seed 42 (95% tile CI)"),
        Line2D([0], [0], color=c1024, marker="s", lw=2.0, markersize=6.8, label="Seed 1024 (95% tile CI)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.52, -0.02),
    )

    fig.tight_layout(rect=[0.0, 0.08, 1.0, 1.0], w_pad=2.0)
    png_path = out_dir / "fig3_rank_reversal_and_seed_flip.png"
    pdf_path = out_dir / "fig3_rank_reversal_and_seed_flip.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


# ---------------------------------------------------------------------------
# Deliverable 3: Table 2 (Complete 15-Model Official Val Summary Table)
# ---------------------------------------------------------------------------
def generate_table2(verified: dict, out_dir: Path) -> Tuple[Path, Path]:
    by_role_seed: Dict[Tuple[str, int], dict] = {
        (m["role"], m["seed"]): m for m in verified["models_15"]
    }
    row_order = [
        ("A", "A (Std. Attn. + Full FT)", "Backbone `5e-5` (Full FT)", "primary_2x2", True),
        ("B", "B (Std. Attn. + LoRA r=8)", "Adapter `5e-4`", "primary_2x2", True),
        ("C", "C (G1 Gate + Full FT)", "Gate `5e-4` / Backbone `5e-5`", "primary_2x2", True),
        ("D", "D (G1 Gate + LoRA r=8)", "Adapter `5e-4`", "primary_2x2", True),
        ("B_matched_alr5e4", "B_matched (LoRA r=56, α=112)", "Adapter `5e-4`", "budget_control_unified_lr", True),
        ("B_matched_alr15e4", "B_matched (LoRA r=56, α=112)", "Adapter `1.5e-4`", "budget_control_tuned_lr", True),
        ("D_HEAD", "D_HEAD (Head-wise Gate + r=8)", "Adapter `5e-4`", "secondary_seed42_unselected", False),
        ("D_MODE_k6", "D_MODE_k6 (Rank-6 Gate + r=8)", "Adapter `5e-4`", "secondary_seed42_unselected", False),
        ("D_MODE_k16", "D_MODE_k16 (Rank-16 Gate + r=8)", "Adapter `5e-4`", "secondary_seed42_unselected", False),
    ]

    def _fmt_params(m: dict) -> str:
        tot_m = m["trainable_params"] / 1e6
        gp = m["gate_trainable"]
        if gp == 0:
            return f"{tot_m:.2f}M (0)"
        inv = m["gate_inv_ratio_vs_D"]
        if gp == 1_774_080:
            return f"{tot_m:.2f}M ({gp/1e6:.2f}M; 1.0×)"
        return f"{tot_m:.2f}M ({gp/1e3:.1f}K; 1/{inv:.1f})"

    def _fmt_scores(m: dict) -> str:
        s = m["official_val_metrics"]
        return f"{s['mIoU']:.2f} / {s['urban_mIoU']:.2f} / {s['rural_mIoU']:.2f} / {s['road_IoU']:.2f} / **{s['boundary_F1']:.2f}**"

    md_lines = [
        "# Table 2 · Complete 15-Model Performance on the Held-Out LoveDA Official Validation Set (1,669 Tiles)",
        "",
        "> Fixed Epoch-50 cosine endpoints; identical `seg_head_init_hash` within each seed. Scores shown as `mIoU / Urban / Rural / Road / BF1` (%). Loaded strictly from `verified_numbers.json`.",
        "",
        "| Model | Reporting Category | Learning-rate setting | Trainable Params (Gate Params; Gate Ratio vs. D) | Seed 42 (`mIoU / Urb / Rur / Road / BF1`) | Seed 1024 (`mIoU / Urb / Rur / Road / BF1`) |",
        "|---|---|---|---|---:|---:|",
    ]
    for role, disp, lr_txt, cat, has_1024 in row_order:
        m42 = by_role_seed[(role, 42)]
        s42 = _fmt_scores(m42)
        s1024 = _fmt_scores(by_role_seed[(role, 1024)]) if has_1024 else "—"
        md_lines.append(f"| {disp} | `{cat}` | {lr_txt} | {_fmt_params(m42)} | {s42} | {s1024} |")
    md_lines.extend(
        [
            "",
            "**Notes:**",
            "- All models share the DINOv2 ViT-S/14 backbone (`22.06M` base params) and GroupNorm multi-depth segmentation head (`1.35M` trainable params, `head_lr = 5e-4`).",
            "- Gate parameter ratios (`1/64.0` for `D_HEAD`, `1/29.6` for `D_MODE_k6`, `1/11.7` for `D_MODE_k16`) denote **gate-only** trainable parameters relative to full channel-wise gating `D` (`1,774,080` gate params), not whole-model compression ratios.",
            "- `secondary_seed42_unselected` models were trained only on `seed=42` because neither bottleneck gate met the `val_inner` replication threshold; they are included transparently to avoid post-hoc omission.",
        ]
    )
    md_path = out_dir / "table2_official_val_15models.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # LaTeX version — One row per trained instance (15 rows), grouped cleanly by Seed 42 & Seed 1024;
    # zero '/' concatenation so every cell renders naturally at >= 8.0 pt!
    tex_lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Complete 15-model evaluation on the held-out LoveDA official validation set (1,669 tiles; fixed Epoch-50 checkpoints), listed as one row per trained instance and grouped by training seed.}",
        r"\label{tab:official_val_15models}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Model & Category & Trainable & mIoU & Urban & Rural & Road & BF1 \\",
        r"\midrule",
    ]
    cat_tex_map = {
        "primary_2x2": r"Primary $2{\times}2$",
        "budget_control_unified_lr": "Budget (5e-4)",
        "budget_control_tuned_lr": "Budget (1.5e-4)",
        "secondary_seed42_unselected": "Secondary (s42)",
    }
    disp_tex_map = {
        "A": r"$A$ (Std. + Full FT)",
        "B": r"$B$ (Std. + LoRA $r{=}8$)",
        "C": r"$C$ (G1 + Full FT)",
        "D": r"$D$ (G1 + LoRA $r{=}8$)",
        "B_matched_alr5e4": r"$B_{\mathrm{m}}$ ($r{=}56$, 5e-4)",
        "B_matched_alr15e4": r"$B_{\mathrm{m}}$ ($r{=}56$, 1.5e-4)",
        "D_HEAD": r"$D_{\mathrm{HEAD}}$ (1/64.0 gate)",
        "D_MODE_k6": r"$D_{\mathrm{MODE},k6}$ (1/29.6 gate)",
        "D_MODE_k16": r"$D_{\mathrm{MODE},k16}$ (1/11.7 gate)",
    }
    for sd_idx, sd in enumerate((42, 1024)):
        if sd_idx > 0:
            tex_lines.append(r"\midrule")
        sd_label = r"\textbf{Seed 42 (9 trained instances)}" if sd == 42 else r"\textbf{Seed 1024 (6 trained instances)}"
        tex_lines.append(rf"\multicolumn{{8}}{{l}}{{{sd_label}}} \\")
        for role, _, _, cat, has_1024 in row_order:
            if sd == 1024 and not has_1024:
                continue
            m_obj = by_role_seed[(role, sd)]
            s = m_obj["official_val_metrics"]
            tot_str = f"{m_obj['trainable_params'] / 1e6:.2f}M"
            tex_lines.append(
                f"{disp_tex_map[role]} & {cat_tex_map[cat]} & {tot_str} & "
                f"{s['mIoU']:.2f} & {s['urban_mIoU']:.2f} & {s['rural_mIoU']:.2f} & "
                f"{s['road_IoU']:.2f} & \\textbf{{{s['boundary_F1']:.2f}}} \\\\"
            )
    tex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}}",
            r"\begin{minipage}{\textwidth}\vspace{3pt}\footnotesize",
            r"All models share the DINOv2 ViT-S/14 backbone (22.06M base parameters) and segmentation head (1.35M trainable parameters, $\mathrm{head\_lr}{=}5{\times}10^{-4}$); active component learning rates are detailed in Table~\ref{tab:model_configs}. "
            r"Gate fractions ($1/64.0$, $1/29.6$, $1/11.7$) denote gate-only trainable parameters relative to $D$ (1,774,080 gate parameters), not whole-model compression. "
            r"Secondary \texttt{seed=42} controls were not nominated on \texttt{val\_inner} and are reported transparently for completeness.",
            r"\end{minipage}",
            r"\end{table*}",
        ]
    )
    tex_text = "\n".join(tex_lines) + "\n"
    _verify_latex_table_hygiene(tex_text, expected_cols=8, label="Table 2")
    tex_path = out_dir / "table2_official_val_15models.tex"
    tex_path.write_text(tex_text, encoding="utf-8")
    return md_path, tex_path


# ---------------------------------------------------------------------------
# Deliverable 4: Fig. 2 (In-Domain val_inner vs. Held-Out Official Val Forest)
# ---------------------------------------------------------------------------
def generate_fig2(verified: dict, out_dir: Path) -> Tuple[Path, Path]:
    off = verified["official_val_paired"]
    vi = verified["val_inner_paired"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.2,
            "axes.titlesize": 11.0,
            "axes.labelsize": 10.2,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "legend.fontsize": 9.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    c42 = "#0072B2"
    c1024 = "#D55E00"

    # Native 9.4 x 4.55 in canvas so all labels render >= 7.0 pt in main.pdf
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.55), gridspec_kw={"width_ratios": [1.0, 1.04]})

    panel_a_specs = [
        ("D − B\n(LoRA r=8)", "locked_primary", "D_minus_B", "boundary_F1"),
        ("2×2 Interaction\n(D−B)−(C−A)", "locked_primary", "interaction_DB_minus_CA", "boundary_F1"),
        ("B_m (1.5e-4 − 5e-4)\nFixed r=56 LR", "locked_primary", "B_matched_alr15e4_minus_B_matched_alr5e4", "boundary_F1"),
        ("D − B_m (1.5e-4)\nEqual-budget", "locked_primary", "D_minus_B_matched_alr15e4", "boundary_F1"),
    ]

    panel_b_specs = [
        ("B − A (std.)\nOverall mIoU", "locked_primary", "B_minus_A", "overall_mIoU"),
        ("D − C† (gated)\nOverall mIoU", "supplementary_post_lock_from_frozen_npz", "D_minus_C", "overall_mIoU"),
        ("B − A (std.)\nRural mIoU", "locked_primary", "B_minus_A", "rural_mIoU"),
        ("B_m (1.5e-4 − 5e-4)\nOverall mIoU", "locked_primary", "B_matched_alr15e4_minus_B_matched_alr5e4", "overall_mIoU"),
    ]

    def _plot_forest_panel(ax, specs, xlim, title, xlabel):
        ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.1, zorder=1)
        y_centers = np.array([3.0, 2.0, 1.0, 0.0])
        # Vertical offsets for 4 series: (val_inner s42, official s42, val_inner s1024, official s1024)
        layout = [
            ("val_inner", 42, +0.24, c42, "o", False, ":"),
            ("official", 42, +0.08, c42, "o", True, "-"),
            ("val_inner", 1024, -0.08, c1024, "s", False, ":"),
            ("official", 1024, -0.24, c1024, "s", True, "-"),
        ]

        for row_i, (_, off_blk, c_key, m_key) in enumerate(specs):
            yc = y_centers[row_i]
            if row_i % 2 == 1:
                ax.axhspan(yc - 0.45, yc + 0.45, color="#F4F6F8", alpha=0.65, zorder=0)
            for split_tag, sd, dy, col, mk, filled, ls in layout:
                if split_tag == "val_inner":
                    d = vi[f"seed{sd}"][c_key][m_key]
                else:
                    d = off[f"seed{sd}"][off_blk][c_key][m_key]
                x = d["point"]
                y = yc + dy
                # Draw CI bar manually so dashed vs solid line styles render crisply
                ax.plot([d["ci95_low"], d["ci95_high"]], [y, y], color=col, linestyle=ls, linewidth=1.7 if filled else 1.4, zorder=3)
                ax.plot([d["ci95_low"], d["ci95_low"]], [y - 0.035, y + 0.035], color=col, linewidth=1.2, zorder=3)
                ax.plot([d["ci95_high"], d["ci95_high"]], [y - 0.035, y + 0.035], color=col, linewidth=1.2, zorder=3)
                ax.scatter(
                    [x],
                    [y],
                    marker=mk,
                    s=40 if filled else 36,
                    facecolor=col if filled else "white",
                    edgecolor=col,
                    linewidths=1.4,
                    zorder=4,
                )

        ax.set_yticks(y_centers)
        ax.set_yticklabels([s[0] for s in specs])
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.52, 3.52)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", linestyle=":", alpha=0.5)

    _plot_forest_panel(
        ax1,
        panel_a_specs,
        xlim=(-0.85, 2.40),
        title="(a) Boundary F1: val_inner vs. Official Val",
        xlabel="Paired BF1 diff (pp, 95% tile CI)",
    )
    _plot_forest_panel(
        ax2,
        panel_b_specs,
        xlim=(-2.25, 6.85),
        title="(b) mIoU: LoRA vs. Full FT & LR Effect",
        xlabel="Paired mIoU diff (pp, 95% tile CI)",
    )

    legend_handles = [
        Line2D([0], [0], color=c42, marker="o", mfc="white", mec=c42, mew=1.5, ls=":", lw=1.6, markersize=6.6, label="val_inner (378) · Seed 42"),
        Line2D([0], [0], color=c42, marker="o", mfc=c42, mec=c42, mew=1.0, ls="-", lw=1.8, markersize=6.8, label="Official Val (1,669) · Seed 42"),
        Line2D([0], [0], color=c1024, marker="s", mfc="white", mec=c1024, mew=1.5, ls=":", lw=1.6, markersize=6.6, label="val_inner (378) · Seed 1024"),
        Line2D([0], [0], color=c1024, marker="s", mfc=c1024, mec=c1024, mew=1.0, ls="-", lw=1.8, markersize=6.8, label="Official Val (1,669) · Seed 1024"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.52, -0.04),
    )

    fig.tight_layout(rect=[0.0, 0.11, 1.0, 1.0], w_pad=2.0)
    png_path = out_dir / "fig2_indomain_vs_heldout_forest.png"
    pdf_path = out_dir / "fig2_indomain_vs_heldout_forest.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


# ---------------------------------------------------------------------------
# Deliverable 5: Fig. 4 (Mechanistic Reliance on val_inner vs. Held-Out D - B)
# ---------------------------------------------------------------------------
def generate_fig4(verified: dict, out_dir: Path) -> Tuple[Path, Path]:
    """Two-panel mechanistic contrast:
    Panel (a): Same trained model on val_inner (strict FP32 dynamic vs. static k=0 gate drop).
    Panel (b): Independently trained models on official_val_locked (D - B Boundary F1 difference).
    Panels answer distinct questions and are intentionally never subtracted from each other.
    """
    mech = verified["mechanistic_val_inner"]
    off = verified["official_val_paired"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.2,
            "axes.titlesize": 10.8,
            "axes.labelsize": 10.2,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "legend.fontsize": 9.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    c42 = "#0072B2"
    c1024 = "#D55E00"

    # Native 9.2 x 4.25 in canvas so every non-subscript label renders >= 7.0 pt in main.pdf
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.25), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # --- Panel (a): Same trained model — static k=0 gate drop on val_inner ---
    x_pos = np.array([0.0, 1.0])
    width = 0.30
    for idx, (sd, col, dx) in enumerate(((42, c42, -width / 2 - 0.02), (1024, c1024, width / 2 + 0.02))):
        m_sd = mech[f"seed{sd}"]["c_vs_d_static_k0_strict_fp32"]
        c_drop = m_sd["C_drop_dyn_minus_k0"]["boundary_F1"]
        d_drop = m_sd["D_drop_dyn_minus_k0"]["boundary_F1"]
        ys = [c_drop["point"], d_drop["point"]]
        yerr_lo = [c_drop["point"] - c_drop["ci95_low"], d_drop["point"] - d_drop["ci95_low"]]
        yerr_hi = [c_drop["ci95_high"] - c_drop["point"], d_drop["ci95_high"] - d_drop["point"]]

        ax1.bar(
            x_pos + dx,
            ys,
            width=width,
            color=col,
            alpha=0.88,
            edgecolor="white",
            linewidth=0.8,
            label=f"Seed {sd}",
            zorder=3,
        )
        ax1.errorbar(
            x_pos + dx,
            ys,
            yerr=[yerr_lo, yerr_hi],
            fmt="none",
            ecolor="#222222",
            elinewidth=1.5,
            capsize=4,
            zorder=4,
        )
        for xi, yi, hi in zip(x_pos + dx, ys, [c_drop["ci95_high"], d_drop["ci95_high"]]):
            ax1.text(xi, hi + 0.14, f"{yi:.2f}", ha="center", va="bottom", color=col, fontweight="bold", fontsize=9.8)

    did42 = mech["seed42"]["c_vs_d_static_k0_strict_fp32"]["DiD_D_drop_minus_C_drop"]["boundary_F1"]
    did10 = mech["seed1024"]["c_vs_d_static_k0_strict_fp32"]["DiD_D_drop_minus_C_drop"]["boundary_F1"]
    ax1.text(
        -0.46,
        4.55,
        f"DiD (D − C drop):\n"
        f"s42: +{did42['point']:.2f} pp\n"
        f"s1024: +{did10['point']:.2f} pp",
        fontsize=9.6,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.9),
    )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["Model C\n(Full FT + G1)", "Model D\n(LoRA r=8 + G1)"])
    ax1.set_xlim(-0.52, 1.52)
    ax1.set_ylim(0.0, 5.20)
    ax1.set_ylabel("BF1 drop after fixing gate (pp)")
    ax1.set_title("(a) Single-Model Gate Drop (val_inner)", fontweight="bold", pad=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # --- Panel (b): Independently trained D vs. B on held-out official Val ---
    ax2.axhline(0.0, color="#444444", linestyle="--", linewidth=1.2, zorder=1)
    ax2.axhspan(0.0, 0.72, color="#E8F4F8", alpha=0.32, zorder=0)
    ax2.axhspan(-0.72, 0.0, color="#FDF0E8", alpha=0.32, zorder=0)

    xs_b = [0.0, 1.0]
    for xi, (sd, col, mk) in zip(xs_b, ((42, c42, "o"), (1024, c1024, "s"))):
        db = off[f"seed{sd}"]["locked_primary"]["D_minus_B"]["boundary_F1"]
        y = db["point"]
        yerr = [[y - db["ci95_low"]], [db["ci95_high"] - y]]
        ax2.errorbar(
            [xi],
            [y],
            yerr=yerr,
            fmt=mk,
            color=col,
            markersize=7.6,
            capsize=5,
            elinewidth=2.1,
            markeredgecolor="white",
            markeredgewidth=0.8,
            zorder=4,
        )
        txt = f"{y:+.2f}\n[{db['ci95_low']:+.2f}, {db['ci95_high']:+.2f}]"
        if y < 0:
            ax2.text(xi, db["ci95_low"] - 0.06, txt, ha="center", va="top", color=col, fontweight="bold", fontsize=9.6)
        else:
            ax2.text(xi, db["ci95_high"] + 0.06, txt, ha="center", va="bottom", color=col, fontweight="bold", fontsize=9.6)

    ax2.text(-0.46, 0.66, "Gated D higher", fontsize=9.6, color="#2B5B6C", style="italic", va="top")
    ax2.text(-0.46, -0.66, "Ungated B higher", fontsize=9.6, color="#7A3E1D", style="italic", va="bottom")

    ax2.set_xticks(xs_b)
    ax2.set_xticklabels(["Seed 42\n(D − B)", "Seed 1024\n(D − B)"])
    ax2.set_xlim(-0.52, 1.52)
    ax2.set_ylim(-0.74, 0.74)
    ax2.set_ylabel("Held-out BF1 diff: D − B (pp)")
    ax2.set_title("(b) Independently Trained D − B (Val)", fontweight="bold", pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    handles = [
        Line2D([0], [0], color=c42, marker="o", lw=2.0, markersize=6.8, label="Seed 42 (95% tile CI)"),
        Line2D([0], [0], color=c1024, marker="s", lw=2.0, markersize=6.8, label="Seed 1024 (95% tile CI)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.51, -0.02),
    )

    fig.tight_layout(rect=[0.0, 0.09, 1.0, 1.0], w_pad=2.0)
    png_path = out_dir / "fig4_reliance_vs_heldout_gain.png"
    pdf_path = out_dir / "fig4_reliance_vs_heldout_gain.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


# ---------------------------------------------------------------------------
# Deliverable 6: Table 1 (9 Model Configurations = 15 Trained Instances Audit)
# ---------------------------------------------------------------------------
def generate_table1(verified: dict, out_dir: Path) -> Tuple[Path, Path]:
    by_role_seed: Dict[Tuple[str, int], dict] = {
        (m["role"], m["seed"]): m for m in verified["models_15"]
    }
    assert len(verified["models_15"]) == 15

    # (role, md_name, tex_name, backbone_status, lora_spec, gate_spec, bb_lr, lora_lr, gate_lr, seeds_md, seeds_tex)
    specs = [
        ("A", "A", r"$A$", "Trainable", "—", "—", "`5e-5`", "—", "—", "42, 1024", "42, 1024"),
        ("B", "B", r"$B$", "Frozen", "`r=8, α=16`", "—", "—", "`5e-4`", "—", "42, 1024", "42, 1024"),
        ("C", "C", r"$C$", "Trainable", "—", "Channel-wise G1", "`5e-5`", "—", "`5e-4`", "42, 1024", "42, 1024"),
        ("D", "D", r"$D$", "Frozen", "`r=8, α=16`", "Channel-wise G1", "—", "`5e-4`", "`5e-4`", "42, 1024", "42, 1024"),
        ("B_matched_alr5e4", "B_matched (5e-4)", r"$B_{\mathrm{m}}(5{\times}10^{-4})$", "Frozen", "`r=56, α=112`", "—", "—", "`5e-4`", "—", "42, 1024", "42, 1024"),
        ("B_matched_alr15e4", "B_matched (1.5e-4)", r"$B_{\mathrm{m}}(1.5{\times}10^{-4})$", "Frozen", "`r=56, α=112`", "—", "—", "`1.5e-4`", "—", "42, 1024", "42, 1024"),
        ("D_HEAD", "D_HEAD", r"$D_{\mathrm{HEAD}}$", "Frozen", "`r=8, α=16`", "Head-wise (6/layer)", "—", "`5e-4`", "`5e-4`", "42 only*", "42 only$^{*}$"),
        ("D_MODE_k6", "D_MODE_k6", r"$D_{\mathrm{MODE},k6}$", "Frozen", "`r=8, α=16`", "Bottleneck (`k=6`)", "—", "`5e-4`", "`5e-4`", "42 only*", "42 only$^{*}$"),
        ("D_MODE_k16", "D_MODE_k16", r"$D_{\mathrm{MODE},k16}$", "Frozen", "`r=8, α=16`", "Bottleneck (`k=16`)", "—", "`5e-4`", "`5e-4`", "42 only*", "42 only$^{*}$"),
    ]

    # Verify total trained instances == 15
    total_instances = sum(2 if s[9] == "42, 1024" else 1 for s in specs)
    assert total_instances == 15

    def _fmt_cnt(n: int) -> str:
        if n == 0:
            return "0"
        if n >= 1_000_000:
            return f"{n/1e6:.2f}M"
        return f"{n/1e3:.1f}K"

    md_lines = [
        "# Table 1 · Controlled Model Configurations, Component Learning Rates, and Trainable Parameter Budgets",
        "",
        "> All 9 configurations share the DINOv2 ViT-S/14 backbone (`22,056,576` base parameters; unused `mask_token` frozen) and the GroupNorm multi-depth segmentation head (`1,352,311` trainable parameters, `head_lr = 5e-4`). Frozen or disabled components are marked `—`.",
        "",
        "| Config | Backbone | LoRA (Q/K/V/O) | Attention Gate | Backbone LR | LoRA LR | Gate LR | Head LR | Trainable Params (LoRA / Gate / Total) | Gate Ratio vs. D | Seeds |",
        "|---|---|---|---|---|---|---|---|---|---:|---|",
    ]
    for role, md_name, _, bb_st, lora_sp, gate_sp, bb_lr, lora_lr, gate_lr, s_md, _ in specs:
        m = by_role_seed[(role, 42)]
        p_str = f"{_fmt_cnt(m['lora_trainable'])} / {_fmt_cnt(m['gate_trainable'])} / **{_fmt_cnt(m['trainable_params'])}**"
        if m["gate_trainable"] == 0:
            g_ratio = "—"
        elif m["gate_trainable"] == 1_774_080:
            g_ratio = "1.0×"
        else:
            g_ratio = f"1/{m['gate_inv_ratio_vs_D']:.1f}"
        md_lines.append(
            f"| {md_name} | {bb_st} | {lora_sp} | {gate_sp} | {bb_lr} | {lora_lr} | {gate_lr} | `5e-4` | {p_str} | {g_ratio} | {s_md} |"
        )
    md_lines.extend(
        [
            "",
            "**Notes:**",
            "- The **9 configurations correspond to 15 trained model instances in total**: 6 primary/budget configurations trained across 2 seeds (`42, 1024`; `12` instances) plus `*` 3 lightweight gate configurations (`D_HEAD`, `D_MODE_k6`, `D_MODE_k16`) trained on `seed=42` only (`3` instances, stopped after neither bottleneck gate met the `val_inner` replication threshold).",
            "- Parameter arithmetic: all configurations train `1,352,311` segmentation-head parameters; `A` and `C` additionally train `22,056,192` active backbone parameters, whereas all other configurations freeze the backbone (`0` trainable backbone parameters), so each row's component counts sum exactly to **Total**.",
            "- Learning rates are reported **only for actively optimized parameter groups**; frozen backbone weights and absent modules are marked `—`.",
            "- Equal-budget matching: `B_matched` (`3,416,695` trainable params) matches `D` (`3,421,303` trainable params) within `0.13%` (`2,064,384` LoRA params vs. `2,068,992` combined LoRA + gate params).",
            "- Gate parameter ratios (`1/64.0`, `1/29.6`, `1/11.7`) compare **gate-only** trainable parameters against `D` (`1,774,080` gate params), not total trainable parameters.",
        ]
    )
    md_path = out_dir / "table1_configurations_and_params.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # LaTeX version (clean compact 10 columns, booktabs)
    def _lr_tex(val: str) -> str:
        if val == "—":
            return "---"
        v = val.strip("`")
        if v == "5e-5":
            return r"$5{\times}10^{-5}$"
        if v == "5e-4":
            return r"$5{\times}10^{-4}$"
        if v == "1.5e-4":
            return r"$1.5{\times}10^{-4}$"
        return v

    def _lora_tex(val: str) -> str:
        if val == "—":
            return "---"
        return val.strip("`").replace("r=", "$r{=}$").replace("α=", "$\\alpha{=}$")

    def _gate_tex(val: str) -> str:
        if val == "—":
            return "---"
        return val.replace("`k=6`", "$k{=}6$").replace("`k=16`", "$k{=}16$")

    tex_lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Controlled model configurations, active component learning rates, and trainable parameter budgets on LoveDA (9 configurations corresponding to 15 trained model instances).}",
        r"\label{tab:model_configs}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{lllcccccc}",
        r"\toprule",
        r"Config & LoRA & Gate & BB LR & LoRA LR & Gate LR & Trainable (Gate / Total) & Gate Ratio & Seeds \\",
        r"\midrule",
    ]
    for i, (role, _, tex_name, bb_st, lora_sp, gate_sp, bb_lr, lora_lr, gate_lr, _, s_tex) in enumerate(specs):
        if i in (4, 6):
            tex_lines.append(r"\midrule")
        m = by_role_seed[(role, 42)]
        p_tex = f"{_fmt_cnt(m['gate_trainable'])} / \\textbf{{{_fmt_cnt(m['trainable_params'])}}}"
        if m["gate_trainable"] == 0:
            g_tex = "---"
        elif m["gate_trainable"] == 1_774_080:
            g_tex = r"1.0$\times$"
        else:
            g_tex = f"1/{m['gate_inv_ratio_vs_D']:.1f}"
        tex_lines.append(
            f"{tex_name} & {_lora_tex(lora_sp)} & {_gate_tex(gate_sp)} & "
            f"{_lr_tex(bb_lr)} & {_lr_tex(lora_lr)} & {_lr_tex(gate_lr)} & {p_tex} & {g_tex} & {s_tex} \\\\"
        )
    tex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}}",
            r"\begin{minipage}{\textwidth}\vspace{3pt}\footnotesize",
            r"The 9 configurations correspond to 15 trained instances: 6 primary/budget configurations trained across 2 seeds (\texttt{42, 1024}; 12 instances) plus $^{*}$3 lightweight gate configurations trained on \texttt{seed=42} only (3 instances). "
            r"All models train 1,352,311 GroupNorm head parameters ($5{\times}10^{-4}$); $A$ and $C$ also train 22,056,192 active DINOv2 ViT-S/14 backbone parameters (unused \texttt{mask\_token} frozen), whereas all other models freeze the backbone and add LoRA ($r{=}8$: 294.9K; $r{=}56$: 2.06M). "
            r"Frozen/absent components are marked ``---''. Gate Ratio compares gate-only parameters against $D$ (1.77M). $B_{\mathrm{m}}$ (3,416,695 trainable) matches $D$ (3,421,303) within 0.13\%.",
            r"\end{minipage}",
            r"\end{table*}",
        ]
    )
    tex_text = "\n".join(tex_lines) + "\n"
    _verify_latex_table_hygiene(tex_text, expected_cols=9, label="Table 1")
    tex_path = out_dir / "table1_configurations_and_params.tex"
    tex_path.write_text(tex_text, encoding="utf-8")
    return md_path, tex_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate verified LoveDA manuscript package v1 (Tables 1-3 and Figs. 2-4; fixed 2,000 bootstrap resamples)."
    )
    parser.add_argument("--project-root", type=str, default=str(ROOT), help="Project root containing logs/ and runs/")
    parser.add_argument("--official-dir", type=str, default="", help="Override official Val blind summary directory")
    parser.add_argument("--runs-dir", type=str, default="", help="Override runs directory for val_inner JSON/.npz")
    parser.add_argument("--logs-dir", type=str, default="", help="Override logs directory for mechanistic diagnostic JSONs")
    parser.add_argument("--out-dir", type=str, default="", help="Output directory for verified_numbers.json, tables, and figures")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    official_dir = Path(args.official_dir).resolve() if args.official_dir else (project_root / "logs" / "official_val_blind_final_v1")
    runs_dir = Path(args.runs_dir).resolve() if args.runs_dir else (project_root / "runs")
    logs_dir = Path(args.logs_dir).resolve() if args.logs_dir else (project_root / "logs")
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (project_root / "paper_artifacts_v1")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Build, verify, and persist single source of truth (fixed 2,000 resamples)
    verified_raw = build_verified_numbers(project_root, official_dir, runs_dir, logs_dir)
    verified_path = out_dir / "verified_numbers.json"
    verified_path.write_text(json.dumps(verified_raw, indent=2, ensure_ascii=False), encoding="utf-8")

    # Step 2: Reload strictly from verified_numbers.json to enforce single-source-of-truth generation
    verified = json.loads(verified_path.read_text(encoding="utf-8"))

    t1_md, t1_tex = generate_table1(verified, out_dir)
    t3_md, t3_tex = generate_table3(verified, out_dir)
    f3_png, f3_pdf = generate_fig3(verified, out_dir)
    t2_md, t2_tex = generate_table2(verified, out_dir)
    f2_png, f2_pdf = generate_fig2(verified, out_dir)
    f4_png, f4_pdf = generate_fig4(verified, out_dir)

    print("=== VERIFIED PAPER PACKAGE V1 GENERATED CLEANLY (LOCKED N_BOOT=2000, ALL 3 TABLES LATEX HYGIENE PASS) ===")
    print(f"  [0] Source of truth : {verified_path}")
    print(f"  [1] Table 1         : {t1_md} | {t1_tex}")
    print(f"  [2] Table 2         : {t2_md} | {t2_tex}")
    print(f"  [3] Table 3         : {t3_md} | {t3_tex}")
    print(f"  [4] Fig. 2          : {f2_png} | {f2_pdf}")
    print(f"  [5] Fig. 3          : {f3_png} | {f3_pdf}")
    print(f"  [6] Fig. 4          : {f4_png} | {f4_pdf}")
    for sd in (42, 1024):
        dc = verified["official_val_paired"][f"seed{sd}"]["supplementary_post_lock_from_frozen_npz"]["D_minus_C"]
        print(
            f"  [Check] Official Val D-C (seed={sd}): "
            f"mIoU={_fmt_diff_md(dc['overall_mIoU'])} | BF1={_fmt_diff_md(dc['boundary_F1'])} | "
            f"Road={_fmt_diff_md(dc['road_IoU'])} | Rural={_fmt_diff_md(dc['rural_mIoU'])}"
        )


if __name__ == "__main__":
    main()
