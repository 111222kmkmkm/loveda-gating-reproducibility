"""Build Supplementary Material verified tables (Tables S1-S5) strictly from frozen .npz and diagnostic JSONs.

Outputs in `--out-dir` (default: <project_root>/paper_artifacts_v1):
  - official_val_per_class_15models.json
  - tableS1_per_class_iou_15models.{md,tex}   (appears as Table S2 in supplementary.tex)
  - tableS2_per_class_bf1_15models.{md,tex}   (appears as Table S3 in supplementary.tex)
  - tableS3_selected_tiles_per_class.{md,tex} (appears as Table S4: per-class + ROI M/FP/FN counts)
  - tableS4_6dof_ladder_summary.{md,tex}      (appears as Table S1 in supplementary.tex)
  - tableS5_urban_rural_paired.{md,tex}       (appears as Table S5: complete Urban & Rural paired CIs)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.data.loveda import CLASS_NAMES
from attn_rs_lab.paths import DEFAULT_PROJECT_ROOT

SHORT_TEX_NAMES = {
    "A_s42": r"$A$ (Full FT)",
    "A_s1024": r"$A$ (Full FT)",
    "B_s42": r"$B$ (LoRA $r{=}8$)",
    "B_s1024": r"$B$ (LoRA $r{=}8$)",
    "C_s42": r"$C$ (Full FT + G1)",
    "C_s1024": r"$C$ (Full FT + G1)",
    "D_s42": r"$D$ ($r{=}8$ + G1)",
    "D_s1024": r"$D$ ($r{=}8$ + G1)",
    "B_matched_alr5e4_s42": r"$B_{\mathrm{m}}$ ($5{\times}10^{-4}$)",
    "B_matched_alr5e4_s1024": r"$B_{\mathrm{m}}$ ($5{\times}10^{-4}$)",
    "B_matched_alr15e4_s42": r"$B_{\mathrm{m}}$ ($1.5{\times}10^{-4}$)",
    "B_matched_alr15e4_s1024": r"$B_{\mathrm{m}}$ ($1.5{\times}10^{-4}$)",
    "D_HEAD_s42": r"$D_{\mathrm{HEAD}}$",
    "D_MODE_k6_s42": r"$D_{\mathrm{MODE},k6}$",
    "D_MODE_k16_s42": r"$D_{\mathrm{MODE},k16}$",
}


def _fmt_diff_md(d: dict) -> str:
    return f"{d['point']:+.2f} [{d['ci95_low']:+.2f}, {d['ci95_high']:+.2f}]"


def _fmt_diff_tex(d: dict) -> str:
    def _s(v: float) -> str:
        s = f"{v:+.2f}"
        return s.replace("-", "$-$") if v < 0 else s

    return f"{_s(d['point'])} [{_s(d['ci95_low'])}, {_s(d['ci95_high'])}]"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Supplementary Tables S1-S5 from frozen archives.")
    parser.add_argument("--project-root", type=str, default=str(DEFAULT_PROJECT_ROOT))
    parser.add_argument("--out-dir", type=str, default="")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (project_root / "paper_artifacts_v1")
    official_dir = project_root / "logs" / "official_val_blind_final_v1"

    vn = json.loads((out_dir / "verified_numbers.json").read_text(encoding="utf-8"))
    f6 = json.loads((out_dir / "fig6_selected_tiles.json").read_text(encoding="utf-8"))
    ladder = json.loads((project_root / vn["meta"]["sources"]["ladder_6dof_summary"]).read_text(encoding="utf-8"))

    # 1. Exact 7-class IoU & BF1 across all 15 locked models from frozen .npz
    per_class_15: List[dict] = []
    for m in vn["models_15"]:
        name = m["name"]
        z = np.load(official_dir / f"{name}_official_val_tiles.npz", allow_pickle=False)
        cm = z["tile_cms"].sum(axis=0).astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        ious = tp / (tp + fp + fn) * 100.0
        miou = float(ious.mean())
        ref_miou = float(m["official_val_metrics"]["mIoU"])
        ref_road = float(m["official_val_metrics"]["road_IoU"])
        ref_bf1 = float(m["official_val_metrics"]["boundary_F1"])
        assert abs(round(miou, 2) - round(ref_miou, 2)) <= 0.01, f"{name} mIoU mismatch: {miou} vs {ref_miou}"
        assert abs(round(float(ious[2]), 2) - round(ref_road, 2)) <= 0.01, f"{name} Road IoU mismatch"

        pm = z["tile_pred_matched"].sum(axis=0).astype(np.float64)
        pt = z["tile_pred_total"].sum(axis=0).astype(np.float64)
        gm = z["tile_gt_matched"].sum(axis=0).astype(np.float64)
        gt = z["tile_gt_total"].sum(axis=0).astype(np.float64)
        p = pm / pt
        r = gm / gt
        bf1s = 2.0 * p * r / (p + r) * 100.0
        mbf1 = float(bf1s.mean())
        assert abs(round(mbf1, 2) - round(ref_bf1, 2)) <= 0.01, f"{name} BF1 mismatch: {mbf1} vs {ref_bf1}"

        per_class_15.append(
            {
                "name": name,
                "seed": int(m["seed"]),
                "ious": {CLASS_NAMES[c]: round(float(ious[c]), 2) for c in range(7)},
                "overall_mIoU": round(miou, 2),
                "bf1s": {CLASS_NAMES[c]: round(float(bf1s[c]), 2) for c in range(7)},
                "boundary_F1": round(mbf1, 2),
            }
        )

    (out_dir / "official_val_per_class_15models.json").write_text(
        json.dumps(per_class_15, indent=2), encoding="utf-8"
    )

    def _emit_per_class_table(metric_key: str, macro_key: str, macro_label: str, tag: str, caption: str, label: str):
        md = [
            f"# {caption}",
            "",
            "| Model | Seed | Background | Building | Road | Water | Barren | Forest | Agriculture | " + macro_label + " |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        tex = [
            r"\begin{table*}[htbp]",
            r"\centering",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{4.5pt}",
            r"\begin{tabular}{lccccccccc}",
            r"\toprule",
            rf"Model & Seed & Backgr. & Building & Road & Water & Barren & Forest & Agric. & {macro_label} \\",
            r"\midrule",
        ]
        for row in per_class_15:
            vals = [row[metric_key][c] for c in CLASS_NAMES]
            md.append(
                f"| {row['name']} | {row['seed']} | "
                + " | ".join(f"{v:.2f}" for v in vals)
                + f" | **{row[macro_key]:.2f}** |"
            )
            tex.append(
                f"{SHORT_TEX_NAMES[row['name']]} & {row['seed']} & "
                + " & ".join(f"{v:.2f}" for v in vals)
                + rf" & \textbf{{{row[macro_key]:.2f}}} \\"
            )
        tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
        (out_dir / f"{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        (out_dir / f"{tag}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    _emit_per_class_table(
        "ious",
        "overall_mIoU",
        "mIoU",
        "tableS1_per_class_iou_15models",
        "Per-class IoU (\\%) and overall mIoU (\\%) of all 15 locked Epoch-50 models on the held-out LoveDA official validation set (1,669 tiles).",
        "tab:s1_per_class_iou",
    )
    _emit_per_class_table(
        "bf1s",
        "boundary_F1",
        "Macro BF1",
        "tableS2_per_class_bf1_15models",
        "Per-class Boundary F1 (\\%) and macro Boundary F1 (\\%) under valid-region 4-neighbor extraction and $5{\\times}5$ Chebyshev ($L_{\\infty}\\le 2$~px) matching across all 15 locked models on the held-out LoveDA official validation set (1,669 tiles).",
        "tab:s2_per_class_bf1",
    )

    # Table S4 (file tableS3_selected_tiles_per_class):
    # Split 5e-4 and 1.5e-4 into two clean rows per tile for >= 8.5 pt print legibility,
    # PLUS include A, B, D full-tile macro BF1 scores moved out of Supplementary Fig. S1!
    v_by_model = {
        mn: {x["tile_id"]: x for x in f6["reinference_verification"][mn]}
        for mn in ("A_s42", "B_s42", "D_s42", "B_matched_alr5e4_s42", "B_matched_alr15e4_s42")
    }

    t3_md = [
        "# Table S4 · Full-Tile Per-Class Metrics, ROI Boundary Pixel Counts, and Five-Model Macro BF1 for Fig. 5 / Fig. S1 Tiles (Seed 42)",
        "",
        "| Tile (Role) | `B_m` LR | Macro BF1 | Bldg IoU | Bldg BF1 | Road IoU | Road BF1 | ROI `M / FP / FN` | Other Models BF1 (`A / B / D`) |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    t3_tex = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Full-tile ($1024{\times}1024$) per-class IoU (\%) and Boundary F1 (\%), $384{\times}384$ ROI boundary pixel counts ($M$/FP/FN), and accompanying \texttt{seed=42} full-tile macro Boundary F1 for models $A$, $B$, and $D$ (moved out of Fig.~S1 for print legibility) on the four deterministically selected LoveDA official validation tiles. Co-reported \texttt{seed=1024} full-tile $\Delta$BF1 values ($B_{\mathrm{m}}$ $1.5{\times}10^{-4} - 5{\times}10^{-4}$) are shown in parentheses next to each tile role.}",
        r"\label{tab:s3_selected_tiles}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Tile / Role (s1024 $\Delta$) & $B_{\mathrm{m}}$ LR & Macro BF1 & Bldg IoU & Bldg BF1 & Road IoU & Road BF1 & ROI $M$/FP/FN & $A/B/D$ BF1 \\",
        r"\midrule",
    ]
    for t_idx, t in enumerate(f6["selected_tiles"]):
        if t_idx > 0:
            t3_tex.append(r"\midrule")
        tid = t["tile_id"]
        tid_tex = tid.replace("_", r"\_")
        s10_str = f"{t['seed1024_delta_bf1']:+.2f}"
        s10_tex = s10_str.replace("-", "$-$")
        abd_str = (
            f"{v_by_model['A_s42'][tid]['per_tile_bf1_pct']:.2f}/"
            f"{v_by_model['B_s42'][tid]['per_tile_bf1_pct']:.2f}/"
            f"{v_by_model['D_s42'][tid]['per_tile_bf1_pct']:.2f}"
        )
        for lr_i, (lr_md, lr_tex, pc_key, bf_key, v_key) in enumerate(
            (
                ("5e-4", r"$5{\times}10^{-4}$", "seed42_per_class_5e4", "seed42_bf1_5e4", "B_matched_alr5e4_s42"),
                ("1.5e-4", r"$1.5{\times}10^{-4}$", "seed42_per_class_15e4", "seed42_bf1_15e4", "B_matched_alr15e4_s42"),
            )
        ):
            pc = t[pc_key]
            vr = v_by_model[v_key][tid]
            roi_str = f"{vr['roi_matched_boundary_px']}/{vr['roi_fp_boundary_px']}/{vr['roi_fn_boundary_px']}"
            tile_md = f"`{tid}` ({t['domain']} {t['quantile_role']}; s1024 {s10_str})" if lr_i == 0 else ""
            tile_tex = rf"\texttt{{{tid_tex}}}" if lr_i == 0 else rf"({t['domain']} {t['quantile_role']}; {s10_tex})"
            abd_cell = abd_str if lr_i == 0 else ""
            t3_md.append(
                f"| {tile_md} | {lr_md} | {t[bf_key]:.2f} | {pc['Building']['iou_pct']:.2f} | {pc['Building']['bf1_pct']:.2f} | "
                f"{pc['Road']['iou_pct']:.2f} | {pc['Road']['bf1_pct']:.2f} | {roi_str} | {abd_cell} |"
            )
            t3_tex.append(
                f"{tile_tex} & {lr_tex} & {t[bf_key]:.2f} & {pc['Building']['iou_pct']:.2f} & {pc['Building']['bf1_pct']:.2f} & "
                f"{pc['Road']['iou_pct']:.2f} & {pc['Road']['bf1_pct']:.2f} & {roi_str} & {abd_cell} \\\\"
            )
    t3_tex.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (out_dir / "tableS3_selected_tiles_per_class.md").write_text("\n".join(t3_md) + "\n", encoding="utf-8")
    (out_dir / "tableS3_selected_tiles_per_class.tex").write_text("\n".join(t3_tex) + "\n", encoding="utf-8")

    # Table S1 (file tableS4_6dof_ladder_summary): Strict IEEE FP32 4-Step 6-DOF Ladder on val_inner
    s4_md = [
        "# Table S1 · Strict IEEE FP32 6-DOF Orthogonal Projection Ladder on `val_inner` (378 Tiles, Model `D`)",
        "",
        "| Projection Step / Incremental Contrast | Seed | 12-Layer Mean Captured Var. (%) | Δ Boundary F1 (pp) | Δ Road IoU (pp) | Δ Overall mIoU (pp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    s4_tex = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Strict IEEE FP32 four-step rank-six (6-DOF per layer) orthogonal projection ladder evaluated on \texttt{val\_inner} (378 tiles) for frozen-backbone gated LoRA model $D$ across both seeds. Captured variance is the 12-layer mean fraction of centered pre-sigmoid gate variance on \texttt{train\_inner} (guaranteed monotonic as constraints relax); out-of-sample \texttt{val\_inner} paired differences report 2,000-resample 95\% tile bootstrap CIs and need not vary monotonically.}",
        r"\label{tab:s4_6dof_ladder}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{lccccc}",
        r"\toprule",
        r"Ladder Step / Incremental Contrast & Seed & Mean Captured Var.\ (\%) & $\Delta$ Boundary F1 (pp) & $\Delta$ Road IoU (pp) & $\Delta$ Overall mIoU (pp) \\",
        r"\midrule",
    ]
    step_rows = [
        ("Step 1: Uniform per-head means (6-DOF baseline)", r"Step~1: Uniform per-head means (6-DOF)", "step1_head_centered", None),
        ("Step 2 − Step 1: Intra-head sign variation (per-head 1st PC)", r"Step~2 $-$ Step~1: Intra-head 1st PC", "step2_per_head_1d", "STEP2_minus_STEP1_perhead1d_minus_headmean"),
        ("Step 3 − Step 2: Non-uniform per-head allocation (greedy top-6)", r"Step~3 $-$ Step~2: Non-uniform allocation", "step3_per_head_top6", "STEP3_minus_STEP2_perheadtop6_minus_perhead1d"),
        ("Step 4 − Step 3: Cross-head sharing (global PCA-6)", r"Step~4 $-$ Step~3: Cross-head sharing (PCA-6)", "step4_global_pca6", "STEP4_minus_STEP3_globalpca6_minus_perheadtop6"),
        ("Total (Step 4 − Step 1): Global PCA-6 vs. head means", r"Total (Step~4 $-$ Step~1)", "step4_global_pca6", "TOTAL_STEP4_minus_STEP1_globalpca6_minus_headmean"),
    ]
    for md_lbl, tex_lbl, var_k, p_key in step_rows:
        for idx, sd in enumerate((42, 1024)):
            res = ladder["results"][f"seed{sd}"]
            cv = res["aggregate_mechanism_stats"]["mean_captured_var_ratio_12L"][var_k] * 100.0
            if p_key is None:
                bf1_s = road_s = miou_s = "—"
                bf1_t = road_t = miou_t = "---"
            else:
                pb = res["paired_comparisons"][p_key]
                bf1_s = _fmt_diff_md(pb["boundary_F1"])
                road_s = _fmt_diff_md(pb["road_IoU"])
                miou_s = _fmt_diff_md(pb["overall_mIoU"])
                bf1_t = _fmt_diff_tex(pb["boundary_F1"])
                road_t = _fmt_diff_tex(pb["road_IoU"])
                miou_t = _fmt_diff_tex(pb["overall_mIoU"])
            s4_md.append(f"| {md_lbl if idx == 0 else ''} | {sd} | {cv:.1f} | {bf1_s} | {road_s} | {miou_s} |")
            s4_tex.append(f"{tex_lbl if idx == 0 else ''} & {sd} & {cv:.1f} & {bf1_t} & {road_t} & {miou_t} \\\\")
    s4_tex.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    (out_dir / "tableS4_6dof_ladder_summary.md").write_text("\n".join(s4_md) + "\n", encoding="utf-8")
    (out_dir / "tableS4_6dof_ladder_summary.tex").write_text("\n".join(s4_tex) + "\n", encoding="utf-8")

    # NEW Table S5: Complete Urban mIoU & Rural mIoU Paired Contrasts on Held-Out Official Val (companion to main Table 3)
    off = vn["official_val_paired"]
    rows_spec = [
        ("A. 2x2 Factorial Adaptation Contrasts", "D − B (Gating, LoRA r=8)", r"$D - B$ (Gating, LoRA $r{=}8$)", "locked_primary", "D_minus_B", (42, 1024)),
        ("A. 2x2 Factorial Adaptation Contrasts", "C − A (Gating, Full FT)", r"$C - A$ (Gating, Full FT)", "locked_primary", "C_minus_A", (42, 1024)),
        ("A. 2x2 Factorial Adaptation Contrasts", "(D − B) − (C − A) (Interaction)", r"$(D-B)-(C-A)$ (Interaction)", "locked_primary", "interaction_DB_minus_CA", (42, 1024)),
        ("A. 2x2 Factorial Adaptation Contrasts", "B − A (LoRA vs. Full FT, std.)", r"$B - A$ (LoRA vs. Full FT, std.)", "locked_primary", "B_minus_A", (42, 1024)),
        ("A. 2x2 Factorial Adaptation Contrasts", "D − C† (LoRA vs. Full FT, gated)", r"$D - C^{\dagger}$ (LoRA vs. Full FT, gated)", "supplementary_post_lock_from_frozen_npz", "D_minus_C", (42, 1024)),
        ("B. Fixed High-Rank (r=56) Pure Learning-Rate Effect", "B_matched(1.5e-4) − B_matched(5e-4)", r"$B_{\mathrm{m}}(1.5{\times}10^{-4}) - B_{\mathrm{m}}(5{\times}10^{-4})$", "locked_primary", "B_matched_alr15e4_minus_B_matched_alr5e4", (42, 1024)),
        ("C. Equal-Budget & High-Rank Recipe Comparisons", "D − B_matched(5e-4)", r"$D - B_{\mathrm{m}}(5{\times}10^{-4})$", "locked_primary", "D_minus_B_matched_alr5e4", (42, 1024)),
        ("C. Equal-Budget & High-Rank Recipe Comparisons", "D − B_matched(1.5e-4)", r"$D - B_{\mathrm{m}}(1.5{\times}10^{-4})$", "locked_primary", "D_minus_B_matched_alr15e4", (42, 1024)),
        ("C. Equal-Budget & High-Rank Recipe Comparisons", "B_matched(5e-4) − B", r"$B_{\mathrm{m}}(5{\times}10^{-4}) - B$", "locked_primary", "B_matched_alr5e4_minus_B", (42, 1024)),
        ("C. Equal-Budget & High-Rank Recipe Comparisons", "B_matched(1.5e-4) − B", r"$B_{\mathrm{m}}(1.5{\times}10^{-4}) - B$", "locked_primary", "B_matched_alr15e4_minus_B", (42, 1024)),
        ("D. Secondary Lightweight Gate Controls (Seed 42 Only)", "D − D_HEAD", r"$D - D_{\mathrm{HEAD}}$", "secondary_seed42_unselected", "D_minus_D_HEAD", (42,)),
        ("D. Secondary Lightweight Gate Controls (Seed 42 Only)", "D − D_MODE_k6", r"$D - D_{\mathrm{MODE},k6}$", "secondary_seed42_unselected", "D_minus_D_MODE_k6", (42,)),
        ("D. Secondary Lightweight Gate Controls (Seed 42 Only)", "D − D_MODE_k16", r"$D - D_{\mathrm{MODE},k16}$", "secondary_seed42_unselected", "D_minus_D_MODE_k16", (42,)),
        ("D. Secondary Lightweight Gate Controls (Seed 42 Only)", "D_MODE_k16 − D_HEAD‡", r"$D_{\mathrm{MODE},k16} - D_{\mathrm{HEAD}}^{\ddagger}$", "secondary_seed42_unselected", "D_MODE_k16_minus_D_HEAD", (42,)),
    ]
    s5_md = [
        "# Table S5 · Urban and Rural mIoU Paired Tile-Level Comparisons on Official LoveDA Val (677 Urban, 992 Rural Tiles)",
        "",
        "| Contrast | Seed | Urban mIoU (pp) | Rural mIoU (pp) |",
        "|---|---:|---:|---:|",
    ]
    s5_tex = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Companion Urban mIoU (677 tiles) and Rural mIoU (992 tiles) paired differences (pp) and 2,000-resample 95\% tile bootstrap confidence intervals on the held-out LoveDA official validation set (companion to Table~3 of the main text).}",
        r"\label{tab:s5_urban_rural_paired}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{7pt}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Contrast & Seed & Urban mIoU (pp) & Rural mIoU (pp) \\",
        r"\midrule",
    ]
    cur_sec = None
    for sec, md_lbl, tex_lbl, blk_key, c_key, seeds in rows_spec:
        if sec != cur_sec:
            if cur_sec is not None:
                s5_tex.append(r"\midrule")
            s5_md.append(f"| **{sec}** | | | |")
            sec_tex = sec.replace("&", r"\&").replace("2x2", r"$2{\times}2$")
            s5_tex.append(rf"\multicolumn{{4}}{{l}}{{\textbf{{{sec_tex}}}}} \\")
            cur_sec = sec
        for idx, sd in enumerate(seeds):
            d = off[f"seed{sd}"][blk_key][c_key]
            s5_md.append(
                f"| {md_lbl if idx == 0 else ''} | {sd} | {_fmt_diff_md(d['urban_mIoU'])} | {_fmt_diff_md(d['rural_mIoU'])} |"
            )
            s5_tex.append(
                f"{tex_lbl if idx == 0 else ''} & {sd} & {_fmt_diff_tex(d['urban_mIoU'])} & {_fmt_diff_tex(d['rural_mIoU'])} \\\\"
            )
    s5_tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (out_dir / "tableS5_urban_rural_paired.md").write_text("\n".join(s5_md) + "\n", encoding="utf-8")
    (out_dir / "tableS5_urban_rural_paired.tex").write_text("\n".join(s5_tex) + "\n", encoding="utf-8")

    print("GENERATED & VERIFIED ALL SUPPLEMENTARY TABLES (S1-S5) CLEANLY!")


if __name__ == "__main__":
    main()
