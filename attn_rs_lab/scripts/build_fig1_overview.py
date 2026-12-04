"""Generate Fig. 1: Clean Print-Legible Architecture & Locked Hold-Out Evaluation Workflow.

Designed natively at 9.2 x 4.8 in (scale ~0.71x to 6.5 in journal textwidth) with 9.8-11.2 pt
fonts so every non-subscript text element renders cleanly at >= 7.0 pt in the final compiled PDF,
with generous margins inside every card. Parameter counts, LRs, and file names live in Table 1.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.paths import DEFAULT_PROJECT_ROOT


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    fc: str = "#F8FAFC",
    ec: str = "#334155",
    lw: float = 1.25,
    ls: str = "-",
    fontsize: float = 9.8,
    fontweight: str = "normal",
    text_color: str = "#0F172A",
    pad: float = 0.008,
    zorder: int = 3,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    if text:
        ax.text(
            x + w / 2.0,
            y + h / 2.0,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight=fontweight,
            color=text_color,
            linespacing=1.24,
            zorder=zorder + 1,
        )
    return patch


def _arrow(
    ax,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = "#334155",
    lw: float = 1.45,
    ls: str = "-",
    zorder: int = 5,
):
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def build_fig1(out_dir: Path) -> tuple[Path, Path]:
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(9.4, 4.85), gridspec_kw={"width_ratios": [0.98, 1.04], "wspace": 0.045}
    )
    for ax in (ax_a, ax_b):
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")

    # =========================================================================
    # PANEL (a): Where LoRA & Gating Sit Inside DINOv2 ViT-S/14
    # =========================================================================
    ax_a.text(
        0.01,
        0.99,
        "(a) Controlled DINOv2 ViT-S/14 Adaptation",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        ha="left",
        va="top",
    )

    _box(
        ax_a,
        0.03,
        0.84,
        0.94,
        0.092,
        "LoveDA RGB Imagery (0.3 m GSD)",
        fc="#EFF6FF",
        ec="#2563EB",
        fontsize=10.0,
        fontweight="bold",
    )

    _box(
        ax_a,
        0.02,
        0.21,
        0.96,
        0.57,
        "",
        fc="#F8FAFC",
        ec="#475569",
        lw=1.35,
        zorder=1,
    )
    ax_a.text(
        0.50,
        0.766,
        "DINOv2 ViT-S/14 Backbone (12 Blocks)",
        ha="center",
        va="top",
        fontsize=10.0,
        fontweight="bold",
        color="#1E293B",
        zorder=2,
    )

    _box(
        ax_a,
        0.045,
        0.615,
        0.415,
        0.098,
        "Full FT (A, C)\nBackbone updated",
        fc="#FEF3C7",
        ec="#D97706",
        fontsize=9.6,
        fontweight="bold",
    )
    _box(
        ax_a,
        0.495,
        0.615,
        0.460,
        0.098,
        "Frozen + LoRA (B, D, B_m)\nQ/K/V/O LoRA (r=8, 56)",
        fc="#DBEAFE",
        ec="#1D4ED8",
        fontsize=9.5,
        fontweight="bold",
    )

    _box(
        ax_a,
        0.045,
        0.435,
        0.270,
        0.115,
        "Q, K, V (+LoRA)\n→ SDPA → Y",
        fc="#FFFFFF",
        ec="#1D4ED8",
        fontsize=9.5,
    )
    _box(
        ax_a,
        0.370,
        0.435,
        0.275,
        0.115,
        "Post-SDPA Gate\nY ⊙ σ(z)",
        fc="#FFE4E6",
        ec="#BE123C",
        lw=1.5,
        fontsize=9.7,
        fontweight="bold",
        text_color="#881337",
    )
    _box(
        ax_a,
        0.700,
        0.435,
        0.255,
        0.115,
        "O Proj (+LoRA)\n& MLP Block",
        fc="#FFFFFF",
        ec="#64748B",
        fontsize=9.5,
    )

    _box(
        ax_a,
        0.045,
        0.242,
        0.910,
        0.115,
        "Gated: G1 (C, D)  |  Head & Bottleneck (s42)\n"
        "Ungated: A, B, B_m   (all params & LRs in Table 1)",
        fc="#FFF1F2",
        ec="#E11D48",
        lw=1.1,
        ls="--",
        fontsize=9.4,
        text_color="#881337",
    )

    _box(
        ax_a,
        0.03,
        0.03,
        0.94,
        0.12,
        "Shared Fusion Head (Layers 3, 6, 9, 12)\n"
        "GroupNorm → 7 LoveDA classes (No-Data ignored)",
        fc="#ECFDF5",
        ec="#059669",
        fontsize=9.6,
        fontweight="bold",
    )

    _arrow(ax_a, 0.50, 0.832, 0.50, 0.790, color="#1E293B")
    _arrow(ax_a, 0.323, 0.492, 0.362, 0.492, color="#BE123C")
    _arrow(ax_a, 0.653, 0.492, 0.692, 0.492, color="#BE123C")
    _arrow(ax_a, 0.508, 0.427, 0.508, 0.366, color="#E11D48", ls="--", lw=1.2)
    _arrow(ax_a, 0.50, 0.202, 0.50, 0.160, color="#059669")

    # =========================================================================
    # PANEL (b): Train / Select → Lock → Held-Out Eval & Separate Internal Branch
    # Official Val bypasses PRE-UNLOCK FREEZE cleanly down the right side directly
    # into One-Shot Held-Out Eval so it is never misread as a pre-lock input!
    # =========================================================================
    ax_b.text(
        0.01,
        0.99,
        "(b) Locked Hold-Out Protocol & Internal Branch",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        ha="left",
        va="top",
    )

    _box(
        ax_b,
        0.025,
        0.815,
        0.580,
        0.118,
        "Official Train (2,522 tiles)\n"
        "train 2,144  |  val_inner 378",
        fc="#EFF6FF",
        ec="#2563EB",
        fontsize=9.6,
        fontweight="bold",
    )
    _box(
        ax_b,
        0.645,
        0.815,
        0.330,
        0.118,
        "Official Val (1,669)\n"
        "ISOLATED",
        fc="#FEF2F2",
        ec="#DC2626",
        lw=1.55,
        fontsize=9.6,
        fontweight="bold",
        text_color="#991B1B",
    )

    _box(
        ax_b,
        0.025,
        0.615,
        0.580,
        0.130,
        "1. Internal Recipe Selection\n"
        "Ep-50 endpoint · B_m 1.5e-4 LR\n"
        "Lightweight gate check (s42)",
        fc="#F8FAFC",
        ec="#475569",
        fontsize=9.4,
    )

    # PRE-UNLOCK FREEZE stays strictly on the training/selection side (left/center),
    # leaving a clean vertical channel on the right for Official Val -> Held-Out Eval!
    _box(
        ax_b,
        0.025,
        0.415,
        0.640,
        0.130,
        "PRE-UNLOCK FREEZE\n"
        "15 Ep-50 Checkpoints & Contrasts\n"
        "6 × 2 seeds  +  3 lightweight × 1 seed",
        fc="#1E293B",
        ec="#F59E0B",
        lw=2.0,
        fontsize=9.4,
        fontweight="bold",
        text_color="#FFFFFF",
    )

    _box(
        ax_b,
        0.025,
        0.03,
        0.435,
        0.305,
        "Separate Internal Branch\n"
        "(val_inner only)\n\n"
        "Strict FP32 Probes (C, D)\n"
        "• Static σ(E[z]) drop\n"
        "• 6-DOF ladder",
        fc="#F0FDFA",
        ec="#0D9488",
        lw=1.45,
        ls="--",
        fontsize=9.4,
        text_color="#115E59",
    )

    _box(
        ax_b,
        0.500,
        0.03,
        0.475,
        0.305,
        "2. One-Shot Held-Out Eval\n"
        "(1,669 Official Val Tiles)\n\n"
        "• mIoU, Road IoU, 2 px BF1\n"
        "• 2,000-resample paired CIs\n"
        "• Dual-seed & post-lock D−C†",
        fc="#FFFBEB",
        ec="#D97706",
        lw=1.55,
        fontsize=9.3,
        text_color="#78350F",
    )

    # Train -> Internal Selection -> PRE-UNLOCK FREEZE
    _arrow(ax_b, 0.315, 0.807, 0.315, 0.755, color="#2563EB")
    _arrow(ax_b, 0.315, 0.607, 0.315, 0.555, color="#1E293B")
    # PRE-UNLOCK FREEZE -> Separate Internal Branch (left) AND Held-Out Eval (right)
    _arrow(ax_b, 0.242, 0.407, 0.242, 0.345, color="#0D9488", ls="--")
    _arrow(ax_b, 0.575, 0.407, 0.575, 0.345, color="#B45309", lw=1.55)
    # Official Val (ISOLATED) -> DIRECTLY into Held-Out Eval (bypassing PRE-UNLOCK FREEZE!)
    _arrow(ax_b, 0.815, 0.807, 0.815, 0.345, color="#DC2626", ls="--", lw=1.6)
    ax_b.text(0.835, 0.590, "Unlocked\nonce", fontsize=9.5, fontweight="bold", color="#B91C1C", ha="left", va="center")

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig1_architecture_and_protocol.png"
    pdf_path = out_dir / "fig1_architecture_and_protocol.pdf"
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Fig. 1 (Architecture & Locked Protocol Overview).")
    parser.add_argument("--project-root", type=str, default=str(DEFAULT_PROJECT_ROOT))
    parser.add_argument("--out-dir", type=str, default="")
    args = parser.parse_args()
    project_root = Path(args.project_root).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (project_root / "paper_artifacts_v1")
    png_path, pdf_path = build_fig1(out_dir)
    print(f"Generated Fig. 1: {png_path} | {pdf_path}")


if __name__ == "__main__":
    main()
