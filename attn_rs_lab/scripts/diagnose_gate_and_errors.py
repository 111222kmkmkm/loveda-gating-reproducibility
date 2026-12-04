"""Zero-retraining mechanistic diagnostics on trained models (strictly val_inner, official Val locked):

Part 1: Pre-sigmoid Gate Mode Decomposition on trained D (seed=42 & seed=1024)
  - Fits per-layer pre-sigmoid mean mu (384,) and covariance Sigma (384,384) strictly on train_inner.
  - Quantifies explained variance & multi-head spanning (effective head count H_eff) of top-6 PCA modes.
  - Verifies exact numerical folding: mu + U U^T (W x + b - mu) == U[(U^T W)x] + (mu + U U^T (b - mu)).
  - Evaluates 5 gate replacements on val_inner (378 tiles) with paired tile-level bootstrap CIs:
      1. k0_static_mean    : z_hat = mu
      2. head_raw          : z_hat = HeadMean(z)
      3. head_centered     : z_hat = mu + HeadMean(z - mu)   [fair 6-DOF head-bound control]
      4. pca_6_folded      : folded 384->6->384 affine gate  [fair 6-DOF learned-mode control]
      5. pca_16_folded     : folded 384->16->384 affine gate
  - Primary comparison: PCA-6 minus HeadMean_centered (Boundary F1, Road IoU, mIoU).

Part 2: Geometric Error Decomposition & Complementary Error Tables (A, B, B_matched, D)
  - Distance-to-boundary accuracy bands: 0-2 px (0-0.6m), 3-6 px (0.9-1.8m), >6 px (interior).
  - Road width stratification (local half-width from EDT): narrow (<=6 px), medium (6-15 px), wide (>15 px),
    plus road FP breakdown (near-road shoulder <=6 px vs far FP >6 px).
  - Pixel-level complementary error tables (Both Right, Only X, Only Y, Both Wrong) for A vs B, B vs D, B_matched vs D.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.data.loveda import (
    CLASS_NAMES,
    IGNORE_INDEX,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CLASSES,
    LoveDAEvalDataset,
    create_or_load_splits,
    remap_loveda_mask,
)
from attn_rs_lab.eval_controls_paired import paired_diff_bootstrap
from attn_rs_lab.eval_paired import _summarize_point, load_tile_payload
from attn_rs_lab.metrics.segmentation import extract_class_boundary_valid_only
from attn_rs_lab.models.seg_model import Dinov2SegModel, preset_config
from attn_rs_lab.train import evaluate_tiles, sliding_window_predict


class CenterCropTrainDataset(Dataset):
    """Deterministic center 448x448 crop of train_inner tiles for fitting gate statistics (no leakage)."""

    def __init__(self, records: Sequence[Dict[str, str]], crop_size: int = 448) -> None:
        self.records = list(records)
        self.crop_size = crop_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> torch.Tensor:
        rec = self.records[idx]
        img = np.array(Image.open(rec["image"]).convert("RGB"))
        h, w = img.shape[:2]
        top = (h - self.crop_size) // 2
        left = (w - self.crop_size) // 2
        crop = img[top : top + self.crop_size, left : left + self.crop_size]
        img_f = (crop.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(img_f.transpose(2, 0, 1))


def load_trained_model(
    run_dir: Path,
    preset: str,
    seed: int,
    device: torch.device,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
) -> Tuple[Dinov2SegModel, dict]:
    # Prefer last_checkpoint.pt so every model is evaluated strictly at fixed Epoch 50
    last_ckpt = run_dir / "last_checkpoint.pt"
    ckpt_path = last_ckpt if last_ckpt.is_file() else (run_dir / "best_model.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = preset_config(
        preset,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        gate_init_bias=3.0,
        head_init_seed=seed,
        lora_init_seed=seed,
    )
    model = Dinov2SegModel(cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, ckpt


class FoldedBottleneckGate(nn.Module):
    """Exact folded 384 -> k -> 384 affine gate: U[(U^T W)x] + (mu + U U^T (b - mu))."""

    def __init__(self, W: torch.Tensor, b: torch.Tensor, mu: torch.Tensor, U: torch.Tensor) -> None:
        super().__init__()
        # W: [D, D], b: [D], mu: [D], U: [D, k]
        # V = U^T W: [k, D]
        V = U.T @ W
        b_eff = mu + U @ (U.T @ (b - mu))
        self.down = nn.Linear(W.shape[1], U.shape[1], bias=False)
        self.up = nn.Linear(U.shape[1], W.shape[0], bias=True)
        with torch.no_grad():
            self.down.weight.copy_(V.to(W.dtype))
            self.up.weight.copy_(U.to(W.dtype))
            self.up.bias.copy_(b_eff.to(W.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class ModeReplacedGateProj(nn.Module):
    """Replaces gate_proj(x) pre-sigmoid logits in strictly matched FP32 precision.

    All scientific projection variants (k0_static_mean, head_raw, head_centered,
    pca_project) operate on the EXACT SAME FP32 pre-sigmoid tensor `z = self.orig(x).float()`
    and return FP32 logits into sigmoid, eliminating any BF16-vs-FP32 precision confound
    between `head_centered` and `pca_project`.
    """

    def __init__(
        self,
        orig_gate_proj: nn.Linear,
        mode: str,
        num_heads: int,
        mu: torch.Tensor,
        U: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.orig = orig_gate_proj
        self.mode = mode
        self.num_heads = num_heads
        self.head_dim = orig_gate_proj.out_features // num_heads
        self.register_buffer("mu", mu.to(torch.float32))
        if U is not None:
            self.register_buffer("U", U.to(torch.float32))
        else:
            self.U = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "k0_static_mean":
            return self.mu.view(1, 1, -1).expand(x.shape[0], x.shape[1], -1)
        z = self.orig(x).float()
        if self.mode == "head_raw":
            zh = z.view(z.shape[0], z.shape[1], self.num_heads, self.head_dim)
            return zh.mean(dim=-1, keepdim=True).expand_as(zh).reshape_as(z)
        if self.mode == "head_centered":
            dz = z - self.mu.view(1, 1, -1)
            dzh = dz.view(z.shape[0], z.shape[1], self.num_heads, self.head_dim)
            pooled = dzh.mean(dim=-1, keepdim=True).expand_as(dzh).reshape_as(z)
            return self.mu.view(1, 1, -1) + pooled
        if self.mode == "pca_project":
            dz = z - self.mu.view(1, 1, -1)
            proj = (dz @ self.U) @ self.U.T
            return self.mu.view(1, 1, -1) + proj
        raise ValueError(f"Unknown mode={self.mode}")


def estimate_road_half_width_map(gt_road: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Assigns each road pixel its true local road half-width via centerline Voronoi propagation.

    1. Compute distance `edt` of every road pixel to nearest valid non-road pixel.
    2. Extract the 1-pixel topological skeleton (centerline) on edge-padded `gt_road`
       so roads intersecting the image boundary keep straight centerlines without corner spurs.
    3. Map every road pixel to its nearest centerline pixel and inherit the centerline's `edt`.
    """
    if not gt_road.any():
        return np.zeros(gt_road.shape, dtype=np.float32)

    non_road_valid = valid & (~gt_road)
    if not non_road_valid.any():
        return np.full(gt_road.shape, 999.0, dtype=np.float32)

    edt = distance_transform_edt(~non_road_valid).astype(np.float32)

    # Edge-pad before skeletonization so roads touching tile edges do not form false corner spurs
    pad = 32
    padded = np.pad(gt_road, pad_width=pad, mode="edge")
    skel_padded = skeletonize(padded)
    centerline = skel_padded[pad:-pad, pad:-pad] & gt_road

    if not centerline.any():
        # Fallback for tiny 1-pixel isolated road specks
        centerline = gt_road

    _, nearest_idx = distance_transform_edt(~centerline, return_indices=True)
    local_hw = np.zeros(gt_road.shape, dtype=np.float32)
    local_hw[gt_road] = edt[nearest_idx[0][gt_road], nearest_idx[1][gt_road]]
    return local_hw


@torch.no_grad()
def fit_presigmoid_gate_pca(
    model_d: Dinov2SegModel,
    train_records: Sequence[Dict[str, str]],
    device: torch.device,
    batch_size: int = 16,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Dict[int, Dict[str, object]]:
    """Streaming exact mean & covariance of pre-sigmoid gate logits z = W_g x + b_g on train_inner."""
    n_layers = len(model_d.backbone.encoder.layer)
    d = model_d.hidden_size
    sum_z = [torch.zeros(d, dtype=torch.float64, device=device) for _ in range(n_layers)]
    sum_zz = [torch.zeros((d, d), dtype=torch.float64, device=device) for _ in range(n_layers)]
    counts = [0 for _ in range(n_layers)]

    handles = []

    def make_hook(layer_idx: int):
        def _hook(_mod, _inp, out):
            z = out.detach().reshape(-1, d).to(torch.float64)
            sum_z[layer_idx] += z.sum(dim=0)
            sum_zz[layer_idx] += z.T @ z
            counts[layer_idx] += z.shape[0]

        return _hook

    for l_idx, layer in enumerate(model_d.backbone.encoder.layer):
        handles.append(layer.attention.gate_proj.register_forward_hook(make_hook(l_idx)))

    ds = CenterCropTrainDataset(train_records, crop_size=448)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    try:
        for imgs in tqdm(loader, desc="Fit gate PCA (train_inner)", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _ = model_d(imgs)
    finally:
        for h in handles:
            h.remove()

    layer_stats: Dict[int, Dict[str, object]] = {}
    for l_idx in range(n_layers):
        n = counts[l_idx]
        mu = sum_z[l_idx] / float(n)
        cov = (sum_zz[l_idx] / float(n)) - torch.outer(mu, mu)
        cov = 0.5 * (cov + cov.T)
        evals, evecs = torch.linalg.eigh(cov.cpu())
        # Sort descending
        order = torch.argsort(evals, descending=True)
        evals = torch.clamp(evals[order], min=0.0)
        evecs = evecs[:, order]  # [384, 384], columns are unit eigenvectors
        total_var = float(evals.sum().item())
        cum_var = torch.cumsum(evals, dim=0) / max(total_var, 1e-12)

        # Head-spanning analysis for top 6 eigenvectors (6 heads x 64 dims)
        top6_head_info = []
        for j in range(6):
            u = evecs[:, j].view(6, 64)
            head_energy = (u ** 2).sum(dim=1).numpy()
            head_energy = head_energy / max(float(head_energy.sum()), 1e-12)
            entropy = -float(np.sum(head_energy * np.log(np.clip(head_energy, 1e-12, 1.0))))
            h_eff = float(math.exp(entropy))
            top6_head_info.append(
                {
                    "mode": j + 1,
                    "var_ratio": round(float(evals[j].item() / max(total_var, 1e-12)), 4),
                    "effective_heads_out_of_6": round(h_eff, 3),
                    "max_single_head_energy": round(float(head_energy.max()), 4),
                    "per_head_energy": [round(float(x), 3) for x in head_energy],
                }
            )

        layer_stats[l_idx] = {
            "num_tokens": n,
            "mu": mu.cpu().to(torch.float32),
            "evecs": evecs.to(torch.float32),
            "total_var": round(total_var, 6),
            "cum_var_ratio": {
                f"k{k}": round(float(cum_var[k - 1].item()), 4) for k in (1, 2, 4, 6, 8, 16, 32, 64)
            },
            "top6_head_spanning": top6_head_info,
        }

    return layer_stats


@torch.no_grad()
def verify_folding_equivalence(
    model_d: Dinov2SegModel,
    layer_stats: Dict[int, Dict[str, object]],
    k: int,
    device: torch.device,
) -> Dict[str, float]:
    """Verifies folded 384->k->384 affine gate matches project-after-full-gate in strict IEEE FP32."""
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        m_proj = copy.deepcopy(model_d).to(device).eval()
        m_fold = copy.deepcopy(model_d).to(device).eval()

        torch.manual_seed(999)
        x_tok = torch.randn(2, 16, model_d.hidden_size, device=device, dtype=torch.float32)
        max_layer_diff = 0.0

        for l_idx in range(len(model_d.backbone.encoder.layer)):
            st = layer_stats[l_idx]
            mu = st["mu"].to(device)
            Uk = st["evecs"][:, :k].to(device)
            orig_proj = m_proj.backbone.encoder.layer[l_idx].attention.gate_proj
            orig_fold = m_fold.backbone.encoder.layer[l_idx].attention.gate_proj

            mod_proj = ModeReplacedGateProj(orig_proj, mode="pca_project", num_heads=6, mu=mu, U=Uk).to(device)
            mod_fold = FoldedBottleneckGate(orig_fold.weight.detach(), orig_fold.bias.detach(), mu=mu, U=Uk).to(device)

            ldiff = float((mod_proj(x_tok) - mod_fold(x_tok)).abs().max().item())
            max_layer_diff = max(max_layer_diff, ldiff)

            m_proj.backbone.encoder.layer[l_idx].attention.gate_proj = mod_proj
            m_fold.backbone.encoder.layer[l_idx].attention.gate_proj = mod_fold

        torch.manual_seed(999)
        x = torch.randn(2, 3, 448, 448, device=device, dtype=torch.float32)
        out_proj = m_proj(x)
        out_fold = m_fold(x)
        full_max_diff = float((out_proj - out_fold).abs().max().item())
        full_mean_diff = float((out_proj - out_fold).abs().mean().item())
        assert max_layer_diff < 1e-5, f"Per-layer folding failed for k={k}: max_layer_diff={max_layer_diff}"
        assert full_max_diff < 2e-3, f"Full-model folding failed for k={k}: full_max_diff={full_max_diff}"
        return {
            "per_layer_max_abs_diff": max_layer_diff,
            "full_12L_logits_max_abs_diff": full_max_diff,
            "full_12L_logits_mean_abs_diff": full_mean_diff,
        }
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def run_gate_diagnostics_for_seed(
    seed: int,
    run_b_dir: Path,
    run_d_dir: Path,
    train_records: Sequence[Dict[str, str]],
    val_records: Sequence[Dict[str, str]],
    out_dir: Path,
    device: torch.device,
) -> dict:
    print(f"\n================ GATE DIAGNOSTICS (seed={seed}) ================")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    model_d, ckpt_d = load_trained_model(run_d_dir, preset="D", seed=seed, device=device, lora_rank=8, lora_alpha=16.0)
    assert ckpt_d["epoch"] == 50, f"Expected Ep 50 checkpoint for D seed={seed}, got Ep {ckpt_d['epoch']}"

    t0 = time.perf_counter()
    layer_stats = fit_presigmoid_gate_pca(model_d, train_records, device=device, batch_size=16, amp_dtype=amp_dtype)
    fit_sec = time.perf_counter() - t0
    print(f"  Fitted pre-sigmoid PCA on {len(train_records)} train_inner tiles in {fit_sec:.1f}s")

    # Verify exact folding equivalence for k=6 and k=16
    fold_diff_k6 = verify_folding_equivalence(model_d, layer_stats, k=6, device=device)
    fold_diff_k16 = verify_folding_equivalence(model_d, layer_stats, k=16, device=device)
    print(f"  Folding verification PASS: k=6 {fold_diff_k6} | k=16 {fold_diff_k16}")

    # Load baseline B and original D Ep 50 tile payloads
    pb, ids_b = load_tile_payload(run_b_dir, "final_val_inner_tile_cms.npz")
    pd, ids_d = load_tile_payload(run_d_dir, "final_val_inner_tile_cms.npz")
    assert ids_b == ids_d

    # Save fitted PCA bases & folded weights so results are 100% auditable and deployable
    seed_out = out_dir / f"seed{seed}"
    seed_out.mkdir(parents=True, exist_ok=True)
    basis_export = {}
    for l_idx, st in layer_stats.items():
        orig_gp = model_d.backbone.encoder.layer[l_idx].attention.gate_proj
        W = orig_gp.weight.detach().cpu().float()
        b = orig_gp.bias.detach().cpu().float()
        mu = st["mu"].cpu().float()
        U6 = st["evecs"][:, :6].cpu().float()
        U16 = st["evecs"][:, :16].cpu().float()
        basis_export[f"L{l_idx + 1:02d}"] = {
            "mu": mu,
            "U16": U16,
            "folded_k6_V": U6.T @ W,
            "folded_k6_U": U6,
            "folded_k6_b": mu + U6 @ (U6.T @ (b - mu)),
            "folded_k16_V": U16.T @ W,
            "folded_k16_U": U16,
            "folded_k16_b": mu + U16 @ (U16.T @ (b - mu)),
        }
    torch.save(basis_export, seed_out / f"gate_pca_basis_seed{seed}.pt")

    # Scientific comparisons use matched FP32 pre-sigmoid projection path (`pca_project`);
    # `pca_6_folded_bf16` separately evaluates the deployed 384->6->384 affine gate under BF16 autocast.
    variants = [
        ("k0_static_mean", "k0_static_mean", None),
        ("head_raw", "head_raw", None),
        ("head_centered", "head_centered", None),
        ("pca_6_proj", "pca_project", 6),
        ("pca_16_proj", "pca_project", 16),
        ("pca_6_folded_bf16", "folded", 6),
    ]

    variant_payloads: Dict[str, Dict[str, np.ndarray]] = {"B": pb, "D": pd}
    variant_summaries: Dict[str, dict] = {"B": _summarize_point(pb), "D": _summarize_point(pd)}
    variant_eval_sec: Dict[str, float] = {}

    for vname, vmode, vk in variants:
        m = copy.deepcopy(model_d).to(device).eval()
        for l_idx in range(len(m.backbone.encoder.layer)):
            st = layer_stats[l_idx]
            mu = st["mu"].to(device)
            orig_gp = m.backbone.encoder.layer[l_idx].attention.gate_proj
            if vmode == "folded":
                Uk = st["evecs"][:, :vk].to(device)
                m.backbone.encoder.layer[l_idx].attention.gate_proj = FoldedBottleneckGate(
                    orig_gp.weight.detach(), orig_gp.bias.detach(), mu=mu, U=Uk
                ).to(device)
            else:
                Uk = st["evecs"][:, :vk].to(device) if vk is not None else None
                m.backbone.encoder.layer[l_idx].attention.gate_proj = ModeReplacedGateProj(
                    orig_gp, mode=vmode, num_heads=6, mu=mu, U=Uk
                ).to(device)

        t_ev = time.perf_counter()
        summ, payload = evaluate_tiles(m, list(val_records), device, window_size=448, stride=288, tol_px=2, amp_dtype=amp_dtype)
        ev_sec = time.perf_counter() - t_ev
        assert payload["tile_ids"].tolist() == ids_d
        np.savez_compressed(seed_out / f"{vname}_val_inner_tiles.npz", **payload)
        variant_payloads[vname] = payload
        variant_summaries[vname] = _summarize_point(payload)
        variant_eval_sec[vname] = round(ev_sec, 1)
        print(
            f"  [{vname:18s}] mIoU={summ['mIoU']:.2f} | road={summ['road_IoU']:.2f} | "
            f"BF1={summ['boundary_F1']:.2f} | {ev_sec:.1f}s"
        )

    paired_comparisons = {
        "PRIMARY_pca6_proj_minus_head_centered": paired_diff_bootstrap(
            variant_payloads["pca_6_proj"], variant_payloads["head_centered"], n_boot=2000, seed=42
        ),
        "head_centered_minus_head_raw": paired_diff_bootstrap(
            variant_payloads["head_centered"], variant_payloads["head_raw"], n_boot=2000, seed=42
        ),
        "k0_static_mean_minus_D": paired_diff_bootstrap(
            variant_payloads["k0_static_mean"], variant_payloads["D"], n_boot=2000, seed=42
        ),
        "pca6_proj_minus_D": paired_diff_bootstrap(
            variant_payloads["pca_6_proj"], variant_payloads["D"], n_boot=2000, seed=42
        ),
        "pca6_proj_minus_B": paired_diff_bootstrap(
            variant_payloads["pca_6_proj"], variant_payloads["B"], n_boot=2000, seed=42
        ),
        "pca16_proj_minus_pca6_proj": paired_diff_bootstrap(
            variant_payloads["pca_16_proj"], variant_payloads["pca_6_proj"], n_boot=2000, seed=42
        ),
        "pca16_proj_minus_D": paired_diff_bootstrap(
            variant_payloads["pca_16_proj"], variant_payloads["D"], n_boot=2000, seed=42
        ),
        "deploy_pca6_folded_bf16_minus_pca6_proj": paired_diff_bootstrap(
            variant_payloads["pca_6_folded_bf16"], variant_payloads["pca_6_proj"], n_boot=2000, seed=42
        ),
        "deploy_pca6_folded_bf16_minus_head_centered": paired_diff_bootstrap(
            variant_payloads["pca_6_folded_bf16"], variant_payloads["head_centered"], n_boot=2000, seed=42
        ),
    }

    # Summarize PCA variance & head spanning cleanly (drop raw tensors)
    pca_summary = {
        f"L{l_idx + 1:02d}": {
            "total_var": st["total_var"],
            "cum_var_ratio": st["cum_var_ratio"],
            "top6_head_spanning": st["top6_head_spanning"],
        }
        for l_idx, st in layer_stats.items()
    }

    report = {
        "seed": seed,
        "fit_sec": round(fit_sec, 1),
        "folding_equivalence_max_abs_diff": {"k6": fold_diff_k6, "k16": fold_diff_k16},
        "gate_param_counts": {
            "full_D_gate_12L": 12 * (384 * 384 + 384),
            "head_D_HEAD_gate_12L": 12 * (384 * 6 + 6),
            "folded_pca6_gate_12L": 12 * (384 * 6 + 6 * 384 + 384),
            "folded_pca16_gate_12L": 12 * (384 * 16 + 16 * 384 + 384),
        },
        "point_metrics": variant_summaries,
        "variant_eval_sec": variant_eval_sec,
        "basis_checkpoint": str(seed_out / f"gate_pca_basis_seed{seed}.pt"),
        "paired_comparisons": paired_comparisons,
        "pca_layer_summary": pca_summary,
    }
    (seed_out / f"gate_mode_diagnostics_seed{seed}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


@torch.no_grad()
def run_geometric_and_complementary_diagnostics(
    seed: int,
    model_specs: Dict[str, Tuple[Path, str, int, float]],
    val_records: Sequence[Dict[str, str]],
    out_dir: Path,
    device: torch.device,
) -> dict:
    """Computes boundary-distance accuracy, road-width recall/FP, and pixel complementary error tables."""
    print(f"\n================ GEOMETRIC & COMPLEMENTARY ERRORS (seed={seed}) ================")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    models: Dict[str, Dinov2SegModel] = {}
    for name, (rdir, preset, r, a) in model_specs.items():
        m, ckpt = load_trained_model(rdir, preset=preset, seed=seed, device=device, lora_rank=r, lora_alpha=a)
        assert ckpt["epoch"] == 50, f"Expected Ep 50 for {name} seed={seed}, got {ckpt['epoch']}"
        models[name] = m

    names = list(models.keys())
    # Accumulators per model
    dist_bands = ("0_2px", "3_6px", "gt_6px")
    band_correct = {n: {b: 0 for b in dist_bands} for n in names}
    band_total = {b: 0 for b in dist_bands}

    road_width_bands = ("narrow_le6px", "medium_6_15px", "wide_gt15px")
    road_tp = {n: {b: 0 for b in road_width_bands} for n in names}
    road_gt_total = {b: 0 for b in road_width_bands}
    road_fp_shoulder = {n: 0 for n in names}  # non-road valid pixel with dist_to_gt_road <= 6 px
    road_fp_far = {n: 0 for n in names}       # non-road valid pixel with dist_to_gt_road > 6 px

    # Complementary error pairs
    comp_pairs = [("A", "B"), ("B", "D"), ("B_matched", "D")]
    comp_regions = ("all_valid", "road", "building", "boundary_0_2px", "interior_gt6px")
    comp_stats = {
        f"{x}_vs_{y}": {reg: {"both_ok": 0, f"only_{x}": 0, f"only_{y}": 0, "both_err": 0} for reg in comp_regions}
        for x, y in comp_pairs
        if x in models and y in models
    }

    ds = LoveDAEvalDataset(list(val_records))
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    for img_t, mask_t, _tid, _dom in tqdm(loader, desc=f"Geom/Comp (seed={seed})", leave=False):
        img_t = img_t.to(device, non_blocking=True)
        target = mask_t.squeeze(0).numpy().astype(np.uint8)
        valid = target != IGNORE_INDEX

        # 1. True valid-to-valid inter-class boundary mask (union over all 7 classes)
        any_boundary = np.zeros_like(valid, dtype=bool)
        for c in range(NUM_CLASSES):
            any_boundary |= extract_class_boundary_valid_only(target, c, valid)

        if any_boundary.any():
            dist_to_b = distance_transform_edt(~any_boundary)
            m_0_2 = valid & (dist_to_b <= 2.0)
            m_3_6 = valid & (dist_to_b > 2.0) & (dist_to_b <= 6.0)
            m_gt6 = valid & (dist_to_b > 6.0)
        else:
            m_0_2 = np.zeros_like(valid, dtype=bool)
            m_3_6 = np.zeros_like(valid, dtype=bool)
            m_gt6 = valid.copy()

        band_masks = {"0_2px": m_0_2, "3_6px": m_3_6, "gt_6px": m_gt6}
        for b, bm in band_masks.items():
            band_total[b] += int(bm.sum())

        # 2. Road width (centerline Voronoi assignment) & shoulder masks
        gt_road = valid & (target == 2)
        if gt_road.any():
            local_hw = estimate_road_half_width_map(gt_road, valid)
            rw_masks = {
                "narrow_le6px": gt_road & (local_hw <= 6.0),
                "medium_6_15px": gt_road & (local_hw > 6.0) & (local_hw <= 15.0),
                "wide_gt15px": gt_road & (local_hw > 15.0),
            }
            dist_to_road = distance_transform_edt(~gt_road)
            shoulder_zone = valid & (~gt_road) & (dist_to_road <= 6.0)
            far_nonroad = valid & (~gt_road) & (dist_to_road > 6.0)
        else:
            rw_masks = {b: np.zeros_like(valid, dtype=bool) for b in road_width_bands}
            shoulder_zone = np.zeros_like(valid, dtype=bool)
            far_nonroad = valid.copy()

        for b, rm in rw_masks.items():
            road_gt_total[b] += int(rm.sum())

        # Predict all models on this tile
        preds: Dict[str, np.ndarray] = {}
        for name, m in models.items():
            p_t = sliding_window_predict(m, img_t, window_size=448, stride=288, amp_dtype=amp_dtype)
            preds[name] = p_t.cpu().numpy().astype(np.uint8)

        # Accumulate per-model metrics
        for name, pr in preds.items():
            ok = pr == target
            for b, bm in band_masks.items():
                if bm.any():
                    band_correct[name][b] += int((ok & bm).sum())
            pr_road = pr == 2
            for b, rm in rw_masks.items():
                if rm.any():
                    road_tp[name][b] += int((pr_road & rm).sum())
            road_fp_shoulder[name] += int((pr_road & shoulder_zone).sum())
            road_fp_far[name] += int((pr_road & far_nonroad).sum())

        # Accumulate complementary errors
        reg_masks = {
            "all_valid": valid,
            "road": gt_road,
            "building": valid & (target == 1),
            "boundary_0_2px": m_0_2,
            "interior_gt6px": m_gt6,
        }
        for x, y in comp_pairs:
            key = f"{x}_vs_{y}"
            if key not in comp_stats:
                continue
            ok_x = preds[x] == target
            ok_y = preds[y] == target
            for reg, rm in reg_masks.items():
                if not rm.any():
                    continue
                comp_stats[key][reg]["both_ok"] += int((rm & ok_x & ok_y).sum())
                comp_stats[key][reg][f"only_{x}"] += int((rm & ok_x & (~ok_y)).sum())
                comp_stats[key][reg][f"only_{y}"] += int((rm & (~ok_x) & ok_y).sum())
                comp_stats[key][reg]["both_err"] += int((rm & (~ok_x) & (~ok_y)).sum())

    # Format clean percentage summaries
    dist_acc = {
        n: {b: round(100.0 * band_correct[n][b] / max(1, band_total[b]), 4) for b in dist_bands}
        for n in names
    }
    road_recall = {
        n: {b: round(100.0 * road_tp[n][b] / max(1, road_gt_total[b]), 4) for b in road_width_bands}
        for n in names
    }
    road_fp_summary = {
        n: {
            "shoulder_fp_pixels": road_fp_shoulder[n],
            "far_fp_pixels": road_fp_far[n],
            "total_fp_pixels": road_fp_shoulder[n] + road_fp_far[n],
        }
        for n in names
    }

    comp_pct = {}
    for pair_key, regs in comp_stats.items():
        x, y = pair_key.split("_vs_")
        comp_pct[pair_key] = {}
        for reg, cnts in regs.items():
            tot = max(1, sum(cnts.values()))
            comp_pct[pair_key][reg] = {
                "total_pixels": tot,
                "both_ok_pct": round(100.0 * cnts["both_ok"] / tot, 3),
                f"only_{x}_pct": round(100.0 * cnts[f"only_{x}"] / tot, 3),
                f"only_{y}_pct": round(100.0 * cnts[f"only_{y}"] / tot, 3),
                "both_err_pct": round(100.0 * cnts["both_err"] / tot, 3),
                f"net_{y}_minus_{x}_pct": round(100.0 * (cnts[f"only_{y}"] - cnts[f"only_{x}"]) / tot, 3),
            }

    report = {
        "seed": seed,
        "boundary_distance_pixel_totals": band_total,
        "boundary_distance_accuracy_pct": dist_acc,
        "road_width_pixel_totals": road_gt_total,
        "road_width_recall_pct": road_recall,
        "road_fp_breakdown": road_fp_summary,
        "complementary_errors": comp_pct,
    }
    seed_out = out_dir / f"seed{seed}"
    seed_out.mkdir(parents=True, exist_ok=True)
    (seed_out / f"geom_and_complementary_seed{seed}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("  Boundary-distance accuracy (%):", json.dumps(dist_acc))
    print("  Road-width recall (%):", json.dumps(road_recall))
    return report


def main() -> None:
    from attn_rs_lab.paths import DEFAULT_DATA_ROOT, DEFAULT_LOGS_DIR, DEFAULT_RUNS_DIR, DEFAULT_SPLIT_FILE

    p = argparse.ArgumentParser(description="Run Step-2 gate PCA & geometric error diagnostics on seed=42 and seed=1024.")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--split-file", type=str, default=str(DEFAULT_SPLIT_FILE))
    p.add_argument("--runs-dir", type=str, default=str(DEFAULT_RUNS_DIR))
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_LOGS_DIR / "diagnostics_v1"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 1024])
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = create_or_load_splits(Path(args.data_root), Path(args.split_file), val_ratio=0.15, split_seed=42)
    train_records = splits["train_inner"]
    val_records = splits["val_inner"]
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Upfront strict checkpoint presence & Ep 50 check for ALL seeds and ALL 4 models (A, B, D, B_matched)
    for seed in args.seeds:
        base_batch = runs_dir / f"pilot_seed{seed}_ep50_v1"
        ctrl_batch = runs_dir / f"controls_seed{seed}_ep50_v1"
        required = {
            "A": base_batch / f"A_seed{seed}_r8_b3.0" / "last_checkpoint.pt",
            "B": base_batch / f"B_seed{seed}_r8_b3.0" / "last_checkpoint.pt",
            "D": base_batch / f"D_seed{seed}_r8_b3.0" / "last_checkpoint.pt",
            "B_matched": ctrl_batch / f"B_matched_seed{seed}_r56_a112" / "last_checkpoint.pt",
        }
        for mname, cpath in required.items():
            if not cpath.is_file():
                raise FileNotFoundError(
                    f"Missing required fixed-Ep-50 checkpoint for seed={seed} model={mname}: {cpath}"
                )
            meta_ep = torch.load(cpath, map_location="cpu", weights_only=False).get("epoch")
            if meta_ep != 50:
                raise ValueError(f"Expected epoch=50 in {cpath}, got epoch={meta_ep}")

    full_summary = {}
    for seed in args.seeds:
        base_batch = runs_dir / f"pilot_seed{seed}_ep50_v1"
        ctrl_batch = runs_dir / f"controls_seed{seed}_ep50_v1"

        run_a = base_batch / f"A_seed{seed}_r8_b3.0"
        run_b = base_batch / f"B_seed{seed}_r8_b3.0"
        run_d = base_batch / f"D_seed{seed}_r8_b3.0"
        run_bm = ctrl_batch / f"B_matched_seed{seed}_r56_a112"

        gate_rep = run_gate_diagnostics_for_seed(
            seed=seed,
            run_b_dir=run_b,
            run_d_dir=run_d,
            train_records=train_records,
            val_records=val_records,
            out_dir=out_dir,
            device=device,
        )

        model_specs = {
            "A": (run_a, "A", 8, 16.0),
            "B": (run_b, "B", 8, 16.0),
            "B_matched": (run_bm, "B", 56, 112.0),
            "D": (run_d, "D", 8, 16.0),
        }

        geom_rep = run_geometric_and_complementary_diagnostics(
            seed=seed,
            model_specs=model_specs,
            val_records=val_records,
            out_dir=out_dir,
            device=device,
        )
        full_summary[f"seed{seed}"] = {"gate_mode": gate_rep, "geom_comp": geom_rep}

    (out_dir / "full_diagnostics_summary.json").write_text(
        json.dumps(full_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n=== ALL DIAGNOSTICS COMPLETE. Saved to: {out_dir / 'full_diagnostics_summary.json'} ===")


if __name__ == "__main__":
    main()
