"""Four-step progressive relaxation 6-DOF gate diagnostic in strict IEEE FP32 (strictly val_inner; official Val locked).

Tests four progressively relaxed 6-DOF pre-sigmoid gate projections on the SAME trained
Epoch-50 model D (seed=42 and seed=1024), all sharing the SAME 384-dim static mean `mu`
fitted strictly on `train_inner` and all executing the IDENTICAL IEEE FP32 projection kernel:

    z_fp32 = F.linear(x.float(), W_fp32, b_fp32)        # autocast disabled, TF32 disabled
    z_hat  = mu + ((z_fp32 - mu) @ U) @ U.T             # U in R^{384 x 6}, U^T U = I_6

Four steps (progressive relaxation of constraints at fixed k=6 dynamic DOFs):
  1. step1_head_centered : U1 = 6 block-uniform vectors (1/sqrt(64) on each head)
  2. step2_per_head_1d   : U2 = top-1 intra-head eigenvector per head (6 x 1)
  3. step3_per_head_top6 : U3 = top-6 intra-head eigenvectors globally from diag(Sigma^(1)..Sigma^(6))
                           (allows uneven rank across heads, strictly ZERO cross-head sharing)
  4. step4_global_pca6   : U4 = top-6 global eigenvectors of full 384x384 covariance Sigma
                           (allows cross-head coordination)

Built-in mathematical sanity assertions (checked on every layer of every seed):
  - Exact orthonormality of U1..U4 (FP64 < 1e-11, FP32 < 1e-6)
  - Zero cross-head leakage for U1, U2, U3
  - Exact training variance monotonicity: Var(1) <= Var(2) <= Var(3) <= Var(4) <= tr(Sigma)
  - Exact algebraic equivalence between U1 projection and explicit HeadMean(z - mu) (< 1e-6)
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
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.data.loveda import create_or_load_splits
from attn_rs_lab.eval_controls_paired import paired_diff_bootstrap
from attn_rs_lab.eval_paired import _summarize_point, load_tile_payload
from attn_rs_lab.models.seg_model import Dinov2SegModel
from attn_rs_lab.scripts.diagnose_gate_and_errors import CenterCropTrainDataset, load_trained_model
from attn_rs_lab.train import evaluate_tiles


class StrictFP32RawGate(nn.Module):
    """Computes pre-sigmoid gate logits in strict IEEE FP32 (autocast off) and optionally records FP64 moments."""

    def __init__(self, orig_gate_proj: nn.Linear, record_moments: bool = False) -> None:
        super().__init__()
        self.register_buffer("weight_fp32", orig_gate_proj.weight.detach().to(torch.float32).clone())
        self.register_buffer("bias_fp32", orig_gate_proj.bias.detach().to(torch.float32).clone())
        self.record_moments = bool(record_moments)
        d = orig_gate_proj.out_features
        device = orig_gate_proj.weight.device
        self.sum_z: Optional[torch.Tensor] = torch.zeros(d, dtype=torch.float64, device=device) if record_moments else None
        self.sum_zz: Optional[torch.Tensor] = torch.zeros((d, d), dtype=torch.float64, device=device) if record_moments else None
        self.token_count: int = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            z = F.linear(x.float(), self.weight_fp32, self.bias_fp32)
            if self.record_moments:
                z64 = z.detach().reshape(-1, z.shape[-1]).to(torch.float64)
                assert self.sum_z is not None and self.sum_zz is not None
                self.sum_z += z64.sum(dim=0)
                self.sum_zz += z64.T @ z64
                self.token_count += int(z64.shape[0])
            return z


class StrictFP32SubspaceGate(nn.Module):
    """Unified IEEE FP32 pre-sigmoid subspace projection gate shared by all 4 ladder steps.

    Given orthonormal U in R^{D x k} (FP32) and static mean mu in R^{D} (FP32):
        z_fp32 = F.linear(x.float(), weight_fp32, bias_fp32)
        z_hat  = mu + ((z_fp32 - mu) @ U) @ U.T
    """

    def __init__(self, orig_gate_proj: nn.Linear, mu: torch.Tensor, U: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("weight_fp32", orig_gate_proj.weight.detach().to(torch.float32).clone())
        self.register_buffer("bias_fp32", orig_gate_proj.bias.detach().to(torch.float32).clone())
        self.register_buffer("mu_fp32", mu.detach().to(torch.float32).clone())
        self.register_buffer("U_fp32", U.detach().to(torch.float32).clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            z = F.linear(x.float(), self.weight_fp32, self.bias_fp32)
            mu = self.mu_fp32.view(1, 1, -1)
            dz = z - mu
            proj = (dz @ self.U_fp32) @ self.U_fp32.T
            return mu + proj


def _deterministic_sign(vec: torch.Tensor) -> torch.Tensor:
    """Fix eigenvector sign deterministically so sum(vec) >= 0 (tie-break by largest magnitude entry)."""
    s = float(vec.sum().item())
    if s < -1e-12:
        return -vec
    if abs(s) <= 1e-12:
        idx = int(torch.argmax(vec.abs()).item())
        if float(vec[idx].item()) < 0.0:
            return -vec
    return vec


def build_6dof_ladder_bases(cov_fp64: torch.Tensor, num_heads: int = 6) -> Dict[str, object]:
    """Build exact 4-step progressive relaxation orthonormal bases U1..U4 from FP64 covariance Sigma.

    All four bases have shape [D, num_heads] (here [384, 6]) and satisfy U_m^T U_m = I_6.
    Enforces strict mathematical assertions on orthonormality, zero cross-head leakage (steps 1-3),
    and training variance monotonicity Var(1) <= Var(2) <= Var(3) <= Var(4) <= tr(Sigma).
    """
    cov = cov_fp64.detach().cpu().to(torch.float64)
    cov = 0.5 * (cov + cov.T)
    d = int(cov.shape[0])
    assert cov.shape == (d, d), f"Expected square covariance, got {tuple(cov.shape)}"
    assert d % num_heads == 0, f"Hidden dim {d} not divisible by num_heads {num_heads}"
    head_dim = d // num_heads
    k = num_heads  # fixed 6 dynamic DOFs across all four steps

    # Total variance from full eigendecomposition (clamped at 0 for PSD stability)
    evals_g, evecs_g = torch.linalg.eigh(cov)
    order_g = torch.argsort(evals_g, descending=True)
    evals_g = torch.clamp(evals_g[order_g], min=0.0)
    evecs_g = evecs_g[:, order_g]
    total_var = float(evals_g.sum().item())

    # Step 1: HeadMean_centered (uniform 1/sqrt(head_dim) per head)
    U1 = torch.zeros((d, k), dtype=torch.float64)
    uniform_vec = torch.full((head_dim,), 1.0 / math.sqrt(head_dim), dtype=torch.float64)
    for h in range(num_heads):
        U1[h * head_dim : (h + 1) * head_dim, h] = uniform_vec

    # Step 2 & Step 3: Per-head block eigendecompositions
    U2 = torch.zeros((d, k), dtype=torch.float64)
    all_block_modes: List[Tuple[float, int, int, torch.Tensor]] = []
    per_head_stats: List[Dict[str, object]] = []

    for h in range(num_heads):
        s0, s1 = h * head_dim, (h + 1) * head_dim
        cov_h = 0.5 * (cov[s0:s1, s0:s1] + cov[s0:s1, s0:s1].T)
        ev_h, ec_h = torch.linalg.eigh(cov_h)
        ord_h = torch.argsort(ev_h, descending=True)
        ev_h = torch.clamp(ev_h[ord_h], min=0.0)
        ec_h = ec_h[:, ord_h]

        total_var_h = float(ev_h.sum().item())
        uniform_var_h = float((uniform_vec @ cov_h @ uniform_vec).item())
        top1_var_h = float(ev_h[0].item())
        u_h1 = _deterministic_sign(ec_h[:, 0])
        U2[s0:s1, h] = u_h1

        # Intra-head cancellation & effective rank diagnostics
        abs_cos = float(abs(torch.dot(u_h1, uniform_vec).item()))
        neg_mask = u_h1 < 0.0
        pos_mask = u_h1 > 0.0
        neg_energy_frac = float((u_h1[neg_mask] ** 2).sum().item())
        p_h = (ev_h / max(total_var_h, 1e-12)).numpy()
        p_h_pos = p_h[p_h > 1e-12]
        eff_rank_h = float(math.exp(-float(np.sum(p_h_pos * np.log(p_h_pos))))) if len(p_h_pos) > 0 else 0.0

        per_head_stats.append(
            {
                "head": h + 1,
                "total_var_h": round(total_var_h, 6),
                "head_var_share": round(total_var_h / max(total_var, 1e-12), 4),
                "uniform_var_h": round(uniform_var_h, 6),
                "top1_var_h": round(top1_var_h, 6),
                "uniform_over_top1_var_ratio": round(uniform_var_h / max(top1_var_h, 1e-12), 4),
                "abs_cos_top1_uniform": round(abs_cos, 4),
                "pos_count_top1": int(pos_mask.sum().item()),
                "neg_count_top1": int(neg_mask.sum().item()),
                "neg_energy_frac_top1": round(neg_energy_frac, 4),
                "effective_rank_h": round(eff_rank_h, 3),
            }
        )

        for j in range(head_dim):
            all_block_modes.append((float(ev_h[j].item()), h, j, _deterministic_sign(ec_h[:, j])))

    # Step 3: PerHead_Top6 (globally choose top-k intra-head eigenvectors by eigenvalue; deterministic tie-break)
    all_block_modes.sort(key=lambda item: (-item[0], item[1], item[2]))
    chosen_top6 = all_block_modes[:k]
    U3 = torch.zeros((d, k), dtype=torch.float64)
    rank_alloc = [0 for _ in range(num_heads)]
    chosen_meta = []
    for col_idx, (ev_val, h_idx, intra_j, vec_h) in enumerate(chosen_top6):
        s0, s1 = h_idx * head_dim, (h_idx + 1) * head_dim
        U3[s0:s1, col_idx] = vec_h
        rank_alloc[h_idx] += 1
        chosen_meta.append(
            {
                "col": col_idx + 1,
                "head": h_idx + 1,
                "intra_rank": intra_j + 1,
                "eigenvalue": round(ev_val, 6),
            }
        )

    # Step 4: Global_PCA6
    U4 = torch.stack([_deterministic_sign(evecs_g[:, j]) for j in range(k)], dim=1)

    # Cross-head energy of Global_PCA6 modes
    top6_global_head_info = []
    for j in range(k):
        u_blocks = U4[:, j].view(num_heads, head_dim)
        head_energy = (u_blocks ** 2).sum(dim=1).numpy()
        head_energy = head_energy / max(float(head_energy.sum()), 1e-12)
        entropy = -float(np.sum(head_energy * np.log(np.clip(head_energy, 1e-12, 1.0))))
        top6_global_head_info.append(
            {
                "mode": j + 1,
                "var_ratio": round(float(evals_g[j].item() / max(total_var, 1e-12)), 4),
                "effective_heads_out_of_6": round(float(math.exp(entropy)), 3),
                "max_single_head_energy": round(float(head_energy.max()), 4),
                "per_head_energy": [round(float(v), 3) for v in head_energy],
            }
        )

    # ---- Hard Mathematical Assertions ----
    eye_k = torch.eye(k, dtype=torch.float64)
    eye_k32 = torch.eye(k, dtype=torch.float32)
    bases = {
        "step1_head_centered": U1,
        "step2_per_head_1d": U2,
        "step3_per_head_top6": U3,
        "step4_global_pca6": U4,
    }
    captured_vars: Dict[str, float] = {}
    for name, U in bases.items():
        ortho_err64 = float((U.T @ U - eye_k).abs().max().item())
        assert ortho_err64 < 1e-11, f"FP64 orthonormality failed for {name}: err={ortho_err64}"
        U32 = U.to(torch.float32)
        ortho_err32 = float((U32.T @ U32 - eye_k32).abs().max().item())
        assert ortho_err32 < 1e-6, f"FP32 orthonormality failed for {name}: err={ortho_err32}"

        if name != "step4_global_pca6":
            # Verify strictly ZERO cross-head mixing: each column lives inside exactly 1 head block
            for col in range(k):
                blk_e = (U[:, col].view(num_heads, head_dim) ** 2).sum(dim=1)
                n_active = int((blk_e > 1e-11).sum().item())
                assert n_active == 1 and abs(float(blk_e.max().item()) - 1.0) < 1e-11, (
                    f"Cross-head leakage detected in {name} col={col}: blk_e={blk_e.tolist()}"
                )

        captured_vars[name] = float(torch.trace(U.T @ cov @ U).item())

    v1 = captured_vars["step1_head_centered"]
    v2 = captured_vars["step2_per_head_1d"]
    v3 = captured_vars["step3_per_head_top6"]
    v4 = captured_vars["step4_global_pca6"]

    assert sum(rank_alloc) == k, f"Rank allocation sum mismatch: {rank_alloc}"
    assert v1 <= v2 + 1e-9, f"Variance monotonicity violated (step1 > step2): {v1} > {v2}"
    assert v2 <= v3 + 1e-9, f"Variance monotonicity violated (step2 > step3): {v2} > {v3}"
    assert v3 <= v4 + 1e-9, f"Variance monotonicity violated (step3 > step4): {v3} > {v4}"
    assert v4 <= total_var + 1e-7, f"Captured variance exceeds total_var: {v4} > {total_var}"

    return {
        "bases_fp32": {name: U.to(torch.float32) for name, U in bases.items()},
        "total_var": round(total_var, 6),
        "captured_var": {name: round(val, 6) for name, val in captured_vars.items()},
        "captured_var_ratio": {name: round(val / max(total_var, 1e-12), 4) for name, val in captured_vars.items()},
        "per_head_rank_allocation_step3": rank_alloc,
        "step3_chosen_modes": chosen_meta,
        "per_head_stats": per_head_stats,
        "step4_global_head_spanning": top6_global_head_info,
    }


@torch.no_grad()
def fit_presigmoid_gate_cov_strict_fp32(
    model_d: Dinov2SegModel,
    train_records: Sequence[Dict[str, str]],
    device: torch.device,
    batch_size: int = 16,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Dict[int, Dict[str, object]]:
    """Compute exact train_inner mean mu and covariance Sigma with strict IEEE FP32 gate scoring."""
    assert not torch.backends.cuda.matmul.allow_tf32, "TF32 must be disabled during strict FP32 gate fitting"
    m_fit = copy.deepcopy(model_d).to(device).eval()
    n_layers = len(m_fit.backbone.encoder.layer)
    d = m_fit.hidden_size

    raw_gates: List[StrictFP32RawGate] = []
    for l_idx in range(n_layers):
        orig_gp = m_fit.backbone.encoder.layer[l_idx].attention.gate_proj
        rg = StrictFP32RawGate(orig_gp, record_moments=True).to(device)
        m_fit.backbone.encoder.layer[l_idx].attention.gate_proj = rg
        raw_gates.append(rg)

    ds = CenterCropTrainDataset(train_records, crop_size=448)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))

    for imgs in tqdm(loader, desc="Fit strict-FP32 gate cov (train_inner)", leave=False):
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            _ = m_fit(imgs)

    layer_stats: Dict[int, Dict[str, object]] = {}
    for l_idx in range(n_layers):
        rg = raw_gates[l_idx]
        n = rg.token_count
        assert n > 0 and rg.sum_z is not None and rg.sum_zz is not None
        mu64 = rg.sum_z / float(n)
        cov64 = (rg.sum_zz / float(n)) - torch.outer(mu64, mu64)
        cov64 = 0.5 * (cov64 + cov64.T)
        ladder = build_6dof_ladder_bases(cov64, num_heads=6)
        layer_stats[l_idx] = {
            "num_tokens": n,
            "mu_fp32": mu64.cpu().to(torch.float32),
            "cov_fp64": cov64.cpu(),
            **ladder,
        }

    return layer_stats


@torch.no_grad()
def verify_step1_and_fp32_sanity(
    model_d: Dinov2SegModel,
    layer_stats: Dict[int, Dict[str, object]],
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    """Verify: (1) U1 projection == explicit HeadMean(z - mu) in FP32 (<1e-6),
    (2) StrictFP32SubspaceGate under outer BF16 autocast is bit-exact vs autocast-off FP32,
    (3) Measure full-12L logits delta between original BF16-gate D and strict-FP32-gate D.
    """
    assert not torch.backends.cuda.matmul.allow_tf32
    torch.manual_seed(2026)
    x_tok = torch.randn(2, 32, model_d.hidden_size, device=device, dtype=amp_dtype)

    max_u1_vs_headmean = 0.0
    max_autocast_vs_noamp = 0.0
    for l_idx in range(len(model_d.backbone.encoder.layer)):
        orig_gp = model_d.backbone.encoder.layer[l_idx].attention.gate_proj
        mu = layer_stats[l_idx]["mu_fp32"].to(device)
        U1 = layer_stats[l_idx]["bases_fp32"]["step1_head_centered"].to(device)
        U4 = layer_stats[l_idx]["bases_fp32"]["step4_global_pca6"].to(device)

        g1 = StrictFP32SubspaceGate(orig_gp, mu=mu, U=U1).to(device)
        g4 = StrictFP32SubspaceGate(orig_gp, mu=mu, U=U4).to(device)

        # Explicit FP32 HeadMean reference
        z_ref = F.linear(x_tok.float(), orig_gp.weight.detach().float(), orig_gp.bias.detach().float())
        dz_ref = z_ref - mu.view(1, 1, -1)
        dz_h = dz_ref.view(2, 32, 6, 64)
        hm_ref = mu.view(1, 1, -1) + dz_h.mean(dim=-1, keepdim=True).expand_as(dz_h).reshape_as(z_ref)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out_g1_amp = g1(x_tok)
            out_g4_amp = g4(x_tok)

        out_g4_noamp = g4(x_tok)

        max_u1_vs_headmean = max(max_u1_vs_headmean, float((out_g1_amp - hm_ref).abs().max().item()))
        max_autocast_vs_noamp = max(max_autocast_vs_noamp, float((out_g4_amp - out_g4_noamp).abs().max().item()))

    assert max_u1_vs_headmean < 1e-5, f"U1 vs HeadMean mismatch: {max_u1_vs_headmean}"
    assert max_autocast_vs_noamp == 0.0, f"Autocast leaked into StrictFP32SubspaceGate: diff={max_autocast_vs_noamp}"

    # Check 12-layer logits difference between original BF16 gate D and StrictFP32RawGate D
    m_fp32g = copy.deepcopy(model_d).to(device).eval()
    for l_idx in range(len(m_fp32g.backbone.encoder.layer)):
        orig_gp = m_fp32g.backbone.encoder.layer[l_idx].attention.gate_proj
        m_fp32g.backbone.encoder.layer[l_idx].attention.gate_proj = StrictFP32RawGate(orig_gp, record_moments=False).to(device)

    torch.manual_seed(2026)
    x_img = torch.randn(2, 3, 448, 448, device=device, dtype=torch.float32)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        logits_orig = model_d(x_img).float()
        logits_fp32g = m_fp32g(x_img).float()
    diff_12l = (logits_orig - logits_fp32g).abs()

    return {
        "max_u1_vs_explicit_headmean_fp32": max_u1_vs_headmean,
        "max_autocast_vs_noamp_strict_fp32": max_autocast_vs_noamp,
        "d_orig_vs_d_fp32gate_12L_max_abs_diff": float(diff_12l.max().item()),
        "d_orig_vs_d_fp32gate_12L_mean_abs_diff": float(diff_12l.mean().item()),
    }


def evaluate_ladder_for_seed(
    seed: int,
    run_b_dir: Path,
    run_d_dir: Path,
    train_records: Sequence[Dict[str, str]],
    val_records: Sequence[Dict[str, str]],
    out_dir: Path,
    device: torch.device,
) -> dict:
    print(f"\n================ 6-DOF PROGRESSIVE RELAXATION LADDER (seed={seed}) ================")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    model_d, ckpt_d = load_trained_model(run_d_dir, preset="D", seed=seed, device=device, lora_rank=8, lora_alpha=16.0)
    assert ckpt_d["epoch"] == 50, f"Expected Ep 50 checkpoint for D seed={seed}, got Ep {ckpt_d['epoch']}"

    t0 = time.perf_counter()
    layer_stats = fit_presigmoid_gate_cov_strict_fp32(
        model_d, train_records, device=device, batch_size=16, amp_dtype=amp_dtype
    )
    fit_sec = time.perf_counter() - t0
    print(f"  Fitted strict-FP32 gate covariances on {len(train_records)} train_inner tiles in {fit_sec:.1f}s")

    sanity = verify_step1_and_fp32_sanity(model_d, layer_stats, device=device, amp_dtype=amp_dtype)
    print(f"  Sanity PASS: {sanity}")

    # Load saved Ep 50 B and D tile payloads for paired reference comparisons
    pb, ids_b = load_tile_payload(run_b_dir, "final_val_inner_tile_cms.npz")
    pd, ids_d = load_tile_payload(run_d_dir, "final_val_inner_tile_cms.npz")
    assert ids_b == ids_d

    seed_out = out_dir / f"seed{seed}"
    seed_out.mkdir(parents=True, exist_ok=True)

    # Export exact FP32 mu & orthonormal bases U1..U4 for full auditability
    basis_export = {}
    for l_idx, st in layer_stats.items():
        basis_export[f"L{l_idx + 1:02d}"] = {
            "mu_fp32": st["mu_fp32"],
            "U1_head_centered": st["bases_fp32"]["step1_head_centered"],
            "U2_per_head_1d": st["bases_fp32"]["step2_per_head_1d"],
            "U3_per_head_top6": st["bases_fp32"]["step3_per_head_top6"],
            "U4_global_pca6": st["bases_fp32"]["step4_global_pca6"],
            "per_head_rank_allocation_step3": st["per_head_rank_allocation_step3"],
        }
    torch.save(basis_export, seed_out / f"ladder_6dof_bases_seed{seed}.pt")

    step_names = [
        "step1_head_centered",
        "step2_per_head_1d",
        "step3_per_head_top6",
        "step4_global_pca6",
    ]
    payloads: Dict[str, Dict[str, np.ndarray]] = {"B": pb, "D": pd}
    summaries: Dict[str, dict] = {"B": _summarize_point(pb), "D": _summarize_point(pd)}
    eval_sec_map: Dict[str, float] = {}

    for sname in step_names:
        m = copy.deepcopy(model_d).to(device).eval()
        for l_idx in range(len(m.backbone.encoder.layer)):
            st = layer_stats[l_idx]
            mu = st["mu_fp32"].to(device)
            U = st["bases_fp32"][sname].to(device)
            orig_gp = m.backbone.encoder.layer[l_idx].attention.gate_proj
            m.backbone.encoder.layer[l_idx].attention.gate_proj = StrictFP32SubspaceGate(orig_gp, mu=mu, U=U).to(device)

        t_ev = time.perf_counter()
        summ, payload = evaluate_tiles(
            m, list(val_records), device, window_size=448, stride=288, tol_px=2, amp_dtype=amp_dtype
        )
        ev_sec = time.perf_counter() - t_ev
        assert payload["tile_ids"].tolist() == ids_d
        np.savez_compressed(seed_out / f"{sname}_val_inner_tiles.npz", **payload)
        payloads[sname] = payload
        summaries[sname] = _summarize_point(payload)
        eval_sec_map[sname] = round(ev_sec, 1)
        print(
            f"  [{sname:22s}] mIoU={summ['mIoU']:.2f} | road={summ['road_IoU']:.2f} | "
            f"BF1={summ['boundary_F1']:.2f} | {ev_sec:.1f}s"
        )

    paired = {
        "STEP2_minus_STEP1_perhead1d_minus_headmean": paired_diff_bootstrap(
            payloads["step2_per_head_1d"], payloads["step1_head_centered"], n_boot=2000, seed=12345
        ),
        "STEP3_minus_STEP2_perheadtop6_minus_perhead1d": paired_diff_bootstrap(
            payloads["step3_per_head_top6"], payloads["step2_per_head_1d"], n_boot=2000, seed=12345
        ),
        "STEP4_minus_STEP3_globalpca6_minus_perheadtop6": paired_diff_bootstrap(
            payloads["step4_global_pca6"], payloads["step3_per_head_top6"], n_boot=2000, seed=12345
        ),
        "TOTAL_STEP4_minus_STEP1_globalpca6_minus_headmean": paired_diff_bootstrap(
            payloads["step4_global_pca6"], payloads["step1_head_centered"], n_boot=2000, seed=12345
        ),
        "STEP4_minus_STEP2_globalpca6_minus_perhead1d": paired_diff_bootstrap(
            payloads["step4_global_pca6"], payloads["step2_per_head_1d"], n_boot=2000, seed=12345
        ),
        "STEP2_minus_D": paired_diff_bootstrap(payloads["step2_per_head_1d"], payloads["D"], n_boot=2000, seed=12345),
        "STEP3_minus_D": paired_diff_bootstrap(payloads["step3_per_head_top6"], payloads["D"], n_boot=2000, seed=12345),
        "STEP4_minus_D": paired_diff_bootstrap(payloads["step4_global_pca6"], payloads["D"], n_boot=2000, seed=12345),
        "STEP2_minus_B": paired_diff_bootstrap(payloads["step2_per_head_1d"], payloads["B"], n_boot=2000, seed=12345),
        "STEP3_minus_B": paired_diff_bootstrap(payloads["step3_per_head_top6"], payloads["B"], n_boot=2000, seed=12345),
        "STEP4_minus_B": paired_diff_bootstrap(payloads["step4_global_pca6"], payloads["B"], n_boot=2000, seed=12345),
    }

    # Layer-level & aggregated variance / intra-head cancellation / head-allocation summary
    layer_summary = {}
    all_u_over_t1 = []
    all_abs_cos = []
    all_neg_energy = []
    var_ratios_by_step = {s: [] for s in step_names}
    alloc_matrix = []

    for l_idx, st in layer_stats.items():
        layer_summary[f"L{l_idx + 1:02d}"] = {
            "num_tokens": st["num_tokens"],
            "total_var": st["total_var"],
            "captured_var": st["captured_var"],
            "captured_var_ratio": st["captured_var_ratio"],
            "per_head_rank_allocation_step3": st["per_head_rank_allocation_step3"],
            "step3_chosen_modes": st["step3_chosen_modes"],
            "per_head_stats": st["per_head_stats"],
            "step4_global_head_spanning": st["step4_global_head_spanning"],
        }
        alloc_matrix.append(st["per_head_rank_allocation_step3"])
        for s in step_names:
            var_ratios_by_step[s].append(st["captured_var_ratio"][s])
        for hs in st["per_head_stats"]:
            all_u_over_t1.append(hs["uniform_over_top1_var_ratio"])
            all_abs_cos.append(hs["abs_cos_top1_uniform"])
            all_neg_energy.append(hs["neg_energy_frac_top1"])

    agg_stats = {
        "mean_captured_var_ratio_12L": {s: round(float(np.mean(vals)), 4) for s, vals in var_ratios_by_step.items()},
        "intra_head_uniform_over_top1_var_ratio_72heads": {
            "mean": round(float(np.mean(all_u_over_t1)), 4),
            "median": round(float(np.median(all_u_over_t1)), 4),
            "min": round(float(np.min(all_u_over_t1)), 4),
            "max": round(float(np.max(all_u_over_t1)), 4),
        },
        "intra_head_abs_cos_top1_uniform_72heads": {
            "mean": round(float(np.mean(all_abs_cos)), 4),
            "median": round(float(np.median(all_abs_cos)), 4),
        },
        "intra_head_neg_energy_frac_top1_72heads": {
            "mean": round(float(np.mean(all_neg_energy)), 4),
            "median": round(float(np.median(all_neg_energy)), 4),
        },
        "step3_alloc_non_uniform_layers_out_of_12": int(
            sum(1 for row in alloc_matrix if row != [1, 1, 1, 1, 1, 1])
        ),
        "step3_max_dims_to_single_head": int(max(max(row) for row in alloc_matrix)),
        "step3_zero_dim_heads_total_out_of_72": int(sum(1 for row in alloc_matrix for v in row if v == 0)),
        "step3_alloc_by_layer": {f"L{i + 1:02d}": row for i, row in enumerate(alloc_matrix)},
    }

    report = {
        "seed": seed,
        "checkpoint_epoch": int(ckpt_d["epoch"]),
        "num_train_inner_tiles_fit": len(train_records),
        "num_val_inner_tiles_eval": len(val_records),
        "official_val_locked_untouched": True,
        "precision_audit": {
            "gate_fit_and_eval_dtype": "strict_ieee_fp32",
            "autocast_disabled_inside_gate": True,
            "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "backbone_eval_amp_dtype": str(amp_dtype),
        },
        "fit_seconds": round(fit_sec, 1),
        "eval_seconds": eval_sec_map,
        "sanity_checks": sanity,
        "point_metrics": summaries,
        "paired_comparisons": paired,
        "aggregate_mechanism_stats": agg_stats,
        "layer_summary": layer_summary,
    }
    (seed_out / f"ladder_6dof_seed{seed}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def evaluate_preregistered_decision(results_by_seed: Dict[str, dict]) -> dict:
    """Apply the pre-registered 0.25 BF1 / 0.30 Road&mIoU decision rule transparently.

    Strictly separates:
      1. `statistical_decision`: requires 95% CI upper bound <= 0.25 BF1 on BOTH seeds
         (and no consistent Road/mIoU drop > 0.30) to declare practical equivalence within tolerance,
         plus requires STEP3_minus_STEP2 95% CI > 0 on both seeds to attribute gains to uneven head allocation.
      2. `heuristic_point_ordering`: point-estimate-only scheduling hint (explicitly non-confirmatory).
    """
    s42 = results_by_seed["seed42"]["paired_comparisons"]
    s1024 = results_by_seed["seed1024"]["paired_comparisons"]

    def _triplet(key: str) -> dict:
        return {
            "seed42": {
                "BF1": s42[key]["boundary_F1"],
                "Road": s42[key]["road_IoU"],
                "mIoU": s42[key]["overall_mIoU"],
            },
            "seed1024": {
                "BF1": s1024[key]["boundary_F1"],
                "Road": s1024[key]["road_IoU"],
                "mIoU": s1024[key]["overall_mIoU"],
            },
        }

    d42_3m2 = s42["STEP3_minus_STEP2_perheadtop6_minus_perhead1d"]
    d1024_3m2 = s1024["STEP3_minus_STEP2_perheadtop6_minus_perhead1d"]
    d42_4m2 = s42["STEP4_minus_STEP2_globalpca6_minus_perhead1d"]
    d1024_4m2 = s1024["STEP4_minus_STEP2_globalpca6_minus_perhead1d"]
    d42_4m3 = s42["STEP4_minus_STEP3_globalpca6_minus_perheadtop6"]
    d1024_4m3 = s1024["STEP4_minus_STEP3_globalpca6_minus_perheadtop6"]

    def _ci_within_tol(d42_entry: dict, d1024_entry: dict) -> bool:
        # Equivalence within 0.25 BF1 requires the 95% CI UPPER bound <= 0.25 on both seeds
        bf1_ok = (d42_entry["boundary_F1"]["ci95_high"] <= 0.25) and (d1024_entry["boundary_F1"]["ci95_high"] <= 0.25)
        road_no_drop = not (d42_entry["road_IoU"]["point"] > 0.30 and d1024_entry["road_IoU"]["point"] > 0.30)
        miou_no_drop = not (d42_entry["overall_mIoU"]["point"] > 0.30 and d1024_entry["overall_mIoU"]["point"] > 0.30)
        return bool(bf1_ok and road_no_drop and miou_no_drop)

    def _point_within_tol(d42_entry: dict, d1024_entry: dict) -> bool:
        bf1_ok = (d42_entry["boundary_F1"]["point"] <= 0.25) and (d1024_entry["boundary_F1"]["point"] <= 0.25)
        road_no_drop = not (d42_entry["road_IoU"]["point"] > 0.30 and d1024_entry["road_IoU"]["point"] > 0.30)
        miou_no_drop = not (d42_entry["overall_mIoU"]["point"] > 0.30 and d1024_entry["overall_mIoU"]["point"] > 0.30)
        return bool(bf1_ok and road_no_drop and miou_no_drop)

    uneven_alloc_helped = (
        d42_3m2["boundary_F1"]["ci95_low"] > 0.0 and d1024_3m2["boundary_F1"]["ci95_low"] > 0.0
    )
    cross_head_clear = (
        d42_4m3["boundary_F1"]["point"] > 0.25
        and d1024_4m3["boundary_F1"]["point"] > 0.25
        and d42_4m3["boundary_F1"]["ci95_low"] > 0.0
        and d1024_4m3["boundary_F1"]["ci95_low"] > 0.0
    )

    if _ci_within_tol(d42_4m2, d1024_4m2):
        branch = "BRANCH_A_D_HEAD_DIR_CONFIRMED"
        summary = "95% CI upper bound of (Global PCA-6 minus PerHead_1D) <= 0.25 BF1 on both seeds without consistent Road/mIoU drop; prioritize D_HEAD_DIR (384->6 + per-head 6x64 + 384 bias) alongside D_MODE."
    elif _ci_within_tol(d42_4m3, d1024_4m3) and uneven_alloc_helped:
        branch = "BRANCH_B_UNEQUAL_HEAD_ALLOC_CONFIRMED"
        summary = "Step 3 strictly beats Step 2 (95% CI > 0 on both seeds) AND 95% CI upper bound of (Global PCA-6 minus PerHead_Top6) <= 0.25 BF1 on both seeds; uneven per-head allocation is the primary driver beyond PerHead_1D."
    elif cross_head_clear:
        branch = "BRANCH_C_GLOBAL_CROSS_HEAD_D_MODE_CONFIRMED"
        summary = "Global PCA-6 exceeds PerHead_Top6 by > 0.25 BF1 with 95% CI > 0 on both seeds; prioritize end-to-end global D_MODE_k6 and D_MODE_k16."
    else:
        branch = "BRANCH_D_INCONCLUSIVE_MANUAL_REVIEW"
        summary = "95% CIs do not conclusively establish equivalence within 0.25 BF1 or cross-seed superiority > 0.25 BF1; inspect full CI tables manually before locking the lightweight architecture."

    if _point_within_tol(d42_4m2, d1024_4m2):
        heuristic = "HEURISTIC_POINT_A_D_HEAD_DIR"
    elif _point_within_tol(d42_4m3, d1024_4m3) and (
        d42_3m2["boundary_F1"]["point"] > 0.0 and d1024_3m2["boundary_F1"]["point"] > 0.0
    ):
        heuristic = "HEURISTIC_POINT_B_UNEQUAL_HEAD_ALLOC"
    elif d42_4m3["boundary_F1"]["point"] > 0.25 and d1024_4m3["boundary_F1"]["point"] > 0.25:
        heuristic = "HEURISTIC_POINT_C_GLOBAL_D_MODE"
    else:
        heuristic = "HEURISTIC_POINT_MIXED"

    return {
        "thresholds": {"max_bf1_ci95_high_for_equivalence": 0.25, "max_consistent_road_or_miou_gap": 0.30},
        "recommended_branch": branch,
        "interpretation": summary,
        "heuristic_point_hint_non_confirmatory": heuristic,
        "key_comparisons": {
            "STEP2_minus_STEP1": _triplet("STEP2_minus_STEP1_perhead1d_minus_headmean"),
            "STEP3_minus_STEP2": _triplet("STEP3_minus_STEP2_perheadtop6_minus_perhead1d"),
            "STEP4_minus_STEP3": _triplet("STEP4_minus_STEP3_globalpca6_minus_perheadtop6"),
            "TOTAL_STEP4_minus_STEP1": _triplet("TOTAL_STEP4_minus_STEP1_globalpca6_minus_headmean"),
            "STEP4_minus_STEP2": _triplet("STEP4_minus_STEP2_globalpca6_minus_perhead1d"),
        },
    }


def main() -> None:
    from attn_rs_lab.paths import DEFAULT_DATA_ROOT, DEFAULT_LOGS_DIR, DEFAULT_RUNS_DIR, DEFAULT_SPLIT_FILE

    parser = argparse.ArgumentParser(
        description="Run 4-step progressive relaxation 6-DOF gate diagnostic in strict IEEE FP32."
    )
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--split-path", type=str, default=str(DEFAULT_SPLIT_FILE))
    parser.add_argument("--runs-dir", type=str, default=str(DEFAULT_RUNS_DIR))
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_LOGS_DIR / "diagnostics_6dof_ladder_v1"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1024])
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into an existing non-empty out-dir")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    existing_items = [p.name for p in out_dir.iterdir() if p.name != "run.log"] if out_dir.exists() else []
    if existing_items and not args.overwrite:
        raise FileExistsError(
            f"Output directory {out_dir} already contains artifacts ({existing_items[:5]}). "
            "Pass --overwrite or use a new --out-dir."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")

    splits = create_or_load_splits(
        data_root=Path(args.data_root),
        split_file=Path(args.split_path),
        split_seed=42,
        val_ratio=0.15,
    )
    train_records = splits["train_inner"]
    val_records = splits["val_inner"]
    print(
        f"Loaded splits strictly: train_inner={len(train_records)}, val_inner={len(val_records)} "
        f"(official_val_locked={len(splits['official_val_locked'])} UNTOUCHED)"
    )

    runs_dir = Path(args.runs_dir)
    seed_dirs = {
        42: {
            "B": runs_dir / "pilot_seed42_ep50_v1" / "B_seed42_r8_b3.0",
            "D": runs_dir / "pilot_seed42_ep50_v1" / "D_seed42_r8_b3.0",
        },
        1024: {
            "B": runs_dir / "pilot_seed1024_ep50_v1" / "B_seed1024_r8_b3.0",
            "D": runs_dir / "pilot_seed1024_ep50_v1" / "D_seed1024_r8_b3.0",
        },
    }

    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    results: Dict[str, dict] = {}
    t_all = time.perf_counter()
    try:
        for seed in args.seeds:
            if seed not in seed_dirs:
                raise ValueError(f"Unsupported seed={seed}; known seeds: {sorted(seed_dirs.keys())}")
            results[f"seed{seed}"] = evaluate_ladder_for_seed(
                seed=seed,
                run_b_dir=seed_dirs[seed]["B"],
                run_d_dir=seed_dirs[seed]["D"],
                train_records=train_records,
                val_records=val_records,
                out_dir=out_dir,
                device=device,
            )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    summary = {
        "total_minutes": round((time.perf_counter() - t_all) / 60.0, 2),
        "seeds_completed": list(args.seeds),
        "results": results,
    }
    if "seed42" in results and "seed1024" in results:
        summary["preregistered_decision"] = evaluate_preregistered_decision(results)

    summary_path = out_dir / "ladder_6dof_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== ALL 6-DOF LADDER DIAGNOSTICS COMPLETE in {summary['total_minutes']:.1f} min ===")
    print(f"Summary saved to: {summary_path}")
    if "preregistered_decision" in summary:
        dec = summary["preregistered_decision"]
        print(f"Pre-registered decision: {dec['recommended_branch']} -> {dec['interpretation']}")


if __name__ == "__main__":
    main()
