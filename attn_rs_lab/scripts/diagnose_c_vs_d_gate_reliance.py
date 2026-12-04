"""Two-seed C vs D dynamic gate reliance diagnostic in strict IEEE FP32 (strictly val_inner; official Val locked).

Measures how strongly trained Full-FT+Gate (C) vs LoRA+Gate (D) rely on input-dependent gating:
  1. Fits each model's own per-layer 384-dim pre-sigmoid mean `mu_M` and per-channel spatial variance
     of pre-sigmoid `z` and post-sigmoid `sigmoid(z)` strictly on `train_inner` (2,144 center crops),
     with strict IEEE FP32 gate scoring (`autocast(enabled=False)`, `allow_tf32=False`).
  2. Replaces every layer's `gate_proj` with `StrictFP32StaticMeanGate(mu_M)` (constant `z_hat = mu_M`,
     zero spatial variation) and evaluates `C_k0` and `D_k0` on `val_inner` (378 tiles).
  3. Computes paired tile-level bootstrap (2,000 resamples on identical 378 tiles):
       - Removal drop `D_minus_D_k0 = D - D_k0` (positive = removing dynamic gate hurts performance)
       - Removal drop `C_minus_C_k0 = C - C_k0`
       - Primary DiD reliance comparison: `(D - D_k0) - (C - C_k0)` on Boundary F1, Road IoU, overall mIoU, Urban/Rural.

NOTE on interpretation:
  Static replacement measures trained-model sensitivity / reliance on input-dependent gating,
  NOT training-time causal origin. Both spatial gate variance and paired `k=0` drops are reported together.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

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
from attn_rs_lab.metrics.segmentation import paired_factorial_bootstrap_full
from attn_rs_lab.models.seg_model import Dinov2SegModel
from attn_rs_lab.scripts.diagnose_gate_and_errors import CenterCropTrainDataset, load_trained_model
from attn_rs_lab.scripts.diagnose_gate_6dof_ladder import StrictFP32RawGate
from attn_rs_lab.train import evaluate_tiles


class StrictFP32GateMoments(nn.Module):
    """Computes pre-sigmoid gate logits in strict IEEE FP32 and accumulates exact FP64 moments:
      1. All-token mean `mu_z` (including CLS/register tokens, matching full forward replacement in StaticMeanGate).
      2. Exact Law-of-Total-Variance decomposition on spatial patch tokens ONLY (`x[:, patch_start:, :]`):
         - within_image_spatial_var = E_img[Var_patch(val)]   (0.0 for spatially uniform images)
         - between_image_var        = Var_img(E_patch[val])   (scene-level shift across images)
         - total_patch_var          = within_image_spatial_var + between_image_var
         for BOTH pre-sigmoid `z` and post-sigmoid `sigmoid(z)`.
    """

    def __init__(self, orig_gate_proj: nn.Linear, patch_start: int = 1) -> None:
        super().__init__()
        self.register_buffer("weight_fp32", orig_gate_proj.weight.detach().to(torch.float32).clone())
        self.register_buffer("bias_fp32", orig_gate_proj.bias.detach().to(torch.float32).clone())
        self.patch_start = int(patch_start)
        d = int(orig_gate_proj.out_features)
        device = orig_gate_proj.weight.device

        # All-token mean for static replacement (exact gate replacement across all sequence tokens)
        self.sum_z_all = torch.zeros(d, dtype=torch.float64, device=device)
        self.token_count_all: int = 0

        # Spatial patch-only Law-of-Total-Variance accumulators (per-image means & per-image variances)
        self.sum_img_mean_z = torch.zeros(d, dtype=torch.float64, device=device)
        self.sum_img_mean_z2 = torch.zeros(d, dtype=torch.float64, device=device)
        self.sum_img_within_var_z = torch.zeros(d, dtype=torch.float64, device=device)

        self.sum_img_mean_g = torch.zeros(d, dtype=torch.float64, device=device)
        self.sum_img_mean_g2 = torch.zeros(d, dtype=torch.float64, device=device)
        self.sum_img_within_var_g = torch.zeros(d, dtype=torch.float64, device=device)

        self.image_count: int = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            z = F.linear(x.float(), self.weight_fp32, self.bias_fp32)
            z64 = z.detach().to(torch.float64)  # [B, N, D]
            self.sum_z_all += z64.reshape(-1, z64.shape[-1]).sum(dim=0)
            self.token_count_all += int(z64.shape[0] * z64.shape[1])

            # Spatial patch tokens ONLY (exclude CLS / register tokens)
            zp = z64[:, self.patch_start :, :]  # [B, N_patch, D]
            gp = torch.sigmoid(zp)

            img_mean_z = zp.mean(dim=1)  # [B, D]
            img_var_z = ((zp - img_mean_z.unsqueeze(1)) ** 2).mean(dim=1)  # [B, D]
            self.sum_img_mean_z += img_mean_z.sum(dim=0)
            self.sum_img_mean_z2 += (img_mean_z * img_mean_z).sum(dim=0)
            self.sum_img_within_var_z += img_var_z.sum(dim=0)

            img_mean_g = gp.mean(dim=1)  # [B, D]
            img_var_g = ((gp - img_mean_g.unsqueeze(1)) ** 2).mean(dim=1)  # [B, D]
            self.sum_img_mean_g += img_mean_g.sum(dim=0)
            self.sum_img_mean_g2 += (img_mean_g * img_mean_g).sum(dim=0)
            self.sum_img_within_var_g += img_var_g.sum(dim=0)

            self.image_count += int(zp.shape[0])
            return z

    def finalize_stats(self) -> Dict[str, object]:
        assert self.token_count_all > 0 and self.image_count > 0
        n_img = float(self.image_count)
        mu_z_all = self.sum_z_all / float(self.token_count_all)

        mean_img_z = self.sum_img_mean_z / n_img
        between_var_z = torch.clamp((self.sum_img_mean_z2 / n_img) - (mean_img_z * mean_img_z), min=0.0)
        within_var_z = torch.clamp(self.sum_img_within_var_z / n_img, min=0.0)
        total_patch_var_z = within_var_z + between_var_z

        mean_img_g = self.sum_img_mean_g / n_img
        between_var_g = torch.clamp((self.sum_img_mean_g2 / n_img) - (mean_img_g * mean_img_g), min=0.0)
        within_var_g = torch.clamp(self.sum_img_within_var_g / n_img, min=0.0)
        total_patch_var_g = within_var_g + between_var_g

        return {
            "num_tokens_all": self.token_count_all,
            "num_images": self.image_count,
            "patch_start": self.patch_start,
            "mu_z_fp32": mu_z_all.cpu().to(torch.float32),
            "within_image_spatial_var_z": round(float(within_var_z.mean().item()), 6),
            "within_image_spatial_std_z": round(float(torch.sqrt(within_var_z).mean().item()), 6),
            "between_image_var_z": round(float(between_var_z.mean().item()), 6),
            "total_patch_var_z": round(float(total_patch_var_z.mean().item()), 6),
            "within_image_spatial_var_sigmoid": round(float(within_var_g.mean().item()), 6),
            "within_image_spatial_std_sigmoid": round(float(torch.sqrt(within_var_g).mean().item()), 6),
            "between_image_var_sigmoid": round(float(between_var_g.mean().item()), 6),
            "total_patch_var_sigmoid": round(float(total_patch_var_g.mean().item()), 6),
            "mean_patch_sigmoid": round(float(mean_img_g.mean().item()), 6),
            "mean_abs_mu_z_shift_from_3": round(float((mu_z_all - 3.0).abs().mean().item()), 6),
        }


class StrictFP32StaticMeanGate(nn.Module):
    """Replaces dynamic gate_proj(x) with constant per-channel static pre-sigmoid mean `mu` in strict IEEE FP32."""

    def __init__(self, mu: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("mu_fp32", mu.detach().to(torch.float32).clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            return self.mu_fp32.view(1, 1, -1).expand(x.shape[0], x.shape[1], -1)


@torch.no_grad()
def fit_gate_channel_stats_strict_fp32(
    model: Dinov2SegModel,
    train_records: Sequence[Dict[str, str]],
    device: torch.device,
    batch_size: int = 16,
    amp_dtype: torch.dtype = torch.bfloat16,
    label: str = "model",
) -> Dict[int, Dict[str, object]]:
    """Compute exact per-layer, per-channel pre-sigmoid mean & spatial variance on `train_inner` in strict IEEE FP32."""
    assert not torch.backends.cuda.matmul.allow_tf32, "TF32 must be disabled during strict FP32 gate stats fitting"
    m_fit = copy.deepcopy(model).to(device).eval()
    n_layers = len(m_fit.backbone.encoder.layer)
    num_register_tokens = int(getattr(m_fit.backbone.config, "num_register_tokens", 0))
    patch_start = 1 + num_register_tokens

    trackers: List[StrictFP32GateMoments] = []
    for l_idx in range(n_layers):
        orig_gp = m_fit.backbone.encoder.layer[l_idx].attention.gate_proj
        tr = StrictFP32GateMoments(orig_gp, patch_start=patch_start).to(device)
        m_fit.backbone.encoder.layer[l_idx].attention.gate_proj = tr
        trackers.append(tr)

    ds = CenterCropTrainDataset(train_records, crop_size=448)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))

    for imgs in tqdm(loader, desc=f"Fit strict-FP32 gate moments ({label})", leave=False):
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            _ = m_fit(imgs)

    layer_stats: Dict[int, Dict[str, object]] = {}
    for l_idx, tr in enumerate(trackers):
        layer_stats[l_idx] = tr.finalize_stats()

    return layer_stats


def paired_reliance_did_bootstrap(
    payload_d: Dict[str, np.ndarray],
    payload_d_k0: Dict[str, np.ndarray],
    payload_c: Dict[str, np.ndarray],
    payload_c_k0: Dict[str, np.ndarray],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Compute paired tile-level bootstrap for `(D - D_k0) - (C - C_k0)` on identical tiles.

    Uses `paired_factorial_bootstrap_full(A=C_k0, B=D_k0, C=C, D=D)`, whose interaction term
    `(D - B) - (C - A)` is algebraically `(D - D_k0) - (C - C_k0)`.
    Positive values indicate that removing dynamic gating degrades D MORE than it degrades C.
    """
    assert payload_d["tile_ids"].tolist() == payload_d_k0["tile_ids"].tolist()
    assert payload_d["tile_ids"].tolist() == payload_c["tile_ids"].tolist()
    assert payload_d["tile_ids"].tolist() == payload_c_k0["tile_ids"].tolist()

    raw = paired_factorial_bootstrap_full(
        data_a=payload_c_k0,
        data_b=payload_d_k0,
        data_c=payload_c,
        data_d=payload_d,
        n_boot=n_boot,
        seed=seed,
    )
    return {
        "D_minus_D_k0_BF1_road_mIoU": paired_diff_bootstrap(payload_d, payload_d_k0, n_boot=n_boot, seed=seed),
        "C_minus_C_k0_BF1_road_mIoU": paired_diff_bootstrap(payload_c, payload_c_k0, n_boot=n_boot, seed=seed),
        "DiD_D_drop_minus_C_drop": {
            "boundary_F1": raw["boundary_F1"]["interaction_DB_minus_CA"],
            "road_IoU": raw["road_IoU"]["interaction_DB_minus_CA"],
            "overall_mIoU": raw["overall_mIoU"]["interaction_DB_minus_CA"],
            "urban_mIoU": raw["urban_mIoU"]["interaction_DB_minus_CA"],
            "rural_mIoU": raw["rural_mIoU"]["interaction_DB_minus_CA"],
        },
    }


def _verify_model_run_audit(run_dir: Path, expected_preset: str, expected_seed: int, expected_epoch: int = 50) -> dict:
    audit = json.loads((run_dir / "config_and_audit.json").read_text(encoding="utf-8"))
    a = audit["args"]
    assert str(a["preset"]) == expected_preset, f"Preset mismatch in {run_dir}: {a['preset']} != {expected_preset}"
    assert int(a["seed"]) == expected_seed, f"Seed mismatch in {run_dir}: {a['seed']} != {expected_seed}"
    assert int(a["epochs"]) == expected_epoch, f"Epochs mismatch in {run_dir}: {a['epochs']} != {expected_epoch}"
    return audit


def run_c_vs_d_for_seed(
    seed: int,
    run_c_dir: Path,
    run_d_dir: Path,
    train_records: Sequence[Dict[str, str]],
    val_records: Sequence[Dict[str, str]],
    out_dir: Path,
    device: torch.device,
) -> dict:
    print(f"\n================ C vs D STATIC-REPLACEMENT RELIANCE (seed={seed}) ================")
    _verify_model_run_audit(run_c_dir, expected_preset="C", expected_seed=seed, expected_epoch=50)
    _verify_model_run_audit(run_d_dir, expected_preset="D", expected_seed=seed, expected_epoch=50)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    pc, ids_c = load_tile_payload(run_c_dir, "final_val_inner_tile_cms.npz")
    pd, ids_d = load_tile_payload(run_d_dir, "final_val_inner_tile_cms.npz")
    assert ids_c == ids_d

    seed_out = out_dir / f"seed{seed}"
    seed_out.mkdir(parents=True, exist_ok=True)

    # Evaluate BOTH dynamic (`StrictFP32RawGate`) and static (`StrictFP32StaticMeanGate`) on the
    # EXACT SAME strict IEEE FP32 gate path (allow_tf32=False, autocast disabled inside gate)
    # so zero BF16-vs-FP32 precision confound enters (D - D_k0) - (C - C_k0).
    dyn_fp32_payloads: Dict[str, Dict[str, np.ndarray]] = {}
    k0_payloads: Dict[str, Dict[str, np.ndarray]] = {}
    spatial_stats_summary: Dict[str, dict] = {}
    timings: Dict[str, float] = {}

    for tag, rdir in (("C", run_c_dir), ("D", run_d_dir)):
        model, ckpt = load_trained_model(rdir, preset=tag, seed=seed, device=device, lora_rank=8, lora_alpha=16.0)
        assert int(ckpt["epoch"]) == 50, f"Expected Ep 50 for {tag} seed={seed}, got {ckpt['epoch']}"

        t0 = time.perf_counter()
        lstats = fit_gate_channel_stats_strict_fp32(
            model, train_records, device=device, batch_size=16, amp_dtype=amp_dtype, label=f"{tag}_s{seed}"
        )
        timings[f"fit_{tag}_sec"] = round(time.perf_counter() - t0, 1)

        # Save fitted static means for auditability
        mu_export = {f"L{l + 1:02d}": st["mu_z_fp32"] for l, st in lstats.items()}
        torch.save(mu_export, seed_out / f"static_mu_{tag}_seed{seed}.pt")

        # 1. Dynamic gate evaluated strictly in IEEE FP32
        m_dyn = copy.deepcopy(model).to(device).eval()
        for l_idx in range(len(m_dyn.backbone.encoder.layer)):
            orig_gp = m_dyn.backbone.encoder.layer[l_idx].attention.gate_proj
            m_dyn.backbone.encoder.layer[l_idx].attention.gate_proj = StrictFP32RawGate(orig_gp, record_moments=False).to(device)
        t_dyn = time.perf_counter()
        summ_dyn, payload_dyn = evaluate_tiles(
            m_dyn, list(val_records), device, window_size=448, stride=288, tol_px=2, amp_dtype=amp_dtype
        )
        timings[f"eval_{tag}_dyn_fp32_sec"] = round(time.perf_counter() - t_dyn, 1)
        assert payload_dyn["tile_ids"].tolist() == ids_d
        np.savez_compressed(seed_out / f"{tag}_dyn_fp32_val_inner_tiles.npz", **payload_dyn)
        dyn_fp32_payloads[tag] = payload_dyn
        del m_dyn

        # 2. Static-mean k=0 gate evaluated on the exact same strict IEEE FP32 path
        m_k0 = copy.deepcopy(model).to(device).eval()
        for l_idx in range(len(m_k0.backbone.encoder.layer)):
            mu_l = lstats[l_idx]["mu_z_fp32"].to(device)
            m_k0.backbone.encoder.layer[l_idx].attention.gate_proj = StrictFP32StaticMeanGate(mu_l).to(device)

        # Verify zero spatial variance on a tiny dummy tensor
        with torch.no_grad():
            dummy = torch.randn(2, 16, m_k0.hidden_size, device=device, dtype=amp_dtype)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                g_out = m_k0.backbone.encoder.layer[0].attention.gate_proj(dummy)
            assert float(g_out.std(dim=(0, 1)).max().item()) == 0.0, "Static gate has non-zero spatial variance!"

        t_ev = time.perf_counter()
        summ, payload = evaluate_tiles(
            m_k0, list(val_records), device, window_size=448, stride=288, tol_px=2, amp_dtype=amp_dtype
        )
        timings[f"eval_{tag}_k0_sec"] = round(time.perf_counter() - t_ev, 1)
        assert payload["tile_ids"].tolist() == ids_d
        np.savez_compressed(seed_out / f"{tag}_k0_static_val_inner_tiles.npz", **payload)
        k0_payloads[tag] = payload
        del m_k0

        layer_clean = {
            f"L{l + 1:02d}": {k: v for k, v in st.items() if k != "mu_z_fp32"}
            for l, st in lstats.items()
        }
        spatial_stats_summary[tag] = {
            "mean_12L_within_image_spatial_std_z": round(float(np.mean([st["within_image_spatial_std_z"] for st in lstats.values()])), 6),
            "mean_12L_within_image_spatial_var_z": round(float(np.mean([st["within_image_spatial_var_z"] for st in lstats.values()])), 6),
            "mean_12L_between_image_var_z": round(float(np.mean([st["between_image_var_z"] for st in lstats.values()])), 6),
            "mean_12L_total_patch_var_z": round(float(np.mean([st["total_patch_var_z"] for st in lstats.values()])), 6),
            "mean_12L_within_image_spatial_std_sigmoid": round(float(np.mean([st["within_image_spatial_std_sigmoid"] for st in lstats.values()])), 6),
            "mean_12L_within_image_spatial_var_sigmoid": round(float(np.mean([st["within_image_spatial_var_sigmoid"] for st in lstats.values()])), 6),
            "mean_12L_between_image_var_sigmoid": round(float(np.mean([st["between_image_var_sigmoid"] for st in lstats.values()])), 6),
            "mean_12L_total_patch_var_sigmoid": round(float(np.mean([st["total_patch_var_sigmoid"] for st in lstats.values()])), 6),
            "mean_12L_patch_sigmoid": round(float(np.mean([st["mean_patch_sigmoid"] for st in lstats.values()])), 6),
            "mean_12L_abs_mu_z_shift_from_3": round(float(np.mean([st["mean_abs_mu_z_shift_from_3"] for st in lstats.values()])), 6),
            "by_layer": layer_clean,
        }
        print(
            f"  [{tag}_dyn_fp32] mIoU={summ_dyn['mIoU']:.2f} | road={summ_dyn['road_IoU']:.2f} | BF1={summ_dyn['boundary_F1']:.2f} | "
            f"[{tag}_k0] mIoU={summ['mIoU']:.2f} | road={summ['road_IoU']:.2f} | BF1={summ['boundary_F1']:.2f} | "
            f"within_img_std(sig)={spatial_stats_summary[tag]['mean_12L_within_image_spatial_std_sigmoid']:.4f}"
        )

    paired = paired_reliance_did_bootstrap(
        payload_d=dyn_fp32_payloads["D"],
        payload_d_k0=k0_payloads["D"],
        payload_c=dyn_fp32_payloads["C"],
        payload_c_k0=k0_payloads["C"],
        n_boot=2000,
        seed=42,
    )

    rep = {
        "seed": seed,
        "checkpoint_epoch": 50,
        "num_train_inner_tiles_fit": len(train_records),
        "num_val_inner_tiles_eval": len(val_records),
        "official_val_locked_untouched": True,
        "precision_audit": {
            "gate_fit_dynamic_and_static_eval_dtype": "strict_ieee_fp32_matched",
            "autocast_disabled_inside_gate": True,
            "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "backbone_eval_amp_dtype": str(amp_dtype),
        },
        "timings_sec": timings,
        "point_metrics": {
            "C_saved_bf16_ref": _summarize_point(pc),
            "C_dyn_fp32": _summarize_point(dyn_fp32_payloads["C"]),
            "C_k0": _summarize_point(k0_payloads["C"]),
            "D_saved_bf16_ref": _summarize_point(pd),
            "D_dyn_fp32": _summarize_point(dyn_fp32_payloads["D"]),
            "D_k0": _summarize_point(k0_payloads["D"]),
        },
        "paired_reliance_strict_fp32_matched": paired,
        "train_inner_gate_spatial_stats": spatial_stats_summary,
    }
    (seed_out / f"c_vs_d_reliance_seed{seed}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> None:
    from attn_rs_lab.paths import DEFAULT_DATA_ROOT, DEFAULT_LOGS_DIR, DEFAULT_RUNS_DIR, DEFAULT_SPLIT_FILE

    parser = argparse.ArgumentParser(description="Two-seed C vs D static-mean (k=0) gate reliance diagnostic.")
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--split-file", type=str, default=str(DEFAULT_SPLIT_FILE))
    parser.add_argument("--runs-dir", type=str, default=str(DEFAULT_RUNS_DIR))
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_LOGS_DIR / "diagnostics_c_vs_d_reliance_v1"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1024])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    existing = [p.name for p in out_dir.iterdir() if p.name != "run.log"] if out_dir.exists() else []
    if existing and not args.overwrite:
        raise FileExistsError(f"Output dir {out_dir} already contains artifacts ({existing[:5]}). Pass --overwrite or new --out-dir.")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = create_or_load_splits(
        data_root=Path(args.data_root),
        split_file=Path(args.split_file),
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
            "C": runs_dir / "pilot_seed42_ep50_v1" / "C_seed42_r8_b3.0",
            "D": runs_dir / "pilot_seed42_ep50_v1" / "D_seed42_r8_b3.0",
        },
        1024: {
            "C": runs_dir / "pilot_seed1024_ep50_v1" / "C_seed1024_r8_b3.0",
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
            results[f"seed{seed}"] = run_c_vs_d_for_seed(
                seed=seed,
                run_c_dir=seed_dirs[seed]["C"],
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
    summary_path = out_dir / "c_vs_d_reliance_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== C vs D RELIANCE DIAGNOSTIC COMPLETE in {summary['total_minutes']:.1f} min ===")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
