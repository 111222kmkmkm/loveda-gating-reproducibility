"""Unit and CLI entry smoke tests for the C vs D static-mean (k=0) gate reliance diagnostic."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.scripts import diagnose_c_vs_d_gate_reliance as mod


def test_strict_fp32_moments_and_static_gate() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(77)
        d = 384
        orig = nn.Linear(d, d, bias=True).to(device=device, dtype=torch.float32)
        x = torch.randn(3, 19, d, device=device, dtype=amp_dtype)

        tracker = mod.StrictFP32GateMoments(orig, patch_start=1).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            z_out = tracker(x)

        z_ref = F.linear(x.float(), orig.weight.detach().float(), orig.bias.detach().float())
        assert float((z_out - z_ref).abs().max().item()) == 0.0

        stats = tracker.finalize_stats()
        z64_all = z_ref.reshape(-1, d).to(torch.float64)
        zp64 = z_ref[:, 1:, :].to(torch.float64)  # spatial patches only (exclude CLS at index 0)
        gp64 = torch.sigmoid(zp64)

        assert float((stats["mu_z_fp32"].to(torch.float64) - z64_all.mean(dim=0).cpu()).abs().max().item()) < 1e-6
        # Law of Total Variance check against direct patch-level total variance
        direct_total_var_z = float(zp64.reshape(-1, d).var(dim=0, unbiased=False).mean().item())
        direct_total_var_g = float(gp64.reshape(-1, d).var(dim=0, unbiased=False).mean().item())
        assert abs(stats["within_image_spatial_var_z"] + stats["between_image_var_z"] - stats["total_patch_var_z"]) < 2e-6
        assert abs(stats["total_patch_var_z"] - direct_total_var_z) < 2e-5
        assert abs(stats["total_patch_var_sigmoid"] - direct_total_var_g) < 2e-5

        # Counterexample (Finding #3): two completely spatially uniform images (+1 and -1) with huge CLS outliers (+99, -99)
        # MUST yield within_image_spatial_var_z == 0.0 and between_image_var_z == 1.0!
        id_linear = nn.Linear(d, d, bias=True).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            id_linear.weight.copy_(torch.eye(d, device=device, dtype=torch.float32))
            id_linear.bias.zero_()
        flat_x = torch.ones(2, 17, d, device=device, dtype=torch.float32)
        flat_x[1, :, :] = -1.0
        flat_x[0, 0, :] = 99.0   # CLS outlier image 0
        flat_x[1, 0, :] = -99.0  # CLS outlier image 1
        tr_flat = mod.StrictFP32GateMoments(id_linear, patch_start=1).to(device)
        _ = tr_flat(flat_x)
        st_flat = tr_flat.finalize_stats()
        assert st_flat["within_image_spatial_var_z"] == 0.0, f"Expected 0 within-image var, got {st_flat}"
        assert abs(st_flat["between_image_var_z"] - 1.0) < 1e-6, f"Expected 1.0 between-image var, got {st_flat}"
        assert abs(st_flat["total_patch_var_z"] - 1.0) < 1e-6
        assert st_flat["within_image_spatial_var_sigmoid"] == 0.0

        static_gate = mod.StrictFP32StaticMeanGate(stats["mu_z_fp32"]).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            s_out = static_gate(x)
        assert s_out.dtype == torch.float32
        assert float(s_out.std(dim=(0, 1)).max().item()) == 0.0
        assert float((s_out[0, 0] - stats["mu_z_fp32"].to(device)).abs().max().item()) == 0.0
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def test_paired_reliance_did_sign_and_math() -> None:
    """Verify `(D - D_k0) - (C - C_k0)` has the exact sign: positive when D drops MORE than C."""
    n_tiles = 20
    tile_ids = np.array([f"tile_{i}" for i in range(n_tiles)])
    domains = np.array(["Urban" if i % 2 == 0 else "Rural" for i in range(n_tiles)])

    def _mk_payload(diag_scale: float, tp_bf1: float) -> dict:
        cms = np.zeros((n_tiles, 7, 7), dtype=np.int64)
        for i in range(n_tiles):
            for c in range(7):
                cms[i, c, c] = int(1000 * diag_scale)
                cms[i, c, (c + 1) % 7] = int(1000 * (1.0 - diag_scale))
        pm = np.full((n_tiles, 7), int(100 * tp_bf1), dtype=np.int64)
        pt = np.full((n_tiles, 7), 100, dtype=np.int64)
        gm = np.full((n_tiles, 7), int(100 * tp_bf1), dtype=np.int64)
        gt = np.full((n_tiles, 7), 100, dtype=np.int64)
        return {
            "tile_ids": tile_ids,
            "tile_domains": domains,
            "tile_cms": cms,
            "tile_pred_matched": pm,
            "tile_pred_total": pt,
            "tile_gt_matched": gm,
            "tile_gt_total": gt,
        }

    # D drops heavily: BF1 0.50 -> 0.30 (drop = +20.0 pp), while C drops mildly: 0.50 -> 0.45 (drop = +5.0 pp)
    # Expected DiD = (D - D_k0) - (C - C_k0) = +20.0 - +5.0 = +15.0 pp!
    p_d = _mk_payload(0.80, 0.50)
    p_d_k0 = _mk_payload(0.60, 0.30)
    p_c = _mk_payload(0.80, 0.50)
    p_c_k0 = _mk_payload(0.75, 0.45)

    res = mod.paired_reliance_did_bootstrap(p_d, p_d_k0, p_c, p_c_k0, n_boot=100, seed=42)
    assert abs(res["D_minus_D_k0_BF1_road_mIoU"]["boundary_F1"]["point"] - 20.0) < 1e-6
    assert abs(res["C_minus_C_k0_BF1_road_mIoU"]["boundary_F1"]["point"] - 5.0) < 1e-6
    assert abs(res["DiD_D_drop_minus_C_drop"]["boundary_F1"]["point"] - 15.0) < 1e-6
    assert res["DiD_D_drop_minus_C_drop"]["overall_mIoU"]["point"] > 0.0


def test_main_entry_smoke() -> None:
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    seen_seeds = []

    def _fake_run(seed, run_c_dir, run_d_dir, train_records, val_records, out_dir, device):
        assert not torch.backends.cuda.matmul.allow_tf32
        assert len(train_records) == 2144 and len(val_records) == 378
        assert run_c_dir.is_dir() and run_d_dir.is_dir()
        seen_seeds.append(seed)
        return {"seed": seed, "ok": True}

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir) / "smoke_c_vs_d"
        with (
            mock.patch.object(mod, "run_c_vs_d_for_seed", side_effect=_fake_run),
            mock.patch.object(sys, "argv", ["diagnose_c_vs_d_gate_reliance.py", "--out-dir", str(out_dir), "--seeds", "42", "1024"]),
        ):
            mod.main()
        summ = json.loads((out_dir / "c_vs_d_reliance_summary.json").read_text(encoding="utf-8"))
        assert seen_seeds == [42, 1024]
        assert summ["seeds_completed"] == [42, 1024]
    assert torch.backends.cuda.matmul.allow_tf32 == prev_tf32


if __name__ == "__main__":
    test_strict_fp32_moments_and_static_gate()
    test_paired_reliance_did_sign_and_math()
    test_main_entry_smoke()
    print("ALL 3 C-VS-D RELIANCE DIAGNOSTIC TESTS PASSED!")
