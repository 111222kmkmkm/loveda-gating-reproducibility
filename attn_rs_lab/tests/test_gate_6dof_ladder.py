"""Unit tests for the 4-step progressive relaxation 6-DOF strict IEEE FP32 gate diagnostic."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.scripts.diagnose_gate_6dof_ladder import (
    StrictFP32RawGate,
    StrictFP32SubspaceGate,
    build_6dof_ladder_bases,
    evaluate_preregistered_decision,
)


def test_push_pull_cancellation_case() -> None:
    """When each head modulates via a zero-mean push-pull vector, uniform head-mean captures 0 variance."""
    d, h, hd = 384, 6, 64
    cov = torch.zeros((d, d), dtype=torch.float64)
    v_pp = torch.cat([torch.ones(hd // 2), -torch.ones(hd // 2)]).to(torch.float64)
    v_pp = v_pp / v_pp.norm()
    for i in range(h):
        s0, s1 = i * hd, (i + 1) * hd
        cov[s0:s1, s0:s1] = (10.0 - i) * torch.outer(v_pp, v_pp)

    out = build_6dof_ladder_bases(cov, num_heads=h)
    cv = out["captured_var"]
    assert cv["step1_head_centered"] < 1e-10
    assert abs(cv["step2_per_head_1d"] - sum(10.0 - i for i in range(h))) < 1e-6
    assert abs(cv["step3_per_head_top6"] - cv["step2_per_head_1d"]) < 1e-6
    assert abs(cv["step4_global_pca6"] - cv["step3_per_head_top6"]) < 1e-6
    for hs in out["per_head_stats"]:
        assert hs["uniform_over_top1_var_ratio"] == 0.0
        assert hs["abs_cos_top1_uniform"] == 0.0
        assert abs(hs["neg_energy_frac_top1"] - 0.5) < 1e-4


def test_uneven_head_allocation_case() -> None:
    """Head 0 has 4 strong intra-head modes, Head 1 has 2, Heads 2-5 have 0 -> Step 3 strictly beats Step 2 and matches Step 4."""
    d, h, hd = 384, 6, 64
    torch.manual_seed(7)
    q0, _ = torch.linalg.qr(torch.randn(hd, 4, dtype=torch.float64))
    q1, _ = torch.linalg.qr(torch.randn(hd, 2, dtype=torch.float64))
    cov = torch.zeros((d, d), dtype=torch.float64)
    cov[0:hd, 0:hd] = q0 @ torch.diag(torch.tensor([20.0, 15.0, 10.0, 8.0], dtype=torch.float64)) @ q0.T
    cov[hd : 2 * hd, hd : 2 * hd] = q1 @ torch.diag(torch.tensor([12.0, 9.0], dtype=torch.float64)) @ q1.T

    out = build_6dof_ladder_bases(cov, num_heads=h)
    assert out["per_head_rank_allocation_step3"] == [4, 2, 0, 0, 0, 0]
    cv = out["captured_var"]
    assert abs(cv["step2_per_head_1d"] - (20.0 + 12.0)) < 1e-5
    assert abs(cv["step3_per_head_top6"] - (20.0 + 15.0 + 10.0 + 8.0 + 12.0 + 9.0)) < 1e-5
    assert abs(cv["step4_global_pca6"] - cv["step3_per_head_top6"]) < 1e-5
    assert cv["step3_per_head_top6"] > cv["step2_per_head_1d"] + 30.0


def test_cross_head_shared_mode_case() -> None:
    """Strongly coupled cross-head rank-6 signal with uneven head gain yields strict V1 < V2 < V3 < V4."""
    d, h = 384, 6
    torch.manual_seed(42)
    B = torch.randn(d, 6, dtype=torch.float64)
    # Give Head 0 larger amplitude and Head 5 smaller amplitude so Step 3 allocates >1 dim to Head 0 & 0 to Head 5,
    # while cross-head correlations remain strong enough for Step 4 to strictly beat Step 3.
    B[0:64, :] *= 2.0
    B[5 * 64 : 6 * 64, :] *= 0.35
    cov = B @ torch.diag(torch.tensor([30.0, 22.0, 18.0, 14.0, 11.0, 8.0], dtype=torch.float64)) @ B.T
    cov += 0.2 * torch.eye(d, dtype=torch.float64)

    out = build_6dof_ladder_bases(cov, num_heads=h)
    cv = out["captured_var"]
    assert cv["step1_head_centered"] < cv["step2_per_head_1d"]
    assert cv["step2_per_head_1d"] < cv["step3_per_head_top6"]
    assert cv["step3_per_head_top6"] < cv["step4_global_pca6"]
    mean_heff = sum(m["effective_heads_out_of_6"] for m in out["step4_global_head_spanning"]) / 6.0
    assert mean_heff > 3.0, f"Expected cross-head modes, got mean_heff={mean_heff}"


def test_strict_fp32_subspace_and_raw_gate() -> None:
    """Verify U1 == explicit HeadMean, autocast isolation is bit-exact, and StrictFP32RawGate records exact moments."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(123)
        d = 384
        orig = nn.Linear(d, d, bias=True).to(device=device, dtype=torch.float32)
        x_in = torch.randn(4, 17, d, device=device, dtype=amp_dtype)

        # Record moments via StrictFP32RawGate under outer autocast
        rg = StrictFP32RawGate(orig, record_moments=True).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            z_rg = rg(x_in)

        z_ref = F.linear(x_in.float(), orig.weight.detach().float(), orig.bias.detach().float())
        assert float((z_rg - z_ref).abs().max().item()) == 0.0

        z_ref64 = z_ref.reshape(-1, d).to(torch.float64)
        mu_ref = z_ref64.mean(dim=0)
        cov_ref = ((z_ref64 - mu_ref).T @ (z_ref64 - mu_ref)) / float(z_ref64.shape[0])

        mu_rg = rg.sum_z / float(rg.token_count)
        cov_rg = (rg.sum_zz / float(rg.token_count)) - torch.outer(mu_rg, mu_rg)
        assert float((mu_rg - mu_ref).abs().max().item()) < 1e-12
        assert float((cov_rg - cov_ref).abs().max().item()) < 1e-11

        ladder = build_6dof_ladder_bases(cov_rg.cpu(), num_heads=6)
        mu32 = mu_rg.to(torch.float32).to(device)
        U1 = ladder["bases_fp32"]["step1_head_centered"].to(device)
        U4 = ladder["bases_fp32"]["step4_global_pca6"].to(device)

        g1 = StrictFP32SubspaceGate(orig, mu=mu32, U=U1).to(device)
        g4 = StrictFP32SubspaceGate(orig, mu=mu32, U=U4).to(device)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out1_amp = g1(x_in)
            out4_amp = g4(x_in)
        out4_noamp = g4(x_in)

        # Bit-exact autocast isolation
        assert float((out4_amp - out4_noamp).abs().max().item()) == 0.0

        # Exact equivalence of U1 projection vs explicit HeadMean(z - mu)
        dz = z_ref - mu32.view(1, 1, -1)
        dz_h = dz.view(4, 17, 6, 64)
        hm_ref = mu32.view(1, 1, -1) + dz_h.mean(dim=-1, keepdim=True).expand_as(dz_h).reshape_as(z_ref)
        diff_hm = float((out1_amp - hm_ref).abs().max().item())
        assert diff_hm < 1e-5, f"U1 vs HeadMean diff too large: {diff_hm}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def test_preregistered_decision_branches() -> None:
    def _mk_pair(bf1: float, low: float, high: float, road: float = 0.0, miou: float = 0.0) -> dict:
        return {
            "boundary_F1": {"point": bf1, "ci95_low": low, "ci95_high": high},
            "road_IoU": {"point": road, "ci95_low": road - 0.5, "ci95_high": road + 0.5},
            "overall_mIoU": {"point": miou, "ci95_low": miou - 0.5, "ci95_high": miou + 0.5},
        }

    def _mk_results(
        d3m2: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
        d4m2: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
        d4m3: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
    ) -> dict:
        out = {}
        for s_idx, sname in enumerate(("seed42", "seed1024")):
            out[sname] = {
                "paired_comparisons": {
                    "STEP2_minus_STEP1_perhead1d_minus_headmean": _mk_pair(1.2, 0.9, 1.5),
                    "STEP3_minus_STEP2_perheadtop6_minus_perhead1d": _mk_pair(*d3m2[s_idx]),
                    "STEP4_minus_STEP3_globalpca6_minus_perheadtop6": _mk_pair(*d4m3[s_idx]),
                    "TOTAL_STEP4_minus_STEP1_globalpca6_minus_headmean": _mk_pair(1.8, 1.4, 2.2),
                    "STEP4_minus_STEP2_globalpca6_minus_perhead1d": _mk_pair(*d4m2[s_idx]),
                }
            }
        return out

    # Branch A confirmed only when 95% CI UPPER bound <= 0.25 on both seeds
    res_a = evaluate_preregistered_decision(
        _mk_results(((0.05, -0.10, 0.20), (0.05, -0.10, 0.20)), ((0.05, -0.10, 0.20), (0.08, -0.08, 0.24)), ((0.00, -0.15, 0.15), (0.03, -0.12, 0.18)))
    )
    assert res_a["recommended_branch"] == "BRANCH_A_D_HEAD_DIR_CONFIRMED"

    # Wide-CI counterexample: point = +0.20 but CI = [-0.80, +1.20] -> MUST be INCONCLUSIVE, NOT Branch A!
    res_wide = evaluate_preregistered_decision(
        _mk_results(((0.10, -0.20, 0.40), (0.10, -0.20, 0.40)), ((0.20, -0.80, 1.20), (0.20, -0.80, 1.20)), ((0.10, -0.50, 0.70), (0.10, -0.50, 0.70)))
    )
    assert res_wide["recommended_branch"] == "BRANCH_D_INCONCLUSIVE_MANUAL_REVIEW"
    assert res_wide["heuristic_point_hint_non_confirmatory"] == "HEURISTIC_POINT_A_D_HEAD_DIR"

    # Branch B requires BOTH (Step4 - Step3 CI_high <= 0.25) AND (Step3 - Step2 CI_low > 0) on both seeds
    res_b = evaluate_preregistered_decision(
        _mk_results(((0.55, 0.25, 0.85), (0.60, 0.30, 0.90)), ((0.60, 0.30, 0.90), (0.65, 0.35, 0.95)), ((0.05, -0.10, 0.20), (0.05, -0.10, 0.22)))
    )
    assert res_b["recommended_branch"] == "BRANCH_B_UNEQUAL_HEAD_ALLOC_CONFIRMED"

    # Branch B rejected if Step3 - Step2 is NOT reliably > 0
    res_b_fail = evaluate_preregistered_decision(
        _mk_results(((0.15, -0.15, 0.45), (0.10, -0.20, 0.40)), ((0.20, -0.10, 0.50), (0.20, -0.10, 0.50)), ((0.05, -0.10, 0.20), (0.05, -0.10, 0.22)))
    )
    assert res_b_fail["recommended_branch"] == "BRANCH_D_INCONCLUSIVE_MANUAL_REVIEW"

    # Branch C confirmed when Step4 - Step3 > 0.25 AND CI_low > 0 on both seeds
    res_c = evaluate_preregistered_decision(
        _mk_results(((0.30, 0.05, 0.55), (0.35, 0.10, 0.60)), ((0.90, 0.60, 1.20), (1.05, 0.75, 1.35)), ((0.60, 0.35, 0.85), (0.70, 0.45, 0.95)))
    )
    assert res_c["recommended_branch"] == "BRANCH_C_GLOBAL_CROSS_HEAD_D_MODE_CONFIRMED"


def test_main_entry_smoke() -> None:
    """Smoke-test real main() CLI entry point including real split loading and TF32 restoration."""
    import json
    import tempfile
    from unittest import mock

    from attn_rs_lab.scripts import diagnose_gate_6dof_ladder as mod

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    seen_seeds = []

    def _fake_eval(seed, run_b_dir, run_d_dir, train_records, val_records, out_dir, device):
        assert not torch.backends.cuda.matmul.allow_tf32, "TF32 must be disabled inside main()"
        assert len(train_records) == 2144, f"Expected 2144 train_inner tiles, got {len(train_records)}"
        assert len(val_records) == 378, f"Expected 378 val_inner tiles, got {len(val_records)}"
        assert run_b_dir.is_dir() and run_d_dir.is_dir()
        seen_seeds.append(seed)
        dummy_pair = {
            "boundary_F1": {"point": 0.60, "ci95_low": 0.35, "ci95_high": 0.85},
            "road_IoU": {"point": 0.50, "ci95_low": 0.10, "ci95_high": 0.90},
            "overall_mIoU": {"point": 0.40, "ci95_low": 0.05, "ci95_high": 0.75},
        }
        return {
            "seed": seed,
            "paired_comparisons": {
                "STEP2_minus_STEP1_perhead1d_minus_headmean": dummy_pair,
                "STEP3_minus_STEP2_perheadtop6_minus_perhead1d": dummy_pair,
                "STEP4_minus_STEP3_globalpca6_minus_perheadtop6": dummy_pair,
                "TOTAL_STEP4_minus_STEP1_globalpca6_minus_headmean": dummy_pair,
                "STEP4_minus_STEP2_globalpca6_minus_perhead1d": dummy_pair,
            },
        }

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir) / "smoke_out"
        with (
            mock.patch.object(mod, "evaluate_ladder_for_seed", side_effect=_fake_eval),
            mock.patch.object(sys, "argv", ["diagnose_gate_6dof_ladder.py", "--out-dir", str(out_dir), "--seeds", "42", "1024"]),
        ):
            mod.main()
        summary_file = out_dir / "ladder_6dof_summary.json"
        assert summary_file.is_file()
        data = json.loads(summary_file.read_text(encoding="utf-8"))
        assert seen_seeds == [42, 1024]
        assert data["preregistered_decision"]["recommended_branch"] == "BRANCH_C_GLOBAL_CROSS_HEAD_D_MODE_CONFIRMED"

    assert torch.backends.cuda.matmul.allow_tf32 == prev_tf32, "TF32 flag was not restored after main()"


if __name__ == "__main__":
    test_push_pull_cancellation_case()
    test_uneven_head_allocation_case()
    test_cross_head_shared_mode_case()
    test_strict_fp32_subspace_and_raw_gate()
    test_preregistered_decision_branches()
    test_main_entry_smoke()
    print("ALL 6 GATE 6-DOF LADDER UNIT & ENTRY SMOKE TESTS PASSED!")
