"""Pre-training verification & unit tests for D_MODE_k6 and D_MODE_k16 global bottleneck gates.

Verifies:
  1. Native init hash invariance: D_MODE_k6 & D_MODE_k16 share bit-exact seg_head_init_hash
     and lora_init_hash with B, D, and D_HEAD.
  2. Step-0 exact forward equivalence: D_MODE_k6 and D_MODE_k16 match full gate D to 0.0 max abs diff.
  3. Exact parameter audit breakdown (gate_dynamic_trainable, gate_static_bias_trainable,
     gate_trainable, lora_trainable, backbone_trainable_params, trainable_params) and optimizer grouping.
  4. Two-step finite non-zero gradient flow across ALL trainable tensors (Step 1: up.weight/up.bias/lora_B/head;
     Step 2: down.weight & lora_A also receive finite non-zero gradients; all frozen backbone weights stay None).
  5. Config & CLI guards: gate_rank<=0 rejected for D_MODE; gate_rank!=0 rejected for non-D_MODE presets.
  6. Pre-registered selection logic: Tier 1 tie-break favors k=6, k=16 wins only on strictly higher tier,
     wide-CI statistical claim separated from nomination, and below-threshold cleanly returns NONE.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.eval_d_mode_paired import evaluate_d_mode_candidate, select_d_mode_for_replication
from attn_rs_lab.models.seg_model import Dinov2SegModel, preset_config


def test_config_guards() -> None:
    try:
        preset_config("D_MODE", gate_rank=0)
        raise AssertionError("Expected ValueError for D_MODE with gate_rank=0")
    except ValueError:
        pass

    try:
        preset_config("D_MODE", gate_rank=-4)
        raise AssertionError("Expected ValueError for D_MODE with gate_rank=-4")
    except ValueError:
        pass


def test_init_hashes_step0_params_and_2step_gradients() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    m_b = Dinov2SegModel(preset_config("B", lora_rank=8, lora_alpha=16.0, head_init_seed=42, lora_init_seed=42)).to(device).eval()
    m_d = Dinov2SegModel(preset_config("D", lora_rank=8, lora_alpha=16.0, gate_init_bias=3.0, head_init_seed=42, lora_init_seed=42)).to(device).eval()
    m_dh = Dinov2SegModel(preset_config("D_HEAD", lora_rank=8, lora_alpha=16.0, gate_init_bias=3.0, head_init_seed=42, lora_init_seed=42)).to(device).eval()
    m_k6 = Dinov2SegModel(preset_config("D_MODE", lora_rank=8, lora_alpha=16.0, gate_init_bias=3.0, gate_rank=6, head_init_seed=42, lora_init_seed=42)).to(device).eval()
    m_k16 = Dinov2SegModel(preset_config("D_MODE", lora_rank=8, lora_alpha=16.0, gate_init_bias=3.0, gate_rank=16, head_init_seed=42, lora_init_seed=42)).to(device).eval()

    # 1. Exact init hash invariance across B / D / D_HEAD / D_MODE_k6 / D_MODE_k16
    assert m_k6.head_weight_hash() == m_b.head_weight_hash() == m_d.head_weight_hash() == m_dh.head_weight_hash()
    assert m_k16.head_weight_hash() == m_b.head_weight_hash()
    assert m_k6.lora_weight_hash() == m_b.lora_weight_hash() == m_d.lora_weight_hash() == m_dh.lora_weight_hash()
    assert m_k16.lora_weight_hash() == m_b.lora_weight_hash()
    assert m_k6.gate_weight_hash() != m_k16.gate_weight_hash()
    assert m_k6.gate_weight_hash() != "none"

    # Re-instantiating D_MODE_k6 with same seed yields identical gate_weight_hash (deterministic gate_down init)
    m_k6_dup = Dinov2SegModel(preset_config("D_MODE", lora_rank=8, lora_alpha=16.0, gate_init_bias=3.0, gate_rank=6, head_init_seed=42, lora_init_seed=42))
    assert m_k6_dup.gate_weight_hash() == m_k6.gate_weight_hash()
    # Different layers must have distinct down.weight initializations
    w_l0 = m_k6.backbone.encoder.layer[0].attention.gate_proj.down.weight.detach().cpu()
    w_l1 = m_k6.backbone.encoder.layer[1].attention.gate_proj.down.weight.detach().cpu()
    assert not torch.allclose(w_l0, w_l1), "Layer 0 and Layer 1 gate_down.weight must not be identical!"
    del m_k6_dup

    # 2. Exact Step-0 forward equivalence to full gate D
    torch.manual_seed(999)
    x = torch.randn(2, 3, 224, 224, device=device, dtype=torch.float32)
    with torch.no_grad():
        out_d = m_d(x)
        out_k6 = m_k6(x)
        out_k16 = m_k16(x)
    assert float((out_k6 - out_d).abs().max().item()) == 0.0, "D_MODE_k6 Step-0 output != D!"
    assert float((out_k16 - out_d).abs().max().item()) == 0.0, "D_MODE_k16 Step-0 output != D!"

    # 3. Exact parameter audit counts & optimizer grouping
    a6 = m_k6.audit_parameters()
    assert a6["lora_trainable"] == 294_912
    assert a6["gate_dynamic_trainable"] == 55_296
    assert a6["gate_static_bias_trainable"] == 4_608
    assert a6["gate_trainable"] == 59_904
    assert a6["backbone_trainable_params"] == 354_816
    assert a6["adapter_trainable_params"] == 354_816
    assert a6["head_trainable"] == 1_352_311
    assert a6["trainable_params"] == 1_707_127
    assert a6["backbone_base_trainable"] == 0

    a16 = m_k16.audit_parameters()
    assert a16["lora_trainable"] == 294_912
    assert a16["gate_dynamic_trainable"] == 147_456
    assert a16["gate_static_bias_trainable"] == 4_608
    assert a16["gate_trainable"] == 152_064
    assert a16["backbone_trainable_params"] == 446_976
    assert a16["adapter_trainable_params"] == 446_976
    assert a16["head_trainable"] == 1_352_311
    assert a16["trainable_params"] == 1_799_287
    assert a16["backbone_base_trainable"] == 0

    # Optimizer grouping check (every trainable param appears exactly once; gate down/up weights decay, up.bias no_decay)
    for model_obj, expected_n in ((m_k6, a6["trainable_params"]), (m_k16, a16["trainable_params"])):
        pgs = model_obj.parameter_groups(backbone_lr=5e-5, head_lr=5e-4, adapter_lr=5e-4, weight_decay=0.01)
        by_name = {g["name"]: g for g in pgs}
        assert "adapter_decay" in by_name and "adapter_no_decay" in by_name
        assert "backbone_decay" not in by_name and "backbone_no_decay" not in by_name
        grouped_ids = [id(p) for g in pgs for p in g["params"]]
        assert len(grouped_ids) == len(set(grouped_ids)), "Duplicate parameter in optimizer groups!"
        assert sum(p.numel() for g in pgs for p in g["params"]) == expected_n
        decay_ids = {id(p) for p in by_name["adapter_decay"]["params"]}
        nodecay_ids = {id(p) for p in by_name["adapter_no_decay"]["params"]}
        gp0 = model_obj.backbone.encoder.layer[0].attention.gate_proj
        assert id(gp0.down.weight) in decay_ids
        assert id(gp0.up.weight) in decay_ids
        assert id(gp0.up.bias) in nodecay_ids

    del m_b, m_d, m_dh

    # 4. Two-step gradient flow verification on both D_MODE_k6 and D_MODE_k16
    y = torch.randint(0, 7, (2, 224, 224), device=device)
    for tag, model_obj in (("D_MODE_k6", m_k6), ("D_MODE_k16", m_k16)):
        model_obj.train()
        opt = torch.optim.AdamW(model_obj.parameter_groups(5e-5, 5e-4, 5e-4, 0.01))
        for step in (1, 2):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model_obj(x), y)
            assert torch.isfinite(loss), f"{tag} non-finite loss at step {step}"
            loss.backward()

            # Frozen params must ALWAYS have grad is None
            for pname, p in model_obj.named_parameters():
                if not p.requires_grad:
                    assert p.grad is None, f"{tag} frozen param {pname} got grad!"
                elif step == 2:
                    assert p.grad is not None, f"{tag} trainable param {pname} missing grad at step 2!"
                    assert torch.isfinite(p.grad).all(), f"{tag} non-finite grad on {pname} at step 2!"
                    assert float(p.grad.abs().max().item()) > 0.0, f"{tag} zero grad on {pname} at step 2!"
            opt.step()

    print("PASS: init hashes, Step-0 exact equivalence, parameter/optimizer audit, and 2-step gradient flow!")


def test_preregistered_selection_rules() -> None:
    def _mk(bf1: tuple, road: tuple = (0.2, -0.2, 0.6), miou: tuple = (0.2, -0.2, 0.6)) -> dict:
        return {
            "boundary_F1": {"point": bf1[0], "ci95_low": bf1[1], "ci95_high": bf1[2]},
            "road_IoU": {"point": road[0], "ci95_low": road[1], "ci95_high": road[2]},
            "overall_mIoU": {"point": miou[0], "ci95_low": miou[1], "ci95_high": miou[2]},
        }

    # Case 1: Both reach Tier 1 -> tie-break selects lighter D_MODE_k6
    e6 = evaluate_d_mode_candidate("D_MODE_k6", _mk((0.55, 0.25, 0.85)), _mk((0.16, -0.05, 0.35), (0.10, -0.20, 0.40), (0.05, -0.25, 0.35)))
    e16 = evaluate_d_mode_candidate("D_MODE_k16", _mk((0.60, 0.32, 0.88)), _mk((0.11, -0.08, 0.24), (0.05, -0.15, 0.25), (0.04, -0.18, 0.26)))
    sel1 = select_d_mode_for_replication(e6, e16)
    assert sel1["selected_for_seed1024_replication"] == "D_MODE_k6"
    # Wide CI on k6 gap-to-D (ci95_high=0.35 > 0.25) -> nomination is Tier 1, but strict CI equivalence is False!
    assert e6["nomination_tier"] == 1 and not e6["statistical_claims"]["strict_bf1_loss_vs_d_within_025_ci95_high"]
    # Tight CI on k16 -> strict CI equivalence is True!
    assert e16["statistical_claims"]["strict_all_three_within_tol_vs_d_ci95_high"]
    assert e16["statistical_claims"]["strict_bf1_gain_over_b_exceeds_030_ci95_low"]

    # Case 2: k6 is Tier 2, k16 is Tier 1 -> selects D_MODE_k16
    e6_t2 = evaluate_d_mode_candidate("D_MODE_k6", _mk((0.35, 0.05, 0.65)), _mk((0.36, 0.10, 0.62)))
    sel2 = select_d_mode_for_replication(e6_t2, e16)
    assert e6_t2["nomination_tier"] == 2
    assert sel2["selected_for_seed1024_replication"] == "D_MODE_k16"

    # Case 3: Neither reaches Tier 1 or Tier 2 -> NONE_BELOW_REPLICATION_THRESHOLD
    e6_fail = evaluate_d_mode_candidate("D_MODE_k6", _mk((0.18, -0.12, 0.48)), _mk((0.53, 0.25, 0.80)))
    e16_fail = evaluate_d_mode_candidate("D_MODE_k16", _mk((0.35, -0.05, 0.75)), _mk((0.36, 0.05, 0.68)))
    sel3 = select_d_mode_for_replication(e6_fail, e16_fail)
    assert e6_fail["nomination_label"] == "BELOW_REPLICATION_THRESHOLD"
    assert e16_fail["nomination_label"] == "BELOW_REPLICATION_THRESHOLD"
    assert sel3["selected_for_seed1024_replication"] == "NONE_BELOW_REPLICATION_THRESHOLD"

    # Case 4 (P1 counterexample): BF1 beats B by +0.512 and is within 0.20 of D,
    # BUT Road IoU drops 1.60 points vs D -> MUST NOT fall into Tier 2!
    e_guard_fail = evaluate_d_mode_candidate(
        "D_MODE_k6",
        _mk((0.512, 0.20, 0.82), (0.16, -0.50, 0.80), (0.10, -0.30, 0.50)),
        _mk((0.20, 0.00, 0.40), (1.60, 0.80, 2.40), (0.20, -0.20, 0.60)),
    )
    assert e_guard_fail["nomination_tier"] == 3
    assert e_guard_fail["nomination_label"] == "BF1_NEAR_D_GUARDRAIL_FAILED_MANUAL_REVIEW"
    sel4 = select_d_mode_for_replication(e_guard_fail, e16)
    assert sel4["selected_for_seed1024_replication"] == "D_MODE_k16"

    print("PASS: pre-registered selection & statistical claim separation rules (incl. P1 guardrail counterexample)!")


def test_train_cli_and_eval_entry_smoke() -> None:
    """Smoke-test train.py CLI validation, resume mismatch guards, and eval_d_mode_paired.py real CLI entry."""
    import json
    import tempfile
    from unittest import mock

    from attn_rs_lab import eval_d_mode_paired as eval_mod
    from attn_rs_lab import train as train_mod

    # 1. train.py CLI guard: --preset D_MODE --gate-rank 0 MUST fail before model construction
    with mock.patch.object(sys, "argv", ["train.py", "--preset", "D_MODE", "--gate-rank", "0"]):
        try:
            train_mod.main()
            raise AssertionError("Expected ValueError for --preset D_MODE --gate-rank 0")
        except ValueError as e:
            assert "gate-rank" in str(e)

    # 2. train.py CLI guard: --preset D --gate-rank 6 MUST fail
    with mock.patch.object(sys, "argv", ["train.py", "--preset", "D", "--gate-rank", "6"]):
        try:
            train_mod.main()
            raise AssertionError("Expected ValueError for --preset D --gate-rank 6")
        except ValueError as e:
            assert "gate-rank" in str(e)

    # 2b. train.py --resume guard: mismatched gate_rank or gate_init_hash in config_and_audit.json / last_checkpoint.pt MUST fail
    with tempfile.TemporaryDirectory() as tmpdir:
        run_dir = Path(tmpdir) / "D_MODE_resume_test"
        run_dir.mkdir(parents=True, exist_ok=True)
        m_k6_tmp = Dinov2SegModel(preset_config("D_MODE", lora_rank=8, lora_alpha=16.0, gate_init_bias=3.0, gate_rank=6, head_init_seed=42, lora_init_seed=42))
        (run_dir / "config_and_audit.json").write_text(
            json.dumps(
                {
                    "seg_head_init_hash": m_k6_tmp.head_weight_hash(),
                    "lora_init_hash": m_k6_tmp.lora_weight_hash(),
                    "gate_init_hash": m_k6_tmp.gate_weight_hash(),
                }
            ),
            encoding="utf-8",
        )
        with mock.patch.object(
            sys,
            "argv",
            [
                "train.py",
                "--preset", "D_MODE",
                "--gate-rank", "16",
                "--seed", "42",
                "--output-dir", str(tmpdir),
                "--run-name", "D_MODE_resume_test",
                "--resume",
            ],
        ):
            try:
                train_mod.main()
                raise AssertionError("Expected ValueError when resuming D_MODE k=6 audit with --gate-rank 16")
            except ValueError as e:
                assert "Resume init hash mismatch" in str(e)

    # 3. Verify eval_d_mode_paired.py REJECTS duplicate / mislabeled run directories (P2 counterexample)
    from attn_rs_lab.paths import DEFAULT_RUNS_DIR

    run_b = DEFAULT_RUNS_DIR / "pilot_seed42_ep50_v1" / "B_seed42_r8_b3.0"
    run_d = DEFAULT_RUNS_DIR / "pilot_seed42_ep50_v1" / "D_seed42_r8_b3.0"
    run_dh = DEFAULT_RUNS_DIR / "controls_seed42_ep50_v1" / "D_HEAD_seed42_r8_b3.0"
    run_bm = DEFAULT_RUNS_DIR / "controls_seed42_ep50_v1" / "B_matched_seed42_r56_a112"
    if not all(p.is_dir() for p in (run_b, run_d, run_dh, run_bm)):
        print("  [SKIP] On-disk Ep-50 runs not present in this checkout; skipping disk-backed P2 counterexample.")
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        out_json = Path(tmpdir) / "smoke_eval.json"
        # 3a. Passing D as both k6 and k16 MUST fail!
        with mock.patch.object(
            sys,
            "argv",
            [
                "eval_d_mode_paired.py",
                "--seed", "42",
                "--run-b", str(run_b),
                "--run-d", str(run_d),
                "--run-d-mode-k6", str(run_d),
                "--run-d-mode-k16", str(run_d),
                "--n-boot", "50",
                "--skip-latency-bench",
                "--out-json", str(out_json),
            ],
        ):
            try:
                eval_mod.main()
                raise AssertionError("Expected ValueError when passing duplicate/mislabeled D dir for k6/k16")
            except ValueError as e:
                assert "Duplicate run directory" in str(e) or "preset mismatch" in str(e)

        # 3b. Valid distinct D_MODE_k6 and D_MODE_k16 mock dirs with proper audit + Ep 50 ckpt MUST pass!
        import shutil

        for grank in (6, 16):
            mdir = Path(tmpdir) / f"mock_k{grank}"
            mdir.mkdir(parents=True, exist_ok=True)
            (mdir / "config_and_audit.json").write_text(
                json.dumps({"args": {"preset": "D_MODE", "seed": 42, "lora_rank": 8, "gate_rank": grank, "epochs": 50}}),
                encoding="utf-8",
            )
            torch.save({"epoch": 50}, mdir / "last_checkpoint.pt")
            shutil.copy2(run_d / "final_val_inner_tile_cms.npz", mdir / "final_val_inner_tile_cms.npz")

        with mock.patch.object(
            sys,
            "argv",
            [
                "eval_d_mode_paired.py",
                "--seed", "42",
                "--expected-epoch", "50",
                "--run-b", str(run_b),
                "--run-d", str(run_d),
                "--run-d-mode-k6", str(Path(tmpdir) / "mock_k6"),
                "--run-d-mode-k16", str(Path(tmpdir) / "mock_k16"),
                "--run-d-head", str(run_dh),
                "--run-b-matched", str(run_bm),
                "--n-boot", "50",
                "--skip-latency-bench",
                "--out-json", str(out_json),
            ],
        ):
            eval_mod.main()
        rep = json.loads(out_json.read_text(encoding="utf-8"))
        assert rep["num_tiles"] == 378
        assert rep["official_val_locked_untouched"] is True
        assert "D_MODE_k6_minus_B" in rep["paired_diffs"]
        assert "D_MODE_k16_minus_D_HEAD" in rep["paired_diffs"]
        assert "D_MODE_k6_minus_B_matched" in rep["paired_diffs"]
        assert rep["preregistered_selection"]["selected_for_seed1024_replication"] == "D_MODE_k6"

        # 3c. Mislabeled gate_rank (swapping mock_k16 into --run-d-mode-k6) MUST fail!
        with mock.patch.object(
            sys,
            "argv",
            [
                "eval_d_mode_paired.py",
                "--seed", "42",
                "--expected-epoch", "50",
                "--run-b", str(run_b),
                "--run-d", str(run_d),
                "--run-d-mode-k6", str(Path(tmpdir) / "mock_k16"),
                "--run-d-mode-k16", str(Path(tmpdir) / "mock_k6"),
                "--n-boot", "50",
                "--skip-latency-bench",
                "--out-json", str(out_json),
            ],
        ):
            try:
                eval_mod.main()
                raise AssertionError("Expected ValueError when swapping k16 into --run-d-mode-k6")
            except ValueError as e:
                assert "gate_rank mismatch" in str(e)

    print("PASS: train.py CLI guards & eval_d_mode_paired.py strict audit + rejection counterexamples!")


if __name__ == "__main__":
    test_config_guards()
    test_init_hashes_step0_params_and_2step_gradients()
    test_preregistered_selection_rules()
    test_train_cli_and_eval_entry_smoke()
    print("ALL D_MODE PRE-TRAINING VERIFICATION TESTS PASSED!")
