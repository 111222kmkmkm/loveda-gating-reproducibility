"""Zero-leakage unit tests for eval_official_val_blind.py (NEVER reads or evaluates any official Val image)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.scripts import eval_official_val_blind as mod


def _make_mock_run(
    base_dir: Path,
    name: str,
    preset: str,
    seed: int = 42,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    gate_rank: int = 0,
    adapter_lr: float = 5e-4,
    head_lr: float = 5e-4,
    epoch: int = 50,
    head_hash: str = "head_abc",
    lora_hash: str = "lora_xyz",
) -> Path:
    rdir = base_dir / name
    rdir.mkdir(parents=True, exist_ok=True)
    audit = {
        "args": {
            "preset": preset,
            "seed": seed,
            "epochs": epoch,
            "batch_size": 8,
            "grad_accum": 2,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "gate_rank": gate_rank,
            "gate_init_bias": 3.0,
            "adapter_lr": adapter_lr,
            "head_lr": head_lr,
        },
        "seg_head_init_hash": head_hash,
        "lora_init_hash": lora_hash,
        "param_audit": {"trainable_params": 1000},
    }
    (rdir / "config_and_audit.json").write_text(json.dumps(audit), encoding="utf-8")
    torch.save(
        {
            "epoch": epoch,
            "batch_size": 8,
            "grad_accum": 2,
            "preset": preset,
            "seed": seed,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "gate_rank": gate_rank,
            "adapter_lr": adapter_lr,
            "head_lr": head_lr,
            "seg_head_init_hash": head_hash,
            "lora_init_hash": lora_hash,
            "model_state_dict": {},
        },
        rdir / "last_checkpoint.pt",
    )
    return rdir


def test_lock_flag_required() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        mpath = Path(tmpdir) / "manifest.json"
        mpath.write_text(json.dumps({"models": []}), encoding="utf-8")
        with mock.patch.object(
            sys, "argv", ["eval_official_val_blind.py", "--manifest", str(mpath), "--out-dir", str(Path(tmpdir) / "out")]
        ):
            try:
                mod.main()
                raise AssertionError("Expected PermissionError without --confirm-final-lock-unlock-official-val")
            except PermissionError as e:
                assert "LOCKED" in str(e)


def test_manifest_audit_rejections() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        t = Path(tmpdir)
        ra = _make_mock_run(t, "A", "A", head_hash="h1", lora_hash="none")
        rb = _make_mock_run(t, "B", "B", head_hash="h1")
        rc = _make_mock_run(t, "C", "C", head_hash="h1", lora_hash="none")
        rd = _make_mock_run(t, "D", "D", head_hash="h1")
        rb_bad_hash = _make_mock_run(t, "B_bad", "B", head_hash="h_OTHER")
        rk6 = _make_mock_run(t, "K6", "D_MODE", gate_rank=6, head_hash="h1")

        # 1. Duplicate run_dir rejected
        try:
            mod.audit_locked_manifest(
                {
                    "models": [
                        {"name": "m1", "role": "A", "run_dir": str(ra), "preset": "A", "seed": 42},
                        {"name": "m2", "role": "C", "run_dir": str(ra), "preset": "A", "seed": 42},
                    ]
                }
            )
            raise AssertionError("Expected ValueError for duplicate run_dir")
        except ValueError as e:
            assert "Duplicate run_dir" in str(e)

        # 2. Cross-model seg_head_init_hash mismatch within same seed rejected
        try:
            mod.audit_locked_manifest(
                {
                    "models": [
                        {"name": "A_s42", "role": "A", "run_dir": str(ra), "preset": "A", "seed": 42},
                        {"name": "B_s42", "role": "B", "run_dir": str(rb_bad_hash), "preset": "B", "seed": 42},
                        {"name": "C_s42", "role": "C", "run_dir": str(rc), "preset": "C", "seed": 42},
                        {"name": "D_s42", "role": "D", "run_dir": str(rd), "preset": "D", "seed": 42},
                    ]
                }
            )
            raise AssertionError("Expected ValueError for seg_head_init_hash mismatch")
        except ValueError as e:
            assert "seg_head_init_hash mismatch" in str(e)

        # 3. Wrong gate_rank rejected
        try:
            mod.audit_locked_manifest(
                {"models": [{"name": "k16", "role": "D_MODE_k16", "run_dir": str(rk6), "preset": "D_MODE", "seed": 42, "gate_rank": 16}]}
            )
            raise AssertionError("Expected ValueError for gate_rank mismatch")
        except ValueError as e:
            assert "gate_rank mismatch" in str(e)

        # 4. Counterexample (Finding #2a): D mislabeled with role="C" (duplicate role C & missing D) MUST fail!
        try:
            mod.audit_locked_manifest(
                {
                    "models": [
                        {"name": "A_s42", "role": "A", "run_dir": str(ra), "preset": "A", "seed": 42},
                        {"name": "B_s42", "role": "B", "run_dir": str(rb), "preset": "B", "seed": 42},
                        {"name": "C_s42", "role": "C", "run_dir": str(rc), "preset": "C", "seed": 42},
                        {"name": "D_s42", "role": "C", "run_dir": str(rd), "preset": "D", "seed": 42},
                    ]
                }
            )
            raise AssertionError("Expected ValueError when D is mislabeled as role='C'")
        except ValueError as e:
            assert "Duplicate role" in str(e) or "requires" in str(e)

        # 5. Counterexample (Finding #2b): incomplete 2x2 factorial (missing D) MUST fail!
        try:
            mod.audit_locked_manifest(
                {
                    "models": [
                        {"name": "A_s42", "role": "A", "run_dir": str(ra), "preset": "A", "seed": 42},
                        {"name": "B_s42", "role": "B", "run_dir": str(rb), "preset": "B", "seed": 42},
                        {"name": "C_s42", "role": "C", "run_dir": str(rc), "preset": "C", "seed": 42},
                    ]
                }
            )
            raise AssertionError("Expected ValueError for incomplete 2x2 factorial roles")
        except ValueError as e:
            assert "Incomplete 2x2 factorial" in str(e)


def _mock_factorial_entries(directory: Path, seed: int) -> list[dict]:
    entries = []
    for role in ("A", "B", "C", "D"):
        name = f"{role}_s{seed}"
        run_dir = _make_mock_run(directory, name, role, seed=seed, head_hash=f"head_{seed}")
        entries.append(dict(name=name, role=role, run_dir=str(run_dir), preset=role,
                            seed=seed, reporting_category="primary_2x2"))
    return entries


def test_missing_required_seed_rejected_before_data_access() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        t = Path(tmpdir)
        path = t / "locked_manifest.json"
        argv = ["eval_official_val_blind.py", "--manifest", str(path), "--out-dir", str(t / "out"),
                "--confirm-final-lock-unlock-official-val"]
        for present, missing in ((42, 1024), (1024, 42)):
            entries = _mock_factorial_entries(t, present)
            path.write_text(json.dumps({"models": entries}), encoding="utf-8")
            with mock.patch.object(sys, "argv", argv), mock.patch.object(mod, "create_or_load_splits") as load_data:
                try:
                    mod.main()
                    raise AssertionError(f"Expected rejection for missing seed {missing}")
                except ValueError as e:
                    assert f"seed={missing}:" in str(e) and "missing=['A', 'B', 'C', 'D']" in str(e)
                load_data.assert_not_called()


def test_end_to_end_mock_blind_pipeline_zero_real_val_touch() -> None:
    """Exercise main() with mocked evaluate_tiles & mocked 1,669-record list (zero real image reads)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        t = Path(tmpdir)
        models = _mock_factorial_entries(t, 42) + _mock_factorial_entries(t, 1024)
        for entry in models:
            if entry["role"] == "D":
                entry["role"] = " D "
        rk16 = _make_mock_run(t, "K16", "D_MODE", gate_rank=16, head_hash="head_42")
        models.append({"name": "D_MODE_k16_s42", "role": "D_MODE_k16", "run_dir": str(rk16),
                       "preset": "D_MODE", "seed": 42, "gate_rank": 16,
                       "reporting_category": "secondary_seed42_unselected"})

        manifest_path = t / "locked_manifest.json"
        manifest_path.write_text(
            json.dumps({"meta": {"note": "synthetic smoke"}, "models": models}),
            encoding="utf-8",
        )

        n_fake = 1669
        fake_splits = {"official_val_locked": [{"id": f"val_{i}"} for i in range(n_fake)]}
        tile_ids = np.array([f"val_{i}" for i in range(n_fake)])
        domains = np.array(["Urban" if i % 2 == 0 else "Rural" for i in range(n_fake)])

        call_idx = {"i": 0}

        def _fake_eval(model, records, **kwargs):
            assert len(records) == 1669
            idx = call_idx["i"]
            call_idx["i"] += 1
            matched_counts = [20, 21, 20, 24, 20, 21, 20, 26, 21]
            cms = np.zeros((n_fake, 7, 7), dtype=np.int64)
            for c in range(7):
                cms[:, c, c] = 700 + idx * 10
                cms[:, c, (c + 1) % 7] = 300 - idx * 10
            pm = np.full((n_fake, 7), matched_counts[idx], dtype=np.int64)
            pt = np.full((n_fake, 7), 100, dtype=np.int64)
            gm = pm.copy()
            gt = np.full((n_fake, 7), 100, dtype=np.int64)
            payload = {
                "tile_ids": tile_ids,
                "tile_domains": domains,
                "tile_cms": cms,
                "tile_pred_matched": pm,
                "tile_pred_total": pt,
                "tile_gt_matched": gm,
                "tile_gt_total": gt,
            }
            summ = {"mIoU": 60.0 + idx, "road_IoU": 55.0 + idx, "boundary_F1": matched_counts[idx], "urban_mIoU": 58.0, "rural_mIoU": 62.0}
            return summ, payload

        # Counterexample (Finding #4): 1669 records with a duplicate tile ID MUST be rejected!
        dup_records = [{"id": f"val_{i}"} for i in range(n_fake - 1)] + [{"id": "val_0"}]
        with (
            mock.patch.object(mod, "create_or_load_splits", return_value={"official_val_locked": dup_records}),
            mock.patch.object(
                sys,
                "argv",
                [
                    "eval_official_val_blind.py",
                    "--manifest", str(manifest_path),
                    "--out-dir", str(t / "dup_out"),
                    "--confirm-final-lock-unlock-official-val",
                ],
            ),
        ):
            try:
                mod.main()
                raise AssertionError("Expected ValueError for duplicate tile IDs in official_val_locked")
            except ValueError as e:
                assert "Duplicate tile IDs" in str(e)

        summ, complete = _fake_eval(None, fake_splits["official_val_locked"])
        call_idx["i"] = 0
        invalid_cases = [
            ("missing_tile", "tile_ids", {key: arr[:-1] for key, arr in complete.items()}),
            ("wrong_order", "tile_ids", {**complete, "tile_ids": tile_ids[::-1]}),
        ]
        for key in complete:
            if key != "tile_ids":
                invalid_cases.append((key, key, {**complete, key: complete[key][:-1]}))
        for case, expected_field, invalid in invalid_cases:
            invalid_dir = t / case
            with (
                mock.patch.object(mod, "create_or_load_splits", return_value=fake_splits),
                mock.patch.object(mod, "_load_model_for_blind_eval"),
                mock.patch.object(mod, "evaluate_tiles", return_value=(summ, invalid)) as evaluate,
                mock.patch.object(sys, "argv", ["eval_official_val_blind.py", "--manifest", str(manifest_path),
                                               "--out-dir", str(invalid_dir), "--confirm-final-lock-unlock-official-val"]),
            ):
                try:
                    mod.main()
                    raise AssertionError(f"Unexpected success for {case}")
                except ValueError as e:
                    assert "A_s42" in str(e) and expected_field in str(e)
                evaluate.assert_called_once()
            assert not list(invalid_dir.glob("*.npz"))
            assert not (invalid_dir / "official_val_blind_summary.json").exists()

        out_dir = t / "blind_out"
        with (
            mock.patch.object(mod, "create_or_load_splits", return_value=fake_splits),
            mock.patch.object(mod, "_load_model_for_blind_eval", return_value=object()),
            mock.patch.object(mod, "evaluate_tiles", side_effect=_fake_eval),
            mock.patch.object(
                sys,
                "argv",
                [
                    "eval_official_val_blind.py",
                    "--manifest", str(manifest_path),
                    "--out-dir", str(out_dir),
                    "--n-boot", "40",
                    "--confirm-final-lock-unlock-official-val",
                ],
            ),
        ):
            mod.main()

        rep = json.loads((out_dir / "official_val_blind_summary.json").read_text(encoding="utf-8"))
        assert rep["num_tiles"] == 1669
        for seed, expected in ((42, 3.0), (1024, 5.0)):
            assert rep["point_metrics"][f"D_s{seed}"]["role"] == "D"
            interaction = rep["paired_comparisons"][f"seed{seed}"]["factorial_2x2"]["boundary_F1"]["interaction_DB_minus_CA"]
            assert abs(interaction["point"] - expected) < 1e-6
        assert rep["point_metrics"]["D_MODE_k16_s42"]["reporting_category"] == "secondary_seed42_unselected"
        assert "D_s42_minus_D_MODE_k16_s42" in rep["paired_comparisons"]["seed42"]["pairwise_vs_B_and_D"]
        # Verify atomic .npz writes left zero .tmp files and read back cleanly
        assert not list(out_dir.glob("*.tmp")), f"Leftover temp files in {out_dir}"
        with np.load(out_dir / "D_s42_official_val_tiles.npz") as z:
            assert z["tile_ids"].shape == (1669,)


def test_audit_passes_on_real_seed42_and_seed1024_metadata() -> None:
    """Verify audit_locked_manifest accepts all real completed Ep-50 runs on disk (ZERO Val image access)."""
    from attn_rs_lab.paths import DEFAULT_RUNS_DIR

    r = DEFAULT_RUNS_DIR
    real_manifest = {
        "models": [
            {"name": "A_s42", "role": "A", "run_dir": str(r / "pilot_seed42_ep50_v1" / "A_seed42_r8_b3.0"), "preset": "A", "seed": 42},
            {"name": "B_s42", "role": "B", "run_dir": str(r / "pilot_seed42_ep50_v1" / "B_seed42_r8_b3.0"), "preset": "B", "seed": 42},
            {"name": "C_s42", "role": "C", "run_dir": str(r / "pilot_seed42_ep50_v1" / "C_seed42_r8_b3.0"), "preset": "C", "seed": 42},
            {"name": "D_s42", "role": "D", "run_dir": str(r / "pilot_seed42_ep50_v1" / "D_seed42_r8_b3.0"), "preset": "D", "seed": 42},
            {"name": "B_matched_s42", "role": "B_matched", "run_dir": str(r / "controls_seed42_ep50_v1" / "B_matched_seed42_r56_a112"), "preset": "B", "seed": 42, "lora_rank": 56, "lora_alpha": 112.0},
            {"name": "D_HEAD_s42", "role": "D_HEAD", "run_dir": str(r / "controls_seed42_ep50_v1" / "D_HEAD_seed42_r8_b3.0"), "preset": "D_HEAD", "seed": 42},
            {"name": "D_MODE_k6_s42", "role": "D_MODE_k6", "run_dir": str(r / "d_mode_seed42_ep50_v1" / "D_MODE_k6_seed42_r8_b3.0"), "preset": "D_MODE", "seed": 42, "gate_rank": 6},
            {"name": "D_MODE_k16_s42", "role": "D_MODE_k16", "run_dir": str(r / "d_mode_seed42_ep50_v1" / "D_MODE_k16_seed42_r8_b3.0"), "preset": "D_MODE", "seed": 42, "gate_rank": 16},
            {"name": "A_s1024", "role": "A", "run_dir": str(r / "pilot_seed1024_ep50_v1" / "A_seed1024_r8_b3.0"), "preset": "A", "seed": 1024},
            {"name": "B_s1024", "role": "B", "run_dir": str(r / "pilot_seed1024_ep50_v1" / "B_seed1024_r8_b3.0"), "preset": "B", "seed": 1024},
            {"name": "C_s1024", "role": "C", "run_dir": str(r / "pilot_seed1024_ep50_v1" / "C_seed1024_r8_b3.0"), "preset": "C", "seed": 1024},
            {"name": "D_s1024", "role": "D", "run_dir": str(r / "pilot_seed1024_ep50_v1" / "D_seed1024_r8_b3.0"), "preset": "D", "seed": 1024},
            {"name": "B_matched_s1024", "role": "B_matched", "run_dir": str(r / "controls_seed1024_ep50_v1" / "B_matched_seed1024_r56_a112"), "preset": "B", "seed": 1024, "lora_rank": 56, "lora_alpha": 112.0},
        ]
    }
    if not all((Path(m["run_dir"]) / "last_checkpoint.pt").is_file() for m in real_manifest["models"]):
        print("  [SKIP] Full Ep-50 checkpoint tree not present in this checkout; skipping on-disk 13-model audit.")
        return
    verified = mod.audit_locked_manifest(real_manifest)
    assert len(verified) == 13


def test_plan_a_15models_completeness_and_lr_binding() -> None:
    """Verify `v1_planA_15models` rejects missing 15th item and rejects wrong adapter_lr on B_matched_alr* roles."""
    from attn_rs_lab.paths import DEFAULT_MANIFEST_FILE

    # 1. Removing the 15th entry while keeping version='v1_planA_15models' MUST fail!
    if DEFAULT_MANIFEST_FILE.is_file():
        mf = json.loads(DEFAULT_MANIFEST_FILE.read_text(encoding="utf-8"))
        if all((Path(m["run_dir"]) / "last_checkpoint.pt").is_file() for m in mf["models"]):
            mf_14 = {"meta": mf["meta"], "models": [m for m in mf["models"] if m["name"] != "B_matched_alr15e4_s1024"]}
            try:
                mod.audit_locked_manifest(mf_14)
                raise AssertionError("Expected ValueError when 15th item is dropped from v1_planA_15models")
            except ValueError as e:
                assert "v1_planA_15models" in str(e) and "B_matched_alr15e4" in str(e)

    # 2. Wrong adapter_lr on role='B_matched_alr15e4' MUST fail!
    with tempfile.TemporaryDirectory() as tmpdir:
        t = Path(tmpdir)
        bm_wrong = _make_mock_run(t, "bm5e4", "B", seed=42, lora_rank=56, lora_alpha=112.0, adapter_lr=5e-4)
        try:
            mod.audit_locked_manifest(
                {
                    "models": [
                        {
                            "name": "bm_bad",
                            "role": "B_matched_alr15e4",
                            "run_dir": str(bm_wrong),
                            "preset": "B",
                            "seed": 42,
                            "lora_rank": 56,
                            "lora_alpha": 112.0,
                            "adapter_lr": 5e-4,
                        }
                    ]
                }
            )
            raise AssertionError("Expected ValueError when B_matched_alr15e4 has adapter_lr=5e-4")
        except ValueError as e:
            assert "adapter_lr=1.5e-4" in str(e)


def test_fixed_r56_lr_diff_secondary_recipe_and_atomic_npz() -> None:
    """Verify exact sign/value of (1.5e-4 - 5e-4) on both seeds, secondary placement of k16-D_HEAD, and atomic .npz."""
    n_tiles = 12
    tile_ids = np.array([f"val_{i}" for i in range(n_tiles)])
    domains = np.array(["Urban" if i % 2 == 0 else "Rural" for i in range(n_tiles)])

    def _make_payload(bf1_pct: int, diag_base: int) -> dict[str, np.ndarray]:
        cms = np.zeros((n_tiles, 7, 7), dtype=np.int64)
        for c in range(7):
            cms[:, c, c] = diag_base
            cms[:, c, (c + 1) % 7] = 1000 - diag_base
        pm = np.full((n_tiles, 7), bf1_pct, dtype=np.int64)
        pt = np.full((n_tiles, 7), 100, dtype=np.int64)
        return {
            "tile_ids": tile_ids,
            "tile_domains": domains,
            "tile_cms": cms,
            "tile_pred_matched": pm,
            "tile_pred_total": pt,
            "tile_gt_matched": pm.copy(),
            "tile_gt_total": pt.copy(),
        }

    verified = [
        {"name": "A_s42", "role": "A", "seed": 42},
        {"name": "B_s42", "role": "B", "seed": 42},
        {"name": "C_s42", "role": "C", "seed": 42},
        {"name": "D_s42", "role": "D", "seed": 42},
        {"name": "B_matched_alr5e4_s42", "role": "B_matched_alr5e4", "seed": 42},
        {"name": "B_matched_alr15e4_s42", "role": "B_matched_alr15e4", "seed": 42},
        {"name": "D_HEAD_s42", "role": "D_HEAD", "seed": 42},
        {"name": "D_MODE_k16_s42", "role": "D_MODE_k16", "seed": 42},
        {"name": "A_s1024", "role": "A", "seed": 1024},
        {"name": "B_s1024", "role": "B", "seed": 1024},
        {"name": "C_s1024", "role": "C", "seed": 1024},
        {"name": "D_s1024", "role": "D", "seed": 1024},
        {"name": "B_matched_alr5e4_s1024", "role": "B_matched_alr5e4", "seed": 1024},
        {"name": "B_matched_alr15e4_s1024", "role": "B_matched_alr15e4", "seed": 1024},
        {"name": "D_HEAD_s1024", "role": "D_HEAD", "seed": 1024},
        {"name": "D_MODE_k16_s1024", "role": "D_MODE_k16", "seed": 1024},
    ]
    # Use asymmetric signs across seeds (+3.0 on seed42, -2.0 on seed1024) to verify direction (1.5e-4 - 5e-4) strictly!
    payloads = {
        "A_s42": _make_payload(20, 700),
        "B_s42": _make_payload(21, 710),
        "C_s42": _make_payload(20, 700),
        "D_s42": _make_payload(25, 750),
        "B_matched_alr5e4_s42": _make_payload(22, 720),
        "B_matched_alr15e4_s42": _make_payload(25, 760),  # +3.0 BF1 vs 5e-4
        "D_HEAD_s42": _make_payload(23, 730),
        "D_MODE_k16_s42": _make_payload(24, 755),         # +1.0 BF1 vs D_HEAD
        "A_s1024": _make_payload(20, 700),
        "B_s1024": _make_payload(21, 710),
        "C_s1024": _make_payload(20, 700),
        "D_s1024": _make_payload(26, 760),
        "B_matched_alr5e4_s1024": _make_payload(24, 740),
        "B_matched_alr15e4_s1024": _make_payload(22, 720),  # -2.0 BF1 vs 5e-4
        "D_HEAD_s1024": _make_payload(23, 730),
        "D_MODE_k16_s1024": _make_payload(24, 755),
    }

    paired = mod.summarize_paired_official_val(verified, payloads, n_boot=40)

    # 1. Fixed r=56 LR effect (1.5e-4 - 5e-4) on both seeds with verified direction & exact values
    lr42 = paired["seed42"]["fixed_r56_lr_effect"]["B_matched_alr15e4_s42_minus_B_matched_alr5e4_s42"]
    assert abs(lr42["boundary_F1"]["point"] - 3.0) < 1e-6, f"Expected +3.0, got {lr42['boundary_F1']['point']}"
    assert lr42["overall_mIoU"]["point"] > 0.0

    lr1024 = paired["seed1024"]["fixed_r56_lr_effect"]["B_matched_alr15e4_s1024_minus_B_matched_alr5e4_s1024"]
    assert abs(lr1024["boundary_F1"]["point"] - (-2.0)) < 1e-6, f"Expected -2.0, got {lr1024['boundary_F1']['point']}"
    assert lr1024["overall_mIoU"]["point"] < 0.0

    # 2. Secondary lightweight recipe comparison (D_MODE_k16 - D_HEAD) isolated on seed42 only
    sec42 = paired["seed42"]["secondary_recipe_comparisons_unselected"]
    assert sec42["reporting_category"] == "secondary_seed42_unselected"
    k16_vs_head = sec42["D_MODE_k16_s42_minus_D_HEAD_s42"]
    assert abs(k16_vs_head["boundary_F1"]["point"] - 1.0) < 1e-6
    assert k16_vs_head["overall_mIoU"]["point"] > 0.0
    assert "D_MODE_k16_s42_minus_D_HEAD_s42" not in paired["seed42"]["pairwise_vs_B_and_D"]
    assert "D_MODE_k16_s42_minus_D_HEAD_s42" not in paired["seed42"]["fixed_r56_lr_effect"]
    assert "secondary_recipe_comparisons_unselected" not in paired["seed1024"]

    # 3. Atomic .npz write creates clean target with zero leftover .tmp files and bit-exact readback
    with tempfile.TemporaryDirectory() as tmpdir:
        out_npz = Path(tmpdir) / "D_s42_official_val_tiles.npz"
        mod._atomic_savez_compressed(out_npz, payloads["D_s42"])
        assert out_npz.is_file()
        leftovers = [p.name for p in Path(tmpdir).iterdir() if p.name != out_npz.name]
        assert leftovers == [], f"Unexpected leftover temp files: {leftovers}"
        with np.load(out_npz) as loaded:
            assert set(loaded.files) == set(payloads["D_s42"].keys())
            for k, arr in payloads["D_s42"].items():
                assert np.array_equal(loaded[k], arr), f"Mismatch in loaded array for key {k}"


def test_real_15model_locked_manifest_audit_passes() -> None:
    """Verify the actual frozen 15-model manifest passes audit_locked_manifest() cleanly (zero Val image access)."""
    from attn_rs_lab.paths import DEFAULT_MANIFEST_FILE

    if not DEFAULT_MANIFEST_FILE.is_file():
        print("  [SKIP] Locked manifest not present in this checkout; skipping on-disk 15-model audit.")
        return
    mf = json.loads(DEFAULT_MANIFEST_FILE.read_text(encoding="utf-8"))
    if not all((Path(m["run_dir"]) / "last_checkpoint.pt").is_file() for m in mf["models"]):
        print("  [SKIP] Ep-50 checkpoints not present in this checkout; skipping on-disk 15-model audit.")
        return
    verified = mod.audit_locked_manifest(mf)
    assert len(verified) == 15


def test_resume_incomplete_midrun_interruption_exact_equivalence() -> None:
    """Deliberately crash mid-run + plant corrupt .npz and stray .tmp; resumed report MUST equal uninterrupted run."""
    with tempfile.TemporaryDirectory() as tmpdir:
        t = Path(tmpdir)
        models = _mock_factorial_entries(t, 42) + _mock_factorial_entries(t, 1024)
        bm5_42 = _make_mock_run(t, "bm5_42", "B", seed=42, lora_rank=56, lora_alpha=112.0, adapter_lr=5e-4, head_hash="head_42")
        bm15_42 = _make_mock_run(t, "bm15_42", "B", seed=42, lora_rank=56, lora_alpha=112.0, adapter_lr=1.5e-4, head_hash="head_42")
        models.extend([
            {"name": "B_matched_alr5e4_s42", "role": "B_matched_alr5e4", "run_dir": str(bm5_42), "preset": "B",
             "seed": 42, "lora_rank": 56, "lora_alpha": 112.0, "adapter_lr": 5e-4, "reporting_category": "budget_control_unified_lr"},
            {"name": "B_matched_alr15e4_s42", "role": "B_matched_alr15e4", "run_dir": str(bm15_42), "preset": "B",
             "seed": 42, "lora_rank": 56, "lora_alpha": 112.0, "adapter_lr": 1.5e-4, "reporting_category": "budget_control_tuned_lr"},
        ])
        manifest_path = t / "locked_manifest.json"
        manifest_path.write_text(json.dumps({"meta": {"note": "resume test"}, "models": models}), encoding="utf-8")

        n_fake = 1669
        fake_splits = {"official_val_locked": [{"id": f"val_{i}"} for i in range(n_fake)]}
        tile_ids = np.array([f"val_{i}" for i in range(n_fake)])
        domains = np.array(["Urban" if i % 2 == 0 else "Rural" for i in range(n_fake)])

        # Deterministic per-model synthetic payload keyed by model name
        model_idx_map = {m["name"]: i for i, m in enumerate(models)}

        def _fake_load(ent, device):
            return ent["name"]

        def _make_fake_eval(crash_on_name: str | None = None, evaluated_log: list[str] | None = None):
            def _eval(model_name, records, **kwargs):
                if crash_on_name is not None and model_name == crash_on_name:
                    raise RuntimeError(f"Simulated crash at {model_name}")
                if evaluated_log is not None:
                    evaluated_log.append(model_name)
                idx = model_idx_map[model_name]
                cms = np.zeros((n_fake, 7, 7), dtype=np.int64)
                for c in range(7):
                    cms[:, c, c] = 650 + idx * 13 + c * 5
                    cms[:, c, (c + 1) % 7] = 350 - idx * 13 - c * 5
                pm = np.full((n_fake, 7), 18 + idx * 2, dtype=np.int64)
                pt = np.full((n_fake, 7), 100, dtype=np.int64)
                payload = {
                    "tile_ids": tile_ids,
                    "tile_domains": domains,
                    "tile_cms": cms,
                    "tile_pred_matched": pm,
                    "tile_pred_total": pt,
                    "tile_gt_matched": pm.copy(),
                    "tile_gt_total": pt.copy(),
                }
                return {}, payload
            return _eval

        # 1. Single uninterrupted baseline run
        full_dir = t / "full_out"
        with (
            mock.patch.object(mod, "create_or_load_splits", return_value=fake_splits),
            mock.patch.object(mod, "_load_model_for_blind_eval", side_effect=_fake_load),
            mock.patch.object(mod, "evaluate_tiles", side_effect=_make_fake_eval()),
            mock.patch.object(sys, "argv", [
                "eval_official_val_blind.py", "--manifest", str(manifest_path),
                "--out-dir", str(full_dir), "--n-boot", "40", "--confirm-final-lock-unlock-official-val",
            ]),
        ):
            mod.main()
        rep_full = json.loads((full_dir / "official_val_blind_summary.json").read_text(encoding="utf-8"))

        # 2. Interrupted run crashing at model #5 (index 5 = B_s1024)
        res_dir = t / "resumed_out"
        pass1_evals: list[str] = []
        crash_model = models[5]["name"]
        with (
            mock.patch.object(mod, "create_or_load_splits", return_value=fake_splits),
            mock.patch.object(mod, "_load_model_for_blind_eval", side_effect=_fake_load),
            mock.patch.object(mod, "evaluate_tiles", side_effect=_make_fake_eval(crash_model, pass1_evals)),
            mock.patch.object(sys, "argv", [
                "eval_official_val_blind.py", "--manifest", str(manifest_path),
                "--out-dir", str(res_dir), "--n-boot", "40", "--confirm-final-lock-unlock-official-val",
            ]),
        ):
            try:
                mod.main()
                raise AssertionError("Expected simulated RuntimeError crash")
            except RuntimeError as e:
                assert crash_model in str(e)
        assert len(pass1_evals) == 5
        assert not (res_dir / "official_val_blind_summary.json").exists()

        # Plant a truncated/corrupt .npz for model #5 AND a stray .tmp file
        (res_dir / f"{crash_model}_official_val_tiles.npz").write_bytes(b"corrupt_truncated_bytes")
        (res_dir / f".{crash_model}_official_val_tiles.npz.tmp").write_bytes(b"stray_tmp")

        # 3. Resume with --resume-incomplete; models 0..4 MUST be skipped, models 5..9 computed cleanly
        pass2_evals: list[str] = []
        with (
            mock.patch.object(mod, "create_or_load_splits", return_value=fake_splits),
            mock.patch.object(mod, "_load_model_for_blind_eval", side_effect=_fake_load),
            mock.patch.object(mod, "evaluate_tiles", side_effect=_make_fake_eval(None, pass2_evals)),
            mock.patch.object(sys, "argv", [
                "eval_official_val_blind.py", "--manifest", str(manifest_path),
                "--out-dir", str(res_dir), "--n-boot", "40",
                "--confirm-final-lock-unlock-official-val", "--resume-incomplete",
            ]),
        ):
            mod.main()

        assert pass2_evals == [m["name"] for m in models[5:]]
        assert not list(res_dir.glob(".*.tmp"))
        rep_resumed = json.loads((res_dir / "official_val_blind_summary.json").read_text(encoding="utf-8"))
        assert rep_resumed["resumed_models"] == [m["name"] for m in models[:5]]
        assert rep_resumed["point_metrics"] == rep_full["point_metrics"]
        assert rep_resumed["per_class_details"] == rep_full["per_class_details"]
        assert rep_resumed["paired_comparisons"] == rep_full["paired_comparisons"]

        # 4. Once summary exists, --resume-incomplete MUST refuse (one-shot lock preserved)
        with (
            mock.patch.object(mod, "create_or_load_splits", return_value=fake_splits),
            mock.patch.object(sys, "argv", [
                "eval_official_val_blind.py", "--manifest", str(manifest_path),
                "--out-dir", str(res_dir), "--confirm-final-lock-unlock-official-val", "--resume-incomplete",
            ]),
        ):
            try:
                mod.main()
                raise AssertionError("Expected FileExistsError when resuming an already completed blind eval")
            except FileExistsError:
                pass

        # 5. Tampering with locked_manifest_audited.json on an incomplete dir MUST fail
        (res_dir / "official_val_blind_summary.json").unlink()
        aud = json.loads((res_dir / "locked_manifest_audited.json").read_text(encoding="utf-8"))
        aud["manifest_meta"]["note"] = "TAMPERED"
        (res_dir / "locked_manifest_audited.json").write_text(json.dumps(aud), encoding="utf-8")
        with (
            mock.patch.object(mod, "create_or_load_splits", return_value=fake_splits),
            mock.patch.object(sys, "argv", [
                "eval_official_val_blind.py", "--manifest", str(manifest_path),
                "--out-dir", str(res_dir), "--confirm-final-lock-unlock-official-val", "--resume-incomplete",
            ]),
        ):
            try:
                mod.main()
                raise AssertionError("Expected ValueError on tampered locked_manifest_audited.json")
            except ValueError as e:
                assert "does not match" in str(e)


if __name__ == "__main__":
    test_lock_flag_required()
    test_manifest_audit_rejections()
    test_missing_required_seed_rejected_before_data_access()
    test_end_to_end_mock_blind_pipeline_zero_real_val_touch()
    test_audit_passes_on_real_seed42_and_seed1024_metadata()
    test_plan_a_15models_completeness_and_lr_binding()
    test_fixed_r56_lr_diff_secondary_recipe_and_atomic_npz()
    test_real_15model_locked_manifest_audit_passes()
    test_resume_incomplete_midrun_interruption_exact_equivalence()
    print("ALL 9 OFFICIAL-VAL BLIND EVALUATOR TESTS PASSED (ZERO REAL VAL ACCESS)!")
