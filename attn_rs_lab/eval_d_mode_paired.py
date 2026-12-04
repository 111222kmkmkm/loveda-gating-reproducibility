"""Paired tile-level evaluation, efficiency benchmark, and pre-registered selection readout for D_MODE_k6 / D_MODE_k16.

Strictly operates on `val_inner` (`final_val_inner_tile_cms.npz`) — never touches `official_val_locked`.
Separates:
  1. Nomination / replication selection (which candidate to replicate on seed=1024), and
  2. Statistical claims (requiring CI bounds to clear thresholds, not just point estimates).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.eval_controls_paired import paired_diff_bootstrap
from attn_rs_lab.eval_paired import _summarize_point, load_tile_payload
from attn_rs_lab.models.seg_model import Dinov2SegModel, preset_config


def evaluate_d_mode_candidate(
    cand_name: str,
    diff_cand_minus_b: dict,
    diff_d_minus_cand: dict,
) -> dict:
    """Evaluate one D_MODE candidate under the pre-registered rules.

    Explicitly separates nomination tier (using point estimates + directional CI > 0 vs B)
    from strict statistical claims (requiring CI bounds to clear each threshold).
    """
    bf_vs_b = diff_cand_minus_b["boundary_F1"]
    rd_vs_b = diff_cand_minus_b["road_IoU"]
    mi_vs_b = diff_cand_minus_b["overall_mIoU"]

    bf_gap_d = diff_d_minus_cand["boundary_F1"]
    rd_gap_d = diff_d_minus_cand["road_IoU"]
    mi_gap_d = diff_d_minus_cand["overall_mIoU"]

    # Utility floor vs B (nomination): BF1 point > +0.30 AND 95% CI low > 0, no confirmed regression on Road/mIoU
    beats_b_bf1_nomination = (bf_vs_b["point"] > 0.30) and (bf_vs_b["ci95_low"] > 0.0)
    beats_b_bf1_strict_030 = bf_vs_b["ci95_low"] > 0.30
    no_confirmed_reg_vs_b = (rd_vs_b["ci95_high"] >= 0.0) and (mi_vs_b["ci95_high"] >= 0.0)

    # Guardrail: no statistically confirmed loss > 0.30 vs B on Road/mIoU (i.e., B - cand CI high <= 0.30 <=> cand - B CI low >= -0.30)
    road_miou_tol_vs_b_strict = (rd_vs_b["ci95_low"] >= -0.30) and (mi_vs_b["ci95_low"] >= -0.30)

    # Closeness to D
    road_miou_within_d_tol = (rd_gap_d["point"] <= 0.30) and (mi_gap_d["point"] <= 0.30)
    tier1_nomination = (
        beats_b_bf1_nomination
        and no_confirmed_reg_vs_b
        and (bf_gap_d["point"] <= 0.25)
        and road_miou_within_d_tol
    )
    tier1_strict_equivalence_to_d = (
        (bf_gap_d["ci95_high"] <= 0.25)
        and (rd_gap_d["ci95_high"] <= 0.30)
        and (mi_gap_d["ci95_high"] <= 0.30)
    )
    # Tier 2 strictly enforces the pre-registered (0.25, 0.50] BF1 interval
    tier2_nomination = (
        beats_b_bf1_nomination
        and no_confirmed_reg_vs_b
        and (0.25 < bf_gap_d["point"] <= 0.50)
    )
    bf1_near_d_but_guardrail_failed = (
        beats_b_bf1_nomination
        and no_confirmed_reg_vs_b
        and (bf_gap_d["point"] <= 0.25)
        and (not road_miou_within_d_tol)
    )

    if tier1_nomination:
        tier = 1
        tier_label = "TIER1_NEAR_FULL_D"
    elif tier2_nomination:
        tier = 2
        tier_label = "TIER2_EFFECTIVE_TRADEOFF"
    elif bf1_near_d_but_guardrail_failed:
        tier = 3
        tier_label = "BF1_NEAR_D_GUARDRAIL_FAILED_MANUAL_REVIEW"
    else:
        tier = 3
        tier_label = "BELOW_REPLICATION_THRESHOLD"

    return {
        "candidate": cand_name,
        "nomination_tier": tier,
        "nomination_label": tier_label,
        "nomination_checks": {
            "beats_b_bf1_point_gt_030_and_ci_gt_0": bool(beats_b_bf1_nomination),
            "no_confirmed_regression_vs_b_road_miou": bool(no_confirmed_reg_vs_b),
            "gap_to_d_bf1_point": bf_gap_d["point"],
            "gap_to_d_road_point": rd_gap_d["point"],
            "gap_to_d_miou_point": mi_gap_d["point"],
        },
        "statistical_claims": {
            "strict_bf1_gain_over_b_exceeds_030_ci95_low": bool(beats_b_bf1_strict_030),
            "strict_bf1_loss_vs_d_within_025_ci95_high": bool(bf_gap_d["ci95_high"] <= 0.25),
            "strict_all_three_within_tol_vs_d_ci95_high": bool(tier1_strict_equivalence_to_d),
            "strict_road_miou_no_drop_gt_030_vs_b": bool(road_miou_tol_vs_b_strict),
        },
    }


def select_d_mode_for_replication(
    k6_eval: dict,
    k16_eval: dict,
) -> dict:
    """Apply pre-registered tie-breaking order between D_MODE_k6 and D_MODE_k16.

    Rule:
      1. Compare nomination tier (Tier 1 beats Tier 2; Tier 2 beats BELOW_REPLICATION_THRESHOLD).
      2. On same qualifying tier (Tier 1 or Tier 2), prefer parameter-lighter `k=6`.
      3. Only prioritize `k=16` if `k=16` reaches a strictly higher tier than `k=6`.
      4. If neither reaches Tier 1 or Tier 2, stop expanding tiny-rank gates and report honestly.
    """
    t6 = int(k6_eval["nomination_tier"])
    t16 = int(k16_eval["nomination_tier"])

    if t6 < 3 and t6 <= t16:
        selected = "D_MODE_k6"
        reason = (
            f"D_MODE_k6 reached {k6_eval['nomination_label']} (tier {t6}) vs D_MODE_k16 {k16_eval['nomination_label']} (tier {t16}); "
            "by pre-registered tie-breaker, prioritize lighter k=6 for seed=1024 replication."
        )
    elif t16 < 3 and t16 < t6:
        selected = "D_MODE_k16"
        reason = (
            f"D_MODE_k16 reached strictly higher tier {k16_eval['nomination_label']} (tier {t16}) than D_MODE_k6 "
            f"{k6_eval['nomination_label']} (tier {t6}); prioritize k=16 for seed=1024 replication."
        )
    else:
        selected = "NONE_BELOW_REPLICATION_THRESHOLD"
        reason = (
            "Neither D_MODE_k6 nor D_MODE_k16 cleared the pre-registered replication threshold (未达到预设复验门槛); "
            "report both results completely and do not expand smaller-rank gate sweeps."
        )

    return {
        "selected_for_seed1024_replication": selected,
        "reason": reason,
        "candidates": {
            "D_MODE_k6": k6_eval,
            "D_MODE_k16": k16_eval,
        },
    }


@torch.no_grad()
def benchmark_models_efficiency(seed: int = 42, warmup: int = 10, repeats: int = 50) -> Dict[str, dict]:
    """Measure exact parameter counts, FP32/BF16 adapter storage, and same-device 448x448 forward latency."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    x = torch.randn(1, 3, 448, 448, device=device, dtype=torch.float32)

    specs = [
        ("B", dict(preset="B", lora_rank=8, lora_alpha=16.0)),
        ("D_HEAD", dict(preset="D_HEAD", lora_rank=8, lora_alpha=16.0)),
        ("D_MODE_k6", dict(preset="D_MODE", lora_rank=8, lora_alpha=16.0, gate_rank=6)),
        ("D_MODE_k16", dict(preset="D_MODE", lora_rank=8, lora_alpha=16.0, gate_rank=16)),
        ("D", dict(preset="D", lora_rank=8, lora_alpha=16.0)),
    ]

    out: Dict[str, dict] = {}
    for name, kw in specs:
        cfg = preset_config(
            kw["preset"],
            lora_rank=kw["lora_rank"],
            lora_alpha=kw["lora_alpha"],
            gate_rank=kw.get("gate_rank", 0),
            gate_init_bias=3.0,
            head_init_seed=seed,
            lora_init_seed=seed,
        )
        m = Dinov2SegModel(cfg).to(device).eval()
        audit = m.audit_parameters()

        for _ in range(warmup):
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _ = m(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for _ in range(repeats):
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _ = m(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ms_per_crop = 1000.0 * (time.perf_counter() - t0) / float(repeats)

        out[name] = {
            "gate_trainable": int(audit["gate_trainable"]),
            "gate_dynamic_trainable": int(audit["gate_dynamic_trainable"]),
            "gate_static_bias_trainable": int(audit["gate_static_bias_trainable"]),
            "lora_trainable": int(audit["lora_trainable"]),
            "adapter_trainable_params": int(audit["adapter_trainable_params"]),
            "backbone_trainable_params": int(audit["backbone_trainable_params"]),
            "trainable_params": int(audit["trainable_params"]),
            "total_params": int(audit["total_params"]),
            "gate_fp32_kb": round(int(audit["gate_trainable"]) * 4 / 1024.0, 2),
            "adapter_fp32_kb": round(int(audit["adapter_trainable_params"]) * 4 / 1024.0, 2),
            "trainable_fp32_mb": round(int(audit["trainable_params"]) * 4 / (1024.0 ** 2), 3),
            "latency_ms_per_448crop_bf16": round(ms_per_crop, 3),
            "throughput_crops_per_sec": round(1000.0 / max(ms_per_crop, 1e-6), 2),
        }
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    full_gate = max(1, out["D"]["gate_trainable"])
    full_adapter = max(1, out["D"]["adapter_trainable_params"])
    full_trainable = max(1, out["D"]["trainable_params"])
    for name, rec in out.items():
        rec["gate_compression_vs_D"] = round(full_gate / rec["gate_trainable"], 2) if rec["gate_trainable"] > 0 else None
        rec["adapter_compression_vs_D"] = round(full_adapter / rec["adapter_trainable_params"], 2)
        rec["trainable_compression_vs_D"] = round(full_trainable / rec["trainable_params"], 2)
    return out


def verify_run_dir_audit(
    run_dir: Path,
    role: str,
    expected_preset: str,
    expected_seed: int,
    expected_lora_rank: Optional[int] = None,
    expected_gate_rank: Optional[int] = None,
    expected_epoch: Optional[int] = 50,
    npz_name: str = "final_val_inner_tile_cms.npz",
) -> dict:
    """Verify run directory's config_and_audit.json (and fixed-endpoint checkpoint epoch) match its declared role."""
    audit_path = run_dir / "config_and_audit.json"
    if not audit_path.is_file():
        raise ValueError(f"[{role}] Missing config_and_audit.json in {run_dir}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    a = audit.get("args", {})
    if str(a.get("preset")) != expected_preset:
        raise ValueError(f"[{role}] preset mismatch in {run_dir}: got {a.get('preset')!r}, expected {expected_preset!r}")
    if int(a.get("seed", -1)) != int(expected_seed):
        raise ValueError(f"[{role}] seed mismatch in {run_dir}: got {a.get('seed')!r}, expected {expected_seed}")
    if expected_lora_rank is not None and int(a.get("lora_rank", -1)) != int(expected_lora_rank):
        raise ValueError(
            f"[{role}] lora_rank mismatch in {run_dir}: got {a.get('lora_rank')!r}, expected {expected_lora_rank}"
        )
    if expected_gate_rank is not None and int(a.get("gate_rank", 0)) != int(expected_gate_rank):
        raise ValueError(
            f"[{role}] gate_rank mismatch in {run_dir}: got {a.get('gate_rank')!r}, expected {expected_gate_rank}"
        )
    if expected_epoch is not None and int(a.get("epochs", -1)) != int(expected_epoch):
        raise ValueError(
            f"[{role}] epochs mismatch in {run_dir}: got {a.get('epochs')!r}, expected {expected_epoch}"
        )
    if npz_name == "final_val_inner_tile_cms.npz":
        ckpt_path = run_dir / "last_checkpoint.pt"
        if ckpt_path.is_file():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if expected_epoch is not None and int(ckpt.get("epoch", -1)) != int(expected_epoch):
                raise ValueError(
                    f"[{role}] last_checkpoint.pt epoch mismatch in {run_dir}: got {ckpt.get('epoch')!r}, expected {expected_epoch}"
                )
    return audit


def main() -> None:
    p = argparse.ArgumentParser(description="Paired evaluation of D_MODE_k6 & D_MODE_k16 on val_inner.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--expected-epoch", type=int, default=50)
    p.add_argument("--run-b", type=str, required=True)
    p.add_argument("--run-d", type=str, required=True)
    p.add_argument("--run-d-mode-k6", type=str, required=True)
    p.add_argument("--run-d-mode-k16", type=str, required=True)
    p.add_argument("--run-d-head", type=str, default="")
    p.add_argument("--run-b-matched", type=str, default="")
    p.add_argument("--npz-name", type=str, default="final_val_inner_tile_cms.npz")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--skip-latency-bench", action="store_true")
    p.add_argument("--out-json", type=str, required=True)
    args = p.parse_args()

    # Reject duplicate or mislabeled run directories before loading tile payloads
    dir_specs = [
        ("B", Path(args.run_b), "B", 8, None),
        ("D", Path(args.run_d), "D", 8, None),
        ("D_MODE_k6", Path(args.run_d_mode_k6), "D_MODE", 8, 6),
        ("D_MODE_k16", Path(args.run_d_mode_k16), "D_MODE", 8, 16),
    ]
    if args.run_d_head:
        dir_specs.append(("D_HEAD", Path(args.run_d_head), "D_HEAD", 8, None))
    if args.run_b_matched:
        dir_specs.append(("B_matched", Path(args.run_b_matched), "B", 56, None))

    resolved_seen: Dict[Path, str] = {}
    for role, rdir, exp_preset, exp_lrank, exp_grank in dir_specs:
        r_abs = rdir.resolve()
        if r_abs in resolved_seen:
            raise ValueError(
                f"Duplicate run directory supplied for '{role}' and '{resolved_seen[r_abs]}': {r_abs}"
            )
        resolved_seen[r_abs] = role
        verify_run_dir_audit(
            run_dir=rdir,
            role=role,
            expected_preset=exp_preset,
            expected_seed=args.seed,
            expected_lora_rank=exp_lrank,
            expected_gate_rank=exp_grank,
            expected_epoch=args.expected_epoch,
            npz_name=args.npz_name,
        )

    pb, ids_b = load_tile_payload(Path(args.run_b), args.npz_name)
    pd, ids_d = load_tile_payload(Path(args.run_d), args.npz_name)
    pk6, ids_k6 = load_tile_payload(Path(args.run_d_mode_k6), args.npz_name)
    pk16, ids_k16 = load_tile_payload(Path(args.run_d_mode_k16), args.npz_name)
    assert ids_b == ids_d == ids_k6 == ids_k16, "Tile ID mismatch across evaluated runs!"

    point_metrics = {
        "B": _summarize_point(pb),
        "D": _summarize_point(pd),
        "D_MODE_k6": _summarize_point(pk6),
        "D_MODE_k16": _summarize_point(pk16),
    }

    paired = {
        "D_MODE_k6_minus_B": paired_diff_bootstrap(pk6, pb, n_boot=args.n_boot, seed=42),
        "D_MODE_k16_minus_B": paired_diff_bootstrap(pk16, pb, n_boot=args.n_boot, seed=42),
        "D_minus_D_MODE_k6": paired_diff_bootstrap(pd, pk6, n_boot=args.n_boot, seed=42),
        "D_minus_D_MODE_k16": paired_diff_bootstrap(pd, pk16, n_boot=args.n_boot, seed=42),
        "D_MODE_k16_minus_D_MODE_k6": paired_diff_bootstrap(pk16, pk6, n_boot=args.n_boot, seed=42),
    }

    if args.run_d_head:
        pdh, ids_dh = load_tile_payload(Path(args.run_d_head), args.npz_name)
        assert ids_dh == ids_b
        point_metrics["D_HEAD"] = _summarize_point(pdh)
        paired["D_MODE_k6_minus_D_HEAD"] = paired_diff_bootstrap(pk6, pdh, n_boot=args.n_boot, seed=42)
        paired["D_MODE_k16_minus_D_HEAD"] = paired_diff_bootstrap(pk16, pdh, n_boot=args.n_boot, seed=42)

    if args.run_b_matched:
        pbm, ids_bm = load_tile_payload(Path(args.run_b_matched), args.npz_name)
        assert ids_bm == ids_b
        point_metrics["B_matched"] = _summarize_point(pbm)
        paired["D_MODE_k6_minus_B_matched"] = paired_diff_bootstrap(pk6, pbm, n_boot=args.n_boot, seed=42)
        paired["D_MODE_k16_minus_B_matched"] = paired_diff_bootstrap(pk16, pbm, n_boot=args.n_boot, seed=42)

    k6_eval = evaluate_d_mode_candidate("D_MODE_k6", paired["D_MODE_k6_minus_B"], paired["D_minus_D_MODE_k6"])
    k16_eval = evaluate_d_mode_candidate("D_MODE_k16", paired["D_MODE_k16_minus_B"], paired["D_minus_D_MODE_k16"])
    selection = select_d_mode_for_replication(k6_eval, k16_eval)

    report = {
        "seed": args.seed,
        "num_tiles": len(ids_b),
        "npz_name": args.npz_name,
        "official_val_locked_untouched": True,
        "point_metrics": point_metrics,
        "paired_diffs": paired,
        "preregistered_selection": selection,
    }
    if not args.skip_latency_bench:
        report["efficiency_benchmark"] = benchmark_models_efficiency(seed=args.seed)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
