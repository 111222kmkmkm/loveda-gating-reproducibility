"""One-shot blind evaluator for LoveDA official_val_locked (1,669 held-out official validation tiles, zero prior selection access).

SAFETY PROTOCOL:
  - Refuses to execute unless `--confirm-final-lock-unlock-official-val` is explicitly passed.
  - Requires a pre-written JSON manifest locking EVERY model to evaluate, its role/category,
    and expected hyperparameters (preset, seed, lora_rank, lora_alpha, gate_rank, adapter_lr,
    head_lr, expected_epoch).
  - Audits ALL entries' `config_and_audit.json` and `last_checkpoint.pt` (including cross-entry
    `seg_head_init_hash` invariance within each seed and distinct canonical paths) BEFORE loading
    a single official Val image.
  - Atomically saves per-model `*_official_val_tiles.npz` and writes one immutable summary JSON containing
    all 7-class IoUs, per-class BF1, Urban/Rural mIoU, 2x2 factorial interactions, fixed-r=56 LR diffs
    (1.5e-4 - 5e-4), equal-budget paired diffs, and clearly labeled secondary/unselected controls.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.data.loveda import CLASS_NAMES, create_or_load_splits
from attn_rs_lab.eval_controls_paired import paired_diff_bootstrap
from attn_rs_lab.eval_paired import _summarize_point
from attn_rs_lab.metrics.segmentation import paired_factorial_bootstrap_full, summarize_metrics
from attn_rs_lab.models.seg_model import Dinov2SegModel, preset_config
from attn_rs_lab.train import evaluate_tiles


def audit_locked_manifest(manifest: dict) -> List[dict]:
    """Strictly verify every entry in the locked evaluation manifest against on-disk audit & checkpoint files."""
    models = manifest.get("models")
    if not isinstance(models, list) or len(models) == 0:
        raise ValueError("Manifest must contain a non-empty 'models' list.")

    seen_names: set = set()
    seen_dirs: Dict[Path, str] = {}
    seen_seed_roles: Dict[tuple, str] = {}
    roles_by_seed: Dict[int, set] = {}
    head_hash_by_seed: Dict[int, str] = {}
    verified: List[dict] = []

    canonical_role_rules = {
        "A": ("A", 8, 0),
        "B": ("B", 8, 0),
        "C": ("C", 8, 0),
        "D": ("D", 8, 0),
        "D_HEAD": ("D_HEAD", 8, 0),
        "D_MODE_k6": ("D_MODE", 8, 6),
        "D_MODE_k16": ("D_MODE", 8, 16),
    }

    for entry in models:
        name = str(entry["name"])
        if name in seen_names:
            raise ValueError(f"Duplicate model name in manifest: {name!r}")
        seen_names.add(name)

        role = str(entry.get("role", "")).strip()
        if not role:
            raise ValueError(f"[{name}] Manifest entry MUST specify a non-empty 'role'.")

        run_dir = Path(entry["run_dir"])
        r_abs = run_dir.resolve()
        if r_abs in seen_dirs:
            raise ValueError(f"Duplicate run_dir in manifest for {name!r} and {seen_dirs[r_abs]!r}: {r_abs}")
        seen_dirs[r_abs] = name

        audit_path = run_dir / "config_and_audit.json"
        ckpt_path = run_dir / "last_checkpoint.pt"
        if not audit_path.is_file():
            raise FileNotFoundError(f"[{name}] Missing config_and_audit.json in {run_dir}")
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"[{name}] Missing last_checkpoint.pt in {run_dir}")

        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        a = audit["args"]
        exp_preset = str(entry["preset"])
        exp_seed = int(entry["seed"])
        exp_epoch = int(entry.get("expected_epoch", 50))
        exp_lrank = int(entry.get("lora_rank", 8))
        exp_lalpha = float(entry.get("lora_alpha", 16.0))
        exp_grank = int(entry.get("gate_rank", 0))
        exp_alr = float(entry.get("adapter_lr", 5e-4))
        exp_hlr = float(entry.get("head_lr", 5e-4))

        if (exp_seed, role) in seen_seed_roles:
            raise ValueError(
                f"[{name}] Duplicate role {role!r} within seed={exp_seed} (already used by {seen_seed_roles[(exp_seed, role)]!r})."
            )
        seen_seed_roles[(exp_seed, role)] = name
        roles_by_seed.setdefault(exp_seed, set()).add(role)

        # Enforce role <-> preset/rank consistency so D cannot be mislabeled as C
        if role in canonical_role_rules:
            req_preset, req_lrank, req_grank = canonical_role_rules[role]
            if exp_preset != req_preset or exp_lrank != req_lrank or exp_grank != req_grank:
                raise ValueError(
                    f"[{name}] role={role!r} requires (preset={req_preset!r}, lora_rank={req_lrank}, gate_rank={req_grank}), "
                    f"got ({exp_preset!r}, {exp_lrank}, {exp_grank})"
                )
        elif role.startswith("B_matched"):
            if exp_preset != "B" or exp_lrank != 56:
                raise ValueError(f"[{name}] role={role!r} requires preset='B' and lora_rank=56, got ({exp_preset!r}, {exp_lrank})")
            if role == "B_matched_alr5e4" and not math.isclose(exp_alr, 5e-4, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"[{name}] role='B_matched_alr5e4' requires adapter_lr=5e-4, got {exp_alr}")
            if role == "B_matched_alr15e4" and not math.isclose(exp_alr, 1.5e-4, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"[{name}] role='B_matched_alr15e4' requires adapter_lr=1.5e-4, got {exp_alr}")

        if str(a.get("preset")) != exp_preset:
            raise ValueError(f"[{name}] preset mismatch: saved={a.get('preset')!r} vs manifest={exp_preset!r}")
        if int(a.get("seed", -1)) != exp_seed:
            raise ValueError(f"[{name}] seed mismatch: saved={a.get('seed')!r} vs manifest={exp_seed}")
        if int(a.get("epochs", -1)) != exp_epoch:
            raise ValueError(f"[{name}] epochs mismatch: saved={a.get('epochs')!r} vs manifest={exp_epoch}")
        if int(a.get("lora_rank", -1)) != exp_lrank:
            raise ValueError(f"[{name}] lora_rank mismatch: saved={a.get('lora_rank')!r} vs manifest={exp_lrank}")
        if not math.isclose(float(a.get("lora_alpha", -1.0)), exp_lalpha, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"[{name}] lora_alpha mismatch: saved={a.get('lora_alpha')!r} vs manifest={exp_lalpha}")
        if int(a.get("gate_rank", 0)) != exp_grank:
            raise ValueError(f"[{name}] gate_rank mismatch: saved={a.get('gate_rank', 0)!r} vs manifest={exp_grank}")
        if not math.isclose(float(a.get("adapter_lr", -1.0)), exp_alr, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"[{name}] adapter_lr mismatch: saved={a.get('adapter_lr')!r} vs manifest={exp_alr}")
        if not math.isclose(float(a.get("head_lr", -1.0)), exp_hlr, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"[{name}] head_lr mismatch: saved={a.get('head_lr')!r} vs manifest={exp_hlr}")

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if int(ckpt.get("epoch", -1)) != exp_epoch:
            raise ValueError(f"[{name}] ckpt epoch mismatch: saved={ckpt.get('epoch')!r} vs manifest={exp_epoch}")
        if str(ckpt.get("preset")) != exp_preset:
            raise ValueError(f"[{name}] ckpt preset mismatch: saved={ckpt.get('preset')!r} vs manifest={exp_preset!r}")
        if int(ckpt.get("seed", -1)) != exp_seed:
            raise ValueError(f"[{name}] ckpt seed mismatch: saved={ckpt.get('seed')!r} vs manifest={exp_seed}")
        if int(ckpt.get("lora_rank", -1)) != exp_lrank:
            raise ValueError(f"[{name}] ckpt lora_rank mismatch: saved={ckpt.get('lora_rank')!r} vs manifest={exp_lrank}")
        if not math.isclose(float(ckpt.get("lora_alpha", -1.0)), exp_lalpha, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"[{name}] ckpt lora_alpha mismatch: saved={ckpt.get('lora_alpha')!r} vs manifest={exp_lalpha}")
        if not math.isclose(float(ckpt.get("adapter_lr", -1.0)), exp_alr, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"[{name}] ckpt adapter_lr mismatch: saved={ckpt.get('adapter_lr')!r} vs manifest={exp_alr}")
        if not math.isclose(float(ckpt.get("head_lr", -1.0)), exp_hlr, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"[{name}] ckpt head_lr mismatch: saved={ckpt.get('head_lr')!r} vs manifest={exp_hlr}")
        if "batch_size" in ckpt and int(ckpt["batch_size"]) != int(a.get("batch_size", -1)):
            raise ValueError(f"[{name}] ckpt batch_size mismatch: saved={ckpt['batch_size']!r} vs audit={a.get('batch_size')!r}")
        if "grad_accum" in ckpt and int(ckpt["grad_accum"]) != int(a.get("grad_accum", -1)):
            raise ValueError(f"[{name}] ckpt grad_accum mismatch: saved={ckpt['grad_accum']!r} vs audit={a.get('grad_accum')!r}")
        if "gate_rank" in ckpt and int(ckpt["gate_rank"]) != exp_grank:
            raise ValueError(f"[{name}] ckpt gate_rank mismatch: saved={ckpt['gate_rank']!r} vs manifest={exp_grank}")
        if ckpt.get("seg_head_init_hash") != audit.get("seg_head_init_hash"):
            raise ValueError(f"[{name}] ckpt seg_head_init_hash != audit seg_head_init_hash")
        if ckpt.get("lora_init_hash") != audit.get("lora_init_hash"):
            raise ValueError(f"[{name}] ckpt lora_init_hash != audit lora_init_hash")
        if "gate_init_hash" in audit and ckpt.get("gate_init_hash") != audit.get("gate_init_hash"):
            raise ValueError(f"[{name}] ckpt gate_init_hash != audit gate_init_hash")

        h_head = str(audit["seg_head_init_hash"])
        if exp_seed in head_hash_by_seed and head_hash_by_seed[exp_seed] != h_head:
            raise ValueError(
                f"[{name}] Cross-model seg_head_init_hash mismatch within seed={exp_seed}: "
                f"{h_head} != {head_hash_by_seed[exp_seed]}"
            )
        head_hash_by_seed[exp_seed] = h_head

        verified.append(
            {
                **entry,
                "role": role,
                "run_dir_resolved": str(r_abs),
                "preset": exp_preset,
                "seed": exp_seed,
                "expected_epoch": exp_epoch,
                "lora_rank": exp_lrank,
                "lora_alpha": exp_lalpha,
                "gate_rank": exp_grank,
                "gate_init_bias": float(a.get("gate_init_bias", 3.0)),
                "adapter_lr": exp_alr,
                "head_lr": exp_hlr,
                "reporting_category": str(entry.get("reporting_category", "unspecified")),
                "seg_head_init_hash": h_head,
                "lora_init_hash": str(audit["lora_init_hash"]),
                "param_audit": audit.get("param_audit", {}),
            }
        )

    # 两个预定种子都要生成主表；其他种子只要参与主实验，也须有完整四组。
    req_2x2 = {"A", "B", "C", "D"}
    factorial_seeds = {42, 1024} | {seed for seed, roles in roles_by_seed.items() if roles & req_2x2}
    for seed_val in sorted(factorial_seeds):
        present = roles_by_seed.get(seed_val, set()) & req_2x2
        if present != req_2x2:
            missing = sorted(req_2x2 - present)
            raise ValueError(
                f"Incomplete 2x2 factorial roles for seed={seed_val}: present={sorted(present)}, missing={missing}"
            )

    # If manifest declares Plan A 15-model lock (`v1_planA_15models`), strictly enforce the exact 15 (seed, role) pairs
    manifest_version = str(manifest.get("meta", {}).get("version", "")).strip()
    if manifest_version == "v1_planA_15models":
        expected_plan_a = {
            (42, "A"), (42, "B"), (42, "C"), (42, "D"),
            (42, "B_matched_alr5e4"), (42, "B_matched_alr15e4"),
            (42, "D_HEAD"), (42, "D_MODE_k6"), (42, "D_MODE_k16"),
            (1024, "A"), (1024, "B"), (1024, "C"), (1024, "D"),
            (1024, "B_matched_alr5e4"), (1024, "B_matched_alr15e4"),
        }
        actual_pairs = set(seen_seed_roles.keys())
        if actual_pairs != expected_plan_a:
            missing_pairs = sorted(expected_plan_a - actual_pairs)
            extra_pairs = sorted(actual_pairs - expected_plan_a)
            raise ValueError(
                f"Manifest version 'v1_planA_15models' requires exact 15 (seed, role) entries; "
                f"missing={missing_pairs}, extra={extra_pairs}"
            )

    return verified


def _load_model_for_blind_eval(entry: dict, device: torch.device) -> Dinov2SegModel:
    ckpt_path = Path(entry["run_dir_resolved"]) / "last_checkpoint.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = preset_config(
        entry["preset"],
        lora_rank=entry["lora_rank"],
        lora_alpha=entry["lora_alpha"],
        gate_init_bias=entry["gate_init_bias"],
        gate_rank=entry["gate_rank"],
        head_init_seed=entry["seed"],
        lora_init_seed=entry["seed"],
    )
    model = Dinov2SegModel(cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    return model


def _atomic_savez_compressed(path: Path, payload: Dict[str, np.ndarray]) -> None:
    """Write compressed .npz to a temp file in the same directory, then atomically replace target."""
    tmp_path = path.parent / f".{path.name}.tmp"
    try:
        with open(tmp_path, "wb") as f:
            np.savez_compressed(f, **payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _atomic_write_text(path: Path, text: str) -> None:
    tmp_path = path.parent / f".{path.name}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


_REQUIRED_PAYLOAD_KEYS = (
    "tile_ids",
    "tile_domains",
    "tile_cms",
    "tile_pred_matched",
    "tile_pred_total",
    "tile_gt_matched",
    "tile_gt_total",
)


def _try_load_verified_npz(npz_path: Path, expected_tile_ids: Sequence[str]) -> Optional[Dict[str, np.ndarray]]:
    """Load an existing per-model .npz ONLY if completely intact and matching the exact ordered tile IDs."""
    if not npz_path.is_file():
        return None
    n_expected = len(expected_tile_ids)
    n_classes = len(CLASS_NAMES)
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            if not all(k in data.files for k in _REQUIRED_PAYLOAD_KEYS):
                return None
            payload = {k: np.array(data[k]) for k in _REQUIRED_PAYLOAD_KEYS}
    except Exception:
        return None

    if payload["tile_ids"].tolist() != list(expected_tile_ids):
        return None
    if payload["tile_domains"].shape != (n_expected,):
        return None
    if payload["tile_cms"].shape != (n_expected, n_classes, n_classes):
        return None
    for k in ("tile_pred_matched", "tile_pred_total", "tile_gt_matched", "tile_gt_total"):
        if payload[k].shape != (n_expected, n_classes):
            return None
    return payload


def _per_class_details_from_payload(payload: Dict[str, np.ndarray]) -> dict:
    """Recompute per-class IoU and BF1 strictly from saved per-tile payload (identical to evaluate_tiles)."""
    total_cm = payload["tile_cms"].sum(axis=0, dtype=np.int64)
    total_bf1 = {
        "pred_matched": payload["tile_pred_matched"].sum(axis=0, dtype=np.int64),
        "pred_total": payload["tile_pred_total"].sum(axis=0, dtype=np.int64),
        "gt_matched": payload["tile_gt_matched"].sum(axis=0, dtype=np.int64),
        "gt_total": payload["tile_gt_total"].sum(axis=0, dtype=np.int64),
    }
    summ = summarize_metrics(total_cm, total_bf1, CLASS_NAMES)
    return {
        "per_class_IoU": summ.get("per_class_IoU", {}),
        "per_class_BF1": summ.get("per_class_BF1", {}),
    }


def summarize_paired_official_val(
    verified_entries: Sequence[dict],
    payloads: Dict[str, Dict[str, np.ndarray]],
    n_boot: int = 2000,
) -> dict:
    """Build per-seed 2x2 factorial interactions, fixed-r=56 LR diffs, equal-budget diffs, and secondary controls."""
    by_seed: Dict[int, Dict[str, dict]] = {}
    for ent in verified_entries:
        by_seed.setdefault(ent["seed"], {})[ent["name"]] = ent

    paired_out: Dict[str, dict] = {}
    for seed, emap in sorted(by_seed.items()):
        skey = f"seed{seed}"
        s_block: Dict[str, object] = {}

        # Find canonical A/B/C/D roles for this seed
        def _find_role(role_key: str) -> Optional[str]:
            for n, e in emap.items():
                if e.get("role") == role_key:
                    return n
            return None

        n_a, n_b, n_c, n_d = _find_role("A"), _find_role("B"), _find_role("C"), _find_role("D")
        if all(x is not None for x in (n_a, n_b, n_c, n_d)):
            assert n_a and n_b and n_c and n_d
            pa, pb, pc, pd = payloads[n_a], payloads[n_b], payloads[n_c], payloads[n_d]
            s_block["factorial_2x2"] = paired_factorial_bootstrap_full(
                data_a=pa,
                data_b=pb,
                data_c=pc,
                data_d=pd,
                n_boot=n_boot,
                seed=42,
            )

        # Fixed high-rank (r=56) pure LR effect, strictly ordered as (1.5e-4 - 5e-4)
        n_bm15 = _find_role("B_matched_alr15e4")
        n_bm5 = _find_role("B_matched_alr5e4")
        if n_bm15 is not None and n_bm5 is not None:
            s_block["fixed_r56_lr_effect"] = {
                f"{n_bm15}_minus_{n_bm5}": paired_diff_bootstrap(
                    payloads[n_bm15], payloads[n_bm5], n_boot=n_boot, seed=42
                )
            }

        # Pairwise diffs for all other models in this seed against B and D
        pairwise: Dict[str, dict] = {}
        for n, e in emap.items():
            role = e.get("role", "")
            if role in ("A", "B", "C", "D"):
                continue
            if n_d is not None:
                pairwise[f"{n_d}_minus_{n}"] = paired_diff_bootstrap(payloads[n_d], payloads[n], n_boot=n_boot, seed=42)
            if n_b is not None:
                pairwise[f"{n}_minus_{n_b}"] = paired_diff_bootstrap(payloads[n], payloads[n_b], n_boot=n_boot, seed=42)
        if pairwise:
            s_block["pairwise_vs_B_and_D"] = pairwise

        # Secondary unselected lightweight recipe comparison (seed=42: D_MODE_k16 - D_HEAD)
        n_k16 = _find_role("D_MODE_k16")
        n_dhead = _find_role("D_HEAD")
        if seed == 42 and n_k16 is not None and n_dhead is not None:
            s_block["secondary_recipe_comparisons_unselected"] = {
                "reporting_category": "secondary_seed42_unselected",
                "attribution_note": (
                    "Lightweight recipe comparison on seed=42 (simultaneously changes gate granularity, "
                    "parameter count, and static bias; not attributable solely to cross-head sharing)."
                ),
                f"{n_k16}_minus_{n_dhead}": paired_diff_bootstrap(
                    payloads[n_k16], payloads[n_dhead], n_boot=n_boot, seed=42
                ),
            }

        paired_out[skey] = s_block

    return paired_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ONE-SHOT blind evaluation on LoveDA official_val_locked (1,669 tiles)."
    )
    from attn_rs_lab.paths import DEFAULT_DATA_ROOT, DEFAULT_LOGS_DIR, DEFAULT_SPLIT_FILE

    parser.add_argument("--manifest", type=str, required=True, help="Path to locked evaluation manifest JSON")
    parser.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--split-file", type=str, default=str(DEFAULT_SPLIT_FILE))
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_LOGS_DIR / "official_val_blind_final_v1"))
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument(
        "--confirm-final-lock-unlock-official-val",
        action="store_true",
        help="REQUIRED explicit safety flag confirming all configs are locked for one-shot official Val evaluation.",
    )
    parser.add_argument(
        "--resume-incomplete",
        action="store_true",
        help="Resume an interrupted blind evaluation ONLY if official_val_blind_summary.json does NOT exist yet "
        "and locked_manifest_audited.json matches the current audited manifest identically.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.confirm_final_lock_unlock_official_val:
        raise PermissionError(
            "REFUSED: official_val_locked is LOCKED. Pass --confirm-final-lock-unlock-official-val ONLY after "
            "all models, hyperparameters, and manifest entries are permanently frozen."
        )

    out_dir = Path(args.out_dir)
    report_path = out_dir / "official_val_blind_summary.json"
    if report_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Blind evaluation summary already completed at {report_path}. Refusing to re-run or resume a finished blind evaluation."
        )

    existing = [p.name for p in out_dir.iterdir() if p.name != "run.log"] if out_dir.exists() else []
    if existing and not args.overwrite and not args.resume_incomplete:
        raise FileExistsError(
            f"Output dir {out_dir} already contains artifacts ({existing[:5]}). "
            "Pass --resume-incomplete to continue an interrupted run, or --overwrite to replace."
        )

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    verified_entries = audit_locked_manifest(manifest)
    audited_snapshot = {"manifest_meta": manifest.get("meta", {}), "verified_models": verified_entries}

    splits = create_or_load_splits(
        data_root=Path(args.data_root),
        split_file=Path(args.split_file),
        split_seed=42,
        val_ratio=0.15,
        require_official_val=True,
    )
    official_val_records = splits["official_val_locked"]
    assert len(official_val_records) == 1669, f"Expected 1669 official Val tiles, got {len(official_val_records)}"
    rec_ids = [str(r["id"]) for r in official_val_records]
    if len(set(rec_ids)) != len(rec_ids):
        raise ValueError(
            f"Duplicate tile IDs found in official_val_locked: {len(rec_ids)} total vs {len(set(rec_ids))} unique!"
        )
    if "image" in official_val_records[0]:
        img_paths = [str(Path(r["image"]).resolve()) for r in official_val_records]
        if len(set(img_paths)) != len(img_paths):
            raise ValueError("Duplicate image paths found in official_val_locked!")
    if "mask" in official_val_records[0]:
        mask_paths = [str(Path(r["mask"]).resolve()) for r in official_val_records]
        if len(set(mask_paths)) != len(mask_paths):
            raise ValueError("Duplicate mask paths found in official_val_locked!")

    out_dir.mkdir(parents=True, exist_ok=True)
    audited_manifest_path = out_dir / "locked_manifest_audited.json"
    if args.resume_incomplete and audited_manifest_path.is_file() and not args.overwrite:
        prev_snapshot = json.loads(audited_manifest_path.read_text(encoding="utf-8"))
        if prev_snapshot != audited_snapshot:
            raise ValueError(
                f"Cannot resume in {out_dir}: locked_manifest_audited.json does not match the current audited manifest."
            )
    else:
        _atomic_write_text(audited_manifest_path, json.dumps(audited_snapshot, indent=2, ensure_ascii=False))

    # Remove any partial temp files left over from an interrupted write
    for tmp_file in out_dir.glob(".*.tmp"):
        try:
            tmp_file.unlink()
        except OSError:
            pass

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"=== ONE-SHOT BLIND EVALUATION ON official_val_locked ({len(official_val_records)} tiles) ===")

    payloads: Dict[str, Dict[str, np.ndarray]] = {}
    point_metrics: Dict[str, dict] = {}
    per_class_details: Dict[str, dict] = {}
    eval_seconds: Dict[str, float] = {}
    resumed_models: List[str] = []

    t_all = time.perf_counter()

    for ent in verified_entries:
        name = ent["name"]
        npz_path = out_dir / f"{name}_official_val_tiles.npz"
        loaded_payload = _try_load_verified_npz(npz_path, rec_ids) if (args.resume_incomplete and not args.overwrite) else None

        if loaded_payload is not None:
            payload = loaded_payload
            ev_sec = 0.0
            resumed_models.append(name)
            pt = _summarize_point(payload)
            print(
                f"  [{name:28s}] [RESUMED] mIoU={pt['mIoU']:.2f} | road={pt['road_IoU']:.2f} | "
                f"BF1={pt['boundary_F1']:.2f} | urb={pt['urban_mIoU']:.2f} | rur={pt['rural_mIoU']:.2f}"
            )
        else:
            if npz_path.is_file() and not args.overwrite:
                print(f"  [{name:28s}] Found incomplete/corrupt .npz; recomputing cleanly.")
                npz_path.unlink(missing_ok=True)
            model = _load_model_for_blind_eval(ent, device=device)
            t0 = time.perf_counter()
            _, payload = evaluate_tiles(
                model,
                list(official_val_records),
                device=device,
                window_size=448,
                stride=288,
                tol_px=2,
                amp_dtype=amp_dtype,
            )
            ev_sec = time.perf_counter() - t0
            if "tile_ids" not in payload or payload["tile_ids"].tolist() != rec_ids:
                raise ValueError(f"[{name}] tile_ids differ from the ordered official_val_locked list")
            for key in ("tile_domains", "tile_cms", "tile_pred_matched", "tile_pred_total",
                        "tile_gt_matched", "tile_gt_total"):
                if key not in payload or payload[key].shape[:1] != (len(rec_ids),):
                    shape = payload[key].shape if key in payload else None
                    raise ValueError(f"[{name}] {key}: expected {len(rec_ids)} tile rows, got shape {shape}")

            _atomic_savez_compressed(npz_path, payload)
            pt = _summarize_point(payload)
            print(
                f"  [{name:28s}] mIoU={pt['mIoU']:.2f} | road={pt['road_IoU']:.2f} | "
                f"BF1={pt['boundary_F1']:.2f} | urb={pt['urban_mIoU']:.2f} | rur={pt['rural_mIoU']:.2f} | {ev_sec:.1f}s"
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        payloads[name] = payload
        point_metrics[name] = {
            **pt,
            "seed": ent["seed"],
            "preset": ent["preset"],
            "role": ent.get("role", ""),
            "reporting_category": ent["reporting_category"],
        }
        per_class_details[name] = _per_class_details_from_payload(payload)
        eval_seconds[name] = round(ev_sec, 1)

    paired_summary = summarize_paired_official_val(verified_entries, payloads, n_boot=args.n_boot)
    final_report = {
        "split": "official_val_locked",
        "num_tiles": len(official_val_records),
        "total_minutes": round((time.perf_counter() - t_all) / 60.0, 2),
        "resumed_models": resumed_models,
        "eval_seconds_by_model": eval_seconds,
        "point_metrics": point_metrics,
        "per_class_details": per_class_details,
        "paired_comparisons": paired_summary,
        "class_names": list(CLASS_NAMES),
    }
    _atomic_write_text(report_path, json.dumps(final_report, indent=2, ensure_ascii=False))
    print(f"\n=== OFFICIAL VAL BLIND EVALUATION COMPLETE in {final_report['total_minutes']:.1f} min ===")
    print(f"Summary saved to: {report_path}")


if __name__ == "__main__":
    main()
