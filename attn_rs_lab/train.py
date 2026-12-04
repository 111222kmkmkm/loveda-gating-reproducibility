"""Unified training & internal-holdout evaluation script for 2x2 factorial experiments (A/B/C/D).

Strictly enforces:
  1. Tile-level split manifest is created/loaded BEFORE any cropping.
  2. During pilot runs, evaluation runs ONLY on train-internal holdout (`val_inner`);
     official LoveDA `Val` remains locked unless `--eval-official-val` is explicitly passed.
  3. Sliding-window full-tile inference at 448x448 over 1024x1024 validation tiles,
     saving per-tile confusion matrices for paired bootstrap analysis.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.data.loveda import (
    CLASS_NAMES,
    IGNORE_INDEX,
    NUM_CLASSES,
    LoveDAEvalDataset,
    LoveDATrainDataset,
    create_or_load_splits,
    inspect_loveda_root,
)
from attn_rs_lab.metrics.segmentation import (
    fast_confusion_matrix,
    summarize_metrics,
    tile_boundary_f1_counts,
)
from attn_rs_lab.models.attention_modules import probe_sdpa_backend
from attn_rs_lab.models.seg_model import Dinov2SegModel, preset_config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def sliding_window_predict(
    model: nn.Module,
    image: torch.Tensor,
    window_size: int = 448,
    stride: int = 288,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Sliding-window inference over a single [1, 3, H, W] tile on GPU."""
    _, _, h, w = image.shape
    device = image.device
    logits_sum = torch.zeros((1, NUM_CLASSES, h, w), device=device, dtype=torch.float32)
    count_map = torch.zeros((1, 1, h, w), device=device, dtype=torch.float32)

    ys = list(range(0, max(1, h - window_size + 1), stride))
    if ys[-1] + window_size < h:
        ys.append(h - window_size)
    xs = list(range(0, max(1, w - window_size + 1), stride))
    if xs[-1] + window_size < w:
        xs.append(w - window_size)

    patches = []
    coords = []
    for y0 in ys:
        for x0 in xs:
            patches.append(image[:, :, y0 : y0 + window_size, x0 : x0 + window_size])
            coords.append((y0, x0))

    # Run patches in mini-batches of 4 to stay well inside 8 GB VRAM
    for i in range(0, len(patches), 4):
        batch_p = torch.cat(patches[i : i + 4], dim=0)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(batch_p).float()
        for j, (y0, x0) in enumerate(coords[i : i + 4]):
            logits_sum[:, :, y0 : y0 + window_size, x0 : x0 + window_size] += out[j : j + 1]
            count_map[:, :, y0 : y0 + window_size, x0 : x0 + window_size] += 1.0

    probs_or_logits = logits_sum / torch.clamp(count_map, min=1.0)
    return probs_or_logits.argmax(dim=1).squeeze(0)  # [H, W]


@torch.no_grad()
def evaluate_tiles(
    model: nn.Module,
    records: List[Dict[str, str]],
    device: torch.device,
    window_size: int = 448,
    stride: int = 288,
    tol_px: int = 2,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    model.eval()
    ds = LoveDAEvalDataset(records)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    tile_cms: List[np.ndarray] = []
    tile_ids: List[str] = []
    tile_domains: List[str] = []
    tile_pred_matched: List[np.ndarray] = []
    tile_pred_total: List[np.ndarray] = []
    tile_gt_matched: List[np.ndarray] = []
    tile_gt_total: List[np.ndarray] = []

    total_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    total_bf1 = {
        "pred_matched": np.zeros(NUM_CLASSES, dtype=np.int64),
        "pred_total": np.zeros(NUM_CLASSES, dtype=np.int64),
        "gt_matched": np.zeros(NUM_CLASSES, dtype=np.int64),
        "gt_total": np.zeros(NUM_CLASSES, dtype=np.int64),
    }

    domain_cms = {
        "Urban": np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64),
        "Rural": np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64),
    }

    for img_t, mask_t, tid, domain in tqdm(loader, desc="Eval", leave=False):
        img_t = img_t.to(device, non_blocking=True)
        pred_t = sliding_window_predict(model, img_t, window_size=window_size, stride=stride, amp_dtype=amp_dtype)
        pred_np = pred_t.cpu().numpy().astype(np.uint8)
        target_np = mask_t.squeeze(0).numpy().astype(np.uint8)

        cm = fast_confusion_matrix(pred_np, target_np, NUM_CLASSES, IGNORE_INDEX)
        tile_cms.append(cm)
        tile_ids.append(tid[0])
        dom_key = domain[0]
        tile_domains.append(dom_key)
        total_cm += cm
        if dom_key in domain_cms:
            domain_cms[dom_key] += cm

        bf1 = tile_boundary_f1_counts(pred_np, target_np, NUM_CLASSES, IGNORE_INDEX, tol_px=tol_px)
        tile_pred_matched.append(bf1["pred_matched"])
        tile_pred_total.append(bf1["pred_total"])
        tile_gt_matched.append(bf1["gt_matched"])
        tile_gt_total.append(bf1["gt_total"])
        for k in total_bf1:
            total_bf1[k] += bf1[k]

    summary = summarize_metrics(total_cm, total_bf1, CLASS_NAMES)
    # Add Urban / Rural breakdown
    from attn_rs_lab.metrics.segmentation import miou_from_cm

    for dom_key, dcm in domain_cms.items():
        if dcm.sum() > 0:
            dm, _ = miou_from_cm(dcm)
            summary[f"{dom_key.lower()}_mIoU"] = round(dm * 100.0, 4)

    tile_payload = {
        "tile_cms": np.stack(tile_cms, axis=0),
        "tile_ids": np.array(tile_ids),
        "tile_domains": np.array(tile_domains),
        "tile_pred_matched": np.stack(tile_pred_matched, axis=0),
        "tile_pred_total": np.stack(tile_pred_total, axis=0),
        "tile_gt_matched": np.stack(tile_gt_matched, axis=0),
        "tile_gt_total": np.stack(tile_gt_total, axis=0),
    }
    return summary, tile_payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DINOv2 ViT-S/14 2x2 factorial model on LoveDA.")
    p.add_argument(
        "--preset",
        type=str,
        required=True,
        choices=["A", "B", "C", "D", "C_HEAD", "D_HEAD", "D_MODE", "C_MODE", "D_CONST"],
    )
    from attn_rs_lab.paths import DEFAULT_DATA_ROOT, DEFAULT_RUNS_DIR, DEFAULT_SPLIT_FILE

    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--split-file", type=str, default=str(DEFAULT_SPLIT_FILE))
    p.add_argument("--output-dir", type=str, default=str(DEFAULT_RUNS_DIR))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--crop-size", type=int, default=448)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4, help="Effective batch = batch_size * grad_accum")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--eval-interval", type=int, default=5)
    p.add_argument("--backbone-lr", type=float, default=5e-5)
    p.add_argument("--head-lr", type=float, default=5e-4)
    p.add_argument("--adapter-lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--gate-init-bias", type=float, default=3.0)
    p.add_argument("--gate-rank", type=int, default=0, help="Bottleneck gate rank k (required >0 for D_MODE/C_MODE)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--run-name", type=str, default="")
    p.add_argument("--resume", action="store_true", help="Resume from run_dir/last_checkpoint.pt if present.")
    return p.parse_args()


def _atomic_torch_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_write_text(text: str, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    data_root = Path(args.data_root)
    data_check = inspect_loveda_root(data_root)
    if not data_check.get("train_exists"):
        raise FileNotFoundError(
            f"LoveDA Train directory not found at {data_root}. "
            "Please download official Train.zip and Val.zip from https://zenodo.org/records/5706578 "
            f"and extract them into {data_root}."
        )

    splits = create_or_load_splits(data_root, Path(args.split_file), val_ratio=0.15, split_seed=42)
    train_records = splits["train_inner"]
    val_records = splits["val_inner"]

    if args.preset in ("D_MODE", "C_MODE"):
        if args.gate_rank <= 0:
            raise ValueError(f"--preset {args.preset} requires --gate-rank > 0 (e.g., 6 or 16), got {args.gate_rank}")
    elif args.gate_rank != 0:
        raise ValueError(f"--gate-rank={args.gate_rank} is only valid with --preset D_MODE or C_MODE.")

    default_name = (
        f"{args.preset}_k{args.gate_rank}_seed{args.seed}_r{args.lora_rank}_b{args.gate_init_bias}"
        if args.preset in ("D_MODE", "C_MODE")
        else f"{args.preset}_seed{args.seed}_r{args.lora_rank}_b{args.gate_init_bias}"
    )
    run_name = args.run_name or default_name
    run_dir = Path(args.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = preset_config(
        args.preset,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        gate_init_bias=args.gate_init_bias,
        gate_rank=args.gate_rank,
        gradient_checkpointing=args.grad_ckpt,
        head_init_seed=args.seed,
        lora_init_seed=args.seed,
    )
    model = Dinov2SegModel(cfg).to(device)
    param_audit = model.audit_parameters()
    head_init_hash = model.head_weight_hash()
    lora_init_hash = model.lora_weight_hash()
    gate_init_hash = model.gate_weight_hash()
    sdpa_info = probe_sdpa_backend(device, amp_dtype, seq_len=(args.crop_size // 14) ** 2 + 1)

    meta = {
        "args": vars(args),
        "data_check": data_check,
        "split_counts": splits["counts"],
        "split_granularity": splits["split_granularity"],
        "seg_head_init_hash": head_init_hash,
        "lora_init_hash": lora_init_hash,
        "gate_init_hash": gate_init_hash,
        "param_audit": param_audit,
        "sdpa_info": sdpa_info,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    audit_path = run_dir / "config_and_audit.json"
    if args.resume and audit_path.is_file():
        prev_meta = json.loads(audit_path.read_text(encoding="utf-8"))
        prev_gate_hash = prev_meta.get("gate_init_hash")
        gate_hash_bad = (
            (prev_gate_hash is not None and prev_gate_hash != gate_init_hash)
            or (args.preset in ("D_MODE", "C_MODE") and prev_gate_hash != gate_init_hash)
        )
        if prev_meta.get("seg_head_init_hash") != head_init_hash or prev_meta.get("lora_init_hash") != lora_init_hash or gate_hash_bad:
            raise ValueError(
                f"Resume init hash mismatch in {audit_path}: "
                f"saved=({prev_meta.get('seg_head_init_hash')}, {prev_meta.get('lora_init_hash')}, {prev_gate_hash}) vs "
                f"current=({head_init_hash}, {lora_init_hash}, {gate_init_hash})"
            )
    else:
        _atomic_write_text(json.dumps(meta, indent=2, ensure_ascii=False), audit_path)

    train_ds = LoveDATrainDataset(train_records, crop_size=args.crop_size)
    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        drop_last=True,
        generator=g,
    )

    param_groups = model.parameter_groups(
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        adapter_lr=args.adapter_lr,
        weight_decay=args.weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_opt_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * args.warmup_epochs

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_miou = -1.0
    history = []
    global_opt_step = 0
    start_epoch = 1
    prior_elapsed_sec = 0.0
    last_ckpt_path = run_dir / "last_checkpoint.pt"

    if args.resume and last_ckpt_path.is_file():
        ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        expected_fields = {
            "preset": args.preset,
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "gate_init_bias": args.gate_init_bias,
            "backbone_lr": args.backbone_lr,
            "head_lr": args.head_lr,
            "adapter_lr": args.adapter_lr,
            "seg_head_init_hash": head_init_hash,
            "lora_init_hash": lora_init_hash,
        }
        if args.preset in ("D_MODE", "C_MODE") or "gate_rank" in ckpt:
            expected_fields["gate_rank"] = args.gate_rank
        if args.preset in ("D_MODE", "C_MODE") or "gate_init_hash" in ckpt:
            expected_fields["gate_init_hash"] = gate_init_hash
        for k, v in expected_fields.items():
            if ckpt.get(k) != v:
                raise ValueError(f"Resume checkpoint mismatch on '{k}': saved={ckpt.get(k)!r} vs requested={v!r}")

        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        best_miou = float(ckpt["best_miou"])
        global_opt_step = int(ckpt["global_opt_step"])
        prior_elapsed_sec = float(ckpt.get("elapsed_sec", 0.0))
        history = list(ckpt.get("history", []))
        start_epoch = int(ckpt["epoch"]) + 1

        rng_states = ckpt.get("rng_states", {})
        if "python" in rng_states:
            random.setstate(rng_states["python"])
        if "numpy" in rng_states:
            np.random.set_state(rng_states["numpy"])
        if "torch_cpu" in rng_states:
            torch.set_rng_state(rng_states["torch_cpu"])
        if device.type == "cuda" and "torch_cuda" in rng_states and rng_states["torch_cuda"] is not None:
            torch.cuda.set_rng_state_all(rng_states["torch_cuda"])
        if "dataloader_gen" in rng_states:
            g.set_state(rng_states["dataloader_gen"])

        print(
            f"=== [RESUME] Loaded {last_ckpt_path} (completed Ep {ckpt['epoch']}/{args.epochs}, "
            f"best_miou={best_miou:.4f}, prior_min={prior_elapsed_sec / 60.0:.1f}) ==="
        )
    elif args.resume:
        print(f"=== [RESUME] No checkpoint at {last_ckpt_path}; starting cleanly from Epoch 1 ===")

    t_start = time.perf_counter()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"=== Training {run_name} (Ep {start_epoch}..{args.epochs}) | train_inner={len(train_records)} | "
        f"val_inner={len(val_records)} | trainable={param_audit['trainable_params']:,} ({param_audit['trainable_pct']:.2f}%) ==="
    )

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        ep_t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"[{run_name}] Ep {epoch}/{args.epochs}", leave=False)
        for step_idx, (imgs, masks, _) in enumerate(pbar, start=1):
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = F.cross_entropy(logits, masks, ignore_index=IGNORE_INDEX)
                scaled_loss = loss / args.grad_accum

            scaled_loss.backward()
            ep_loss += float(loss.item())
            n_batches += 1

            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_opt_step += 1

            pbar.set_postfix(loss=f"{ep_loss / n_batches:.4f}")

        ep_sec = time.perf_counter() - ep_t0
        rec = {
            "epoch": epoch,
            "train_loss": round(ep_loss / max(1, n_batches), 5),
            "epoch_sec": round(ep_sec, 1),
            "peak_vram_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
            if device.type == "cuda"
            else 0.0,
        }

        if epoch % args.eval_interval == 0 or epoch == args.epochs:
            val_metrics, tile_payload = evaluate_tiles(
                model, val_records, device, window_size=args.crop_size, stride=288, tol_px=2, amp_dtype=amp_dtype
            )
            rec["val_inner"] = val_metrics
            print(
                f"  Ep {epoch:02d} | loss={rec['train_loss']:.4f} | "
                f"val_inner mIoU={val_metrics['mIoU']:.2f} | urb={val_metrics.get('urban_mIoU', 0):.2f} | "
                f"rur={val_metrics.get('rural_mIoU', 0):.2f} | road={val_metrics['road_IoU']:.2f} | "
                f"BF1={val_metrics['boundary_F1']:.2f} | {ep_sec:.0f}s"
            )
            eval_tiles_dir = run_dir / "eval_tiles"
            eval_tiles_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(eval_tiles_dir / f"ep{epoch:02d}_val_inner_tiles.npz", **tile_payload)

            if epoch == args.epochs:
                np.savez_compressed(run_dir / "final_val_inner_tile_cms.npz", **tile_payload)

            if val_metrics["mIoU"] > best_miou:
                best_miou = val_metrics["mIoU"]
                torch.save(
                    {
                        "epoch": epoch,
                        "preset": args.preset,
                        "seed": args.seed,
                        "model_state_dict": model.state_dict(),
                        "val_inner_metrics": val_metrics,
                    },
                    run_dir / "best_model.pt",
                )
                np.savez_compressed(run_dir / "best_val_inner_tile_cms.npz", **tile_payload)
        else:
            print(f"  Ep {epoch:02d} | loss={rec['train_loss']:.4f} | {ep_sec:.0f}s")

        history.append(rec)
        _atomic_write_text(json.dumps(history, indent=2, ensure_ascii=False), run_dir / "history.json")
        _atomic_torch_save(
            {
                "epoch": epoch,
                "global_opt_step": global_opt_step,
                "best_miou": best_miou,
                "elapsed_sec": prior_elapsed_sec + (time.perf_counter() - t_start),
                "preset": args.preset,
                "seed": args.seed,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "gate_init_bias": args.gate_init_bias,
                "gate_rank": args.gate_rank,
                "backbone_lr": args.backbone_lr,
                "head_lr": args.head_lr,
                "adapter_lr": args.adapter_lr,
                "seg_head_init_hash": head_init_hash,
                "lora_init_hash": lora_init_hash,
                "gate_init_hash": gate_init_hash,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "history": history,
                "rng_states": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch_cpu": torch.get_rng_state(),
                    "torch_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                    "dataloader_gen": g.get_state(),
                },
            },
            last_ckpt_path,
        )

    total_min = (prior_elapsed_sec + (time.perf_counter() - t_start)) / 60.0
    summary = {
        "run_name": run_name,
        "best_val_inner_mIoU": best_miou,
        "total_minutes": round(total_min, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        if device.type == "cuda"
        else 0.0,
    }
    _atomic_write_text(json.dumps(summary, indent=2, ensure_ascii=False), run_dir / "summary.json")
    print(f"=== Finished {run_name}: best val_inner mIoU={best_miou:.2f} in {total_min:.1f} min ===")


if __name__ == "__main__":
    main()
