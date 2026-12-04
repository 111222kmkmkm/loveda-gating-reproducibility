"""End-to-end real LoveDA smoke test:
1. Verifies official Train (2522) and Val (1669) tile counts & raw mask mapping.
2. Generates/validates tile-level split manifest.
3. Runs 1 full optimizer update (batch_size=8, 448x448, bf16) on real LoveDA images and verifies finite loss.
4. Runs full-tile sliding-window evaluation on `val_inner` and verifies:
   - Total confusion-matrix pixel sum == exact count of valid (target != 255) pixels across all tiles.
   - Real end-to-end timing (PNG I/O + GPU inference + CPU Boundary F1) for accurate pilot ETA.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.data.loveda import (
    IGNORE_INDEX,
    LoveDATrainDataset,
    create_or_load_splits,
    inspect_loveda_root,
    remap_loveda_mask,
)
from attn_rs_lab.models.seg_model import Dinov2SegModel, preset_config
from attn_rs_lab.train import evaluate_tiles, seed_everything


def main() -> None:
    p = argparse.ArgumentParser(description="Real LoveDA end-to-end 1-step train + val_inner smoke check.")
    from attn_rs_lab.paths import DEFAULT_DATA_ROOT, DEFAULT_SPLIT_FILE

    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--split-file", type=str, default=str(DEFAULT_SPLIT_FILE))
    p.add_argument("--preset", type=str, default="A")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    data_root = Path(args.data_root)
    info = inspect_loveda_root(data_root)
    print("=== 1. Dataset Inspection ===")
    print(json.dumps(info, indent=2, ensure_ascii=False))
    assert info.get("train_total") == 2522, f"Expected 2522 Train tiles, got {info.get('train_total')}"
    assert info.get("val_total") == 1669, f"Expected 1669 Val tiles, got {info.get('val_total')}"

    splits = create_or_load_splits(data_root, Path(args.split_file), val_ratio=0.15, split_seed=42, require_official_val=True)
    print("\n=== 2. Split Manifest Counts ===")
    print(json.dumps(splits["counts"], indent=2))

    # 3. One real optimizer step
    cfg = preset_config(args.preset, head_init_seed=args.seed, lora_init_seed=args.seed)
    model = Dinov2SegModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameter_groups(backbone_lr=5e-5, head_lr=5e-4, adapter_lr=5e-4))

    train_ds = LoveDATrainDataset(splits["train_inner"], crop_size=448)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)

    model.train()
    t0 = time.perf_counter()
    imgs, masks, _ = next(iter(train_loader))
    imgs = imgs.to(device, non_blocking=True)
    masks = masks.to(device, non_blocking=True)
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        logits = model(imgs)
        loss = F.cross_entropy(logits, masks, ignore_index=IGNORE_INDEX)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    step_sec = time.perf_counter() - t0
    print(f"\n=== 3. Real Train Update OK: loss={loss.item():.4f}, step_sec={step_sec:.2f}s (includes worker startup) ===")

    # 4. Full val_inner sliding-window eval + exact valid pixel count audit
    t1 = time.perf_counter()
    val_records = splits["val_inner"]
    metrics, tile_payload = evaluate_tiles(
        model, val_records, device, window_size=448, stride=288, tol_px=2, amp_dtype=amp_dtype
    )
    tile_cms = tile_payload["tile_cms"]
    eval_sec = time.perf_counter() - t1

    expected_valid_pixels = 0
    for rec in val_records:
        raw = np.array(Image.open(rec["mask"]))
        mapped = remap_loveda_mask(raw)
        expected_valid_pixels += int((mapped != IGNORE_INDEX).sum())
    actual_cm_pixels = int(tile_cms.sum())
    assert actual_cm_pixels == expected_valid_pixels, (
        f"Confusion matrix valid pixel mismatch: cm={actual_cm_pixels} vs mask={expected_valid_pixels}"
    )

    report = {
        "preset": args.preset,
        "train_total": info["train_total"],
        "val_total": info["val_total"],
        "split_counts": splits["counts"],
        "seg_head_init_hash": model.head_weight_hash(),
        "train_step_loss": round(float(loss.item()), 5),
        "val_inner_eval_sec": round(eval_sec, 1),
        "val_inner_tiles": len(val_records),
        "cm_valid_pixels": actual_cm_pixels,
        "mask_valid_pixels": expected_valid_pixels,
        "val_inner_metrics_step1": metrics,
    }
    print("\n=== 4. Real val_inner Sliding-Window Eval & Pixel Count Audit PASSED ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    from attn_rs_lab.paths import DEFAULT_LOGS_DIR

    out = DEFAULT_LOGS_DIR / "smoke_real_loveda_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved report to: {out}")


if __name__ == "__main__":
    main()
