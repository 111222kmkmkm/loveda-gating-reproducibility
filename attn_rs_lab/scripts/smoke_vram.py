"""VRAM & throughput smoke test on local GPU starting from batch_size=1 at 448x448.

Measures real forward + backward + AdamW optimizer.step() peak VRAM and steady-state
step time for Model A (Full FT) and Model C (Gated Full FT), plus Model B/D (LoRA)
at the highest safe batch size, and estimates wall-clock duration for the 4-model pilot.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.models.attention_modules import probe_sdpa_backend
from attn_rs_lab.models.seg_model import Dinov2SegModel, preset_config


def benchmark_one(
    preset: str,
    batch_size: int,
    img_size: int = 448,
    use_bf16: bool = True,
    grad_ckpt: bool = False,
    warmup_steps: int = 3,
    measure_steps: int = 10,
) -> dict:
    device = torch.device("cuda")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    try:
        cfg = preset_config(preset, gradient_checkpointing=grad_ckpt)
        model = Dinov2SegModel(cfg).to(device)
        model.train()
        opt = torch.optim.AdamW(model.parameter_groups(backbone_lr=5e-5, head_lr=5e-4, adapter_lr=5e-4))
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

        x = torch.randn(batch_size, 3, img_size, img_size, device=device)
        y = torch.randint(0, 7, (batch_size, img_size, img_size), device=device, dtype=torch.long)

        # Warmup (includes optimizer state allocation on step 1)
        for _ in range(warmup_steps):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(measure_steps):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        peak_resv_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
        sec_per_step = elapsed / measure_steps
        img_per_sec = batch_size / sec_per_step

        res = {
            "preset": preset,
            "batch_size": batch_size,
            "img_size": img_size,
            "amp_dtype": str(amp_dtype),
            "grad_ckpt": grad_ckpt,
            "status": "OK",
            "peak_allocated_mib": round(peak_alloc_mb, 1),
            "peak_reserved_mib": round(peak_resv_mb, 1),
            "sec_per_step": round(sec_per_step, 4),
            "images_per_sec": round(img_per_sec, 2),
        }
    except torch.cuda.OutOfMemoryError as e:
        res = {
            "preset": preset,
            "batch_size": batch_size,
            "img_size": img_size,
            "amp_dtype": "bf16" if use_bf16 else "fp16",
            "grad_ckpt": grad_ckpt,
            "status": f"OOM: {str(e).splitlines()[0]}",
        }
    finally:
        for var in ("model", "opt", "x", "y", "logits", "loss"):
            if var in locals():
                del locals()[var]
        gc.collect()
        torch.cuda.empty_cache()

    return res


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required for VRAM smoke test."
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    total_vram_mib = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1)
    print(f"=== VRAM & Throughput Smoke Test: {gpu_name} ({total_vram_mib} MiB) ===")

    sdpa_info = probe_sdpa_backend(device, torch.bfloat16, seq_len=1025, num_heads=6, head_dim=64)
    print("Active SDPA (bf16, 448x448 -> 1025 tokens):", sdpa_info)

    results = []
    # Sweep Model A (Full FT) and Model C (Gated Full FT) from batch_size=1 upward
    for preset in ("A", "C"):
        for bs in (1, 2, 4, 6, 8):
            r = benchmark_one(preset=preset, batch_size=bs, img_size=448, use_bf16=True, grad_ckpt=False)
            results.append(r)
            print(" ", r)
            if r["status"] != "OK" or r.get("peak_reserved_mib", 0) > total_vram_mib * 0.90:
                break

    # Pick largest comfortable batch size where Model C peak_reserved < 6500 MiB (leaving desktop headroom on WDDM)
    safe_c = [r for r in results if r["preset"] == "C" and r["status"] == "OK" and r["peak_reserved_mib"] < 6500]
    chosen_bs = max((r["batch_size"] for r in safe_c), default=2)
    print(f"\n=== Benchmarking B & D (LoRA) at safe batch_size={chosen_bs} ===")
    for preset in ("B", "D"):
        r = benchmark_one(preset=preset, batch_size=chosen_bs, img_size=448, use_bf16=True, grad_ckpt=False)
        results.append(r)
        print(" ", r)

    # Estimate wall-clock for 1 run on LoveDA train_inner (~2144 images, e.g. 30 epochs = 64,320 images)
    train_inner_imgs = 2144
    epochs = 30
    total_imgs_per_run = train_inner_imgs * epochs
    estimates = {}
    for preset in ("A", "B", "C", "D"):
        matched = [r for r in results if r["preset"] == preset and r["batch_size"] == chosen_bs and r["status"] == "OK"]
        if matched:
            ips = matched[0]["images_per_sec"]
            train_min = (total_imgs_per_run / ips) / 60.0
            estimates[preset] = {
                "batch_size": chosen_bs,
                "images_per_sec": ips,
                "est_30ep_train_only_min": round(train_min, 1),
                "peak_allocated_mib": matched[0]["peak_allocated_mib"],
                "peak_reserved_mib": matched[0]["peak_reserved_mib"],
            }

    print(f"\n=== Estimated 30-Epoch Training Time (train_inner={train_inner_imgs} tiles, train compute only) ===")
    for k, v in estimates.items():
        print(f"  [{k}] {v}")

    from attn_rs_lab.paths import DEFAULT_LOGS_DIR

    out_path = DEFAULT_LOGS_DIR / "smoke_vram_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "gpu_name": gpu_name,
                "total_vram_mib": total_vram_mib,
                "sdpa_bf16": sdpa_info,
                "chosen_safe_batch_size": chosen_bs,
                "results": results,
                "estimates_30ep_train_only": estimates,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved smoke test report to: {out_path}")


if __name__ == "__main__":
    main()
