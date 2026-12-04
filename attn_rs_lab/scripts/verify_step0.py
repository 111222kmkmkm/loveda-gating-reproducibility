"""Step-0 equivalence, parameter audit, and gradient flow verification for A/B/C/D.

Acceptance checks:
  1. Using identical input and identical initial seg_head weights in eval() mode:
     - A vs B max_abs_diff < 1e-5 (zero-initialized LoRA should produce identical logits)
     - C vs D max_abs_diff < 1e-5 (zero-initialized LoRA should produce identical logits)
     - A vs C exact numerical deviation is recorded explicitly (W=0, b=3.0 -> sigmoid=0.952574)
  2. Parameter audit for A, B, C, D:
     - Explicitly confirms Q, K, V, O have 4 separate LoRA modules per layer (not fused QKV)
     - Confirms B and D have identical LoRA configurations and parameter counts
     - Reports exact gate parameter count vs LoRA parameter count
  3. Gradient flow check across 2 AdamW steps:
     - Step 1: confirms lora_B, gate_proj.weight, gate_proj.bias, and seg_head receive finite non-zero grads
     - Step 2: confirms lora_A ALSO receives non-zero grads once lora_B moves away from 0
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attn_rs_lab.models.attention_modules import AdaptedDinov2Attention, LoRALinear, probe_sdpa_backend
from attn_rs_lab.models.seg_model import Dinov2SegModel, preset_config
from attn_rs_lab.train import seed_everything


def main() -> None:
    seed = 42
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Step-0 Verification on device={device} (exact train.py init path, NO manual head copy) ===")

    # 1. Probe SDPA backend in fp32 and bf16
    sdpa_fp32 = probe_sdpa_backend(device, torch.float32, seq_len=1025, num_heads=6, head_dim=64)
    sdpa_bf16 = (
        probe_sdpa_backend(device, torch.bfloat16, seq_len=1025, num_heads=6, head_dim=64)
        if device.type == "cuda"
        else None
    )
    print("SDPA fp32 probe:", json.dumps(sdpa_fp32, indent=2))
    if sdpa_bf16:
        print("SDPA bf16 probe:", json.dumps(sdpa_bf16, indent=2))

    # 2. Build A, B, C, D via the EXACT same initialization path as train.py (no state_dict copy!)
    models = {}
    head_hashes = {}
    lora_hashes = {}
    for name in ("A", "B", "C", "D"):
        seed_everything(seed)
        cfg = preset_config(
            name,
            lora_rank=8,
            lora_alpha=16.0,
            gate_init_bias=3.0,
            head_init_seed=seed,
            lora_init_seed=seed,
        )
        model = Dinov2SegModel(cfg).to(device)
        model.eval()
        models[name] = model
        head_hashes[name] = model.head_weight_hash()
        lora_hashes[name] = model.lora_weight_hash()

    print("\n=== Initialization Fingerprint Check (train.py native path) ===")
    for name in ("A", "B", "C", "D"):
        print(f"  [{name}] seg_head_sha256={head_hashes[name][:16]}... | lora_sha256={lora_hashes[name][:16]}...")

    assert len(set(head_hashes.values())) == 1, f"seg_head init mismatch across A/B/C/D: {head_hashes}"
    assert lora_hashes["B"] == lora_hashes["D"] != "none", f"LoRA init mismatch between B and D: {lora_hashes}"
    print("  PASS: All 4 models share bit-for-bit identical seg_head weights, and B==D share identical LoRA_A/B init.")

    # 3. Parameter & LoRA structure audit
    audits = {}
    print("\n=== Parameter Audit (A / B / C / D) ===")
    for name, m in models.items():
        audit = m.audit_parameters()
        audits[name] = audit
        # Verify explicit separate Q/K/V/O LoRA structure
        lora_proj_counts = {"query": 0, "key": 0, "value": 0, "out_proj": 0}
        gate_layer_count = 0
        for layer in m.backbone.encoder.layer:
            attn = layer.attention
            assert isinstance(attn, AdaptedDinov2Attention)
            for proj_name in lora_proj_counts:
                if isinstance(getattr(attn, proj_name), LoRALinear):
                    lora_proj_counts[proj_name] += 1
            if attn.gate_type != "none":
                gate_layer_count += 1
        audit["lora_proj_layer_counts"] = lora_proj_counts
        audit["gated_layer_count"] = gate_layer_count
        print(
            f"  [{name}] total={audit['total_params']:,} | "
            f"trainable={audit['trainable_params']:,} ({audit['trainable_pct']:.2f}%) | "
            f"backbone_tr={audit['backbone_base_trainable']:,} | "
            f"lora_tr={audit['lora_trainable']:,} | "
            f"gate_tr={audit['gate_trainable']:,} | "
            f"head_tr={audit['head_trainable']:,} | "
            f"lora_layers={lora_proj_counts} | gated_layers={gate_layer_count}"
        )

    assert audits["B"]["lora_trainable"] == audits["D"]["lora_trainable"] > 0, "B and D LoRA counts must match!"
    assert audits["B"]["lora_proj_layer_counts"] == {"query": 12, "key": 12, "value": 12, "out_proj": 12}
    assert audits["D"]["lora_proj_layer_counts"] == {"query": 12, "key": 12, "value": 12, "out_proj": 12}
    assert audits["B"]["backbone_base_trainable"] == 0 and audits["D"]["backbone_base_trainable"] == 0

    # 4. Step-0 forward logits equivalence in eval() mode (fp32)
    torch.manual_seed(123)
    x = torch.randn(2, 3, 448, 448, device=device, dtype=torch.float32)
    with torch.no_grad():
        logits = {name: m(x) for name, m in models.items()}

    diff_ab = (logits["A"] - logits["B"]).abs()
    diff_cd = (logits["C"] - logits["D"]).abs()
    diff_ac = (logits["A"] - logits["C"]).abs()
    diff_bd = (logits["B"] - logits["D"]).abs()

    init_gate_val = float(torch.sigmoid(torch.tensor(3.0)).item())
    print("\n=== Step-0 Logits Equivalence Check (eval(), fp32, 448x448) ===")
    print(f"  Initial gate sigmoid(3.0) = {init_gate_val:.6f} (attention branch scale = -{100*(1-init_gate_val):.2f}%)")
    print(f"  A vs B: max_abs_diff={diff_ab.max().item():.3e}, mean_abs_diff={diff_ab.mean().item():.3e}")
    print(f"  C vs D: max_abs_diff={diff_cd.max().item():.3e}, mean_abs_diff={diff_cd.mean().item():.3e}")
    print(f"  A vs C: max_abs_diff={diff_ac.max().item():.3e}, mean_abs_diff={diff_ac.mean().item():.3e}")
    print(f"  B vs D: max_abs_diff={diff_bd.max().item():.3e}, mean_abs_diff={diff_bd.mean().item():.3e}")

    assert diff_ab.max().item() < 1e-5, f"A vs B failed Step-0 check: {diff_ab.max().item()}"
    assert diff_cd.max().item() < 1e-5, f"C vs D failed Step-0 check: {diff_cd.max().item()}"
    print("  PASS: A==B and C==D within 1e-5 tolerance.")

    # 5. Gradient flow verification across 2 optimizer steps (including frozen check)
    print("\n=== Gradient Flow & Freeze Integrity Check (2 AdamW steps) ===")
    y = torch.randint(0, 7, (2, 448, 448), device=device, dtype=torch.long)
    grad_report = {}

    for name in ("A", "B", "C", "D"):
        m = models[name]
        m.train()
        opt = torch.optim.AdamW(m.parameter_groups(backbone_lr=5e-5, head_lr=5e-4, adapter_lr=5e-4))
        step_stats = {}

        for step in (1, 2):
            opt.zero_grad(set_to_none=True)
            out = m(x)
            loss = F.cross_entropy(out, y)
            loss.backward()

            buckets = {"backbone_base": [], "lora_A": [], "lora_B": [], "gate_w": [], "gate_b": [], "head": []}
            frozen_got_grad = []
            nonfinite_grad = []

            for pname, p in m.named_parameters():
                if not p.requires_grad:
                    if p.grad is not None:
                        frozen_got_grad.append(pname)
                    continue
                if p.grad is None:
                    nonfinite_grad.append((pname, "None"))
                    continue
                if not torch.isfinite(p.grad).all():
                    nonfinite_grad.append((pname, "nonfinite"))
                    continue
                gnorm = float(p.grad.norm().item())
                if pname.startswith("seg_head."):
                    buckets["head"].append(gnorm)
                elif pname.endswith(".lora_A"):
                    buckets["lora_A"].append(gnorm)
                elif pname.endswith(".lora_B"):
                    buckets["lora_B"].append(gnorm)
                elif pname.endswith(".gate_proj.weight"):
                    buckets["gate_w"].append(gnorm)
                elif pname.endswith(".gate_proj.bias"):
                    buckets["gate_b"].append(gnorm)
                else:
                    buckets["backbone_base"].append(gnorm)

            assert not frozen_got_grad, f"{name} frozen params got grad: {frozen_got_grad[:5]}"
            assert not nonfinite_grad, f"{name} missing/nonfinite grads: {nonfinite_grad[:5]}"

            opt.step()
            step_stats[f"step{step}"] = {
                k: {
                    "count": len(v),
                    "nonzero": sum(1 for g in v if g > 0.0),
                    "mean_norm": round(sum(v) / len(v), 6) if v else 0.0,
                }
                for k, v in buckets.items()
                if v
            }

        # Strict assertions on step 2 (every trainable bucket must have nonzero gradients)
        for bname, binfo in step_stats["step2"].items():
            assert binfo["nonzero"] == binfo["count"], (
                f"[{name}] step2 bucket {bname} had zero grads: {binfo}"
            )
        grad_report[name] = step_stats
        print(f"  [{name}] step1 -> {step_stats['step1']}")
        print(f"  [{name}] step2 -> {step_stats['step2']}")

    from attn_rs_lab.paths import DEFAULT_LOGS_DIR

    out_path = DEFAULT_LOGS_DIR / "verify_step0_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "device": str(device),
        "sdpa_fp32": sdpa_fp32,
        "sdpa_bf16": sdpa_bf16,
        "seg_head_hashes": head_hashes,
        "lora_hashes": lora_hashes,
        "audits": audits,
        "step0_diffs": {
            "init_gate_sigmoid_3.0": init_gate_val,
            "A_vs_B_max": float(diff_ab.max().item()),
            "A_vs_B_mean": float(diff_ab.mean().item()),
            "C_vs_D_max": float(diff_cd.max().item()),
            "C_vs_D_mean": float(diff_cd.mean().item()),
            "A_vs_C_max": float(diff_ac.max().item()),
            "A_vs_C_mean": float(diff_ac.mean().item()),
            "B_vs_D_max": float(diff_bd.max().item()),
            "B_vs_D_mean": float(diff_bd.mean().item()),
        },
        "grad_report": grad_report,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved verification report to: {out_path}")


if __name__ == "__main__":
    main()
