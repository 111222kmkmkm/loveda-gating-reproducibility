"""Core attention modules for 2x2 factorial experiments on DINOv2 ViT-S/14.

Implements:
- Independent per-projection LoRA (separate low-rank branches on Q, K, V, and O)
  so Q/K/V are NOT fused into a shared LoRA bottleneck, and Q/K vs V/O ablations
  are natively supported without code changes.
- Qwen-style G1 output-gated attention (arXiv:2505.06708): multiplicative sigmoid
  gate applied right after SDPA and before W_O (output.dense).
  Supports elementwise, headwise, and input-independent constant gate variants.
- Explicit SDPA backend probing and reporting.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Wraps an existing nn.Linear with a zero-initialized additive LoRA branch.

    At step 0 (before any optimizer step), lora_B == 0, so output matches the
    wrapped nn.Linear identically up to floating-point addition of 0.0.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {rank}")

        self.base = base_linear
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)

        self.lora_drop = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(
            torch.empty(rank, self.in_features, device=base_linear.weight.device, dtype=base_linear.weight.dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(self.out_features, rank, device=base_linear.weight.device, dtype=base_linear.weight.dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # Freeze wrapped base weights by default; caller can unfreeze if needed.
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(self.lora_drop(x), self.lora_A), self.lora_B)
        return base_out + lora_out * self.scaling

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, scaling={self.scaling:.4f}"
        )


def probe_sdpa_backend(
    device: torch.device,
    dtype: torch.dtype,
    seq_len: int = 1025,
    num_heads: int = 6,
    head_dim: int = 64,
) -> dict:
    """Probes which PyTorch SDPA kernels are eligible for the target tensor shape."""
    q = torch.randn(1, num_heads, seq_len, head_dim, device=device, dtype=dtype)
    k = torch.randn(1, num_heads, seq_len, head_dim, device=device, dtype=dtype)
    v = torch.randn(1, num_heads, seq_len, head_dim, device=device, dtype=dtype)

    info = {
        "device": str(device),
        "dtype": str(dtype),
        "shape": list(q.shape),
        "flash_available": False,
        "mem_efficient_available": False,
        "math_available": False,
        "selected_auto": "unknown",
    }

    if device.type != "cuda":
        info["math_available"] = True
        info["selected_auto"] = "cpu_math"
        return info

    from torch.nn.attention import SDPBackend, sdpa_kernel

    for name, backend in [
        ("flash", SDPBackend.FLASH_ATTENTION),
        ("mem_efficient", SDPBackend.EFFICIENT_ATTENTION),
        ("math", SDPBackend.MATH),
    ]:
        try:
            with sdpa_kernel(backend):
                _ = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            info[f"{name}_available"] = True
        except Exception:
            info[f"{name}_available"] = False

    if info["flash_available"]:
        info["selected_auto"] = "flash_attention"
    elif info["mem_efficient_available"]:
        info["selected_auto"] = "efficient_attention"
    elif info["math_available"]:
        info["selected_auto"] = "math"
    return info


class BottleneckGateProj(nn.Module):
    """Global cross-head low-rank bottleneck gate projection: W_up (W_down x) + b.

    - down: Linear(in_features, rank, bias=False), Kaiming-uniform init
    - up:   Linear(rank, out_features, bias=True), weight=0, bias=init_bias
    At Step 0, W_up=0 guarantees exact equivalence to full element-wise gate (z_0 = init_bias -> sigmoid(3.0)=0.952574),
    while cleanly separating out_features-dim static channel calibration (up.bias) from rank-dim dynamic cross-head modes.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        init_bias: float = 3.0,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        if int(rank) <= 0:
            raise ValueError(f"BottleneckGateProj requires rank > 0, got {rank}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.down = nn.Linear(self.in_features, self.rank, bias=False, device=device, dtype=dtype)
        self.up = nn.Linear(self.rank, self.out_features, bias=True, device=device, dtype=dtype)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        nn.init.constant_(self.up.bias, float(init_bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class AdaptedDinov2Attention(nn.Module):
    """Drop-in replacement for transformers Dinov2Attention.

    Preserves pretrained weights for query, key, value, and output.dense
    (all four are separate nn.Linear layers in HF Dinov2Attention), and supports:
      1. Optional independent LoRA on any subset of ('q', 'k', 'v', 'o').
      2. Optional Qwen-G1 output gating right after SDPA, before output.dense:
           - 'none': standard bidirectional self-attention
           - 'elementwise': gate = sigmoid(W_g x + b_g), shape [B, N, D]
           - 'headwise': gate = sigmoid(W_g x + b_g), shape [B, N, H, 1] broadcast over head_dim
           - 'bottleneck': gate = sigmoid(W_up (W_down x) + b_g), shape [B, N, D] with rank k
           - 'const_elementwise': input-independent learned gate sigmoid(b_g), shape [1, 1, D]
           - 'const_headwise': input-independent learned gate sigmoid(b_g), shape [1, 1, H, 1]
    """

    VALID_GATES = ("none", "elementwise", "headwise", "bottleneck", "const_elementwise", "const_headwise")

    def __init__(
        self,
        orig_attn: nn.Module,
        gate_type: str = "none",
        gate_init_bias: float = 3.0,
        gate_rank: int = 0,
        gate_init_seed: Optional[int] = None,
        lora_targets: Iterable[str] = (),
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if gate_type not in self.VALID_GATES:
            raise ValueError(f"Unsupported gate_type={gate_type!r}. Valid: {self.VALID_GATES}")

        self.num_attention_heads: int = orig_attn.attention.num_attention_heads
        self.attention_head_size: int = orig_attn.attention.attention_head_size
        self.all_head_size: int = orig_attn.attention.all_head_size
        self.hidden_size: int = orig_attn.attention.query.in_features
        self.attn_dropout_prob: float = orig_attn.attention.dropout_prob
        self.scaling: float = self.attention_head_size ** -0.5

        targets = {t.lower() for t in lora_targets}
        unknown = targets - {"q", "k", "v", "o"}
        if unknown:
            raise ValueError(f"Unknown lora_targets: {unknown}")
        self.lora_targets = tuple(sorted(targets))

        def maybe_lora(linear: nn.Linear, key: str) -> nn.Module:
            if key in targets:
                return LoRALinear(linear, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)
            return linear

        # Independent projections (Q, K, V, O are strictly separate linear layers)
        self.query = maybe_lora(orig_attn.attention.query, "q")
        self.key = maybe_lora(orig_attn.attention.key, "k")
        self.value = maybe_lora(orig_attn.attention.value, "v")
        self.out_proj = maybe_lora(orig_attn.output.dense, "o")
        self.out_dropout = orig_attn.output.dropout

        # Optional G1 gate applied directly to post-SDPA context_layer before out_proj
        self.gate_type = gate_type
        self.gate_init_bias = float(gate_init_bias)
        self.gate_rank = int(gate_rank)
        self.gate_proj: Optional[nn.Module] = None
        self.gate_bias_param: Optional[nn.Parameter] = None

        device = orig_attn.attention.query.weight.device
        dtype = orig_attn.attention.query.weight.dtype

        # Isolate gate_proj construction RNG so adding a gate never shifts LoRA_A RNG between B, D, and D_MODE
        with torch.random.fork_rng(devices=[]):
            if gate_type == "elementwise":
                self.gate_proj = nn.Linear(self.hidden_size, self.all_head_size, bias=True, device=device, dtype=dtype)
                nn.init.zeros_(self.gate_proj.weight)
                nn.init.constant_(self.gate_proj.bias, self.gate_init_bias)
            elif gate_type == "headwise":
                self.gate_proj = nn.Linear(self.hidden_size, self.num_attention_heads, bias=True, device=device, dtype=dtype)
                nn.init.zeros_(self.gate_proj.weight)
                nn.init.constant_(self.gate_proj.bias, self.gate_init_bias)
            elif gate_type == "bottleneck":
                if gate_init_seed is not None:
                    torch.manual_seed(int(gate_init_seed))
                self.gate_proj = BottleneckGateProj(
                    in_features=self.hidden_size,
                    out_features=self.all_head_size,
                    rank=self.gate_rank,
                    init_bias=self.gate_init_bias,
                    device=device,
                    dtype=dtype,
                )
            elif gate_type == "const_elementwise":
                self.gate_bias_param = nn.Parameter(
                    torch.full((1, 1, self.all_head_size), self.gate_init_bias, device=device, dtype=dtype)
                )
            elif gate_type == "const_headwise":
                self.gate_bias_param = nn.Parameter(
                    torch.full((1, 1, self.num_attention_heads, 1), self.gate_init_bias, device=device, dtype=dtype)
                )

        # Diagnostic hook toggle (disabled by default during training to preserve SDPA speed)
        self.capture_gate_stats: bool = False
        self.last_gate_mean: Optional[float] = None
        self.last_gate_std: Optional[float] = None

    def _compute_gate(self, hidden_states: torch.Tensor) -> Optional[torch.Tensor]:
        if self.gate_type == "none":
            return None
        if self.gate_type in ("elementwise", "bottleneck"):
            return torch.sigmoid(self.gate_proj(hidden_states))
        if self.gate_type == "headwise":
            # [B, N, H] -> [B, N, H, 1]
            return torch.sigmoid(self.gate_proj(hidden_states)).unsqueeze(-1)
        if self.gate_type == "const_elementwise":
            return torch.sigmoid(self.gate_bias_param)
        if self.gate_type == "const_headwise":
            return torch.sigmoid(self.gate_bias_param)
        raise RuntimeError(f"Unexpected gate_type={self.gate_type}")

    def forward(
        self,
        hidden_states: torch.Tensor,
        head_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q = self.query(hidden_states).view(bsz, seq_len, self.num_attention_heads, self.attention_head_size).transpose(1, 2)
        k = self.key(hidden_states).view(bsz, seq_len, self.num_attention_heads, self.attention_head_size).transpose(1, 2)
        v = self.value(hidden_states).view(bsz, seq_len, self.num_attention_heads, self.attention_head_size).transpose(1, 2)

        drop_p = self.attn_dropout_prob if self.training else 0.0
        context = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=drop_p,
            is_causal=False,
            scale=self.scaling,
        )
        # context: [B, H, N, Dh] -> [B, N, H, Dh]
        context = context.transpose(1, 2).contiguous()

        gate = self._compute_gate(hidden_states)
        if gate is not None:
            if self.capture_gate_stats:
                with torch.no_grad():
                    self.last_gate_mean = float(gate.mean().item())
                    self.last_gate_std = float(gate.std().item())
            if self.gate_type in ("headwise", "const_headwise"):
                context = (context * gate).reshape(bsz, seq_len, self.all_head_size)
            else:
                context = context.reshape(bsz, seq_len, self.all_head_size) * gate
        else:
            context = context.reshape(bsz, seq_len, self.all_head_size)

        if head_mask is not None:
            raise NotImplementedError("head_mask is not supported in AdaptedDinov2Attention.")

        out = self.out_proj(context)
        out = self.out_dropout(out)
        return out
