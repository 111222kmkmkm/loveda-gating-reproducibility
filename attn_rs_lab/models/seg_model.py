"""DINOv2 ViT-S/14 segmentation model and 2x2 factorial factory (A, B, C, D).

Architecture:
- Backbone: facebook/dinov2-small (ViT-S/14, D=384, H=6, L=12, patch_size=14)
- Multi-layer feature extraction: layers (3, 6, 9, 12) (1-indexed), all at spatial
  grid (H/14, W/14) = 32x32 for 448x448 input.
- Segmentation head: GroupNorm-based lightweight multi-layer fusion + progressive
  upsampling decoder (batch-size invariant for 8 GB VRAM physical batch sizes).
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Dinov2Model

from .attention_modules import AdaptedDinov2Attention
from ..paths import DEFAULT_HF_CACHE

DEFAULT_MODEL_ID = "facebook/dinov2-small"


@dataclass
class ExperimentModelConfig:
    model_id: str = DEFAULT_MODEL_ID
    cache_dir: str = str(DEFAULT_HF_CACHE)
    num_classes: int = 7
    out_layers: Tuple[int, ...] = (3, 6, 9, 12)  # 1-indexed transformer layers
    decoder_channels: int = 192
    # Attention structure factor
    gate_type: str = "none"  # none | elementwise | headwise | bottleneck | const_elementwise | const_headwise
    gate_init_bias: float = 3.0
    gate_rank: int = 0  # required > 0 when gate_type == "bottleneck" (e.g., 6 or 16)
    gate_layers: Optional[Tuple[int, ...]] = None  # None -> all 12 layers (1..12)
    # Fine-tuning strategy factor
    ft_mode: str = "full"  # full | lora
    lora_targets: Tuple[str, ...] = ("q", "k", "v", "o")
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lora_layers: Optional[Tuple[int, ...]] = None  # None -> all 12 layers (1..12)
    # Activation checkpointing for VRAM savings if needed
    gradient_checkpointing: bool = False
    # Isolated seeds so seg_head (and LoRA_A) init is invariant across A/B/C/D
    head_init_seed: int = 42
    lora_init_seed: int = 42


def preset_config(preset: str, **overrides) -> ExperimentModelConfig:
    """Returns canonical A/B/C/D configs for the 2x2 factorial design."""
    p = preset.upper()
    presets = {
        "A": dict(gate_type="none", ft_mode="full"),
        "B": dict(gate_type="none", ft_mode="lora"),
        "C": dict(gate_type="elementwise", ft_mode="full"),
        "D": dict(gate_type="elementwise", ft_mode="lora"),
        # Optional follow-up controls already wired in:
        "C_HEAD": dict(gate_type="headwise", ft_mode="full"),
        "D_HEAD": dict(gate_type="headwise", ft_mode="lora"),
        "D_MODE": dict(gate_type="bottleneck", ft_mode="lora"),
        "C_MODE": dict(gate_type="bottleneck", ft_mode="full"),
        "D_CONST": dict(gate_type="const_elementwise", ft_mode="lora"),
    }
    if p not in presets:
        raise ValueError(f"Unknown preset={preset!r}. Available: {sorted(presets.keys())}")
    kwargs = {**presets[p], **overrides}
    cfg = ExperimentModelConfig(**kwargs)
    if cfg.gate_type == "bottleneck" and int(cfg.gate_rank) <= 0:
        raise ValueError(f"Preset {preset!r} (gate_type='bottleneck') requires gate_rank > 0, got {cfg.gate_rank}")
    return cfg


class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, groups: int = 16) -> None:
        super().__init__()
        num_groups = min(groups, out_ch)
        while out_ch % num_groups != 0:
            num_groups -= 1
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.GroupNorm(num_groups, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MultiLayerSegHead(nn.Module):
    """Lightweight GroupNorm multi-depth fusion & progressive upsampling decoder.

    Note: In a plain ViT (DINOv2 ViT-S/14), layers (3, 6, 9, 12) share the same
    token grid (32x32 for 448x448 input) while encoding different semantic depths.
    """

    def __init__(
        self,
        in_channels: int = 384,
        num_layers: int = 4,
        mid_channels: int = 192,
        num_classes: int = 7,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        per_layer_ch = mid_channels // 2  # e.g., 96 -> 4*96 = 384
        self.layer_projs = nn.ModuleList(
            [ConvGNAct(in_channels, per_layer_ch, kernel_size=1) for _ in range(num_layers)]
        )
        self.fuse = nn.Sequential(
            ConvGNAct(per_layer_ch * num_layers, mid_channels, kernel_size=3),
            ConvGNAct(mid_channels, mid_channels, kernel_size=3),
        )
        # Progressive upsampling: 32 -> 64 -> 128 -> 256 -> target (448)
        self.up1 = ConvGNAct(mid_channels, mid_channels // 2, kernel_size=3)
        self.up2 = ConvGNAct(mid_channels // 2, mid_channels // 4, kernel_size=3)
        self.drop = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Conv2d(mid_channels // 4, num_classes, kernel_size=1)

    def forward(self, feature_maps: Sequence[torch.Tensor], output_size: Tuple[int, int]) -> torch.Tensor:
        projected = [proj(feat) for proj, feat in zip(self.layer_projs, feature_maps)]
        x = torch.cat(projected, dim=1)
        x = self.fuse(x)

        h, w = x.shape[-2:]
        x = F.interpolate(x, size=(h * 2, w * 2), mode="bilinear", align_corners=False)
        x = self.up1(x)
        x = F.interpolate(x, size=(h * 4, w * 4), mode="bilinear", align_corners=False)
        x = self.up2(x)
        x = self.drop(x)
        logits = self.classifier(x)
        if logits.shape[-2:] != output_size:
            logits = F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)
        return logits


class Dinov2SegModel(nn.Module):
    def __init__(self, cfg: ExperimentModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        cache_dir = Path(cfg.cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(cache_dir))

        # Force token=False to avoid expired local HF token errors on public repos
        self.backbone = Dinov2Model.from_pretrained(
            cfg.model_id,
            revision="ed25f3a31f01632728cabb09d1542f84ab7b0056" if cfg.model_id == DEFAULT_MODEL_ID else "main",
            cache_dir=str(cache_dir),
            token=False,
        )
        self.patch_size: int = int(self.backbone.config.patch_size)
        self.hidden_size: int = int(self.backbone.config.hidden_size)
        self.num_layers: int = int(self.backbone.config.num_hidden_layers)

        for idx in cfg.out_layers:
            if not (1 <= idx <= self.num_layers):
                raise ValueError(f"out_layer {idx} out of range 1..{self.num_layers}")

        gate_layer_set = set(range(1, self.num_layers + 1)) if cfg.gate_layers is None else set(cfg.gate_layers)
        lora_layer_set = set(range(1, self.num_layers + 1)) if cfg.lora_layers is None else set(cfg.lora_layers)

        # Replace every attention module uniformly with AdaptedDinov2Attention so
        # attention kernel execution (F.scaled_dot_product_attention) is identical across A/B/C/D!
        # Isolate LoRA/gate construction RNG so B & D share identical LoRA_A init and
        # never perturb global RNG state before seg_head initialization.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.lora_init_seed)
            for layer_idx_0, layer in enumerate(self.backbone.encoder.layer):
                layer_idx_1 = layer_idx_0 + 1
                layer_gate = cfg.gate_type if layer_idx_1 in gate_layer_set else "none"
                layer_lora = cfg.lora_targets if (cfg.ft_mode == "lora" and layer_idx_1 in lora_layer_set) else ()

                layer.attention = AdaptedDinov2Attention(
                    orig_attn=layer.attention,
                    gate_type=layer_gate,
                    gate_init_bias=cfg.gate_init_bias,
                    gate_rank=cfg.gate_rank,
                    gate_init_seed=cfg.lora_init_seed + 10000 + layer_idx_0,
                    lora_targets=layer_lora,
                    lora_rank=cfg.lora_rank,
                    lora_alpha=cfg.lora_alpha,
                    lora_dropout=cfg.lora_dropout,
                )

        # Configure freezing / trainability strictly according to ft_mode
        self._apply_trainability()

        if cfg.gradient_checkpointing:
            self.backbone.gradient_checkpointing_enable()

        # Isolate seg_head RNG so A/B/C/D with the same head_init_seed always get
        # bit-for-bit identical initial seg_head weights in both training and verification.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.head_init_seed)
            self.seg_head = MultiLayerSegHead(
                in_channels=self.hidden_size,
                num_layers=len(cfg.out_layers),
                mid_channels=cfg.decoder_channels,
                num_classes=cfg.num_classes,
            )

    def head_weight_hash(self) -> str:
        """SHA-256 fingerprint of all seg_head tensors (CPU fp32 bytes) for init auditing."""
        h = hashlib.sha256()
        for name, tensor in self.seg_head.state_dict().items():
            h.update(name.encode("utf-8"))
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def lora_weight_hash(self) -> str:
        """SHA-256 fingerprint of all LoRA A/B tensors (or 'none' if no LoRA layers)."""
        h = hashlib.sha256()
        found = False
        for name, p in self.named_parameters():
            if ".lora_A" in name or ".lora_B" in name:
                found = True
                h.update(name.encode("utf-8"))
                h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest() if found else "none"

    def gate_weight_hash(self) -> str:
        """SHA-256 fingerprint of all gate parameters (or 'none' if no gate layers)."""
        h = hashlib.sha256()
        found = False
        for name, p in self.named_parameters():
            if ".gate_proj." in name or ".gate_bias_param" in name:
                found = True
                h.update(name.encode("utf-8"))
                h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest() if found else "none"

    def _apply_trainability(self) -> None:
        if self.cfg.ft_mode == "full":
            for p in self.backbone.parameters():
                p.requires_grad_(True)
            # mask_token is only used for masked-image-modeling pretraining, never in seg forward
            if hasattr(self.backbone.embeddings, "mask_token"):
                self.backbone.embeddings.mask_token.requires_grad_(False)
        elif self.cfg.ft_mode == "lora":
            # Freeze all backbone parameters first
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            # Unfreeze ONLY LoRA parameters and newly added gate parameters
            for name, p in self.backbone.named_parameters():
                if (
                    ".lora_A" in name
                    or ".lora_B" in name
                    or ".gate_proj." in name
                    or ".gate_bias_param" in name
                ):
                    p.requires_grad_(True)
        else:
            raise ValueError(f"Unsupported ft_mode={self.cfg.ft_mode!r}. Use 'full' or 'lora'.")

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        bsz, _, h, w = pixel_values.shape
        if h % self.patch_size != 0 or w % self.patch_size != 0:
            raise ValueError(
                f"Input spatial size ({h}, {w}) must be divisible by patch_size={self.patch_size}."
            )

        outputs = self.backbone(
            pixel_values=pixel_values,
            output_hidden_states=True,
            interpolate_pos_encoding=True,
            return_dict=True,
        )
        # hidden_states[0] is patch+pos embedding; hidden_states[k] is output of layer k (1-indexed).
        # For the final layer, use outputs.last_hidden_state (which includes backbone.layernorm).
        hidden_states = outputs.hidden_states
        gh, gw = h // self.patch_size, w // self.patch_size
        num_register_tokens = int(getattr(self.backbone.config, "num_register_tokens", 0))
        patch_start = 1 + num_register_tokens

        feature_maps: List[torch.Tensor] = []
        for idx in self.cfg.out_layers:
            seq = outputs.last_hidden_state if idx == self.num_layers else hidden_states[idx]
            tokens = seq[:, patch_start:, :]  # [B, gh*gw, D]
            fmap = tokens.transpose(1, 2).reshape(bsz, self.hidden_size, gh, gw)
            feature_maps.append(fmap)

        logits = self.seg_head(feature_maps, output_size=(h, w))
        return logits

    def audit_parameters(self) -> Dict[str, object]:
        """Returns exact breakdown of total & trainable parameters by component."""
        buckets = {
            "backbone_base_total": 0,
            "backbone_base_trainable": 0,
            "lora_total": 0,
            "lora_trainable": 0,
            "gate_total": 0,
            "gate_trainable": 0,
            "gate_dynamic_trainable": 0,
            "gate_static_bias_trainable": 0,
            "head_total": 0,
            "head_trainable": 0,
        }
        trainable_names: List[str] = []

        for name, p in self.named_parameters():
            n = p.numel()
            tr = p.requires_grad
            if tr:
                trainable_names.append(name)
            if name.startswith("seg_head."):
                buckets["head_total"] += n
                if tr:
                    buckets["head_trainable"] += n
            elif ".lora_A" in name or ".lora_B" in name:
                buckets["lora_total"] += n
                if tr:
                    buckets["lora_trainable"] += n
            elif ".gate_proj." in name or ".gate_bias_param" in name:
                buckets["gate_total"] += n
                if tr:
                    buckets["gate_trainable"] += n
                    if name.endswith(".bias") or ".gate_bias_param" in name:
                        buckets["gate_static_bias_trainable"] += n
                    else:
                        buckets["gate_dynamic_trainable"] += n
            else:
                buckets["backbone_base_total"] += n
                if tr:
                    buckets["backbone_base_trainable"] += n

        total_params = (
            buckets["backbone_base_total"]
            + buckets["lora_total"]
            + buckets["gate_total"]
            + buckets["head_total"]
        )
        backbone_trainable_params = (
            buckets["backbone_base_trainable"]
            + buckets["lora_trainable"]
            + buckets["gate_trainable"]
        )
        adapter_trainable_params = buckets["lora_trainable"] + buckets["gate_trainable"]
        trainable_params = backbone_trainable_params + buckets["head_trainable"]
        return {
            **buckets,
            "backbone_trainable_params": backbone_trainable_params,
            "adapter_trainable_params": adapter_trainable_params,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
            "num_trainable_tensors": len(trainable_names),
            "trainable_tensor_sample": trainable_names[:16],
        }

    def parameter_groups(
        self,
        backbone_lr: float,
        head_lr: float,
        adapter_lr: Optional[float] = None,
        weight_decay: float = 0.01,
    ) -> List[dict]:
        """Separates backbone, adapter (LoRA/gate), and segmentation head parameter groups."""
        if adapter_lr is None:
            adapter_lr = head_lr

        groups = {
            "backbone_decay": [],
            "backbone_no_decay": [],
            "adapter_decay": [],
            "adapter_no_decay": [],
            "head_decay": [],
            "head_no_decay": [],
        }
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            no_decay = (
                p.ndim <= 1
                or name.endswith(".bias")
                or "layernorm" in name.lower()
                or "layer_scale" in name.lower()
                or "pos_embed" in name.lower()
                or "cls_token" in name.lower()
                or "gate_bias_param" in name
            )
            if name.startswith("seg_head."):
                key = "head_no_decay" if no_decay else "head_decay"
            elif ".lora_" in name or ".gate_proj." in name or ".gate_bias_param" in name:
                key = "adapter_no_decay" if no_decay else "adapter_decay"
            else:
                key = "backbone_no_decay" if no_decay else "backbone_decay"
            groups[key].append(p)

        param_groups = []
        lr_map = {
            "backbone": backbone_lr,
            "adapter": adapter_lr,
            "head": head_lr,
        }
        for k, params in groups.items():
            if not params:
                continue
            prefix = k.split("_")[0]
            wd = 0.0 if k.endswith("no_decay") else weight_decay
            param_groups.append({"params": params, "lr": lr_map[prefix], "weight_decay": wd, "name": k})
        return param_groups
