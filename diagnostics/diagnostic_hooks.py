"""
diagnostic_hooks.py — PyTorch forward-hook utilities for GR00T N1.5 diagnostics.

Implements BlindVLA-style probes for:
  1. VLM embedding extraction (for t-SNE / UMAP representation-collapse analysis)
  2. Vision-encoder self-attention extraction (for attention-sink analysis)
  3. DiT cross-attention extraction (action tokens attending to VL features)

Architecture reference (GR00T N1.5):
  ┌─────────────────────────────────────────────────────────────────┐
  │  GR00T_N1_5                                                    │
  │  ├── backbone  (EagleBackbone)                                 │
  │  │   ├── eagle_model  (Eagle2_5_VLForConditionalGeneration)    │
  │  │   │   ├── vision_model  (SiglipVisionModel)                │
  │  │   │   │   └── vision_model.encoder.layers[-1].self_attn     │  ← HOOK 2a
  │  │   │   ├── mlp1  (Linear 1152→2048)                         │
  │  │   │   └── language_model  (Qwen3ForCausalLM)               │
  │  │   └── eagle_linear  (Linear 2048→1536)                     │  ← HOOK 1
  │  │       output: backbone_features [B, seq, 1536]              │
  │  └── action_head  (FlowmatchingActionHead)                    │
  │      ├── vlln + vl_self_attention  (post-processing VL feats)  │
  │      ├── state_encoder / action_encoder                        │
  │      └── model  (DiT)                                          │
  │          └── transformer_blocks[i].attn1                       │  ← HOOK 2b
  └─────────────────────────────────────────────────────────────────┘

Usage:
    from diagnostic_hooks import (
        VLMEmbeddingHook,
        VisionAttentionHook,
        DiTCrossAttentionHook,
    )

    vlm_hook = VLMEmbeddingHook()
    vlm_hook.register(model)  # model is GR00T_N1_5

    # run inference ...
    vlm_hook.save("output_dir/step_0042.pt")
    vlm_hook.remove()
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helper: generic hook storage
# ---------------------------------------------------------------------------
@dataclass
class _HookState:
    """Mutable container shared between a hook closure and its owner."""
    data: Dict[str, torch.Tensor] = field(default_factory=dict)
    handles: List[torch.utils.hooks.RemovableHook] = field(default_factory=list)


# ═══════════════════════════════════════════════════════════════════════════
# HOOK 1 — VLM Embedding Extraction (for t-SNE / UMAP)
# ═══════════════════════════════════════════════════════════════════════════
class VLMEmbeddingHook:
    """
    Captures the *backbone_features* tensor — the dense VLM representation
    **after** the Eagle VLM + linear projection but **before** the
    FlowMatching DiT processes them into actions.

    Hook target: ``model.backbone`` (EagleBackbone.forward output)

    The captured tensor has shape ``[B, seq_len, 1536]`` and contains the
    joint vision-language features that serve as the conditioning signal
    for the diffusion action head.
    """

    def __init__(self):
        self._state = _HookState()

    # ---- public API -------------------------------------------------------
    def register(self, model: nn.Module) -> "VLMEmbeddingHook":
        """Attach the hook to ``model.backbone``."""
        backbone = model.backbone  # EagleBackbone
        handle = backbone.register_forward_hook(self._hook_fn)
        self._state.handles.append(handle)
        print("[DiagHook] VLMEmbeddingHook registered on model.backbone")
        return self

    def remove(self):
        for h in self._state.handles:
            h.remove()
        self._state.handles.clear()
        print("[DiagHook] VLMEmbeddingHook removed")

    @property
    def embeddings(self) -> Optional[torch.Tensor]:
        """Last captured backbone_features tensor [B, seq, 1536]."""
        return self._state.data.get("backbone_features")

    @property
    def attention_mask(self) -> Optional[torch.Tensor]:
        """Last captured backbone_attention_mask tensor [B, seq]."""
        return self._state.data.get("backbone_attention_mask")

    def save(self, path: str, extra_metadata: Optional[Dict[str, Any]] = None):
        """Persist the captured embedding to a ``.pt`` file."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "backbone_features": self.embeddings.detach().cpu()
            if self.embeddings is not None
            else None,
            "backbone_attention_mask": self.attention_mask.detach().cpu()
            if self.attention_mask is not None
            else None,
        }
        if extra_metadata:
            payload["metadata"] = extra_metadata
        torch.save(payload, path)
        print(f"[DiagHook] VLM embeddings saved → {path}")

    # ---- hook callback ----------------------------------------------------
    def _hook_fn(self, module: nn.Module, input: Any, output: Any):
        """Forward-hook callback for EagleBackbone.forward."""
        # EagleBackbone.forward returns a BatchFeature with keys:
        #   backbone_features  [B, seq, 1536]
        #   backbone_attention_mask  [B, seq]
        if hasattr(output, "backbone_features"):
            self._state.data["backbone_features"] = output["backbone_features"].detach()
        if hasattr(output, "backbone_attention_mask"):
            self._state.data["backbone_attention_mask"] = output[
                "backbone_attention_mask"
            ].detach()


# ═══════════════════════════════════════════════════════════════════════════
# HOOK 2a — Vision Encoder (SiglipVisionModel) Self-Attention
# ═══════════════════════════════════════════════════════════════════════════
class VisionAttentionHook:
    """
    Extracts attention weights from the last layer of the SiglipVisionModel
    encoder inside Eagle2.5-VL.

    Because GR00T N1.5 uses ``flash_attention_2`` by default, attention
    weights are **not** returned by the model.  Instead, this hook captures
    the **input** hidden states to the last self-attention layer, manually
    projects Q and K, and computes attention weights:

        attn_weights = softmax(Q @ K^T / sqrt(d_head))

    The result is a tensor of shape ``[B, num_heads, num_patches, num_patches]``.

    To obtain a per-patch importance score suitable for heatmap overlay:
        1. Average over heads  → ``[B, num_patches, num_patches]``
        2. Take the CLS-row or mean-row  → ``[B, num_patches]``
        3. Reshape to ``[B, H_grid, W_grid]``  (H_grid = W_grid = img_size // patch_size)

    Hook target:
        ``model.backbone.eagle_model.vision_model.vision_model.encoder.layers[-1].self_attn``

    SiglipVisionModel config (from config.json):
        image_size   = 224
        patch_size   = 14
        num_patches  = (224/14)^2 = 256  →  16×16 grid
        num_heads    = 16
        hidden_size  = 1152
        head_dim     = 1152 / 16 = 72
    """

    def __init__(self, layer_index: int = -1):
        """
        Args:
            layer_index: Which encoder layer to hook (default -1 = last).
        """
        self._state = _HookState()
        self.layer_index = layer_index

    # ---- public API -------------------------------------------------------
    def register(self, model: nn.Module) -> "VisionAttentionHook":
        """Attach the hook to the SiglipVisionModel attention layer."""
        # Navigate to: model.backbone.eagle_model.vision_model
        # SiglipVisionModel wraps SiglipVisionTransformer as .vision_model
        eagle_model = model.backbone.eagle_model
        siglip: nn.Module = eagle_model.vision_model  # SiglipVisionModel

        # SiglipVisionModel.vision_model → SiglipVisionTransformer
        # SiglipVisionTransformer.encoder.layers → ModuleList[SiglipEncoderLayer]
        encoder_layers = siglip.vision_model.encoder.layers
        target_layer = encoder_layers[self.layer_index]
        self_attn = target_layer.self_attn  # SiglipAttention / SiglipFlashAttention2

        # We hook the *entire* self_attn module so we can access its
        # q_proj / k_proj weights to manually compute attention weights.
        handle = self_attn.register_forward_hook(self._hook_fn)
        self._state.handles.append(handle)

        # Store a reference to q/k projections for manual computation
        self._q_proj = self_attn.q_proj
        self._k_proj = self_attn.k_proj
        self._num_heads = self_attn.num_heads
        self._head_dim = self_attn.head_dim

        layer_idx = self.layer_index if self.layer_index >= 0 else len(encoder_layers) + self.layer_index
        print(
            f"[DiagHook] VisionAttentionHook registered on "
            f"vision_model encoder layer {layer_idx} self_attn  "
            f"(heads={self._num_heads}, head_dim={self._head_dim})"
        )
        return self

    def remove(self):
        for h in self._state.handles:
            h.remove()
        self._state.handles.clear()
        self._q_proj = None
        self._k_proj = None
        print("[DiagHook] VisionAttentionHook removed")

    @property
    def attention_weights(self) -> Optional[torch.Tensor]:
        """Attention weights ``[B, num_heads, num_patches, num_patches]``."""
        return self._state.data.get("attn_weights")

    @property
    def attention_map(self) -> Optional[torch.Tensor]:
        """
        Head-averaged, mean-row attention importance.
        Shape: ``[B, num_patches]``  (can be reshaped to ``[B, H, W]``).
        """
        w = self.attention_weights
        if w is None:
            return None
        # Average over heads → [B, N, N], then mean over the query dim → [B, N]
        return w.mean(dim=1).mean(dim=1)

    def save(self, path: str, extra_metadata: Optional[Dict[str, Any]] = None):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "attn_weights": self.attention_weights.detach().cpu()
            if self.attention_weights is not None
            else None,
            "attn_map": self.attention_map.detach().cpu()
            if self.attention_map is not None
            else None,
        }
        if extra_metadata:
            payload["metadata"] = extra_metadata
        torch.save(payload, path)
        print(f"[DiagHook] Vision attention saved → {path}")

    # ---- hook callback ----------------------------------------------------
    def _hook_fn(self, module: nn.Module, input: Any, output: Any):
        """
        Forward-hook on SiglipAttention / SiglipFlashAttention2.

        With flash-attention the module does NOT return attention weights,
        so we recompute them from the first positional argument
        (hidden_states) using the module's q_proj / k_proj weights.
        """
        # input is a tuple; first element is hidden_states [B, N, C]
        hidden_states = input[0]
        B, N, C = hidden_states.shape

        # Project Q and K using the same weights the model uses
        with torch.no_grad():
            q = self._q_proj(hidden_states)  # [B, N, C]
            k = self._k_proj(hidden_states)  # [B, N, C]

            # Reshape to multi-head: [B, num_heads, N, head_dim]
            q = q.view(B, N, self._num_heads, self._head_dim).transpose(1, 2)
            k = k.view(B, N, self._num_heads, self._head_dim).transpose(1, 2)

            # Compute scaled dot-product attention weights
            scale = math.sqrt(self._head_dim)
            attn = torch.matmul(q, k.transpose(-2, -1)) / scale  # [B, H, N, N]
            attn = F.softmax(attn, dim=-1)

        self._state.data["attn_weights"] = attn.detach()


# ═══════════════════════════════════════════════════════════════════════════
# HOOK 2b — DiT Cross-Attention (action tokens → VL features)
# ═══════════════════════════════════════════════════════════════════════════
class DiTCrossAttentionHook:
    """
    Extracts cross-attention weights from the DiT inside the
    FlowmatchingActionHead.

    In the DiT, even-indexed transformer blocks perform **cross-attention**
    where the action/state tokens (queries) attend to VL backbone features
    (keys/values).  Odd-indexed blocks perform self-attention (if
    ``interleave_self_attention`` is enabled).

    This hook captures the last cross-attention block's weights, showing
    *what parts of the VL context the action head focuses on* during
    each denoising step.

    Hook target:
        ``model.action_head.model.transformer_blocks[block_index].attn1``

    The ``Attention`` module (from ``diffusers``) in cross-attention mode
    uses ``hidden_states`` for Q and ``encoder_hidden_states`` for K/V.
    """

    def __init__(self, block_index: int = -2):
        """
        Args:
            block_index: Which transformer block in the DiT to hook.
                         Default -2 → the last cross-attention (even) block
                         when num_layers is even (default 12 → block 10).
        """
        self._state = _HookState()
        self._denoising_step_attns: List[torch.Tensor] = []
        self.block_index = block_index

    # ---- public API -------------------------------------------------------
    def register(self, model: nn.Module) -> "DiTCrossAttentionHook":
        """Attach the hook to a DiT cross-attention block."""
        dit: nn.Module = model.action_head.model  # DiT
        blocks = dit.transformer_blocks
        target_block = blocks[self.block_index]
        attn_module = target_block.attn1  # diffusers Attention

        # Grab the to_q / to_k projections for manual weight computation
        self._to_q = attn_module.to_q
        self._to_k = attn_module.to_k
        self._num_heads = attn_module.heads
        inner_dim = attn_module.to_q.out_features
        self._head_dim = inner_dim // self._num_heads

        # Whether this block actually does cross-attention
        self._is_cross = target_block.cross_attention_dim is not None

        handle = target_block.register_forward_hook(self._hook_fn)
        self._state.handles.append(handle)

        blk_idx = self.block_index if self.block_index >= 0 else len(blocks) + self.block_index
        print(
            f"[DiagHook] DiTCrossAttentionHook registered on "
            f"DiT block {blk_idx} ({'cross' if self._is_cross else 'self'}-attn, "
            f"heads={self._num_heads}, head_dim={self._head_dim})"
        )
        return self

    def remove(self):
        for h in self._state.handles:
            h.remove()
        self._state.handles.clear()
        self._to_q = None
        self._to_k = None
        print("[DiagHook] DiTCrossAttentionHook removed")

    def reset_denoising_cache(self):
        """Call before a new inference pass to clear per-step attention cache."""
        self._denoising_step_attns.clear()

    @property
    def attention_weights(self) -> Optional[torch.Tensor]:
        """Most recent cross-attention weights ``[B, H, T_q, T_kv]``."""
        return self._state.data.get("cross_attn_weights")

    @property
    def all_denoising_step_attns(self) -> List[torch.Tensor]:
        """Attention weights collected across all denoising steps."""
        return self._denoising_step_attns

    def save(self, path: str, extra_metadata: Optional[Dict[str, Any]] = None):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "cross_attn_weights": self.attention_weights.detach().cpu()
            if self.attention_weights is not None
            else None,
            "all_denoising_steps": [a.detach().cpu() for a in self._denoising_step_attns],
        }
        if extra_metadata:
            payload["metadata"] = extra_metadata
        torch.save(payload, path)
        print(f"[DiagHook] DiT cross-attention saved → {path}")

    # ---- hook callback ----------------------------------------------------
    def _hook_fn(self, module: nn.Module, input: Any, output: Any):
        """
        Forward-hook on BasicTransformerBlock.

        BasicTransformerBlock.forward signature:
            (hidden_states, attention_mask, encoder_hidden_states,
             encoder_attention_mask, temb)

        For cross-attention blocks, encoder_hidden_states carries the
        VL features (keys/values).
        """
        # input is a tuple of positional args
        hidden_states = input[0]  # [B, T_q, D]  (state + future + action tokens)

        if self._is_cross and len(input) > 2 and input[2] is not None:
            encoder_hidden_states = input[2]  # [B, T_kv, D]  (VL features)
        else:
            encoder_hidden_states = hidden_states  # self-attention fallback

        B = hidden_states.shape[0]
        T_q = hidden_states.shape[1]
        T_kv = encoder_hidden_states.shape[1]

        with torch.no_grad():
            # The BasicTransformerBlock normalizes before passing to attn1.
            # For ada_norm: norm1(hidden_states, temb), otherwise norm1(hidden_states).
            # We'll apply the same normalization.
            temb = input[4] if len(input) > 4 else None
            block = module  # BasicTransformerBlock

            if hasattr(block, 'norm_type') and block.norm_type == "ada_norm" and temb is not None:
                norm_hidden_states = block.norm1(hidden_states, temb)
            else:
                norm_hidden_states = block.norm1(hidden_states)

            q = self._to_q(norm_hidden_states)  # [B, T_q, inner_dim]
            k = self._to_k(encoder_hidden_states)  # [B, T_kv, inner_dim]

            # Reshape to multi-head
            q = q.view(B, T_q, self._num_heads, self._head_dim).transpose(1, 2)
            k = k.view(B, T_kv, self._num_heads, self._head_dim).transpose(1, 2)

            scale = math.sqrt(self._head_dim)
            attn = torch.matmul(q, k.transpose(-2, -1)) / scale
            attn = F.softmax(attn, dim=-1)  # [B, H, T_q, T_kv]

        self._state.data["cross_attn_weights"] = attn.detach()
        self._denoising_step_attns.append(attn.detach())


# ═══════════════════════════════════════════════════════════════════════════
# Convenience: register all hooks at once
# ═══════════════════════════════════════════════════════════════════════════
def register_all_hooks(
    model: nn.Module,
    vision_layer_index: int = -1,
    dit_block_index: int = -2,
) -> Dict[str, Any]:
    """
    Register all three diagnostic hooks on a GR00T_N1_5 model.

    Returns a dict of hook objects keyed by name.
    """
    vlm_hook = VLMEmbeddingHook().register(model)
    vis_hook = VisionAttentionHook(layer_index=vision_layer_index).register(model)
    dit_hook = DiTCrossAttentionHook(block_index=dit_block_index).register(model)
    return {
        "vlm_embedding": vlm_hook,
        "vision_attention": vis_hook,
        "dit_cross_attention": dit_hook,
    }


def remove_all_hooks(hooks: Dict[str, Any]):
    """Remove all hooks returned by ``register_all_hooks``."""
    for hook in hooks.values():
        hook.remove()


def save_all_hooks(
    hooks: Dict[str, Any],
    output_dir: str,
    step_id: int = 0,
    extra_metadata: Optional[Dict[str, Any]] = None,
):
    """Persist all captured data to ``output_dir``."""
    os.makedirs(output_dir, exist_ok=True)
    hooks["vlm_embedding"].save(
        os.path.join(output_dir, f"vlm_embeddings_step{step_id:05d}.pt"),
        extra_metadata=extra_metadata,
    )
    hooks["vision_attention"].save(
        os.path.join(output_dir, f"vision_attn_step{step_id:05d}.pt"),
        extra_metadata=extra_metadata,
    )
    hooks["dit_cross_attention"].save(
        os.path.join(output_dir, f"dit_cross_attn_step{step_id:05d}.pt"),
        extra_metadata=extra_metadata,
    )
