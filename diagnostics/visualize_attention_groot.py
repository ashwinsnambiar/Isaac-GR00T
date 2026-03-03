#!/usr/bin/env python3
"""
visualize_attention_groot.py — BlindVLA-style attention heatmap overlay
for GR00T N1.5, diagnosing *Attention Sinks*.

This script takes raw attention weight files (produced by
``VisionAttentionHook`` or ``DiTCrossAttentionHook`` in
``diagnostic_hooks.py``), reshapes patch-level attention into a spatial
grid, resizes to match the original camera resolution, applies a colour-
map, and alpha-blends the result over the input RGB frame.

Attention Sink Diagnostic
--------------------------
If a large fraction of attention mass concentrates on a **single token**
(typically CLS or a padding/border patch) regardless of image content,
this indicates an *Attention Sink* — the model has learned a degenerate
shortcut that ignores visual input.

Usage examples::

    # Vision encoder self-attention overlay
    python visualize_attention_groot.py \\
        --attn-file vision_attn_step00000.pt \\
        --image input_frame.png \\
        --mode vision \\
        --output heatmap_vision.png

    # DiT cross-attention overlay
    python visualize_attention_groot.py \\
        --attn-file dit_cross_attn_step00000.pt \\
        --image input_frame.png \\
        --mode dit \\
        --output heatmap_dit.png

    # Batch process a directory
    python visualize_attention_groot.py \\
        --attn-dir ./diagnostics_output \\
        --image-dir ./input_frames \\
        --mode vision \\
        --output-dir ./heatmaps
"""

from __future__ import annotations

import argparse
import glob
import math
import os
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch


# ---------------------------------------------------------------------------
# Core attention → heatmap
# ---------------------------------------------------------------------------
def attention_to_heatmap(
    attn_weights: torch.Tensor,
    image_size: Tuple[int, int] = (224, 224),
    grid_size: Optional[Tuple[int, int]] = None,
    head_reduction: str = "mean",
    query_reduction: str = "mean",
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Convert a raw attention tensor to a resized colormapped heatmap.

    Args:
        attn_weights: Attention weights.
            - Vision self-attn:  ``[B, H, N, N]``  (N = num_patches)
            - DiT cross-attn:    ``[B, H, T_q, T_kv]``
        image_size: ``(H, W)`` of the original camera image.
        grid_size:  ``(Gh, Gw)`` of the patch grid.  If None, inferred
                    as ``int(sqrt(N))`` for square grids.
        head_reduction: How to aggregate over attention heads
                        (``"mean"`` | ``"max"``).
        query_reduction: How to aggregate over query positions
                         (``"mean"`` | ``"cls"``  — first row — |
                          ``"max"``).
        colormap: OpenCV colormap constant (default ``COLORMAP_JET``).

    Returns:
        heatmap_bgr: ``np.ndarray`` of shape ``(H, W, 3)`` uint8 BGR.
    """
    if attn_weights.dim() == 4:
        attn = attn_weights[0]  # take first batch element → [H, N_q, N_kv]
    elif attn_weights.dim() == 3:
        attn = attn_weights
    else:
        raise ValueError(f"Unexpected attn_weights shape: {attn_weights.shape}")

    # --- Head reduction ---
    if head_reduction == "mean":
        attn = attn.mean(dim=0)  # [N_q, N_kv]
    elif head_reduction == "max":
        attn = attn.max(dim=0).values
    else:
        raise ValueError(f"Unknown head_reduction: {head_reduction}")

    # --- Query reduction → per-key importance [N_kv] ---
    if query_reduction == "mean":
        importance = attn.mean(dim=0)
    elif query_reduction == "cls":
        importance = attn[0]
    elif query_reduction == "max":
        importance = attn.max(dim=0).values
    else:
        raise ValueError(f"Unknown query_reduction: {query_reduction}")

    importance = importance.float().cpu().numpy()  # [N_kv]

    # --- Infer patch grid ---
    N_kv = importance.shape[0]
    if grid_size is not None:
        Gh, Gw = grid_size
    else:
        side = int(math.sqrt(N_kv))
        if side * side == N_kv:
            Gh = Gw = side
        else:
            # Non-square: try to find factors
            Gw = side
            Gh = N_kv // Gw
            if Gh * Gw != N_kv:
                # If it still doesn't factor, pad/truncate to nearest square
                print(
                    f"  [warn] N_kv={N_kv} is not a perfect square; "
                    f"truncating to {side*side}"
                )
                importance = importance[: side * side]
                Gh = Gw = side

    attn_map_2d = importance.reshape(Gh, Gw)

    # --- Normalize to [0, 255] ---
    vmin, vmax = attn_map_2d.min(), attn_map_2d.max()
    if vmax - vmin > 1e-8:
        attn_map_2d = (attn_map_2d - vmin) / (vmax - vmin)
    else:
        attn_map_2d = np.zeros_like(attn_map_2d)

    attn_uint8 = (attn_map_2d * 255).astype(np.uint8)

    # --- Resize to image resolution ---
    H, W = image_size
    attn_resized = cv2.resize(attn_uint8, (W, H), interpolation=cv2.INTER_LINEAR)

    # --- Apply colormap ---
    heatmap_bgr = cv2.applyColorMap(attn_resized, colormap)
    return heatmap_bgr


def blend_heatmap_on_image(
    image_bgr: np.ndarray,
    heatmap_bgr: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Alpha-blend a heatmap over an image (both BGR, uint8)."""
    H, W = image_bgr.shape[:2]
    if heatmap_bgr.shape[:2] != (H, W):
        heatmap_bgr = cv2.resize(heatmap_bgr, (W, H))
    blended = cv2.addWeighted(image_bgr, 1 - alpha, heatmap_bgr, alpha, 0)
    return blended


# ---------------------------------------------------------------------------
# Attention statistics (for Sink detection)
# ---------------------------------------------------------------------------
def compute_attention_statistics(attn_weights: torch.Tensor) -> dict:
    """
    Compute summary statistics useful for detecting Attention Sinks.

    Returns a dict with:
        - max_patch_frac: fraction of attention on the most-attended patch
        - entropy: information-theoretic entropy of the attention distribution
        - top5_patches: indices of the top-5 most-attended patches
        - gini: Gini coefficient (higher = more concentrated)
    """
    # Get per-key importance (head-averaged, query-averaged)
    if attn_weights.dim() == 4:
        a = attn_weights[0]
    else:
        a = attn_weights
    # a: [H, N_q, N_kv]
    a = a.mean(dim=0).mean(dim=0).float()  # [N_kv]

    probs = a / (a.sum() + 1e-12)
    probs_np = probs.cpu().numpy()

    max_frac = float(probs.max().item())
    entropy = float(-(probs * (probs + 1e-12).log()).sum().item())
    top5 = probs.topk(min(5, len(probs))).indices.cpu().tolist()

    # Gini coefficient
    sorted_p = np.sort(probs_np)
    n = len(sorted_p)
    index = np.arange(1, n + 1)
    gini = float(((2 * index - n - 1) * sorted_p).sum() / (n * sorted_p.sum() + 1e-12))

    return {
        "max_patch_frac": max_frac,
        "entropy": entropy,
        "top5_patches": top5,
        "gini": gini,
    }


def print_attention_report(stats: dict, label: str = ""):
    """Pretty-print attention sink diagnostic report."""
    prefix = f"[{label}] " if label else ""
    print(f"\n{'='*60}")
    print(f"{prefix}Attention Sink Diagnostic Report")
    print(f"{'='*60}")
    print(f"  Max patch attention fraction : {stats['max_patch_frac']:.4f}")
    print(f"  Attention entropy            : {stats['entropy']:.4f}")
    print(f"  Gini coefficient             : {stats['gini']:.4f}")
    print(f"  Top-5 patch indices          : {stats['top5_patches']}")
    if stats["max_patch_frac"] > 0.3:
        print("  ⚠️  WARNING: High attention concentration — possible Attention Sink!")
    elif stats["max_patch_frac"] > 0.15:
        print("  ⚡ NOTICE: Moderately concentrated attention — monitor during training.")
    else:
        print("  ✓  Attention distribution looks healthy.")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# File-level processing
# ---------------------------------------------------------------------------
def process_attention_file(
    attn_path: str,
    image_path: Optional[str],
    output_path: str,
    mode: str = "vision",
    image_size: Tuple[int, int] = (224, 224),
    grid_size: Optional[Tuple[int, int]] = None,
    colormap: str = "jet",
    alpha: float = 0.5,
    head_reduction: str = "mean",
    query_reduction: str = "mean",
    print_stats: bool = True,
):
    """
    End-to-end: load attention .pt → generate heatmap → blend → save.

    Args:
        attn_path: Path to .pt attention file.
        image_path: Path to input RGB image (optional; if None, heatmap only).
        output_path: Where to save the resulting image.
        mode: ``"vision"`` (self-attn) or ``"dit"`` (cross-attn).
        image_size: Resolution ``(H, W)`` for heatmap resizing.
        grid_size: Patch grid ``(Gh, Gw)`` (None = auto).
        colormap: ``"jet"`` or ``"viridis"``.
        alpha: Blending alpha.
        head_reduction / query_reduction: Aggregation strategies.
        print_stats: Whether to print attention-sink statistics.
    """
    # Load attention weights
    data = torch.load(attn_path, map_location="cpu", weights_only=False)

    if mode == "vision":
        attn_key = "attn_weights"
    else:  # dit
        attn_key = "cross_attn_weights"

    if isinstance(data, dict):
        attn = data.get(attn_key)
        if attn is None:
            # Try to find any tensor key
            for k, v in data.items():
                if isinstance(v, torch.Tensor) and v.dim() >= 3:
                    attn = v
                    break
    elif isinstance(data, torch.Tensor):
        attn = data
    else:
        raise ValueError(f"Cannot parse attention data from {attn_path}")

    if attn is None:
        raise ValueError(f"No attention weights found in {attn_path}")

    # Print statistics
    if print_stats:
        stats = compute_attention_statistics(attn)
        label = Path(attn_path).stem
        print_attention_report(stats, label=label)

    # Colormap mapping
    cmap_cv = {"jet": cv2.COLORMAP_JET, "viridis": cv2.COLORMAP_VIRIDIS}
    cv_cmap = cmap_cv.get(colormap, cv2.COLORMAP_JET)

    # Load image if provided
    if image_path and os.path.exists(image_path):
        image_bgr = cv2.imread(image_path)
        if image_bgr is not None:
            actual_size = (image_bgr.shape[0], image_bgr.shape[1])
        else:
            actual_size = image_size
            image_bgr = None
    else:
        actual_size = image_size
        image_bgr = None

    # Generate heatmap
    heatmap = attention_to_heatmap(
        attn,
        image_size=actual_size,
        grid_size=grid_size,
        head_reduction=head_reduction,
        query_reduction=query_reduction,
        colormap=cv_cmap,
    )

    # Blend or output raw heatmap
    if image_bgr is not None:
        result = blend_heatmap_on_image(image_bgr, heatmap, alpha=alpha)
    else:
        result = heatmap

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    cv2.imwrite(output_path, result)
    print(f"  Heatmap saved → {output_path}")


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------
def batch_process(
    attn_dir: str,
    image_dir: Optional[str],
    output_dir: str,
    mode: str = "vision",
    **kwargs,
):
    """Process all attention files in a directory."""
    pattern = "vision_attn_*.pt" if mode == "vision" else "dit_cross_attn_*.pt"
    attn_files = sorted(glob.glob(os.path.join(attn_dir, pattern)))
    if not attn_files:
        attn_files = sorted(glob.glob(os.path.join(attn_dir, "*.pt")))

    if not attn_files:
        print(f"No attention files found in: {attn_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Try to match images by index
    image_files = []
    if image_dir and os.path.isdir(image_dir):
        for ext in ("*.png", "*.jpg", "*.jpeg"):
            image_files.extend(glob.glob(os.path.join(image_dir, ext)))
        image_files = sorted(image_files)

    for i, attn_path in enumerate(attn_files):
        stem = Path(attn_path).stem
        img_path = image_files[i] if i < len(image_files) else None
        out_path = os.path.join(output_dir, f"heatmap_{stem}.png")

        print(f"[{i+1}/{len(attn_files)}] {stem}")
        process_attention_file(
            attn_path=attn_path,
            image_path=img_path,
            output_path=out_path,
            mode=mode,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# Denoising-step animation
# ---------------------------------------------------------------------------
def visualize_denoising_attention(
    attn_path: str,
    image_path: Optional[str],
    output_dir: str,
    image_size: Tuple[int, int] = (224, 224),
    grid_size: Optional[Tuple[int, int]] = None,
    colormap: str = "jet",
    alpha: float = 0.5,
):
    """
    Visualize how DiT cross-attention evolves across denoising steps.

    Produces one heatmap per denoising step, showing how the action
    head's attention to visual features changes during the diffusion
    process.
    """
    data = torch.load(attn_path, map_location="cpu", weights_only=False)
    all_steps = data.get("all_denoising_steps", [])

    if not all_steps:
        print("No per-denoising-step attention data found.")
        return

    os.makedirs(output_dir, exist_ok=True)

    cmap_cv = {"jet": cv2.COLORMAP_JET, "viridis": cv2.COLORMAP_VIRIDIS}
    cv_cmap = cmap_cv.get(colormap, cv2.COLORMAP_JET)

    if image_path and os.path.exists(image_path):
        image_bgr = cv2.imread(image_path)
    else:
        image_bgr = None

    actual_size = (image_bgr.shape[0], image_bgr.shape[1]) if image_bgr is not None else image_size

    for step_idx, step_attn in enumerate(all_steps):
        heatmap = attention_to_heatmap(
            step_attn,
            image_size=actual_size,
            grid_size=grid_size,
            colormap=cv_cmap,
        )
        if image_bgr is not None:
            result = blend_heatmap_on_image(image_bgr, heatmap, alpha=alpha)
        else:
            result = heatmap

        out_path = os.path.join(output_dir, f"denoising_step_{step_idx:03d}.png")
        cv2.imwrite(out_path, result)

    print(f"  {len(all_steps)} denoising-step heatmaps saved → {output_dir}/")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Attention heatmap overlay for GR00T N1.5 "
        "(Attention Sink diagnostic).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", help="Sub-commands")

    # --- single file ---
    p_single = sub.add_parser("single", help="Process a single attention file.")
    p_single.add_argument("--attn-file", required=True, help="Path to .pt attention file.")
    p_single.add_argument("--image", default=None, help="Input RGB image to overlay.")
    p_single.add_argument("--output", default="heatmap.png", help="Output image path.")
    p_single.add_argument("--mode", choices=["vision", "dit"], default="vision")
    p_single.add_argument(
        "--image-size", type=int, nargs=2, default=[224, 224], help="H W if no image provided."
    )
    p_single.add_argument(
        "--grid-size", type=int, nargs=2, default=None, help="Patch grid Gh Gw (auto if omitted)."
    )
    p_single.add_argument("--colormap", choices=["jet", "viridis"], default="jet")
    p_single.add_argument("--alpha", type=float, default=0.5)
    p_single.add_argument("--head-reduction", choices=["mean", "max"], default="mean")
    p_single.add_argument("--query-reduction", choices=["mean", "cls", "max"], default="mean")

    # --- batch ---
    p_batch = sub.add_parser("batch", help="Batch-process a directory.")
    p_batch.add_argument("--attn-dir", required=True)
    p_batch.add_argument("--image-dir", default=None)
    p_batch.add_argument("--output-dir", default="./heatmaps")
    p_batch.add_argument("--mode", choices=["vision", "dit"], default="vision")
    p_batch.add_argument(
        "--image-size", type=int, nargs=2, default=[224, 224], help="H W if no images."
    )
    p_batch.add_argument("--colormap", choices=["jet", "viridis"], default="jet")
    p_batch.add_argument("--alpha", type=float, default=0.5)

    # --- denoising animation ---
    p_denoise = sub.add_parser("denoise", help="Per-denoising-step heatmaps.")
    p_denoise.add_argument("--attn-file", required=True)
    p_denoise.add_argument("--image", default=None)
    p_denoise.add_argument("--output-dir", default="./denoising_heatmaps")
    p_denoise.add_argument(
        "--image-size", type=int, nargs=2, default=[224, 224]
    )
    p_denoise.add_argument("--colormap", choices=["jet", "viridis"], default="jet")
    p_denoise.add_argument("--alpha", type=float, default=0.5)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    if args.command == "single":
        process_attention_file(
            attn_path=args.attn_file,
            image_path=args.image,
            output_path=args.output,
            mode=args.mode,
            image_size=tuple(args.image_size),
            grid_size=tuple(args.grid_size) if args.grid_size else None,
            colormap=args.colormap,
            alpha=args.alpha,
            head_reduction=args.head_reduction,
            query_reduction=args.query_reduction,
        )

    elif args.command == "batch":
        batch_process(
            attn_dir=args.attn_dir,
            image_dir=args.image_dir,
            output_dir=args.output_dir,
            mode=args.mode,
            image_size=tuple(args.image_size),
            colormap=args.colormap,
            alpha=args.alpha,
        )

    elif args.command == "denoise":
        visualize_denoising_attention(
            attn_path=args.attn_file,
            image_path=args.image,
            output_dir=args.output_dir,
            image_size=tuple(args.image_size),
            colormap=args.colormap,
            alpha=args.alpha,
        )


if __name__ == "__main__":
    main()
