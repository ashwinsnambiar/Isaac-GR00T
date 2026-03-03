#!/usr/bin/env python3
"""
run_groot_diagnostics.py — End-to-end diagnostic inference wrapper for
GR00T N1.5, implementing BlindVLA-style analysis for Representation
Collapse and Attention Sinks.

This script:
  1. Loads a GR00T N1.5 model (pretrained or finetuned checkpoint)
  2. Registers all diagnostic hooks (VLM embeddings, vision attention,
     DiT cross-attention)
  3. Runs inference on synthetic dummy data or a real dataset sample
  4. Saves raw diagnostic artifacts (.pt files)
  5. Automatically generates visualizations (t-SNE / attention heatmaps)

Usage examples::

    # Quick diagnostic with synthetic data
    python run_groot_diagnostics.py \\
        --model-path nvidia/GR00T-N1.5-3B \\
        --embodiment-tag new_embodiment \\
        --data-config so100 \\
        --output-dir ./diagnostics_output

    # With a real image
    python run_groot_diagnostics.py \\
        --model-path /path/to/finetuned_checkpoint \\
        --embodiment-tag new_embodiment \\
        --data-config so100 \\
        --image ./sample_frame.png \\
        --task-instruction "Pick up the red block" \\
        --output-dir ./diagnostics_output

    # Compare pretrained vs finetuned
    python run_groot_diagnostics.py \\
        --model-path nvidia/GR00T-N1.5-3B /path/to/finetuned \\
        --embodiment-tag new_embodiment new_embodiment \\
        --data-config so100 \\
        --num-steps 20 \\
        --output-dir ./comparison_output

Architecture hook attachment points (for reference)::

    GR00T_N1_5
    ├── backbone (EagleBackbone)
    │   ├── eagle_model (Eagle2_5_VLForConditionalGeneration)
    │   │   ├── vision_model (SiglipVisionModel)
    │   │   │   └── .vision_model.encoder.layers[-1].self_attn  ← VisionAttentionHook
    │   │   ├── mlp1 (Linear 1152→2048)
    │   │   └── language_model (Qwen3ForCausalLM)
    │   └── eagle_linear (Linear 2048→1536)
    │       output: backbone_features [B, seq, 1536]              ← VLMEmbeddingHook
    └── action_head (FlowmatchingActionHead)
        ├── vlln + vl_self_attention
        └── model (DiT)
            └── transformer_blocks[-2].attn1                      ← DiTCrossAttentionHook
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

# Ensure the diagnostics directory is on the path
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Ensure the Isaac-GR00T root is on the path (for gr00t imports)
GROOT_ROOT = SCRIPT_DIR.parent
if str(GROOT_ROOT) not in sys.path:
    sys.path.insert(0, str(GROOT_ROOT))


def build_policy(
    model_path: str,
    embodiment_tag: str,
    data_config_name: str,
    device: str = "cuda",
    denoising_steps: Optional[int] = None,
):
    """
    Build a Gr00tPolicy with the given data config.

    Returns:
        policy: Gr00tPolicy instance (model loaded, transforms ready)
        data_config: The BaseDataConfig used
    """
    from gr00t.data.transform.base import ComposedModalityTransform
    from gr00t.experiment.data_config import load_data_config
    from gr00t.model.policy import Gr00tPolicy

    data_config = load_data_config(data_config_name)
    modality_config = data_config.modality_config()
    modality_transform = data_config.transform()
    # Wrap in ComposedModalityTransform if needed
    if not isinstance(modality_transform, ComposedModalityTransform):
        modality_transform = ComposedModalityTransform(transforms=[modality_transform])

    policy = Gr00tPolicy(
        model_path=model_path,
        embodiment_tag=embodiment_tag,
        modality_config=modality_config,
        modality_transform=modality_transform,
        denoising_steps=denoising_steps,
        device=device,
    )
    return policy, data_config


def make_dummy_observation(
    data_config,
    image: Optional[np.ndarray] = None,
    task_instruction: str = "Pick up the object.",
    image_size: Tuple[int, int] = (224, 224),
) -> Dict[str, Any]:
    """
    Create a synthetic observation dictionary compatible with the data config.

    Args:
        data_config: BaseDataConfig with video_keys, state_keys, etc.
        image: Optional real image (H, W, 3) uint8. If None, random noise.
        task_instruction: Language instruction string.
        image_size: (H, W) for synthetic images.

    Returns:
        obs: Dict suitable for ``policy.get_action(obs)``
    """
    obs = {}
    H, W = image_size

    # Video keys: shape [T, H, W, C] uint8
    n_obs_frames = len(data_config.observation_indices)
    for vk in data_config.video_keys:
        if image is not None:
            # Resize provided image to expected size
            import cv2

            frame = cv2.resize(image, (W, H))
            if frame.ndim == 2:
                frame = np.stack([frame] * 3, axis=-1)
            elif frame.shape[2] == 4:
                frame = frame[:, :, :3]
            # Repeat for T frames
            video = np.stack([frame] * n_obs_frames, axis=0)  # [T, H, W, C]
        else:
            video = np.random.randint(0, 256, (n_obs_frames, H, W, 3), dtype=np.uint8)
        obs[vk] = video

    # State keys: shape [T, D] float
    # We use small random values for state
    for sk in data_config.state_keys:
        # Guess dimension from key name
        dim = _guess_state_dim(sk)
        state = np.random.randn(n_obs_frames, dim).astype(np.float32) * 0.1
        obs[sk] = state

    # Language keys
    for lk in data_config.language_keys:
        obs[lk] = np.array([task_instruction] * n_obs_frames)

    return obs


def _guess_state_dim(key: str) -> int:
    """Heuristic for state dimensionality based on key name."""
    key_lower = key.lower()
    if "gripper" in key_lower:
        return 1
    elif "hand" in key_lower:
        return 6
    elif "arm" in key_lower:
        return 6
    elif "waist" in key_lower:
        return 3
    elif "head" in key_lower:
        return 2
    elif "leg" in key_lower:
        return 6
    elif "full" in key_lower:
        return 32
    else:
        return 7


def run_single_diagnostic(
    model_path: str,
    embodiment_tag: str,
    data_config_name: str,
    output_dir: str,
    image_path: Optional[str] = None,
    task_instruction: str = "Pick up the object.",
    num_steps: int = 5,
    device: str = "cuda",
    denoising_steps: Optional[int] = None,
    run_label: str = "run",
) -> str:
    """
    Run diagnostic inference and save artifacts.

    Returns:
        artifacts_dir: Path to directory containing saved .pt files.
    """
    from diagnostic_hooks import (
        DiTCrossAttentionHook,
        VisionAttentionHook,
        VLMEmbeddingHook,
        register_all_hooks,
        remove_all_hooks,
        save_all_hooks,
    )

    artifacts_dir = os.path.join(output_dir, run_label)
    os.makedirs(artifacts_dir, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"GR00T N1.5 Diagnostic Run: {run_label}")
    print(f"{'='*70}")
    print(f"  Model       : {model_path}")
    print(f"  Embodiment  : {embodiment_tag}")
    print(f"  Data config : {data_config_name}")
    print(f"  Output      : {artifacts_dir}")
    print(f"  Device      : {device}")
    print(f"  Num steps   : {num_steps}")

    # --- 1. Build policy ---
    print("\n[1/4] Loading model and building policy...")
    t0 = time.time()
    policy, data_config = build_policy(
        model_path=model_path,
        embodiment_tag=embodiment_tag,
        data_config_name=data_config_name,
        device=device,
        denoising_steps=denoising_steps,
    )
    print(f"  Model loaded in {time.time()-t0:.1f}s")

    # --- 2. Register hooks ---
    print("\n[2/4] Registering diagnostic hooks...")
    model = policy.model  # GR00T_N1_5
    hooks = register_all_hooks(model)

    # --- 3. Load or create dummy observation ---
    print("\n[3/4] Running diagnostic inference...")
    image = None
    if image_path and os.path.exists(image_path):
        import cv2

        image = cv2.imread(image_path)
        if image is not None:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            print(f"  Using real image: {image_path} ({image.shape})")
        # Save the input image for reference
        cv2.imwrite(
            os.path.join(artifacts_dir, "input_frame.png"),
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
        )

    saved_images_dir = os.path.join(artifacts_dir, "input_frames")
    os.makedirs(saved_images_dir, exist_ok=True)

    for step_idx in range(num_steps):
        print(f"\n  --- Step {step_idx+1}/{num_steps} ---")

        # Reset denoising cache for DiT attention tracking
        hooks["dit_cross_attention"].reset_denoising_cache()

        # Create observation (vary state slightly across steps for diversity)
        obs = make_dummy_observation(
            data_config,
            image=image,
            task_instruction=task_instruction,
        )

        # Slightly perturb state to simulate different timesteps
        for k in obs:
            if "state" in k and isinstance(obs[k], np.ndarray):
                obs[k] = obs[k] + np.random.randn(*obs[k].shape).astype(np.float32) * 0.01

        # Save input frame for attention overlay reference
        for vk in data_config.video_keys:
            if vk in obs:
                frame = obs[vk][-1]  # last (most recent) frame [H, W, C]
                import cv2

                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if frame.shape[-1] == 3 else frame
                cv2.imwrite(
                    os.path.join(saved_images_dir, f"frame_step{step_idx:05d}.png"),
                    frame_bgr,
                )
                break

        # Run inference
        t1 = time.time()
        try:
            action = policy.get_action(obs)
            dt = time.time() - t1
            print(f"  Inference completed in {dt:.3f}s")

            # Show action shape
            for k, v in action.items():
                if isinstance(v, (np.ndarray, torch.Tensor)):
                    print(f"  Action[{k}]: shape={getattr(v, 'shape', '?')}")
        except Exception as e:
            print(f"  ⚠️  Inference failed: {e}")
            print(f"  Saving whatever was captured before the error...")

        # Save all hook data
        metadata = {
            "model_path": model_path,
            "embodiment_tag": embodiment_tag,
            "data_config": data_config_name,
            "task_instruction": task_instruction,
            "step_idx": step_idx,
            "run_label": run_label,
        }
        save_all_hooks(hooks, artifacts_dir, step_id=step_idx, extra_metadata=metadata)

    # --- 4. Clean up hooks ---
    remove_all_hooks(hooks)

    print(f"\n  Artifacts saved to: {artifacts_dir}")
    return artifacts_dir


def run_visualizations(
    artifacts_dir: str,
    output_dir: str,
    method: str = "tsne",
    image_size: Tuple[int, int] = (224, 224),
):
    """Run t-SNE embedding plot and attention heatmaps on saved artifacts."""

    print(f"\n{'='*70}")
    print(f"Generating Visualizations")
    print(f"{'='*70}")

    viz_dir = os.path.join(output_dir, "visualizations")
    os.makedirs(viz_dir, exist_ok=True)

    # --- t-SNE / UMAP ---
    print("\n[VIZ 1] Generating embedding scatter plot...")
    try:
        from visualize_tsne_groot import load_embeddings_from_dir, plot_scatter, reduce_2d

        vecs, labels = load_embeddings_from_dir(artifacts_dir, pool="mean")
        if len(vecs) >= 2:
            coords = reduce_2d(vecs, method=method, pca_dim=min(50, vecs.shape[1]))
            plot_path = os.path.join(viz_dir, f"embeddings_{method}.png")
            plot_scatter(
                coords,
                labels,
                title=f"GR00T N1.5 VLM Embeddings ({method.upper()})",
                method=method,
                output_path=plot_path,
            )
        else:
            print("  Skipping scatter plot: need >= 2 samples for reduction.")
    except Exception as e:
        print(f"  ⚠️  Embedding visualization failed: {e}")

    # --- Vision attention heatmaps ---
    print("\n[VIZ 2] Generating vision attention heatmaps...")
    try:
        from visualize_attention_groot import batch_process

        image_dir = os.path.join(artifacts_dir, "input_frames")
        batch_process(
            attn_dir=artifacts_dir,
            image_dir=image_dir if os.path.isdir(image_dir) else None,
            output_dir=os.path.join(viz_dir, "vision_heatmaps"),
            mode="vision",
            image_size=image_size,
        )
    except Exception as e:
        print(f"  ⚠️  Vision attention visualization failed: {e}")

    # --- DiT cross-attention heatmaps ---
    print("\n[VIZ 3] Generating DiT cross-attention heatmaps...")
    try:
        from visualize_attention_groot import batch_process

        batch_process(
            attn_dir=artifacts_dir,
            image_dir=None,  # DiT attention is over VL tokens, not directly spatial
            output_dir=os.path.join(viz_dir, "dit_heatmaps"),
            mode="dit",
            image_size=image_size,
        )
    except Exception as e:
        print(f"  ⚠️  DiT attention visualization failed: {e}")

    # --- Denoising step animation (from the last DiT attention file) ---
    print("\n[VIZ 4] Generating denoising-step attention sequence...")
    try:
        import glob

        from visualize_attention_groot import visualize_denoising_attention

        dit_files = sorted(glob.glob(os.path.join(artifacts_dir, "dit_cross_attn_*.pt")))
        if dit_files:
            # Use the last step's denoising data
            last_dit = dit_files[-1]
            image_files = sorted(
                glob.glob(os.path.join(artifacts_dir, "input_frames", "*.png"))
            )
            img = image_files[-1] if image_files else None
            visualize_denoising_attention(
                attn_path=last_dit,
                image_path=img,
                output_dir=os.path.join(viz_dir, "denoising_animation"),
                image_size=image_size,
            )
    except Exception as e:
        print(f"  ⚠️  Denoising visualization failed: {e}")

    print(f"\n  All visualizations saved to: {viz_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="GR00T N1.5 diagnostic inference wrapper "
        "(BlindVLA-style Representation Collapse & Attention Sink analysis).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--model-path",
        nargs="+",
        required=True,
        help="One or more model paths (HF hub ID or local dir). "
        "Multiple paths enable side-by-side comparison.",
    )
    parser.add_argument(
        "--embodiment-tag",
        nargs="+",
        required=True,
        help="Embodiment tag(s), one per model. "
        "Options: new_embodiment, gr1, oxe_droid, agibot_genie1",
    )
    parser.add_argument(
        "--data-config",
        required=True,
        help="Data config name (so100, unitree_g1, fourier_gr1_arms_only, …) "
        "or external 'module:ClassName'.",
    )
    parser.add_argument(
        "--output-dir",
        default="./diagnostics_output",
        help="Root output directory (default: ./diagnostics_output).",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Path to an input RGB image (optional; uses random noise if omitted).",
    )
    parser.add_argument(
        "--task-instruction",
        default="Pick up the object.",
        help="Language instruction for the observation.",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=5,
        help="Number of inference steps to run (default: 5).",
    )
    parser.add_argument(
        "--denoising-steps",
        type=int,
        default=None,
        help="Override number of denoising steps in the action head.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device (default: cuda if available).",
    )
    parser.add_argument(
        "--viz-method",
        choices=["tsne", "umap"],
        default="tsne",
        help="Dimensionality reduction method for embeddings (default: tsne).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        default=[224, 224],
        help="Image size H W (default: 224 224).",
    )
    parser.add_argument(
        "--skip-viz",
        action="store_true",
        help="Skip visualization generation (only save raw .pt artifacts).",
    )

    args = parser.parse_args()

    # Validate model-path / embodiment-tag counts
    if len(args.embodiment_tag) == 1 and len(args.model_path) > 1:
        # Broadcast single embodiment tag to all models
        args.embodiment_tag = args.embodiment_tag * len(args.model_path)
    elif len(args.model_path) != len(args.embodiment_tag):
        parser.error(
            f"Number of --model-path ({len(args.model_path)}) must match "
            f"--embodiment-tag ({len(args.embodiment_tag)}), or provide a single tag."
        )

    all_artifact_dirs = []

    for idx, (mpath, etag) in enumerate(zip(args.model_path, args.embodiment_tag)):
        label = Path(mpath).name if len(args.model_path) > 1 else "run"
        if len(args.model_path) > 1:
            label = f"model_{idx}_{label}"

        artifacts_dir = run_single_diagnostic(
            model_path=mpath,
            embodiment_tag=etag,
            data_config_name=args.data_config,
            output_dir=args.output_dir,
            image_path=args.image,
            task_instruction=args.task_instruction,
            num_steps=args.num_steps,
            device=args.device,
            denoising_steps=args.denoising_steps,
            run_label=label,
        )
        all_artifact_dirs.append(artifacts_dir)

    # --- Visualizations ---
    if not args.skip_viz:
        for adir in all_artifact_dirs:
            run_visualizations(
                artifacts_dir=adir,
                output_dir=args.output_dir,
                method=args.viz_method,
                image_size=tuple(args.image_size),
            )

        # If multiple models, also generate a combined t-SNE
        if len(all_artifact_dirs) > 1:
            print(f"\n{'='*70}")
            print("Generating combined comparison plot...")
            print(f"{'='*70}")
            try:
                from visualize_tsne_groot import (
                    load_embeddings_from_dir,
                    plot_scatter,
                    reduce_2d,
                )

                all_vecs = []
                all_labels = []
                for adir in all_artifact_dirs:
                    label = Path(adir).name
                    vecs, lbls = load_embeddings_from_dir(adir, task_name=label, pool="mean")
                    all_vecs.append(vecs)
                    all_labels.extend(lbls)

                X = np.concatenate(all_vecs, axis=0)
                if X.shape[0] >= 2:
                    method = args.viz_method
                    coords = reduce_2d(X, method=method, pca_dim=min(50, X.shape[1]))
                    combo_dir = os.path.join(args.output_dir, "visualizations")
                    os.makedirs(combo_dir, exist_ok=True)
                    plot_scatter(
                        coords,
                        all_labels,
                        title=f"GR00T N1.5 — Model Comparison ({method.upper()})",
                        method=method,
                        output_path=os.path.join(combo_dir, f"comparison_{method}.png"),
                    )
            except Exception as e:
                print(f"  ⚠️  Comparison plot failed: {e}")

    print(f"\n{'='*70}")
    print("Diagnostic run complete!")
    print(f"{'='*70}")
    print(f"  Artifacts : {args.output_dir}")
    if not args.skip_viz:
        print(f"  Plots     : {os.path.join(args.output_dir, 'visualizations')}")
    print()


if __name__ == "__main__":
    main()
