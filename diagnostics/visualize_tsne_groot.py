#!/usr/bin/env python3
"""
visualize_tsne_groot.py — BlindVLA-style t-SNE / UMAP visualization of
GR00T N1.5 VLM embeddings for detecting *Representation Collapse*.

This script loads saved ``.pt`` embedding files (produced by
``VLMEmbeddingHook`` in ``diagnostic_hooks.py``), pools them into a
single vector per inference step, reduces them to 2-D with
PCA → t-SNE (or UMAP), and generates a scatter plot color-coded by
task / embodiment.

Representation Collapse Diagnostic
-----------------------------------
If the finetuned model's embeddings for *different* tasks / embodiments
collapse into a single tight cluster (while the pretrained model shows
clear separation), this indicates the VLM representations have lost
discriminative power — i.e. **Representation Collapse**.

Directory structure expected::

    embeddings_dir/
    ├── task_A/
    │   ├── vlm_embeddings_step00000.pt
    │   ├── vlm_embeddings_step00001.pt
    │   └── ...
    └── task_B/
        ├── vlm_embeddings_step00000.pt
        └── ...

Alternatively, you can pass flat directories and use ``--task-name`` to
label all files from one run.

Usage examples::

    # Multi-task comparison (sub-dirs = task labels)
    python visualize_tsne_groot.py \\
        --embeddings-dir ./diagnostics_output \\
        --method tsne \\
        --output tsne_plot.png

    # Single-task flat directory
    python visualize_tsne_groot.py \\
        --embeddings-dir ./diagnostics_output/pick_place \\
        --task-name pick_place \\
        --method umap \\
        --output umap_plot.png

    # Side-by-side pretrained vs finetuned
    python visualize_tsne_groot.py \\
        --embeddings-dir ./pretrained_embeds ./finetuned_embeds \\
        --method tsne \\
        --output comparison.png
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

try:
    import umap

    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_embeddings_from_dir(
    embeddings_dir: str,
    task_name: Optional[str] = None,
    pool: str = "mean",
    max_files: int = 0,
) -> Tuple[np.ndarray, List[str]]:
    """
    Load ``.pt`` embedding files and return a matrix + label list.

    If ``task_name`` is None and the directory contains sub-directories,
    each sub-directory name is used as the task label.  Otherwise all
    files get ``task_name`` (or the directory basename).

    Args:
        embeddings_dir: Path to directory (or parent of task sub-dirs).
        task_name: Override label for all files in this directory.
        pool: Pooling strategy over the sequence dimension.
              ``"mean"`` (default) | ``"cls"`` (first token) | ``"max"``.
        max_files: If > 0, limit the number of files loaded per task.

    Returns:
        vectors: ``np.ndarray`` of shape ``[N, D]``
        labels:  list of length ``N`` with task/embodiment labels
    """
    vectors: List[np.ndarray] = []
    labels: List[str] = []

    root = Path(embeddings_dir)

    # Determine if sub-directories exist (multi-task layout)
    subdirs = sorted([d for d in root.iterdir() if d.is_dir()])
    if subdirs and task_name is None:
        # Multi-task: each subdir is a task
        for subdir in subdirs:
            label = subdir.name
            _load_pt_files(subdir, label, vectors, labels, pool, max_files)
    else:
        # Flat directory
        label = task_name or root.name
        _load_pt_files(root, label, vectors, labels, pool, max_files)

    if len(vectors) == 0:
        raise FileNotFoundError(
            f"No .pt embedding files found in {embeddings_dir}"
        )

    return np.stack(vectors, axis=0), labels


def _load_pt_files(
    directory: Path,
    label: str,
    vectors: List[np.ndarray],
    labels: List[str],
    pool: str,
    max_files: int,
):
    """Scan *directory* for ``vlm_embeddings_*.pt`` or any ``.pt`` files."""
    pt_files = sorted(directory.glob("vlm_embeddings_*.pt"))
    if not pt_files:
        pt_files = sorted(directory.glob("*.pt"))

    if max_files > 0:
        pt_files = pt_files[:max_files]

    for pt_path in pt_files:
        data = torch.load(pt_path, map_location="cpu", weights_only=False)

        # Support both raw tensors and dict payloads
        if isinstance(data, dict):
            emb = data.get("backbone_features", None)
            mask = data.get("backbone_attention_mask", None)
        elif isinstance(data, torch.Tensor):
            emb = data
            mask = None
        else:
            continue

        if emb is None:
            continue

        # emb shape: [B, seq, D] or [seq, D]
        if emb.dim() == 2:
            emb = emb.unsqueeze(0)

        for b in range(emb.shape[0]):
            # Get per-sample mask if available
            sample_emb = emb[b]  # [seq, D]
            if mask is not None and mask.dim() >= 2:
                sample_mask = mask[b].bool()  # [seq]
                sample_emb = sample_emb[sample_mask]  # [valid_seq, D]

            vec = _pool(sample_emb, pool)
            vectors.append(vec.numpy().astype(np.float32))
            labels.append(label)


def _pool(emb: torch.Tensor, method: str) -> torch.Tensor:
    """Pool a ``[seq, D]`` tensor to ``[D]``."""
    if method == "mean":
        return emb.mean(dim=0)
    elif method == "cls":
        return emb[0]
    elif method == "max":
        return emb.max(dim=0).values
    else:
        raise ValueError(f"Unknown pooling method: {method}")


# ---------------------------------------------------------------------------
# Dimensionality reduction
# ---------------------------------------------------------------------------
def reduce_2d(
    X: np.ndarray,
    method: str = "tsne",
    pca_dim: int = 50,
    perplexity: float = 30.0,
    random_state: int = 42,
) -> np.ndarray:
    """
    PCA → t-SNE or UMAP to obtain 2-D coordinates.

    Args:
        X: ``[N, D]`` array of embedding vectors.
        method: ``"tsne"`` or ``"umap"``.
        pca_dim: Intermediate PCA dimensionality.
        perplexity: t-SNE perplexity (ignored for UMAP).
        random_state: Seed for reproducibility.

    Returns:
        ``[N, 2]`` array of 2-D coordinates.
    """
    N, D = X.shape

    # PCA pre-reduction (only if dimensionality > pca_dim)
    if D > pca_dim:
        print(f"  PCA: {D} → {pca_dim}")
        pca = PCA(n_components=pca_dim, random_state=random_state)
        X = pca.fit_transform(X)
        explained = pca.explained_variance_ratio_.sum()
        print(f"  PCA explained variance: {explained:.2%}")

    # Adjust perplexity if N is small
    effective_perplexity = min(perplexity, max(5.0, (N - 1) / 3.0))

    if method == "tsne":
        print(f"  t-SNE: perplexity={effective_perplexity:.1f}, n_samples={N}")
        reducer = TSNE(
            n_components=2,
            perplexity=effective_perplexity,
            random_state=random_state,
            init="pca",
            learning_rate="auto",
        )
        return reducer.fit_transform(X)

    elif method == "umap":
        if not HAS_UMAP:
            raise ImportError(
                "umap-learn is not installed.  pip install umap-learn"
            )
        n_neighbors = min(15, N - 1) if N > 1 else 1
        print(f"  UMAP: n_neighbors={n_neighbors}, n_samples={N}")
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=n_neighbors,
            random_state=random_state,
        )
        return reducer.fit_transform(X)

    else:
        raise ValueError(f"Unknown reduction method: {method}")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_scatter(
    coords_2d: np.ndarray,
    labels: List[str],
    title: str = "GR00T N1.5 VLM Embeddings",
    method: str = "tsne",
    output_path: str = "tsne_plot.png",
    figsize: Tuple[int, int] = (10, 8),
    point_size: int = 40,
    alpha: float = 0.7,
):
    """Generate a publication-quality scatter plot of reduced embeddings."""
    sns.set_theme(style="whitegrid", font_scale=1.2)

    unique_labels = sorted(set(labels))
    palette = sns.color_palette("husl", n_colors=len(unique_labels))

    fig, ax = plt.subplots(figsize=figsize)

    for idx, lbl in enumerate(unique_labels):
        mask = [l == lbl for l in labels]
        pts = coords_2d[mask]
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            c=[palette[idx]],
            label=lbl,
            s=point_size,
            alpha=alpha,
            edgecolors="white",
            linewidths=0.3,
        )

    axis_label = "t-SNE" if method == "tsne" else "UMAP"
    ax.set_xlabel(f"{axis_label}-1")
    ax.set_ylabel(f"{axis_label}-2")
    ax.set_title(title)
    ax.legend(
        title="Task / Embodiment",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        borderaxespad=0,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"  Plot saved → {output_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Visualize GR00T N1.5 VLM embeddings with t-SNE or UMAP.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--embeddings-dir",
        nargs="+",
        required=True,
        help="One or more directories containing .pt embedding files. "
        "If a directory has sub-dirs, each sub-dir is treated as a "
        "separate task/embodiment label.",
    )
    parser.add_argument(
        "--task-name",
        default=None,
        help="Override task label for all files (useful for flat dirs or "
        "single-task runs).",
    )
    parser.add_argument(
        "--method",
        choices=["tsne", "umap"],
        default="tsne",
        help="Dimensionality reduction method (default: tsne).",
    )
    parser.add_argument(
        "--pool",
        choices=["mean", "cls", "max"],
        default="mean",
        help="How to pool the sequence dimension (default: mean).",
    )
    parser.add_argument(
        "--pca-dim",
        type=int,
        default=50,
        help="Intermediate PCA dimensionality (default: 50).",
    )
    parser.add_argument(
        "--perplexity",
        type=float,
        default=30.0,
        help="t-SNE perplexity (default: 30).",
    )
    parser.add_argument(
        "--output",
        default="tsne_plot.png",
        help="Output image path (default: tsne_plot.png).",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Plot title override.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Max .pt files to load per task (0 = all).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )

    args = parser.parse_args()

    # Collect from all specified dirs
    all_vectors = []
    all_labels = []
    for edir in args.embeddings_dir:
        print(f"Loading from: {edir}")
        vecs, lbls = load_embeddings_from_dir(
            edir,
            task_name=args.task_name,
            pool=args.pool,
            max_files=args.max_files,
        )
        all_vectors.append(vecs)
        all_labels.extend(lbls)

    X = np.concatenate(all_vectors, axis=0)
    print(f"Total samples: {X.shape[0]}, embedding dim: {X.shape[1]}")

    # Reduce
    print(f"Running {args.method.upper()} reduction …")
    coords = reduce_2d(
        X,
        method=args.method,
        pca_dim=args.pca_dim,
        perplexity=args.perplexity,
        random_state=args.seed,
    )

    # Plot
    title = args.title or f"GR00T N1.5 — VLM Embeddings ({args.method.upper()})"
    plot_scatter(
        coords,
        all_labels,
        title=title,
        method=args.method,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
