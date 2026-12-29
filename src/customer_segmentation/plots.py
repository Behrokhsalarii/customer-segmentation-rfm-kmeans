"""Figures for the report and the notebooks. Every figure is produced by code from the CSV outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PALETTE = ["#1f4e79", "#c55a11", "#548235", "#7f6000", "#7030a0", "#2e75b6", "#833c0b", "#375623"]


def _save(fig: plt.Figure, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(target, dpi=130)
    plt.close(fig)


def kscan(scan: pd.DataFrame, path: str | Path) -> None:
    """Silhouette, Davies-Bouldin and stability against k, one line per transform."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for axis, column, title in zip(
        axes,
        ["silhouette", "davies_bouldin", "stability_mean_ari"],
        ["Silhouette (higher is better; only within a transform)", "Davies-Bouldin (lower is better)", "Stability: mean refit ARI"],
        strict=True,
    ):
        for position, (method, group) in enumerate(scan.groupby("transform")):
            axis.plot(group["k"], group[column], marker="o", color=PALETTE[position], label=method)
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("k")
        axis.grid(alpha=0.3)
    axes[2].axhline(0.8, color="grey", ls="--", lw=1)
    axes[0].legend(fontsize=8)
    _save(fig, path)


def skew_before_after(skew: pd.DataFrame, path: str | Path) -> None:
    """Grouped bars: skewness of each feature before and after each transform."""
    columns = [c for c in skew.columns if c != "feature"]
    fig, axis = plt.subplots(figsize=(9, 4))
    width = 0.2
    positions = np.arange(len(skew))
    for offset, column in enumerate(columns):
        axis.bar(positions + (offset - 1.5) * width, skew[column].abs(), width, label=column, color=PALETTE[offset])
    axis.set_xticks(positions, skew["feature"])
    axis.set_ylabel("|skewness|")
    axis.set_title("Skewness before and after each transform")
    axis.legend(fontsize=8)
    axis.grid(axis="y", alpha=0.3)
    _save(fig, path)


def dbscan_kdistance(curve: np.ndarray, eps: float, min_samples: int, path: str | Path) -> None:
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot(np.arange(len(curve)), curve, color=PALETTE[0])
    axis.axhline(eps, color=PALETTE[1], ls="--", label=f"knee eps = {eps:.3f}")
    axis.set_title(f"Sorted {min_samples}-distance curve (DBSCAN eps choice)")
    axis.set_xlabel("points sorted by distance")
    axis.set_ylabel(f"distance to {min_samples}th neighbour")
    axis.legend()
    axis.grid(alpha=0.3)
    _save(fig, path)


def pca_segments(features: np.ndarray, names: np.ndarray, path: str | Path) -> None:
    """Two-component PCA view with explained variance printed on the axes."""
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, random_state=0).fit(features)
    coords = pca.transform(features)
    variance = pca.explained_variance_ratio_ * 100
    fig, axis = plt.subplots(figsize=(8, 6))
    for position, name in enumerate(sorted(set(names))):
        mask = names == name
        axis.scatter(coords[mask, 0], coords[mask, 1], s=10, alpha=0.6, color=PALETTE[position % len(PALETTE)], label=name)
    axis.set_xlabel(f"PC1 ({variance[0]:.1f}% of variance)")
    axis.set_ylabel(f"PC2 ({variance[1]:.1f}% of variance)")
    axis.set_title("Segments in the clustering space (PCA projection; distances are distorted)")
    axis.legend(fontsize=7, markerscale=2)
    axis.grid(alpha=0.3)
    _save(fig, path)


def share_customers_vs_revenue(profile: pd.DataFrame, names: dict[int, str], path: str | Path) -> None:
    labels = [names[int(c)] for c in profile["cluster_id"]]
    positions = np.arange(len(profile))
    fig, axis = plt.subplots(figsize=(9, 4.5))
    axis.bar(positions - 0.2, profile["pct_customers"], 0.4, label="% of customers", color=PALETTE[0])
    axis.bar(positions + 0.2, profile["pct_revenue"], 0.4, label="% of net revenue", color=PALETTE[1])
    axis.set_xticks(positions, [textwrap(label) for label in labels], fontsize=8)
    axis.set_ylabel("percent")
    axis.set_title("Customer share versus revenue share by segment (actual Monetary)")
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    _save(fig, path)


def backtest_bars(table: pd.DataFrame, path: str | Path) -> None:
    fig, axis = plt.subplots(figsize=(9, 4.5))
    labels = [textwrap(label) for label in table["segment"]]
    axis.bar(labels, table["repurchase_rate_pct"], color=PALETTE[0])
    for position, value in enumerate(table["repurchase_rate_pct"]):
        axis.text(position, value + 0.5, f"{value:.1f}%", ha="center", fontsize=8)
    axis.set_ylabel("repurchase rate after T0 (%)")
    axis.set_title("Temporal backtest: post-T0 repurchase rate by segment frozen at T0")
    axis.tick_params(axis="x", labelsize=8)
    axis.grid(axis="y", alpha=0.3)
    _save(fig, path)


def migration_heatmap(matrix: pd.DataFrame, path: str | Path) -> None:
    values = matrix.to_numpy(dtype=float)
    shares = values / values.sum(axis=1, keepdims=True).clip(min=1)
    fig, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(matrix.shape[1]), [textwrap(c) for c in matrix.columns], rotation=35, ha="right", fontsize=8)
    axis.set_yticks(range(matrix.shape[0]), [textwrap(r) for r in matrix.index], fontsize=8)
    for i in range(shares.shape[0]):
        for j in range(shares.shape[1]):
            axis.text(j, i, f"{100 * shares[i, j]:.0f}%", ha="center", va="center", fontsize=8, color="black")
    axis.set_xlabel("segment at T1 (same frozen model)")
    axis.set_ylabel("segment at T0")
    axis.set_title("Migration matrix (row-normalised)")
    fig.colorbar(image, ax=axis, shrink=0.7)
    _save(fig, path)


def textwrap(label: str, width: int = 22) -> str:
    words = label.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > width and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    lines.append(current)
    return "\n".join(lines)
