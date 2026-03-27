"""Interactive charts for search progress and Pareto analysis using Plotly."""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


def plot_search_progress(
    history: list[dict[str, Any]],
    title: str = "Search Progress",
    output: str = "search_progress.html",
) -> str | None:
    """Plot search progress over epochs/iterations.

    Supports both DARTS (val_acc, train_loss) and evolutionary (best_fitness)
    history formats.
    """
    if not HAS_PLOTLY:
        logger.warning("Plotly not installed, skipping chart generation")
        return None

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Accuracy / Fitness", "Loss"))

    epochs = [h.get("epoch", i) for i, h in enumerate(history)]

    # Accuracy / fitness
    if "val_acc" in history[0]:
        fig.add_trace(
            go.Scatter(x=epochs, y=[h["val_acc"] for h in history],
                       mode="lines", name="Val Accuracy", line=dict(color="#1565C0")),
            row=1, col=1,
        )
    if "train_acc" in history[0]:
        fig.add_trace(
            go.Scatter(x=epochs, y=[h["train_acc"] for h in history],
                       mode="lines", name="Train Accuracy",
                       line=dict(color="#42A5F5", dash="dash")),
            row=1, col=1,
        )
    if "best_fitness" in history[0]:
        fig.add_trace(
            go.Scatter(x=epochs, y=[h["best_fitness"] for h in history],
                       mode="lines", name="Best Fitness", line=dict(color="#2E7D32")),
            row=1, col=1,
        )
    if "avg_fitness" in history[0]:
        fig.add_trace(
            go.Scatter(x=epochs, y=[h["avg_fitness"] for h in history],
                       mode="lines", name="Avg Fitness",
                       line=dict(color="#66BB6A", dash="dash")),
            row=1, col=1,
        )
    if "fitness" in history[0]:
        fig.add_trace(
            go.Scatter(x=epochs, y=[h["fitness"] for h in history],
                       mode="markers", name="Sample Fitness",
                       marker=dict(color="#FF7043", size=4)),
            row=1, col=1,
        )
        # Running best
        best_so_far = []
        running = -float("inf")
        for h in history:
            running = max(running, h["fitness"])
            best_so_far.append(running)
        fig.add_trace(
            go.Scatter(x=epochs, y=best_so_far,
                       mode="lines", name="Best So Far", line=dict(color="#D32F2F")),
            row=1, col=1,
        )

    # Loss
    if "train_loss" in history[0]:
        fig.add_trace(
            go.Scatter(x=epochs, y=[h["train_loss"] for h in history],
                       mode="lines", name="Train Loss", line=dict(color="#E53935")),
            row=1, col=2,
        )
    if "val_loss" in history[0]:
        fig.add_trace(
            go.Scatter(x=epochs, y=[h["val_loss"] for h in history],
                       mode="lines", name="Val Loss", line=dict(color="#FF7043")),
            row=1, col=2,
        )

    fig.update_layout(
        title=title,
        template="plotly_white",
        height=450,
        showlegend=True,
    )
    fig.write_html(output)
    logger.info(f"Saved search progress chart to {output}")
    return output


def plot_pareto_front(
    results: list[dict[str, Any]],
    x_key: str = "flops_M",
    y_key: str = "val_accuracy",
    title: str = "Pareto Front: Accuracy vs FLOPs",
    output: str = "pareto_front.html",
) -> str | None:
    """Plot the Pareto front of accuracy vs efficiency (FLOPs/params/latency)."""
    if not HAS_PLOTLY:
        return None

    xs = [r[x_key] for r in results]
    ys = [r[y_key] for r in results]
    names = [r.get("name", f"arch_{i}") for i, r in enumerate(results)]

    # Find Pareto-optimal points (maximize y, minimize x)
    pareto_mask = _compute_pareto(xs, ys, minimize_x=True)

    fig = go.Figure()

    # All points
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers+text",
        text=names, textposition="top center",
        marker=dict(size=10, color="#90CAF9"),
        name="All architectures",
    ))

    # Pareto front
    pareto_x = [x for x, m in zip(xs, pareto_mask) if m]
    pareto_y = [y for y, m in zip(ys, pareto_mask) if m]
    pareto_names = [n for n, m in zip(names, pareto_mask) if m]

    # Sort by x for line
    sorted_pts = sorted(zip(pareto_x, pareto_y, pareto_names))
    fig.add_trace(go.Scatter(
        x=[p[0] for p in sorted_pts],
        y=[p[1] for p in sorted_pts],
        mode="lines+markers",
        marker=dict(size=14, color="#D32F2F", symbol="star"),
        line=dict(color="#D32F2F", dash="dot"),
        name="Pareto front",
        text=[p[2] for p in sorted_pts],
    ))

    fig.update_layout(
        title=title,
        xaxis_title=x_key.replace("_", " ").title(),
        yaxis_title=y_key.replace("_", " ").title(),
        template="plotly_white",
        height=500,
    )
    fig.write_html(output)
    return output


def plot_comparison_table(
    results: list[dict[str, Any]],
    output: str = "comparison.html",
) -> str | None:
    """Generate an interactive comparison table."""
    if not HAS_PLOTLY:
        return None

    if not results:
        return None

    headers = list(results[0].keys())
    values = [[r.get(h, "") for r in results] for h in headers]

    fig = go.Figure(data=[go.Table(
        header=dict(values=[h.replace("_", " ").title() for h in headers],
                    fill_color="#1565C0", font=dict(color="white", size=12),
                    align="center"),
        cells=dict(values=values,
                   fill_color=[["#E3F2FD" if i % 2 == 0 else "white"
                                for i in range(len(results))] for _ in headers],
                   align="center"),
    )])

    fig.update_layout(title="Architecture Comparison", height=max(300, 60 * len(results)))
    fig.write_html(output)
    return output


def _compute_pareto(xs: list[float], ys: list[float],
                    minimize_x: bool = True) -> list[bool]:
    """Identify Pareto-optimal points (maximize y, optionally minimize x)."""
    n = len(xs)
    mask = [True] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # j dominates i if j is at least as good in both objectives
            # and strictly better in at least one
            if minimize_x:
                x_better = xs[j] <= xs[i]
                x_strict = xs[j] < xs[i]
            else:
                x_better = xs[j] >= xs[i]
                x_strict = xs[j] > xs[i]
            y_better = ys[j] >= ys[i]
            y_strict = ys[j] > ys[i]

            if x_better and y_better and (x_strict or y_strict):
                mask[i] = False
                break
    return mask
