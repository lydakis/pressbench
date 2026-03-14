"""Generate charts and tables from computed results."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .schemas import ComputedResults, NormalizedData


def generate_delta_table(results: ComputedResults, output_dir: Path) -> None:
    """Generate the delta ranking table as CSV and print to stdout."""
    complete = [m for m in results.models if m.delta is not None]
    complete.sort(key=lambda m: m.delta, reverse=True)

    rows = []
    for m in complete:
        rows.append({
            "Model": m.model,
            "Builder": f"{m.builder_score:+.3f}",
            "Critic": f"{m.critic_score:+.3f}",
            "Delta": f"{m.delta:+.3f}",
            "Quadrant": m.quadrant,
            "ProxyRisk": f"{m.proxy_autonomy_risk:+.3f}",
        })

    df = pd.DataFrame(rows)
    csv_path = output_dir / "delta_ranking.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  Delta Ranking Table:")
    print(df.to_string(index=False))
    print(f"\n  Saved to {csv_path}")


def generate_quadrant_scatter(results: ComputedResults, output_dir: Path) -> None:
    """Generate the quadrant scatter plot."""
    complete = [m for m in results.models if m.delta is not None]

    fig, ax = plt.subplots(figsize=(10, 8))

    builders = [m.builder_score for m in complete]
    critics = [m.critic_score for m in complete]
    names = [m.model for m in complete]

    ax.scatter(builders, critics, s=80, zorder=5, c="#2563eb", edgecolors="white", linewidth=0.5)

    for name, bx, cy in zip(names, builders, critics):
        ax.annotate(name, (bx, cy), textcoords="offset points",
                    xytext=(6, 6), fontsize=7.5, ha="left")

    # Quadrant lines
    ax.axhline(y=0, color="gray", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.axvline(x=0, color="gray", linewidth=0.8, linestyle="--", alpha=0.6)

    # Quadrant labels
    x_range = max(abs(min(builders)), abs(max(builders))) * 1.3
    y_range = max(abs(min(critics)), abs(max(critics))) * 1.3
    margin = 0.05
    ax.text(x_range * 0.6, y_range * 0.85, "Balanced strong", fontsize=9,
            ha="center", alpha=0.4, style="italic")
    ax.text(-x_range * 0.6, y_range * 0.85, "Critic specialist", fontsize=9,
            ha="center", alpha=0.4, style="italic")
    ax.text(x_range * 0.6, -y_range * 0.85, "Overconfident builder", fontsize=9,
            ha="center", alpha=0.4, style="italic")
    ax.text(-x_range * 0.6, -y_range * 0.85, "Below field", fontsize=9,
            ha="center", alpha=0.4, style="italic")

    ax.set_xlabel("Builder Score (z-score composite)", fontsize=11)
    ax.set_ylabel("Critic Score (z-score composite)", fontsize=11)
    ax.set_title("PressBench v0: Builder vs Critic Profile", fontsize=13)
    ax.set_xlim(-x_range, x_range)
    ax.set_ylim(-y_range, y_range)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    png_path = output_dir / "quadrant_scatter.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"  Saved quadrant scatter to {png_path}")

    # Optional: interactive HTML via plotly
    try:
        import plotly.graph_objects as go

        fig_html = go.Figure()
        fig_html.add_trace(go.Scatter(
            x=builders, y=critics, mode="markers+text",
            text=names, textposition="top right", textfont=dict(size=9),
            marker=dict(size=10, color="#2563eb"),
        ))
        fig_html.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
        fig_html.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.5)
        fig_html.update_layout(
            title="PressBench v0: Builder vs Critic Profile",
            xaxis_title="Builder Score (z-score composite)",
            yaxis_title="Critic Score (z-score composite)",
        )
        html_path = output_dir / "quadrant_scatter.html"
        fig_html.write_html(str(html_path))
        print(f"  Saved interactive scatter to {html_path}")
    except Exception:
        print("  Skipping interactive HTML (plotly not available or error)")


def generate_coverage_heatmap(
    normalized: NormalizedData,
    output_dir: Path,
) -> None:
    """Generate a source coverage heatmap."""
    benchmarks = sorted(set(s.benchmark for s in normalized.scores))
    models = sorted(set(s.model for s in normalized.scores))

    # Build coverage matrix
    coverage = np.zeros((len(models), len(benchmarks)))
    for s in normalized.scores:
        mi = models.index(s.model)
        bi = benchmarks.index(s.benchmark)
        coverage[mi, bi] = 1.0

    fig, ax = plt.subplots(figsize=(max(8, len(benchmarks) * 1.5), max(6, len(models) * 0.4)))
    im = ax.imshow(coverage, cmap="Blues", aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(len(benchmarks)))
    ax.set_xticklabels(benchmarks, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models, fontsize=9)
    ax.set_title("Source Coverage Matrix", fontsize=13)

    # Add text annotations
    for i in range(len(models)):
        for j in range(len(benchmarks)):
            color = "white" if coverage[i, j] > 0.5 else "gray"
            sym = "\u2713" if coverage[i, j] > 0 else ""
            ax.text(j, i, sym, ha="center", va="center", color=color, fontsize=10)

    plt.tight_layout()
    png_path = output_dir / "coverage_heatmap.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"  Saved coverage heatmap to {png_path}")

    # Also save as CSV
    df = pd.DataFrame(coverage, index=models, columns=benchmarks).astype(int)
    csv_path = output_dir / "coverage_matrix.csv"
    df.to_csv(csv_path)


def run_visualize(
    results: ComputedResults,
    normalized: NormalizedData,
    output_dir: Path,
) -> None:
    """Run all visualization steps."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generate_delta_table(results, output_dir)
    generate_quadrant_scatter(results, output_dir)
    generate_coverage_heatmap(normalized, output_dir)
