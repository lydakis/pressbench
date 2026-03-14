# PressBench v0

Synthetic builder-critic benchmark derived from existing evaluation data.

PressBench v0 validates the hypothesis that the gap between a model's code generation ability and its code critique ability varies meaningfully across models. It collects published results from existing benchmarks, normalizes them into a common scale, and computes the builder-critic delta.

## Quick Start

```bash
pip install pydantic numpy pandas matplotlib plotly
python run.py
```

## Pipeline Stages

1. **Collect** — Validate raw JSON benchmark data (`data/raw/`)
2. **Normalize** — Z-score within each benchmark
3. **Compute** — Delta, quadrant assignment, proxy autonomy risk
4. **Visualize** — Quadrant scatter, coverage heatmap, delta ranking table
5. **Sensitivity** — Leave-one-out stability analysis

## Adding Data

Place JSON files in `data/raw/` following this schema:

```json
{
  "benchmark": "benchmark_name",
  "axis": "builder|critic",
  "retrieved": "2026-03-14",
  "source_url": "https://...",
  "metric_name": "metric",
  "higher_is_better": true,
  "results": [
    {"model": "model-name", "score": 50.0}
  ]
}
```

Update `data/model_aliases.json` to map variant model names to canonical names.

## Output

- `data/output/delta_ranking.csv` — Models ranked by builder-critic delta
- `data/output/quadrant_scatter.png` — 2D builder vs critic scatter plot
- `data/output/quadrant_scatter.html` — Interactive version (plotly)
- `data/output/coverage_heatmap.png` — Which models appear in which benchmarks
- `data/computed/sensitivity.json` — Leave-one-out stability results
