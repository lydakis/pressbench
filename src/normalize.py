"""Z-score normalization of benchmark results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .schemas import BenchmarkStats, NormalizedData, NormalizedScore, RawBenchmarkData


def compute_z_scores(benchmarks: list[RawBenchmarkData]) -> NormalizedData:
    """Compute z-scores for each model within each benchmark."""
    all_scores: list[NormalizedScore] = []
    all_stats: list[BenchmarkStats] = []

    for bm in benchmarks:
        raw_scores = np.array([r.score for r in bm.results])

        if not bm.higher_is_better:
            raw_scores = -raw_scores

        mean = float(np.mean(raw_scores))
        std = float(np.std(raw_scores, ddof=0))
        if std == 0:
            std = 1.0  # avoid division by zero

        all_stats.append(BenchmarkStats(
            benchmark=bm.benchmark,
            axis=bm.axis,
            mean=mean,
            std=std,
            count=len(bm.results),
        ))

        for r in bm.results:
            score = r.score if bm.higher_is_better else -r.score
            z = (score - mean) / std
            all_scores.append(NormalizedScore(
                model=r.model,
                benchmark=bm.benchmark,
                axis=bm.axis,
                raw_score=r.score,
                z_score=round(z, 4),
            ))

    return NormalizedData(scores=all_scores, benchmark_stats=all_stats)


def save_normalized(data: NormalizedData, output_dir: Path) -> None:
    """Save normalized data to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "normalized_scores.json"
    with open(path, "w") as f:
        json.dump(data.model_dump(), f, indent=2)
    print(f"  Saved normalized scores to {path}")
