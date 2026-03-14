"""Leave-one-out sensitivity analysis."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .compute import compute_profiles, assign_quadrant
from .normalize import compute_z_scores
from .schemas import ComputedResults, NormalizedData, RawBenchmarkData, SensitivityResult


def run_sensitivity(
    benchmarks: list[RawBenchmarkData],
    original_results: ComputedResults,
) -> list[SensitivityResult]:
    """Run leave-one-out analysis: drop each benchmark and check quadrant stability."""
    original_quadrants = {
        m.model: m.quadrant
        for m in original_results.models
        if m.quadrant is not None
    }

    results: list[SensitivityResult] = []

    for drop_idx, dropped in enumerate(benchmarks):
        remaining = [b for i, b in enumerate(benchmarks) if i != drop_idx]

        # Check we still have at least one benchmark per axis
        axes = set(b.axis for b in remaining)
        if "builder" not in axes or "critic" not in axes:
            continue

        normalized = compute_z_scores(remaining)
        profiles = compute_profiles(normalized)

        for p in profiles:
            if p.quadrant is None:
                continue
            original_q = original_quadrants.get(p.model)
            if original_q is None:
                continue

            results.append(SensitivityResult(
                model=p.model,
                original_quadrant=original_q,
                dropped_benchmark=dropped.benchmark,
                new_quadrant=p.quadrant,
                changed=p.quadrant != original_q,
            ))

    return results


def compute_instability_pct(sensitivity_results: list[SensitivityResult]) -> float:
    """Fraction of models that change quadrant in any leave-one-out run."""
    models_with_results = set(r.model for r in sensitivity_results)
    models_that_changed = set(r.model for r in sensitivity_results if r.changed)
    if not models_with_results:
        return 0.0
    return len(models_that_changed) / len(models_with_results)


def save_sensitivity(
    sensitivity_results: list[SensitivityResult],
    instability_pct: float,
    output_dir: Path,
) -> None:
    """Save sensitivity results."""
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = [r.model_dump() for r in sensitivity_results]
    path = output_dir / "sensitivity.json"
    with open(path, "w") as f:
        json.dump({"instability_pct": instability_pct, "results": rows}, f, indent=2)

    # Summary: which models changed
    changed = [r for r in sensitivity_results if r.changed]
    if changed:
        print(f"\n  Sensitivity: {len(set(r.model for r in changed))} models unstable "
              f"({instability_pct:.0%} instability)")
        df = pd.DataFrame([r.model_dump() for r in changed])
        print(df[["model", "dropped_benchmark", "original_quadrant", "new_quadrant"]].to_string(index=False))
    else:
        print(f"\n  Sensitivity: All models stable across leave-one-out (0% instability)")

    print(f"  Saved sensitivity results to {path}")

    # Go/no-go check
    if instability_pct < 0.25:
        print(f"  Sensitivity stability: PASS ({instability_pct:.0%} < 25%)")
    else:
        print(f"  Sensitivity stability: FAIL ({instability_pct:.0%} >= 25%)")
