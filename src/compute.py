"""Compute delta, quadrant assignments, and proxy autonomy risk."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .schemas import ComputedResults, GoNoGo, ModelProfile, NormalizedData


def assign_quadrant(builder: float, critic: float) -> str:
    if builder >= 0 and critic >= 0:
        return "Balanced strong"
    elif builder < 0 and critic >= 0:
        return "Critic specialist"
    elif builder >= 0 and critic < 0:
        return "Overconfident builder"
    else:
        return "Below field"


def compute_profiles(normalized: NormalizedData) -> list[ModelProfile]:
    """Compute builder/critic composite scores, delta, and quadrant for each model."""
    builder_scores: dict[str, list[float]] = defaultdict(list)
    critic_scores: dict[str, list[float]] = defaultdict(list)

    for s in normalized.scores:
        if s.axis == "builder":
            builder_scores[s.model].append(s.z_score)
        else:
            critic_scores[s.model].append(s.z_score)

    all_models = set(builder_scores.keys()) | set(critic_scores.keys())
    profiles = []

    for model in sorted(all_models):
        b_scores = builder_scores.get(model, [])
        c_scores = critic_scores.get(model, [])

        builder = float(np.mean(b_scores)) if b_scores else None
        critic = float(np.mean(c_scores)) if c_scores else None

        delta = None
        quadrant = None
        proxy_risk = None

        if builder is not None and critic is not None:
            delta = round(critic - builder, 4)
            builder = round(builder, 4)
            critic = round(critic, 4)
            quadrant = assign_quadrant(builder, critic)
            # Proxy autonomy risk: higher when both scores are low
            proxy_risk = round((-builder) + (-critic), 4)

        profiles.append(ModelProfile(
            model=model,
            builder_score=builder,
            critic_score=critic,
            delta=delta,
            quadrant=quadrant,
            proxy_autonomy_risk=proxy_risk,
            builder_benchmarks=len(b_scores),
            critic_benchmarks=len(c_scores),
        ))

    return profiles


def compute_go_nogo(profiles: list[ModelProfile]) -> GoNoGo:
    """Compute go/no-go criteria for v1."""
    complete = [p for p in profiles if p.delta is not None]
    deltas = [p.delta for p in complete]
    quadrants = set(p.quadrant for p in complete)

    delta_std = float(np.std(deltas, ddof=0)) if deltas else 0.0

    verdict_parts = []
    if delta_std > 0.3:
        verdict_parts.append("Delta variance: PASS (std={:.3f} > 0.3)".format(delta_std))
    else:
        verdict_parts.append("Delta variance: FAIL (std={:.3f} <= 0.3)".format(delta_std))

    if len(quadrants) >= 3:
        verdict_parts.append(f"Quadrant spread: PASS ({len(quadrants)}/4 populated)")
    else:
        verdict_parts.append(f"Quadrant spread: FAIL ({len(quadrants)}/4 populated)")

    return GoNoGo(
        delta_variance=round(float(np.var(deltas, ddof=0)) if deltas else 0.0, 4),
        delta_std=round(delta_std, 4),
        quadrants_populated=len(quadrants),
        quadrant_list=sorted(quadrants),
        sensitivity_instability_pct=None,  # filled by sensitivity.py
        verdict=" | ".join(verdict_parts),
    )


def run_compute(normalized: NormalizedData) -> ComputedResults:
    """Run the full compute stage."""
    profiles = compute_profiles(normalized)
    go_nogo = compute_go_nogo(profiles)
    return ComputedResults(models=profiles, go_nogo=go_nogo)


def save_computed(results: ComputedResults, output_dir: Path) -> None:
    """Save computed results to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "computed_results.json"
    with open(path, "w") as f:
        json.dump(results.model_dump(), f, indent=2)
    print(f"  Saved computed results to {path}")
