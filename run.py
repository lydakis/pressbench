#!/usr/bin/env python3
"""PressBench v0 end-to-end pipeline.

Stages: collect → normalize → compute → visualize → sensitivity
"""

from __future__ import annotations

from pathlib import Path

from src.collect import canonicalize_benchmarks, load_aliases, load_raw_benchmarks
from src.compute import run_compute, save_computed
from src.normalize import compute_z_scores, save_normalized
from src.sensitivity import compute_instability_pct, run_sensitivity, save_sensitivity
from src.visualize import run_visualize

DATA_DIR = Path(__file__).parent / "data"
RAW_DIR = DATA_DIR / "raw"
NORMALIZED_DIR = DATA_DIR / "normalized"
COMPUTED_DIR = DATA_DIR / "computed"
OUTPUT_DIR = DATA_DIR / "output"


def main() -> None:
    print("=" * 60)
    print("PressBench v0 Pipeline")
    print("=" * 60)

    # Stage 1: Collect & validate
    print("\n[1/5] Collecting and validating raw benchmark data...")
    benchmarks = load_raw_benchmarks(RAW_DIR)
    aliases = load_aliases(DATA_DIR)
    benchmarks = canonicalize_benchmarks(benchmarks, aliases)
    print(f"  Loaded {len(benchmarks)} benchmarks")

    builder_count = sum(1 for b in benchmarks if b.axis == "builder")
    critic_count = sum(1 for b in benchmarks if b.axis == "critic")
    print(f"  Builder benchmarks: {builder_count}, Critic benchmarks: {critic_count}")

    # Stage 2: Normalize
    print("\n[2/5] Normalizing scores (z-score within each benchmark)...")
    normalized = compute_z_scores(benchmarks)
    save_normalized(normalized, NORMALIZED_DIR)

    # Stage 3: Compute
    print("\n[3/5] Computing profiles, deltas, and quadrants...")
    results = run_compute(normalized)
    save_computed(results, COMPUTED_DIR)
    print(f"\n  Go/No-Go: {results.go_nogo.verdict}")

    # Stage 4: Visualize
    print("\n[4/5] Generating visualizations...")
    run_visualize(results, normalized, OUTPUT_DIR)

    # Stage 5: Sensitivity
    print("\n[5/5] Running sensitivity analysis (leave-one-out)...")
    sensitivity_results = run_sensitivity(benchmarks, results)
    instability_pct = compute_instability_pct(sensitivity_results)
    save_sensitivity(sensitivity_results, instability_pct, COMPUTED_DIR)

    # Update go/no-go with sensitivity
    results.go_nogo.sensitivity_instability_pct = instability_pct
    save_computed(results, COMPUTED_DIR)

    # Final summary
    print("\n" + "=" * 60)
    print("Pipeline complete. Artifacts:")
    print(f"  Normalized: {NORMALIZED_DIR}/")
    print(f"  Computed:   {COMPUTED_DIR}/")
    print(f"  Output:     {OUTPUT_DIR}/")
    print("=" * 60)

    # Print go/no-go summary
    g = results.go_nogo
    print(f"\nGo/No-Go Summary for v1:")
    print(f"  Delta std:     {g.delta_std:.3f} {'(PASS > 0.3)' if g.delta_std > 0.3 else '(FAIL <= 0.3)'}")
    print(f"  Quadrants:     {g.quadrants_populated}/4 {'(PASS >= 3)' if g.quadrants_populated >= 3 else '(FAIL < 3)'}")
    if g.sensitivity_instability_pct is not None:
        print(f"  Instability:   {g.sensitivity_instability_pct:.0%} "
              f"{'(PASS < 25%)' if g.sensitivity_instability_pct < 0.25 else '(FAIL >= 25%)'}")


if __name__ == "__main__":
    main()
