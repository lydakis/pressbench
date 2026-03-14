"""Validate raw JSON benchmark files against the schema."""

from __future__ import annotations

import json
from pathlib import Path

from .schemas import RawBenchmarkData


def load_raw_benchmarks(raw_dir: Path) -> list[RawBenchmarkData]:
    """Load and validate all raw benchmark JSON files."""
    benchmarks = []
    for path in sorted(raw_dir.glob("*.json")):
        with open(path) as f:
            data = json.load(f)
        benchmark = RawBenchmarkData.model_validate(data)
        benchmarks.append(benchmark)
        print(f"  Validated {path.name}: {len(benchmark.results)} models, axis={benchmark.axis}")
    return benchmarks


def resolve_model_name(name: str, aliases: dict[str, list[str]]) -> str:
    """Resolve a model name to its canonical form using the alias map."""
    for canonical, variants in aliases.items():
        if name == canonical or name in variants:
            return canonical
    return name


def load_aliases(data_dir: Path) -> dict[str, list[str]]:
    """Load model alias mapping."""
    path = data_dir / "model_aliases.json"
    with open(path) as f:
        return json.load(f)


def canonicalize_benchmarks(
    benchmarks: list[RawBenchmarkData],
    aliases: dict[str, list[str]],
) -> list[RawBenchmarkData]:
    """Replace model names with canonical names in all benchmarks."""
    result = []
    for bm in benchmarks:
        new_results = []
        for r in bm.results:
            canonical = resolve_model_name(r.model, aliases)
            new_results.append(r.model_copy(update={"model": canonical}))
        result.append(bm.model_copy(update={"results": new_results}))
    return result
