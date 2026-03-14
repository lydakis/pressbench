"""Pydantic models for all PressBench JSON schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class BenchmarkResult(BaseModel):
    model: str
    score: float


class RawBenchmarkData(BaseModel):
    benchmark: str
    axis: Literal["builder", "critic"]
    retrieved: str
    source_url: str
    metric_name: str
    higher_is_better: bool
    results: list[BenchmarkResult] = Field(min_length=1)


class NormalizedScore(BaseModel):
    model: str
    benchmark: str
    axis: Literal["builder", "critic"]
    raw_score: float
    z_score: float


class NormalizedData(BaseModel):
    scores: list[NormalizedScore]
    benchmark_stats: list[BenchmarkStats]


class BenchmarkStats(BaseModel):
    benchmark: str
    axis: Literal["builder", "critic"]
    mean: float
    std: float
    count: int


class ModelProfile(BaseModel):
    model: str
    builder_score: float | None = None
    critic_score: float | None = None
    delta: float | None = None
    quadrant: str | None = None
    proxy_autonomy_risk: float | None = None
    builder_benchmarks: int = 0
    critic_benchmarks: int = 0


class ComputedResults(BaseModel):
    models: list[ModelProfile]
    go_nogo: GoNoGo


class GoNoGo(BaseModel):
    delta_variance: float
    delta_std: float
    quadrants_populated: int
    quadrant_list: list[str]
    sensitivity_instability_pct: float | None = None
    verdict: str


class SensitivityResult(BaseModel):
    model: str
    original_quadrant: str
    dropped_benchmark: str
    new_quadrant: str
    changed: bool
