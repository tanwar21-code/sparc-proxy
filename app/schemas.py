"""Pydantic request and response schemas for SPARC Proxy."""

from typing import Literal

from pydantic import BaseModel, field_validator


class PromptRequest(BaseModel):
    """Incoming prompt payload for chat completions."""

    prompt: str
    force_frontier: bool = False

    @field_validator("prompt")
    @classmethod
    def validate_non_empty_prompt(cls, value: str) -> str:
        """Reject empty or whitespace-only prompts before hitting cache or LLMs."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Prompt must not be empty or whitespace-only.")
        return stripped


class ChatResponse(BaseModel):
    """Standardized proxy response with routing, cache, and latency metadata."""

    answer: str
    routed_to: str
    complexity_score: float | None = None
    cache_hit: bool = False
    similarity_score: float | None = None
    latency_ms: float


class HealthResponse(BaseModel):
    """Health check response reporting API, Redis, and Ollama status."""

    api: Literal["ok"]
    redis: Literal["connected", "degraded"]
    ollama: Literal["connected", "degraded"]


class MetricsResponse(BaseModel):
    """Aggregated routing, cost-savings, and latency metrics from SQLite."""

    total_requests: int
    cache_hit_rate_pct: float
    local_slm_rate_pct: float
    frontier_rate_pct: float
    total_baseline_cost_usd: float
    total_actual_cost_usd: float
    estimated_cost_saved_usd: float
    cost_savings_pct: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
