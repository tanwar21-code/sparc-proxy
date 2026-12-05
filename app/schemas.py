"""Pydantic request and response schemas for SPARC Proxy."""

from typing import Literal

from pydantic import BaseModel


class PromptRequest(BaseModel):
    """Incoming prompt payload for chat completions."""

    prompt: str
    force_frontier: bool = False


class ChatResponse(BaseModel):
    """Standardized proxy response with routing, cache, and latency metadata."""

    answer: str
    routed_to: str
    cache_hit: bool = False
    similarity_score: float | None = None
    latency_ms: float


class HealthResponse(BaseModel):
    """Health check response reporting API, Redis, and Ollama status."""

    api: Literal["ok"]
    redis: Literal["connected", "degraded"]
    ollama: Literal["connected", "degraded"]
