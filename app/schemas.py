"""Pydantic request and response schemas for SPARC Proxy."""

from pydantic import BaseModel


class PromptRequest(BaseModel):
    """Incoming prompt payload for chat completions."""

    prompt: str


class ChatResponse(BaseModel):
    """Standardized proxy response with routing and latency metadata."""

    answer: str
    routed_to: str
    cache_hit: bool = False
    latency_ms: float
