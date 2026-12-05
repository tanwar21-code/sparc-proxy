"""FastAPI entrypoint for SPARC Proxy."""

from contextlib import asynccontextmanager
import logging
import time
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, HTTPException

from app.cache import redis_connection
from app.config import settings
from app.schemas import ChatResponse, HealthResponse, PromptRequest

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Check Redis connectivity on startup without failing if Redis is unavailable."""
    is_redis_ready = await redis_connection.ping()
    if is_redis_ready:
        logger.info("Connected to Redis at %s", settings.redis_url)
    else:
        logger.warning(
            "Starting SPARC Proxy in degraded mode: Redis is unreachable; "
            "requests will pass directly to the LLM."
        )
    try:
        yield
    finally:
        await redis_connection.close()


app = FastAPI(title="SPARC Proxy", lifespan=lifespan)


async def _check_ollama_status() -> str:
    """Return 'connected' if the Ollama server responds, otherwise 'degraded'."""
    parts = urlsplit(settings.ollama_url)
    tags_url = f"{parts.scheme}://{parts.netloc}/api/tags"
    async with httpx.AsyncClient(timeout=2.0) as client:
        try:
            response = await client.get(tags_url)
            response.raise_for_status()
            return "connected"
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            logger.warning("Ollama health check failed (%s): %s", tags_url, exc)
            return "degraded"


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Report live health status for the API, Redis cache, and Ollama."""
    redis_ok = await redis_connection.ping()
    ollama_status = await _check_ollama_status()
    return HealthResponse(
        api="ok",
        redis="connected" if redis_ok else "degraded",
        ollama=ollama_status,
    )


@app.post("/v1/chat/completions", response_model=ChatResponse)
async def proxy_chat(request: PromptRequest) -> ChatResponse:
    """Forward prompt to the configured local Ollama model and return response metadata."""
    start_time = time.perf_counter()

    payload = {
        "model": settings.local_model,
        "messages": [{"role": "user", "content": request.prompt}],
        "stream": False,
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            response = await client.post(settings.ollama_url, json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.RequestError as e:
            raise HTTPException(
                status_code=503,
                detail=f"Ollama is not reachable: {e}",
            ) from e
        except httpx.HTTPStatusError as e:
            raise HTTPException(
                status_code=e.response.status_code,
                detail=f"Ollama returned an error: {e.response.text}",
            ) from e

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    answer = data["choices"][0]["message"]["content"]

    return ChatResponse(
        answer=answer,
        routed_to=f"local_slm ({settings.local_model})",
        cache_hit=False,
        latency_ms=latency_ms,
    )
