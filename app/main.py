"""FastAPI entrypoint for SPARC Proxy."""

import asyncio
from contextlib import asynccontextmanager
import logging
import time
from urllib.parse import urlsplit

import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool

from app.cache import redis_connection, semantic_cache, should_bypass_cache
from app.config import settings
from app.schemas import ChatResponse, HealthResponse, PromptRequest

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the embedding model once and ensure the Redis vector index on startup."""
    await asyncio.to_thread(semantic_cache.load_model)

    is_redis_ready = await redis_connection.ping()
    if is_redis_ready:
        logger.info("Connected to Redis at %s", settings.redis_url)
        await semantic_cache.ensure_index()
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
async def proxy_chat(
    request: PromptRequest,
    background_tasks: BackgroundTasks,
) -> ChatResponse:
    """Check semantic cache first, otherwise forward to Ollama and cache in background."""
    start_time = time.perf_counter()

    bypass_cache = should_bypass_cache(request.prompt)
    vector_bytes: bytes | None = None

    if not bypass_cache and semantic_cache.is_model_loaded:
        vector_bytes = await run_in_threadpool(semantic_cache.embed, request.prompt)
        cache_hit = await semantic_cache.lookup(vector_bytes)
        if cache_hit is not None:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return ChatResponse(
                answer=cache_hit.answer,
                routed_to="semantic_cache",
                cache_hit=True,
                similarity_score=round(cache_hit.similarity_score, 4),
                latency_ms=latency_ms,
            )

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

    answer = data["choices"][0]["message"]["content"]
    routed_to = f"local_slm ({settings.local_model})"

    if not bypass_cache and vector_bytes is not None:
        background_tasks.add_task(
            semantic_cache.store,
            request.prompt,
            answer,
            routed_to,
            vector_bytes,
        )

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return ChatResponse(
        answer=answer,
        routed_to=routed_to,
        cache_hit=False,
        similarity_score=None,
        latency_ms=latency_ms,
    )
