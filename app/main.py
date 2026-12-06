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
from app.database import get_metrics, init_db, log_request
from app.llm_clients import LLMClientError, generate_with_fallback
from app.router import complexity_score_from, prompt_router
from app.schemas import ChatResponse, HealthResponse, MetricsResponse, PromptRequest

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize SQLite metrics, embeddings, ML router, and Redis vector index on startup."""
    init_db()
    await asyncio.to_thread(semantic_cache.load_model)
    await asyncio.to_thread(prompt_router.load, semantic_cache.model)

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


@app.get("/metrics", response_model=MetricsResponse)
async def metrics() -> MetricsResponse:
    """Return aggregated routing distribution, cost savings, and latency percentiles."""
    data = await run_in_threadpool(get_metrics)
    return MetricsResponse(**data)


@app.post("/v1/chat/completions", response_model=ChatResponse)
async def proxy_chat(
    request: PromptRequest,
    background_tasks: BackgroundTasks,
) -> ChatResponse:
    """Execute the 5-stage SPARC pipeline: bypass -> cache -> ML router -> LLM -> log & store."""
    start_time = time.perf_counter()

    # Stage 1: Intercept & check bypass rules
    bypass_cache = should_bypass_cache(request.prompt) or request.force_frontier
    embedding_vec = None
    vector_bytes: bytes | None = None

    # Stage 2: Check Redis Semantic Cache
    if not bypass_cache and semantic_cache.is_model_loaded:
        embedding_vec = await run_in_threadpool(semantic_cache.embed_vector, request.prompt)
        vector_bytes = embedding_vec.tobytes()
        cache_hit = await semantic_cache.lookup(vector_bytes)
        if cache_hit is not None:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            similarity = round(cache_hit.similarity_score, 4)
            background_tasks.add_task(
                log_request,
                request.prompt,
                cache_hit.answer,
                "semantic_cache",
                latency_ms,
                similarity,
            )
            return ChatResponse(
                answer=cache_hit.answer,
                routed_to="semantic_cache",
                complexity_score=None,
                cache_hit=True,
                similarity_score=similarity,
                latency_ms=latency_ms,
            )

    # Stage 3: Classify prompt complexity via non-generative ML router
    if request.force_frontier:
        label, confidence, router_latency_ms = 1, 1.0, 0.0
    else:
        label, confidence, router_latency_ms = await run_in_threadpool(
            prompt_router.classify,
            request.prompt,
            embedding_vec,
        )
    complexity_score = complexity_score_from(label, confidence)
    logger.info(
        "Router decision: label=%s complexity_score=%.4f router_latency_ms=%.2f",
        label,
        complexity_score,
        router_latency_ms,
    )

    # Stage 4: Route to Local SLM (0, with fallback) or Frontier Cloud API (1, with fallback unless force_frontier)
    try:
        answer, routed_to = await generate_with_fallback(
            request.prompt,
            force_frontier=(label == 1),
            allow_fallback=not request.force_frontier,
        )
    except LLMClientError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    # Stage 5: Save to Redis cache and log metrics in background
    if not bypass_cache and vector_bytes is not None:
        background_tasks.add_task(
            semantic_cache.store,
            request.prompt,
            answer,
            routed_to,
            vector_bytes,
        )

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    background_tasks.add_task(
        log_request,
        request.prompt,
        answer,
        routed_to,
        latency_ms,
        None,
    )

    return ChatResponse(
        answer=answer,
        routed_to=routed_to,
        complexity_score=complexity_score,
        cache_hit=False,
        similarity_score=None,
        latency_ms=latency_ms,
    )
