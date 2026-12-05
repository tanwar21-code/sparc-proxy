"""FastAPI entrypoint for SPARC Proxy."""

import time
import httpx
from fastapi import FastAPI, HTTPException

from app.config import settings
from app.schemas import ChatResponse, PromptRequest

app = FastAPI(title="SPARC Proxy - Phase 1")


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
