"""Async LLM clients for local Ollama SLM and Frontier Cloud API with fallback."""

import logging

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

LOCAL_SLM_TIMEOUT_SECONDS = 45.0
FRONTIER_LLM_TIMEOUT_SECONDS = 45.0


class LLMClientError(Exception):
    """Raised when an upstream LLM provider fails and no fallback succeeds."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def _extract_completion_text(data: dict) -> str:
    """Extract assistant message text from an OpenAI-compatible chat completion JSON."""
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMClientError(f"Malformed LLM response payload: {exc}") from exc
    if not isinstance(content, str):
        raise LLMClientError("LLM response content is not a string.")
    return content


async def call_local_slm(prompt: str) -> str:
    """Call local Ollama OpenAI-compatible endpoint with a 45-second timeout."""
    payload = {
        "model": settings.local_model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    async with httpx.AsyncClient(timeout=LOCAL_SLM_TIMEOUT_SECONDS) as client:
        response = await client.post(settings.ollama_url, json=payload)
        response.raise_for_status()
        return _extract_completion_text(response.json())


async def call_frontier_llm(prompt: str) -> str:
    """Call the configured OpenAI-compatible Frontier Cloud API using .env credentials."""
    api_key = settings.frontier_api_key.strip()
    if not api_key or api_key == "your_free_api_key_here":
        raise LLMClientError(
            "FRONTIER_API_KEY is not configured in .env.",
            status_code=503,
        )

    payload = {
        "model": settings.frontier_model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=FRONTIER_LLM_TIMEOUT_SECONDS) as client:
        try:
            response = await client.post(
                settings.frontier_api_url,
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            return _extract_completion_text(response.json())
        except httpx.TimeoutException as exc:
            logger.error("Frontier LLM request timed out: %s", type(exc).__name__)
            raise LLMClientError("Frontier LLM request timed out.", status_code=504) from exc
        except httpx.RequestError as exc:
            logger.error("Frontier LLM connection error: %s", type(exc).__name__)
            raise LLMClientError("Frontier LLM is not reachable.", status_code=503) from exc
        except httpx.HTTPStatusError as exc:
            logger.error("Frontier LLM HTTP error: status=%s", exc.response.status_code)
            raise LLMClientError(
                f"Frontier LLM returned HTTP {exc.response.status_code}.",
                status_code=exc.response.status_code,
            ) from exc


async def generate_with_fallback(
    prompt: str,
    *,
    force_frontier: bool = False,
    allow_fallback: bool = True,
) -> tuple[str, str]:
    """Route prompt to local SLM or Frontier LLM with automatic bidirectional fallback."""
    if force_frontier:
        try:
            answer = await call_frontier_llm(prompt)
            return answer, f"frontier_llm ({settings.frontier_model})"
        except LLMClientError as exc:
            if not allow_fallback:
                raise
            logger.warning(
                "Frontier LLM call failed (status=%s); falling back to local SLM.",
                exc.status_code,
            )
            try:
                answer = await call_local_slm(prompt)
                return answer, "local_slm_fallback"
            except (httpx.TimeoutException, httpx.RequestError, httpx.HTTPStatusError, LLMClientError):
                raise exc

    try:
        answer = await call_local_slm(prompt)
        return answer, f"local_slm ({settings.local_model})"
    except (httpx.TimeoutException, httpx.RequestError, httpx.HTTPStatusError, LLMClientError) as exc:
        logger.warning(
            "Local SLM call failed (%s); falling back to frontier LLM.",
            type(exc).__name__,
        )
        answer = await call_frontier_llm(prompt)
        return answer, "frontier_fallback"
