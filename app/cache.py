"""Redis connection helper with graceful degradation for SPARC Proxy."""

import logging

import redis.asyncio as aioredis
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.config import settings

logger = logging.getLogger(__name__)


class RedisConnection:
    """Manages an async Redis client that degrades gracefully when unreachable."""

    def __init__(self, url: str = settings.redis_url) -> None:
        self._url = url
        self._client: Redis | None = None

    @property
    def client(self) -> Redis | None:
        """Return the underlying Redis client if initialized."""
        return self._client

    def connect(self) -> Redis | None:
        """Lazily initialize the async Redis client without raising on failure."""
        if self._client is not None:
            return self._client
        try:
            self._client = aioredis.from_url(
                self._url,
                encoding="utf-8",
                decode_responses=False,
                socket_connect_timeout=2.0,
                socket_timeout=2.0,
            )
        except Exception as exc:
            logger.warning("Failed to initialize Redis client (%s): %s", self._url, exc)
            self._client = None
        return self._client

    async def ping(self) -> bool:
        """Check Redis connectivity; log a warning and return False if unreachable."""
        client = self.connect()
        if client is None:
            return False
        try:
            return bool(await client.ping())
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning(
                "Redis unavailable at %s; continuing in degraded mode: %s",
                self._url,
                exc,
            )
            return False

    async def close(self) -> None:
        """Close the Redis connection pool if open."""
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception as exc:
                logger.warning("Error closing Redis connection: %s", exc)
            finally:
                self._client = None


redis_connection = RedisConnection()
