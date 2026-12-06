"""Redis connection and Semantic Cache helpers with graceful degradation."""

from dataclasses import dataclass
import logging
import re
import time
import uuid

import numpy as np
import redis.asyncio as aioredis
from redis.asyncio import Redis
from redis.commands.search.field import TextField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import RedisError
from sentence_transformers import SentenceTransformer

from app.config import settings

logger = logging.getLogger(__name__)

# Time-sensitive and personalized/sensitive patterns that must bypass the cache.
_BYPASS_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Time-sensitive queries
    re.compile(r"\btoday\b", re.IGNORECASE),
    re.compile(r"\byesterday\b", re.IGNORECASE),
    re.compile(r"\btomorrow\b", re.IGNORECASE),
    re.compile(r"\bcurrent\b", re.IGNORECASE),
    re.compile(r"\bcurrently\b", re.IGNORECASE),
    re.compile(r"\bnow\b", re.IGNORECASE),
    re.compile(r"\bweather\b", re.IGNORECASE),
    re.compile(r"\bstock\s+price\b", re.IGNORECASE),
    re.compile(r"\bnews\b", re.IGNORECASE),
    re.compile(r"\blatest\b", re.IGNORECASE),
    # Personalized / sensitive queries
    re.compile(r"\bmy\s+medical\b", re.IGNORECASE),
    re.compile(r"\bmy\s+health\b", re.IGNORECASE),
    re.compile(r"\bmy\s+diagnosis\b", re.IGNORECASE),
    re.compile(r"\bmy\s+prescription\b", re.IGNORECASE),
    re.compile(r"\bmy\s+ssn\b", re.IGNORECASE),
    re.compile(r"\bmy\s+credit\s+card\b", re.IGNORECASE),
    re.compile(r"\bmy\s+bank\b", re.IGNORECASE),
    re.compile(r"\bmy\s+salary\b", re.IGNORECASE),
    re.compile(
        r"(?:what(?:'s|\s+is)|tell\s+me|show\s+me|find|get|reveal|check)\s+my\s+password\b"
        r"|\bmy\s+password\s+is\b",
        re.IGNORECASE,
    ),
)


def should_bypass_cache(prompt: str) -> bool:
    """Return True if a prompt is time-sensitive or personalized and must skip caching."""
    return any(pattern.search(prompt) for pattern in _BYPASS_PATTERNS)


def _decode_redis_value(value: bytes | str) -> str:
    """Decode bytes values returned from Redis into UTF-8 strings."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


@dataclass(slots=True)
class CacheHit:
    """Matched semantic cache entry."""

    answer: str
    routed_to: str
    similarity_score: float


class RedisConnection:
    """Manages an async Redis client that degrades gracefully when unreachable."""

    COOLDOWN_SECONDS = 10.0

    def __init__(self, url: str = settings.redis_url) -> None:
        self._url = url
        self._client: Redis | None = None
        self._last_failure_ts: float | None = None

    @property
    def client(self) -> Redis | None:
        """Return the underlying Redis client if initialized."""
        return self._client

    def is_in_cooldown(self) -> bool:
        """Return True when Redis recently failed and is in short degraded cooldown."""
        if self._last_failure_ts is None:
            return False
        return (time.monotonic() - self._last_failure_ts) < self.COOLDOWN_SECONDS

    def mark_unhealthy(self) -> None:
        """Record a Redis failure timestamp to avoid repeated TCP stalls."""
        self._last_failure_ts = time.monotonic()

    def mark_healthy(self) -> None:
        """Clear any active Redis failure cooldown."""
        self._last_failure_ts = None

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
            self.mark_unhealthy()
        return self._client

    async def ping(self) -> bool:
        """Check Redis connectivity; log a warning and return False if unreachable."""
        client = self.connect()
        if client is None:
            return False
        try:
            ok = bool(await client.ping())
            if ok:
                self.mark_healthy()
            return ok
        except (RedisError, OSError, TimeoutError) as exc:
            self.mark_unhealthy()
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


class SemanticCache:
    """Vector similarity cache backed by Redis Stack and BAAI/bge-small-en-v1.5."""

    MODEL_NAME = "BAAI/bge-small-en-v1.5"
    VECTOR_DIM = 384
    INDEX_NAME = "idx:sparc_cache"
    KEY_PREFIX = "sparc:cache:"

    def __init__(self, redis_conn: RedisConnection) -> None:
        self._redis = redis_conn
        self._model: SentenceTransformer | None = None
        self._index_ensured = False

    @property
    def is_model_loaded(self) -> bool:
        """Return True once the embedding model is loaded."""
        return self._model is not None

    @property
    def model(self) -> SentenceTransformer | None:
        """Return the loaded SentenceTransformer instance for shared reuse."""
        return self._model

    def load_model(self) -> None:
        """Load the sentence-transformer model once at application startup."""
        if self._model is None:
            logger.info("Loading embedding model %s...", self.MODEL_NAME)
            self._model = SentenceTransformer(self.MODEL_NAME)
            logger.info("Embedding model %s loaded.", self.MODEL_NAME)

    def embed_vector(self, text: str) -> np.ndarray:
        """Encode text into a normalized 384-d float32 NumPy vector."""
        if self._model is None:
            raise RuntimeError("Embedding model must be loaded at startup.")
        vector = self._model.encode(text, normalize_embeddings=True)
        return np.asarray(vector, dtype=np.float32)

    def embed(self, text: str) -> bytes:
        """Encode text into a normalized 384-d float32 byte vector."""
        return self.embed_vector(text).tobytes()

    async def ensure_index(self) -> bool:
        """Create the Redis Vector Search index on startup if it does not exist."""
        client = self._redis.connect()
        if client is None or not await self._redis.ping():
            return False

        try:
            await client.ft(self.INDEX_NAME).info()
            self._index_ensured = True
            return True
        except RedisError:
            pass

        try:
            schema = (
                TextField("prompt"),
                TextField("answer"),
                TextField("routed_to"),
                VectorField(
                    "embedding",
                    "FLAT",
                    {
                        "TYPE": "FLOAT32",
                        "DIM": self.VECTOR_DIM,
                        "DISTANCE_METRIC": "COSINE",
                    },
                ),
            )
            definition = IndexDefinition(
                prefix=[self.KEY_PREFIX],
                index_type=IndexType.HASH,
            )
            await client.ft(self.INDEX_NAME).create_index(
                fields=schema,
                definition=definition,
            )
            self._index_ensured = True
            logger.info("Created Redis vector index %s", self.INDEX_NAME)
            return True
        except (RedisError, OSError, TimeoutError) as exc:
            self._redis.mark_unhealthy()
            logger.warning("Failed to create Redis vector index: %s", exc)
            return False

    async def lookup(self, vector_bytes: bytes) -> CacheHit | None:
        """Query Redis KNN (top 1) and return a CacheHit if similarity meets threshold."""
        if self._redis.is_in_cooldown():
            return None
        client = self._redis.connect()
        if client is None:
            return None
        if not self._index_ensured and not await self.ensure_index():
            return None

        query = (
            Query("*=>[KNN 1 @embedding $vec AS vector_distance]")
            .sort_by("vector_distance")
            .return_fields("answer", "routed_to", "vector_distance")
            .dialect(2)
        )
        try:
            results = await client.ft(self.INDEX_NAME).search(
                query,
                query_params={"vec": vector_bytes},
            )
            self._redis.mark_healthy()
        except (RedisError, OSError, TimeoutError) as exc:
            self._redis.mark_unhealthy()
            logger.warning("Redis vector lookup failed; falling back to LLM: %s", exc)
            return None

        if not results.docs:
            return None

        doc = results.docs[0]
        distance = float(_decode_redis_value(doc.vector_distance))
        similarity = 1.0 - distance
        if similarity < settings.cache_similarity_threshold:
            return None

        return CacheHit(
            answer=_decode_redis_value(doc.answer),
            routed_to=_decode_redis_value(doc.routed_to),
            similarity_score=similarity,
        )

    async def store(
        self,
        prompt: str,
        answer: str,
        routed_to: str,
        vector_bytes: bytes,
    ) -> None:
        """Persist prompt, answer, metadata, and vector in Redis with configured TTL."""
        if self._redis.is_in_cooldown():
            return
        client = self._redis.connect()
        if client is None:
            return
        if not self._index_ensured and not await self.ensure_index():
            return

        key = f"{self.KEY_PREFIX}{uuid.uuid4().hex}"
        try:
            async with client.pipeline(transaction=True) as pipe:
                pipe.hset(
                    key,
                    mapping={
                        "prompt": prompt,
                        "answer": answer,
                        "routed_to": routed_to,
                        "embedding": vector_bytes,
                    },
                )
                pipe.expire(key, settings.cache_ttl_seconds)
                await pipe.execute()
            self._redis.mark_healthy()
        except (RedisError, OSError, TimeoutError) as exc:
            self._redis.mark_unhealthy()
            logger.warning("Failed to store entry in Redis cache: %s", exc)


redis_connection = RedisConnection()
semantic_cache = SemanticCache(redis_connection)
