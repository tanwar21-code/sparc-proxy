"""Stage 3 non-generative ML Prompt Router for SPARC Proxy."""

import logging
from pathlib import Path
import time
from typing import Literal

import numpy as np
from sentence_transformers import SentenceTransformer
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)

_SIMPLE_ANCHORS: tuple[str, ...] = (
    "Fix the grammar: me and him went to store.",
    "Summarize this short paragraph in two sentences.",
    "Summarize this short article about a Python library.",
    "Briefly explain what FastAPI is in simple terms.",
    "Translate 'good morning' into Spanish.",
    "What is the capital of France?",
    "Convert 50 kilometers to miles.",
    "Define photosynthesis in simple terms.",
    "Write a short polite thank-you email.",
    "Write a Python function to reverse a list.",
    "What does HTTP 404 status code mean?",
    "Format this JSON object with proper indentation.",
    "What is the difference between a list and a tuple in Python?",
)

_COMPLEX_ANCHORS: tuple[str, ...] = (
    "Design a distributed rate limiter in Python using Redis Lua scripts and explain race conditions.",
    "Architect a fault-tolerant, multi-region microservices system with Kafka and idempotent consumers.",
    "Analyze lock contention, memory ordering, and ABA race conditions in a lock-free concurrent queue.",
    "Compare Raft and Paxos consensus protocols under network partitions and split-brain scenarios.",
    "Derive the time complexity proof of Dinic's maximum flow algorithm and prove correctness.",
    "Explain how PostgreSQL MVCC snapshot isolation prevents dirty reads but permits write skew anomalies.",
    "Debug a subtle memory leak and deadlock in an asyncio event loop with nested coroutine cancellation.",
    "Design a vector similarity search engine with HNSW indexing, quantization trade-offs, and sharding.",
    "Evaluate zero-trust security architecture, mTLS key rotation, and OAuth2 token binding at scale.",
    "Analyze macroeconomic monetary policy trade-offs, fiscal multipliers, and Phillips curve dynamics under stagflation.",
    "Construct a formal mathematical proof by strong induction and evaluate asymptotic error bounds.",
    "Design a multi-stage randomized controlled experiment with statistical power analysis and confounding mitigation.",
)


def _softmax(values: np.ndarray) -> np.ndarray:
    """Compute numerically stable 1-D softmax probabilities."""
    shifted = values - np.max(values)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


def complexity_score_from(label: int, confidence: float) -> float:
    """Map predicted class (0=simple, 1=complex) and confidence to P(complex)."""
    score = confidence if label == 1 else (1.0 - confidence)
    return round(float(score), 4)


class PromptRouter:
    """Fast local non-generative prompt complexity router (0=Simple, 1=Complex)."""

    DEFAULT_MODEL_DIR = Path("models/sparc-router")
    FALLBACK_EMBEDDER_NAME = "BAAI/bge-small-en-v1.5"
    CENTROID_TEMPERATURE = 20.0

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR) -> None:
        self._model_dir = Path(model_dir)
        self._mode: Literal["uninitialized", "sequence_classifier", "bge_centroid"] = "uninitialized"
        self._tokenizer = None
        self._classifier = None
        self._embedder: SentenceTransformer | None = None
        self._simple_centroid: np.ndarray | None = None
        self._complex_centroid: np.ndarray | None = None

    @property
    def mode(self) -> str:
        """Return active router backend ('sequence_classifier' or 'bge_centroid')."""
        return self._mode

    @property
    def is_loaded(self) -> bool:
        """Return True once the router has been initialized."""
        return self._mode != "uninitialized"

    def load(self, embedder: SentenceTransformer | None = None) -> None:
        """Load fine-tuned classifier from ./models/sparc-router or BGE centroid fallback."""
        config_path = self._model_dir / "config.json"
        if self._model_dir.is_dir() and config_path.is_file():
            logger.info("Loading fine-tuned sequence classifier from %s", self._model_dir)
            self._tokenizer = AutoTokenizer.from_pretrained(str(self._model_dir))
            self._classifier = AutoModelForSequenceClassification.from_pretrained(
                str(self._model_dir)
            )
            self._classifier.eval()
            self._mode = "sequence_classifier"
            logger.info("PromptRouter ready in sequence_classifier mode.")
            return

        logger.info(
            "%s not found; initializing fast BGE-small semantic centroid classifier.",
            self._model_dir,
        )
        self._embedder = embedder or SentenceTransformer(self.FALLBACK_EMBEDDER_NAME)

        simple_vecs = self._embedder.encode(list(_SIMPLE_ANCHORS), normalize_embeddings=True)
        complex_vecs = self._embedder.encode(list(_COMPLEX_ANCHORS), normalize_embeddings=True)

        simple_mean = np.mean(simple_vecs, axis=0, dtype=np.float32)
        complex_mean = np.mean(complex_vecs, axis=0, dtype=np.float32)

        self._simple_centroid = simple_mean / np.linalg.norm(simple_mean)
        self._complex_centroid = complex_mean / np.linalg.norm(complex_mean)
        self._mode = "bge_centroid"
        logger.info("PromptRouter ready in bge_centroid mode.")

    def classify(
        self,
        prompt: str,
        embedding: np.ndarray | None = None,
    ) -> tuple[int, float, float]:
        """Classify prompt complexity as (label: 0|1, confidence, router_latency_ms)."""
        if not self.is_loaded:
            raise RuntimeError("PromptRouter must be loaded at application startup.")

        start = time.perf_counter()

        if self._mode == "sequence_classifier":
            assert self._tokenizer is not None and self._classifier is not None
            inputs = self._tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )
            with torch.inference_mode():
                logits = self._classifier(**inputs).logits
                probs = torch.softmax(logits, dim=-1).squeeze(0)
                label = int(torch.argmax(probs).item())
                confidence = float(probs[label].item())
        else:
            assert self._simple_centroid is not None and self._complex_centroid is not None
            if embedding is None:
                assert self._embedder is not None
                vec = np.asarray(
                    self._embedder.encode(prompt, normalize_embeddings=True),
                    dtype=np.float32,
                )
            else:
                vec = np.asarray(embedding, dtype=np.float32)

            sim_simple = float(np.dot(vec, self._simple_centroid))
            sim_complex = float(np.dot(vec, self._complex_centroid))
            probs = _softmax(
                np.array([sim_simple, sim_complex], dtype=np.float32)
                * self.CENTROID_TEMPERATURE
            )
            label = 1 if probs[1] >= probs[0] else 0
            confidence = float(probs[label])

        router_latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return label, round(confidence, 4), router_latency_ms


prompt_router = PromptRouter()
