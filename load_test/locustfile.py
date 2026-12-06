"""Locust load-testing suite for SPARC Proxy (40% cache, 35% local SLM, 25% frontier)."""

from __future__ import annotations

import itertools
import random

from locust import HttpUser, between, task

# 40% Repeated & paraphrased common questions (targets Redis Semantic Cache)
CACHE_PARAPHRASE_CLUSTERS: tuple[tuple[str, ...], ...] = (
    (
        "How do I reset my password?",
        "I forgot my password, help me reset it",
        "Please tell me how to reset my password",
    ),
    (
        "How do I delete my account?",
        "How can I permanently delete my account?",
        "I want to delete my account, how do I do it?",
    ),
    (
        "How do I enable two-factor authentication?",
        "Steps to turn on two-factor authentication on my account",
        "How can I set up two-factor authentication?",
    ),
    (
        "What does HTTP 429 Too Many Requests mean?",
        "Explain what HTTP status code 429 Too Many Requests means",
        "Why did I get an HTTP 429 Too Many Requests error?",
    ),
    (
        "What is JSON used for in web APIs?",
        "Explain what JSON is used for in REST web APIs",
        "Why do web APIs use JSON format?",
    ),
)

_NAMES = ("Alice", "Bob", "Carlos", "Diana", "Elena", "Farah", "Gavin", "Hannah")
_ITEMS = ("notebooks", "keyboards", "chargers", "adapters", "monitors", "cables", "folders", "pens")
_TOPICS = (
    "photosynthesis", "osmosis", "gravity", "inflation", "encryption",
    "recursion", "bandwidth", "latency", "friction", "evaporation",
    "mitochondria", "biodiversity", "democracy", "amortization", "collateral",
)

_COMPLEX_SCENARIOS = (
    "Design a distributed rate limiter in Python using Redis Lua scripts",
    "Architect a multi-region active-active URL shortener with global ID generation",
    "Compare PostgreSQL MVCC snapshot isolation vs Serializable Snapshot Isolation on write skew",
    "Analyze Raft vs Paxos consensus protocols under asymmetric network partitions",
    "Evaluate B-tree vs LSM-tree storage engines for write-heavy telemetry workloads",
    "Design a fault-tolerant distributed job scheduler with exactly-once execution leases",
    "Diagnose lock contention and ABA race conditions in a lock-free MPMC ring buffer",
    "Optimize a 500M-row PostgreSQL analytical join with window functions and keyset pagination",
    "Prove the Min-Cut Max-Flow theorem using residual graphs and augmenting paths",
    "Design a real-time collaborative editor comparing CRDTs vs Operational Transformation",
    "Analyze Kubernetes HPA autoscaling vs serverless functions for spiky ML inference",
    "Design a distributed cache invalidation layer preventing thundering herd stampedes",
)
_COMPLEX_CONSTRAINTS = (
    "for 50k RPS with sub-20ms tail latency, focusing on race conditions concisely.",
    "handling node crashes and split-brain failover cleanly, summarizing key trade-offs.",
    "under strict memory budgets and concurrent burst load, highlighting bottlenecks.",
    "with end-to-end idempotency guarantees and backpressure control, in concise bullet points.",
    "detailing concrete failure modes, query plans, and production mitigations concisely.",
)

_COUNTER = itertools.count(1)


def _next_simple_prompt() -> str:
    """Generate a unique simple task (grammar, summary, definition, conversion)."""
    idx = next(_COUNTER)
    mode = idx % 4
    if mode == 0:
        a, b = _NAMES[idx % len(_NAMES)], _NAMES[(idx + 3) % len(_NAMES)]
        item = _ITEMS[(idx // 2) % len(_ITEMS)]
        return f"Fix the grammar in one sentence: me and {a} gave {b} {idx} {item} on Monday."
    if mode == 1:
        km = 10 + (idx * 7) % 900
        return f"Convert {km} kilometers to miles in one concise sentence."
    if mode == 2:
        topic = _TOPICS[idx % len(_TOPICS)]
        return f"Define {topic} in one simple sentence for beginner #{idx}."
    name = _NAMES[idx % len(_NAMES)]
    item = _ITEMS[idx % len(_ITEMS)]
    return f"Write a two-sentence polite thank-you note to {name} for delivering {idx} {item}."


def _next_complex_prompt() -> str:
    """Generate a distinct complex architecture/debugging/proof prompt."""
    idx = next(_COUNTER)
    scenario = _COMPLEX_SCENARIOS[idx % len(_COMPLEX_SCENARIOS)]
    constraint = _COMPLEX_CONSTRAINTS[(idx // len(_COMPLEX_SCENARIOS)) % len(_COMPLEX_CONSTRAINTS)]
    return f"[Req-{idx}] {scenario} {constraint}"


class SparcProxyUser(HttpUser):
    """Simulated production client driving 40/35/25 traffic mix against SPARC Proxy."""

    wait_time = between(0.5, 1.5)

    def _post_completion(self, prompt: str, route_group: str) -> None:
        with self.client.post(
            "/v1/chat/completions",
            json={"prompt": prompt},
            name=f"/v1/chat/completions [{route_group}]",
            timeout=60.0,
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:200]}")
                return
            try:
                data = resp.json()
            except ValueError as exc:
                resp.failure(f"Invalid JSON response: {exc}")
                return
            if "answer" not in data or "routed_to" not in data:
                resp.failure(f"Missing expected fields in response: {data}")
            else:
                resp.success()

    @task(40)
    def repeated_or_paraphrased_query(self) -> None:
        """40%: Common FAQ queries & paraphrases targeting Redis Semantic Cache."""
        cluster = random.choice(CACHE_PARAPHRASE_CLUSTERS)
        prompt = random.choice(cluster)
        self._post_completion(prompt, "cache_repeat")

    @task(35)
    def unique_simple_query(self) -> None:
        """35%: Unique simple prompts targeting Local SLM."""
        self._post_completion(_next_simple_prompt(), "simple_slm")

    @task(25)
    def complex_reasoning_query(self) -> None:
        """25%: Complex coding & system design prompts targeting Frontier LLM."""
        self._post_completion(_next_complex_prompt(), "complex_frontier")
