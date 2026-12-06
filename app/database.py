"""SQLite metrics logger and aggregation queries for SPARC Proxy."""

from datetime import datetime, timezone
import logging
import math
import os
from pathlib import Path
import sqlite3

import numpy as np

logger = logging.getLogger(__name__)

DB_PATH = Path(os.getenv("SPARC_METRICS_DB", "sparc_metrics.db"))

# Hypothetical GPT-4o baseline pricing ($2.50 / 1M input tokens, $10.00 / 1M output tokens)
BASELINE_INPUT_COST_PER_M = 2.50
BASELINE_OUTPUT_COST_PER_M = 10.00

# Realistic Frontier Cloud pricing (e.g. Groq / fast hosted open-weights tier: $0.59 in, $0.79 out per 1M)
FRONTIER_INPUT_COST_PER_M = 0.59
FRONTIER_OUTPUT_COST_PER_M = 0.79


def normalize_route(routed_to: str) -> str:
    """Normalize display route strings to canonical SQLite route_taken labels."""
    if routed_to == "semantic_cache":
        return "semantic_cache"
    if routed_to.startswith("local_slm"):
        return "local_slm"
    if routed_to.startswith("frontier_fallback"):
        return "frontier_fallback"
    if routed_to.startswith("frontier_llm"):
        return "frontier_llm"
    return routed_to


def estimate_tokens(text: str) -> int:
    """Estimate token count from character length (~4 chars per token)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def estimate_costs(prompt: str, answer: str, route_taken: str) -> tuple[float, float]:
    """Return (estimated_baseline_cost_usd, actual_cost_usd) for a completed request."""
    input_tokens = estimate_tokens(prompt)
    output_tokens = estimate_tokens(answer)

    baseline_cost = (
        input_tokens * BASELINE_INPUT_COST_PER_M
        + output_tokens * BASELINE_OUTPUT_COST_PER_M
    ) / 1_000_000

    if route_taken in ("semantic_cache", "local_slm"):
        actual_cost = 0.0
    else:
        actual_cost = (
            input_tokens * FRONTIER_INPUT_COST_PER_M
            + output_tokens * FRONTIER_OUTPUT_COST_PER_M
        ) / 1_000_000

    return round(baseline_cost, 8), round(actual_cost, 8)


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection configured for concurrent background writes."""
    conn = sqlite3.connect(db_path, timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the request_logs table if it does not already exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS request_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                prompt_preview TEXT NOT NULL,
                route_taken TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                similarity_score REAL,
                estimated_baseline_cost_usd REAL NOT NULL,
                actual_cost_usd REAL NOT NULL
            )
            """
        )
        conn.commit()
    logger.info("Initialized SQLite metrics database at %s", db_path)


def _insert_request_row(
    db_path: Path,
    values: tuple[str, str, str, float, float | None, float, float],
) -> None:
    """Execute a single request_logs INSERT statement."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO request_logs (
                timestamp,
                prompt_preview,
                route_taken,
                latency_ms,
                similarity_score,
                estimated_baseline_cost_usd,
                actual_cost_usd
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            values,
        )
        conn.commit()


def log_request(
    prompt: str,
    answer: str,
    routed_to: str,
    latency_ms: float,
    similarity_score: float | None = None,
    db_path: Path = DB_PATH,
) -> None:
    """Persist a single completed request record to SQLite (safe for BackgroundTasks)."""
    route_taken = normalize_route(routed_to)
    baseline_cost, actual_cost = estimate_costs(prompt, answer, route_taken)
    values = (
        datetime.now(timezone.utc).isoformat(),
        prompt[:100],
        route_taken,
        float(latency_ms),
        similarity_score,
        baseline_cost,
        actual_cost,
    )

    try:
        try:
            _insert_request_row(db_path, values)
        except sqlite3.OperationalError:
            init_db(db_path)
            _insert_request_row(db_path, values)
    except sqlite3.Error as exc:
        logger.warning("Failed to write request metric to SQLite: %s", exc)


def get_metrics(db_path: Path = DB_PATH) -> dict[str, int | float]:
    """Query request_logs and compute traffic split, cost savings, and latency percentiles."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT route_taken, latency_ms, estimated_baseline_cost_usd, actual_cost_usd
            FROM request_logs
            """
        ).fetchall()

    total_requests = len(rows)
    if total_requests == 0:
        return {
            "total_requests": 0,
            "cache_hit_rate_pct": 0.0,
            "local_slm_rate_pct": 0.0,
            "frontier_rate_pct": 0.0,
            "total_baseline_cost_usd": 0.0,
            "total_actual_cost_usd": 0.0,
            "estimated_cost_saved_usd": 0.0,
            "cost_savings_pct": 0.0,
            "avg_latency_ms": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "p99_latency_ms": 0.0,
        }

    cache_hits = sum(1 for r in rows if r["route_taken"] == "semantic_cache")
    local_hits = sum(1 for r in rows if r["route_taken"] == "local_slm")
    frontier_hits = sum(
        1 for r in rows if r["route_taken"] in ("frontier_llm", "frontier_fallback")
    )

    total_baseline = sum(float(r["estimated_baseline_cost_usd"]) for r in rows)
    total_actual = sum(float(r["actual_cost_usd"]) for r in rows)
    cost_saved = max(0.0, total_baseline - total_actual)
    cost_savings_pct = (cost_saved / total_baseline * 100.0) if total_baseline > 0 else 0.0

    latencies = np.array([float(r["latency_ms"]) for r in rows], dtype=np.float64)
    p50, p95, p99 = np.percentile(latencies, [50, 95, 99])

    return {
        "total_requests": total_requests,
        "cache_hit_rate_pct": round(cache_hits / total_requests * 100.0, 2),
        "local_slm_rate_pct": round(local_hits / total_requests * 100.0, 2),
        "frontier_rate_pct": round(frontier_hits / total_requests * 100.0, 2),
        "total_baseline_cost_usd": round(total_baseline, 6),
        "total_actual_cost_usd": round(total_actual, 6),
        "estimated_cost_saved_usd": round(cost_saved, 6),
        "cost_savings_pct": round(cost_savings_pct, 2),
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "p50_latency_ms": round(float(p50), 2),
        "p95_latency_ms": round(float(p95), 2),
        "p99_latency_ms": round(float(p99), 2),
    }


def get_recent_requests(
    limit: int = 25,
    db_path: Path = DB_PATH,
) -> list[dict[str, object]]:
    """Return the most recent request log rows ordered newest-first."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                timestamp,
                prompt_preview,
                route_taken,
                latency_ms,
                similarity_score,
                estimated_baseline_cost_usd,
                actual_cost_usd
            FROM request_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_route_latency_stats(db_path: Path = DB_PATH) -> list[dict[str, object]]:
    """Return average latency and count grouped by route category."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT route_taken, latency_ms
            FROM request_logs
            """
        ).fetchall()

    grouped: dict[str, list[float]] = {
        "semantic_cache": [],
        "local_slm": [],
        "frontier_llm": [],
    }
    for row in rows:
        route = row["route_taken"]
        key = "frontier_llm" if route == "frontier_fallback" else route
        if key in grouped:
            grouped[key].append(float(row["latency_ms"]))

    stats: list[dict[str, object]] = []
    for route_key in ("semantic_cache", "local_slm", "frontier_llm"):
        vals = grouped[route_key]
        stats.append(
            {
                "route": route_key,
                "count": len(vals),
                "avg_latency_ms": round(float(np.mean(vals)), 2) if vals else 0.0,
            }
        )
    return stats

