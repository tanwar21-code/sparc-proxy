"""Export SPARC Proxy SQLite metrics into a README-ready Markdown benchmark table."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.database import DB_PATH, get_metrics, get_route_latency_stats  # noqa: E402


def format_markdown_report(db_path: Path = DB_PATH) -> str:
    """Build a Markdown summary and per-route latency table from sparc_metrics.db."""
    metrics = get_metrics(db_path=db_path)
    route_stats = get_route_latency_stats(db_path=db_path)

    lines = [
        "### SPARC Proxy Benchmark Results",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total Requests | {metrics['total_requests']} |",
        f"| Cache Hit Rate (%) | {metrics['cache_hit_rate_pct']:.2f}% |",
        f"| Local SLM Rate (%) | {metrics['local_slm_rate_pct']:.2f}% |",
        f"| Frontier LLM Rate (%) | {metrics['frontier_rate_pct']:.2f}% |",
        f"| Estimated Baseline Cost (GPT-4o) | ${metrics['total_baseline_cost_usd']:.6f} |",
        f"| Actual Cost | ${metrics['total_actual_cost_usd']:.6f} |",
        f"| Estimated Cost Saved | ${metrics['estimated_cost_saved_usd']:.6f} ({metrics['cost_savings_pct']:.2f}%) |",
        f"| Avg Latency | {metrics['avg_latency_ms']:.2f} ms |",
        f"| p50 Latency | {metrics['p50_latency_ms']:.2f} ms |",
        f"| p95 Latency | {metrics['p95_latency_ms']:.2f} ms |",
        f"| p99 Latency | {metrics['p99_latency_ms']:.2f} ms |",
        "",
        "#### Per-Route Breakdown",
        "",
        "| Route | Requests | Avg Latency (ms) |",
        "| --- | --- | --- |",
    ]

    for row in route_stats:
        lines.append(f"| `{row['route']}` | {row['count']} | {row['avg_latency_ms']:.2f} ms |")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export SPARC Proxy SQLite metrics as a Markdown benchmark table."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DB_PATH,
        help="Path to SQLite metrics database (default: sparc_metrics.db)",
    )
    args = parser.parse_args()
    if not args.db.exists():
        raise SystemExit(f"Metrics database not found: {args.db}")
    print(format_markdown_report(db_path=args.db))


if __name__ == "__main__":
    main()
