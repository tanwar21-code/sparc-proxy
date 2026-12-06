"""SPARC Proxy — Dark-Mode Portfolio & Live Telemetry Dashboard."""

from __future__ import annotations

import html
import os
from typing import Any

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.database import get_metrics, get_recent_requests, get_route_latency_stats

API_BASE_URL = os.getenv("SPARC_API_URL", "http://127.0.0.1:8000").rstrip("/")

ROUTE_LABELS = {
    "semantic_cache": "Semantic Cache",
    "local_slm": "Local SLM",
    "frontier_llm": "Frontier LLM",
    "frontier_fallback": "Frontier Fallback",
}

ROUTE_COLORS = {
    "Semantic Cache": "#10B981",
    "Local SLM": "#38BDF8",
    "Frontier LLM": "#A855F7",
}

DEMO_PROMPTS = {
    "complex": (
        "Design a distributed rate limiter in Python using Redis Lua scripts "
        "and explain race conditions"
    ),
    "simple": "Fix the grammar: me and him went to store",
    "repeat": "Please fix the grammar: me and him went to store",
}

st.set_page_config(
    page_title="SPARC Proxy — Live Telemetry & Router",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #111827 0%, #0B0F19 55%);
        color: #F8FAFC;
    }
    .sparc-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.75rem 1.25rem;
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.12), rgba(168, 85, 247, 0.10));
        border: 1px solid rgba(148, 163, 184, 0.18);
        margin-bottom: 1rem;
    }
    .sparc-title {
        font-size: 1.45rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
        color: #F8FAFC;
    }
    .sparc-subtitle {
        font-size: 0.85rem;
        color: #94A3B8;
        margin: 0.15rem 0 0 0;
    }
    .status-row {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
    }
    .status-pill {
        padding: 0.25rem 0.65rem;
        border-radius: 9999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(148, 163, 184, 0.25);
        background: rgba(15, 23, 42, 0.85);
    }
    .pill-ok { color: #34D399; border-color: rgba(16, 185, 129, 0.4); }
    .pill-warn { color: #FBBF24; border-color: rgba(245, 158, 11, 0.4); }
    .pill-err { color: #F87171; border-color: rgba(239, 68, 68, 0.4); }
    div[data-testid="stMetric"] {
        background: rgba(17, 24, 39, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.16);
        padding: 0.9rem 1.1rem;
        border-radius: 12px;
    }
    .route-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-cache { background: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.4); }
    .badge-local { background: rgba(56, 189, 248, 0.16); color: #38BDF8; border: 1px solid rgba(56, 189, 248, 0.4); }
    .badge-frontier { background: rgba(168, 85, 247, 0.18); color: #C084FC; border: 1px solid rgba(168, 85, 247, 0.4); }
    </style>
    """,
    unsafe_allow_html=True,
)


def _fetch_health() -> dict[str, str]:
    """Query /health from the local FastAPI service without throwing."""
    try:
        with httpx.Client(timeout=2.0, trust_env=False) as client:
            resp = client.get(f"{API_BASE_URL}/health")
            resp.raise_for_status()
            return resp.json()
    except Exception:
        return {"api": "offline", "redis": "unknown", "ollama": "unknown"}


def _fetch_metrics() -> tuple[dict[str, Any], bool]:
    """Fetch aggregated metrics from FastAPI /metrics, falling back to SQLite."""
    try:
        with httpx.Client(timeout=2.5, trust_env=False) as client:
            resp = client.get(f"{API_BASE_URL}/metrics")
            resp.raise_for_status()
            return resp.json(), True
    except Exception:
        return get_metrics(), False


def _send_prompt(prompt: str) -> tuple[dict[str, Any] | None, str | None]:
    """Send a prompt to POST /v1/chat/completions and return (data, error)."""
    try:
        with httpx.Client(timeout=60.0, trust_env=False) as client:
            resp = client.post(
                f"{API_BASE_URL}/v1/chat/completions",
                json={"prompt": prompt},
            )
            resp.raise_for_status()
            return resp.json(), None
    except httpx.HTTPStatusError as exc:
        return None, f"API returned HTTP {exc.response.status_code}: {exc.response.text}"
    except Exception as exc:
        return (
            None,
            f"Could not reach FastAPI server at {API_BASE_URL} ({exc}). "
            "Start it with: .\\venv\\Scripts\\python.exe -m fastapi dev app/main.py",
        )


def _pill_class(status: str) -> str:
    if status in ("ok", "connected"):
        return "pill-ok"
    if status == "degraded":
        return "pill-warn"
    return "pill-err"


def _route_badge_html(routed_to: str) -> str:
    if routed_to == "semantic_cache":
        cls = "badge-cache"
    elif routed_to.startswith("local_slm"):
        cls = "badge-local"
    else:
        cls = "badge-frontier"
    return f'<span class="route-badge {cls}">{html.escape(routed_to)}</span>'


health = _fetch_health()
st.markdown(
    f"""
    <div class="sparc-header">
        <div>
            <p class="sparc-title">⚡ SPARC Proxy — Semantic Cache &amp; ML Router</p>
            <p class="sparc-subtitle">
                5-Stage Adaptive Inference Gateway (Redis Vector Cache · Local ML Classifier · Ollama SLM · Frontier Cloud)
            </p>
        </div>
        <div class="status-row">
            <span class="status-pill {_pill_class(health.get('api', 'offline'))}">API: {health.get('api', 'offline')}</span>
            <span class="status-pill {_pill_class(health.get('redis', 'unknown'))}">Redis: {health.get('redis', 'unknown')}</span>
            <span class="status-pill {_pill_class(health.get('ollama', 'unknown'))}">Ollama: {health.get('ollama', 'unknown')}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_telemetry, tab_tester = st.tabs(
    ["📊 Live Telemetry & Savings", "🚀 Live Interactive Tester"]
)


def _render_telemetry_section() -> None:
    metrics, from_api = _fetch_metrics()
    recent_rows = get_recent_requests(limit=30)
    route_stats = get_route_latency_stats()

    if not from_api:
        st.info(
            "FastAPI server is currently offline — displaying metrics directly from `sparc_metrics.db`."
        )

    # Top KPI cards
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Total Requests", f"{metrics['total_requests']}")
    kpi2.metric("Cache Hit Rate", f"{metrics['cache_hit_rate_pct']:.1f}%")
    kpi3.metric(
        "Estimated Cost Saved",
        f"${metrics['estimated_cost_saved_usd']:.5f}",
        delta=f"{metrics['cost_savings_pct']:.1f}% vs GPT-4o",
    )
    kpi4.metric(
        "p99 Latency",
        f"{metrics['p99_latency_ms']:.1f} ms",
        delta=f"p50: {metrics['p50_latency_ms']:.1f} ms | avg: {metrics['avg_latency_ms']:.1f} ms",
        delta_color="off",
    )

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    # Interactive Plotly charts
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("Traffic Distribution")
        dist_labels = ["Semantic Cache", "Local SLM", "Frontier LLM"]
        dist_values = [
            metrics["cache_hit_rate_pct"],
            metrics["local_slm_rate_pct"],
            metrics["frontier_rate_pct"],
        ]
        if metrics["total_requests"] == 0:
            st.caption("No requests logged yet. Run prompts in Tab 2 to populate charts.")
        else:
            fig_pie = go.Figure(
                data=[
                    go.Pie(
                        labels=dist_labels,
                        values=dist_values,
                        hole=0.58,
                        marker=dict(
                            colors=[ROUTE_COLORS[lbl] for lbl in dist_labels],
                            line=dict(color="#0B0F19", width=2),
                        ),
                        textinfo="label+percent",
                        hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
                    )
                ]
            )
            fig_pie.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=15, b=15, l=10, r=10),
                height=320,
                legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_pie, width="stretch")

    with chart_col2:
        header_c1, header_c2 = st.columns([2, 1])
        with header_c1:
            st.subheader("Latency Across Routes")
        with header_c2:
            chart_mode = st.radio(
                "View",
                ["Avg Bar", "Histogram"],
                horizontal=True,
                label_visibility="collapsed",
                key="latency_chart_mode",
            )

        if metrics["total_requests"] == 0:
            st.caption("No latency data recorded yet.")
        elif chart_mode == "Avg Bar":
            bar_df = pd.DataFrame(
                [
                    {
                        "Route": ROUTE_LABELS.get(item["route"], item["route"]),
                        "Avg Latency (ms)": item["avg_latency_ms"],
                        "Count": item["count"],
                    }
                    for item in route_stats
                ]
            )
            fig_bar = px.bar(
                bar_df,
                x="Route",
                y="Avg Latency (ms)",
                color="Route",
                color_discrete_map=ROUTE_COLORS,
                text="Avg Latency (ms)",
                hover_data=["Count"],
            )
            fig_bar.update_traces(texttemplate="%{text:.1f} ms", textposition="outside")
            fig_bar.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                margin=dict(t=25, b=15, l=10, r=10),
                height=320,
                yaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
            )
            st.plotly_chart(fig_bar, width="stretch")
        else:
            hist_df = pd.DataFrame(recent_rows)
            hist_df["Route"] = hist_df["route_taken"].map(
                lambda r: "Frontier LLM" if r == "frontier_fallback" else ROUTE_LABELS.get(r, r)
            )
            fig_hist = px.histogram(
                hist_df,
                x="latency_ms",
                color="Route",
                nbins=15,
                barmode="overlay",
                color_discrete_map=ROUTE_COLORS,
                labels={"latency_ms": "Latency (ms)"},
            )
            fig_hist.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=20, b=15, l=10, r=10),
                height=320,
                yaxis=dict(title="Requests", gridcolor="rgba(148,163,184,0.12)"),
                xaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
            )
            st.plotly_chart(fig_hist, width="stretch")

    st.subheader("Recent Requests")
    if not recent_rows:
        st.caption("No requests logged yet.")
    else:
        table_df = pd.DataFrame(recent_rows)[
            ["timestamp", "prompt_preview", "route_taken", "similarity_score", "latency_ms"]
        ].rename(
            columns={
                "timestamp": "Timestamp (UTC)",
                "prompt_preview": "Prompt Preview",
                "route_taken": "Route Taken",
                "similarity_score": "Similarity Score",
                "latency_ms": "Latency (ms)",
            }
        )
        table_df["Timestamp (UTC)"] = table_df["Timestamp (UTC)"].str.slice(0, 19).str.replace("T", " ")
        table_df["Similarity Score"] = table_df["Similarity Score"].map(
            lambda v: "—" if pd.isna(v) else f"{float(v):.4f}"
        )
        table_df["Latency (ms)"] = table_df["Latency (ms)"].map(lambda v: round(float(v), 2))
        st.dataframe(table_df, width="stretch", hide_index=True)


with tab_telemetry:
    ctrl_col1, ctrl_col2, _ = st.columns([1.2, 1.8, 5])
    with ctrl_col1:
        if st.button("🔄 Refresh Now", width="stretch"):
            st.rerun()
    with ctrl_col2:
        auto_refresh = st.toggle("Auto-refresh (3s)", value=False, key="auto_refresh_toggle")

    if auto_refresh:
        @st.fragment(run_every=3)
        def _auto_telemetry() -> None:
            _render_telemetry_section()

        _auto_telemetry()
    else:
        _render_telemetry_section()


with tab_tester:
    st.subheader("One-Click Demo Prompts")
    btn_col1, btn_col2, btn_col3 = st.columns(3)
    triggered_prompt: str | None = None

    with btn_col1:
        if st.button("🧠 Complex Coding Prompt", width="stretch", type="primary"):
            triggered_prompt = DEMO_PROMPTS["complex"]
    with btn_col2:
        if st.button("✍️ Simple Grammar Fix", width="stretch"):
            triggered_prompt = DEMO_PROMPTS["simple"]
    with btn_col3:
        if st.button("⚡ Paraphrased Repeat Prompt", width="stretch"):
            triggered_prompt = DEMO_PROMPTS["repeat"]

    with st.form("custom_prompt_form", clear_on_submit=False):
        custom_prompt = st.text_input(
            "Or enter any custom prompt",
            placeholder="Ask a simple question, paste text to summarize, or ask a hard systems question...",
        )
        submitted = st.form_submit_button("Send Prompt")
        if submitted and custom_prompt.strip():
            triggered_prompt = custom_prompt.strip()

    if "tester_history" not in st.session_state:
        st.session_state.tester_history = []

    if triggered_prompt:
        with st.spinner("Routing prompt through SPARC 5-stage pipeline..."):
            result, err = _send_prompt(triggered_prompt)
        if err:
            st.error(err)
        elif result is not None:
            st.session_state.tester_history.insert(
                0,
                {"prompt": triggered_prompt, "response": result},
            )

    if st.session_state.tester_history:
        latest = st.session_state.tester_history[0]
        res = latest["response"]

        st.markdown("---")
        st.markdown("**Prompt:**")
        st.code(latest["prompt"], language=None)
        st.markdown(f"**Route Handled:** {_route_badge_html(res['routed_to'])}", unsafe_allow_html=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Cache Hit", "YES ⚡" if res.get("cache_hit") else "NO")
        sim_val = res.get("similarity_score")
        m2.metric("Similarity Score", f"{sim_val:.4f}" if sim_val is not None else "N/A")
        comp_val = res.get("complexity_score")
        m3.metric("Complexity Score", f"{comp_val:.4f}" if comp_val is not None else "N/A")
        m4.metric("Exact Latency", f"{res['latency_ms']:.2f} ms")

        st.markdown("**Response:**")
        st.markdown(res["answer"])

        if len(st.session_state.tester_history) > 1:
            with st.expander(f"Previous Tester Runs ({len(st.session_state.tester_history) - 1})"):
                for item in st.session_state.tester_history[1:]:
                    r = item["response"]
                    st.markdown(
                        f"- `{item['prompt'][:80]}` → **{r['routed_to']}** "
                        f"(`cache_hit={r.get('cache_hit')}`, `sim={r.get('similarity_score')}`, "
                        f"`{r['latency_ms']:.2f} ms`)"
                    )
