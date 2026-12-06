# SPARC — Semantic Proxy for Adaptive Routing & Caching

[![Python](https://img.shields.io/badge/Python-3.12+-111827?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async-111827?style=flat-square&logo=fastapi&logoColor=009688)](https://fastapi.tiangolo.com/)
[![Redis](https://img.shields.io/badge/Redis_Stack-Vector_Search-111827?style=flat-square&logo=redis&logoColor=DC382D)](https://redis.io/)
[![Ollama](https://img.shields.io/badge/Ollama-Local_SLM-111827?style=flat-square)](https://ollama.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose-111827?style=flat-square&logo=docker&logoColor=2496ED)](https://www.docker.com/)

Most AI applications send every incoming prompt directly to expensive frontier LLMs, burning cloud compute on trivial grammar fixes and paying repeatedly for semantically identical questions phrased slightly differently. **SPARC** is an OpenAI-compatible AI proxy that serves paraphrased repeats in ~20 ms for `$0` via a Redis Vector Semantic Cache and uses a fast local non-generative ML classifier to route simple tasks to a free local SLM (Ollama) while reserving Frontier Cloud APIs for complex reasoning.

---

## 01. System Architecture

```mermaid
flowchart LR
    U["Client App<br/>POST /v1/chat/completions"] --> P["1. FastAPI Proxy<br/>Bypass Rules Check"]
    P --> C{"2. Redis Semantic Cache<br/>BGE-small + Cosine >= 0.92?"}
    C -->|"HIT (~20 ms, $0)"| M["5. Log to SQLite"]
    C -->|"MISS"| R{"3. Local ML Router<br/>DeBERTa-v3 / BGE Centroid"}
    R -->|"0 (Simple)"| SLM["4a. Local SLM<br/>Ollama qwen2.5:7b ($0)"]
    R -->|"1 (Complex)"| F["4b. Frontier Cloud API<br/>Groq / Gemini ($$$)"]
    SLM -.->|"Timeout/Error Fallback"| F
    F -.->|"429 Rate-Limit Fallback"| SLM
    SLM --> S["5. Background Save to Redis<br/>& Log Metrics to SQLite"]
    F --> S
    M --> U
    S --> U
```

### 5-Stage Request Pipeline

| Stage | Component | Role |
| :--- | :--- | :--- |
| **1. Intercept & Bypass** | FastAPI + Regex Guard | Validates `PromptRequest` and skips cache lookup/storage for time-sensitive or personalized queries (`today`, `weather`, `current`, `my medical`, etc.). |
| **2. Semantic Cache** | `BAAI/bge-small-en-v1.5` + Redis Stack | Encodes prompt to a 384-dim normalized `FLOAT32` vector and runs top-1 Cosine KNN search (`idx:sparc_cache`). Returns immediately when similarity `>= 0.92`. |
| **3. Complexity Router** | `PromptRouter` (`DeBERTa-v3-small` / BGE Centroid) | Non-generative classifier loaded once at startup (`lifespan`); outputs `0` (Simple) or `1` (Complex) in `< 15 ms` without generating text. |
| **4. Adaptive Execution** | Ollama (`qwen2.5:7b`) / Frontier Cloud API | Routes `0` to Local SLM (with automatic fallback to `frontier_fallback`) and `1` to Frontier LLM (with automatic fallback to `local_slm_fallback` on `429` bursts). |
| **5. Async Telemetry & Save** | FastAPI `BackgroundTasks` + SQLite | Persists vector + answer to Redis (`24h` TTL) and logs request latency, route, and cost savings to `sparc_metrics.db` with `0 ms` added response latency. |

---

## 02. Real Benchmark Results

Measured locally with Locust (`load_test/locustfile.py` driving **40%** repeated/paraphrased queries, **35%** unique simple tasks, **25%** complex coding/architecture prompts) and exported via `python load_test/export_benchmarks.py` from a cold-cache 30-second smoke test (`-u 10 -r 2 -t 30s`, `0` errors):

| Metric | Value |
| --- | --- |
| **Total Requests** | `14` (`0.00%` failures) |
| **Cache Hit Rate (%)** | `14.29%` |
| **Local SLM Rate (%)** | `64.29%` |
| **Frontier LLM Rate (%)** | `21.43%` |
| **Estimated Baseline Cost (GPT-4o)** | `$0.093615` |
| **Actual Cost** | `$0.004093` |
| **Estimated Cost Saved** | `$0.089522` (`95.63%`) |
| **Avg Latency** | `8674.01 ms` |
| **p50 Latency** | `6678.29 ms` |
| **p95 Latency** | `19311.69 ms` |
| **p99 Latency** | `19426.47 ms` |

#### Per-Route Latency Breakdown

| Route | Requests | Avg Latency (ms) |
| --- | --- | --- |
| `semantic_cache` | `2` | `19.34 ms` |
| `local_slm` | `9` | `12014.86 ms` |
| `frontier_llm` | `3` | `4421.22 ms` |

> Run a longer steady-state benchmark (`locust -f load_test/locustfile.py --headless -u 50 -r 5 -t 3m --host http://127.0.0.1:8000`) once the 5 FAQ clusters are warm to observe cache hit rates climbing toward `~40%` and lower tail latency.

---

## 03. Key Engineering Decisions

* **Non-Generative Classifier Instead of an LLM Router**
  Calling a small generative LLM (e.g., GPT-4o-mini) to classify complexity adds 1–2 seconds of autoregressive latency and per-token cost to every request. SPARC uses a single forward-pass classifier (`microsoft/deberta-v3-small` when `./models/sparc-router` is present, or a `< 1 ms` BGE-small semantic centroid classifier reusing the Stage 2 embedding vector) to decide in milliseconds.
* **Tuned Cosine Similarity Threshold (`0.92`)**
  Lower thresholds (`~0.80`) cause false-positive collisions between related but distinct intents (e.g., *"How do I delete my account?"* vs. *"How do I reset my password?"*, which score `0.7451` on `bge-small-en-v1.5`). At `0.92`, genuine paraphrases such as *"How do I reset my password?"* and *"I forgot my password, help me reset it"* (`0.9383`) match cleanly while distinct questions miss cleanly.
* **Cache Bypass Rules for Time-Sensitive & Private Queries**
  Prompts matching temporal or personalized patterns (`today`, `yesterday`, `current`, `now`, `weather`, `stock price`, `news`, `my medical`, `my ssn`, `what is my password`, etc.) bypass both Redis lookup and storage so stale or user-specific answers are never served across users.
* **Graceful Redis Degradation & Bidirectional Fallback**
  * If Redis Stack is down at startup or during a request, `RedisConnection.ping()` and `SemanticCache` log a warning and pass traffic straight to Stage 3/4 instead of returning `500` errors.
  * If local Ollama times out or fails, `generate_with_fallback` fails over to the Frontier API (`frontier_fallback`); if the Frontier free-tier API returns `429` under burst load, ML-routed requests automatically fall back to Ollama (`local_slm_fallback`).
* **Zero-Reload Startup (`lifespan`)**
  `BAAI/bge-small-en-v1.5`, `PromptRouter`, SQLite schema initialization, and the Redis Vector Search index (`idx:sparc_cache`) are initialized once in FastAPI's `lifespan` context manager—never inside route handlers.

---

## 04. Project Structure

```text
sparc-proxy/
├── app/
│   ├── main.py                  # FastAPI app, lifespan loader, 5-stage pipeline & endpoints
│   ├── config.py                # pydantic-settings config loaded from .env
│   ├── schemas.py               # Pydantic request/response/metrics models
│   ├── cache.py                 # BGE-small embeddings, bypass rules, Redis Vector Search
│   ├── router.py                # Stage 3 non-generative ML complexity router
│   ├── llm_clients.py           # Async Ollama & Frontier clients + bidirectional fallback
│   └── database.py              # SQLite request logger & percentile/cost aggregator
├── training/
│   ├── generate_dataset.py      # Generates balanced 600-prompt CSV (300 simple / 300 complex)
│   ├── prompts_dataset.csv      # Generated labeled dataset
│   └── train_router_colab.ipynb # Free Google Colab T4 fine-tuning notebook for DeBERTa-v3-small
├── load_test/
│   ├── locustfile.py            # 40% cache / 35% local SLM / 25% frontier Locust traffic suite
│   └── export_benchmarks.py     # Prints Markdown benchmark tables from sparc_metrics.db
├── .streamlit/config.toml       # Dark-mode Streamlit theme
├── dashboard.py                 # 2-tab dark-mode Streamlit + Plotly telemetry & tester UI
├── Dockerfile                   # Container image for SPARC proxy & dashboard
├── docker-compose.yml           # One-command Redis Stack + FastAPI Proxy + Streamlit Dashboard
├── DEMO_SCRIPT.md               # 90-second live recording walkthrough script
├── .env.example                 # Environment variable template
└── requirements.txt             # Pinned Python dependencies
```

---

## 05. Quickstart

### Prerequisites
* **Ollama** running on the host with a local model pulled:
  ```bash
  ollama pull qwen2.5:7b
  ```
* A free-tier API key from [Groq](https://console.groq.com) or Google AI Studio (`FRONTIER_API_KEY` in `.env`).

### Option A: One-Command Docker Compose (Recommended)
```bash
cp .env.example .env
# Add your FRONTIER_API_KEY in .env
docker compose up --build
```
* **SPARC Proxy API & Docs:** `http://127.0.0.1:8000/docs`
* **Streamlit Telemetry Dashboard:** `http://127.0.0.1:8501`
* **Redis Insight UI:** `http://localhost:8001`

*(Note: `sparc-proxy` connects to `redis://redis:6379` inside Compose and reaches Ollama on your host via `http://host.docker.internal:11434/v1/chat/completions`.)*

### Option B: Local Development Mode
```bash
# 1. Start Redis Stack only
docker compose up -d redis

# 2. Create & activate virtual environment, install dependencies
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# macOS/Linux:        source venv/bin/activate
pip install -r requirements.txt

# 3. Copy .env and set FRONTIER_API_KEY
cp .env.example .env

# 4. Start FastAPI proxy (Terminal 1)
python -m fastapi dev app/main.py

# 5. Start Streamlit dashboard (Terminal 2)
python -m streamlit run dashboard.py
```

---

## 06. API Reference

### `POST /v1/chat/completions`
```bash
curl -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Fix the grammar: me and him went to store"}'
```
Example response:
```json
{
  "answer": "The corrected sentence is: \"He and I went to the store.\"",
  "routed_to": "local_slm (qwen2.5:7b)",
  "complexity_score": 0.0328,
  "cache_hit": false,
  "similarity_score": null,
  "latency_ms": 6971.16
}
```

### `GET /health` & `GET /metrics`
* `GET /health` reports live status for the API (`ok`), Redis (`connected` / `degraded`), and Ollama (`connected` / `degraded`).
* `GET /metrics` returns `total_requests`, route percentages, baseline vs. actual USD cost, cost savings %, and `avg`/`p50`/`p95`/`p99` latencies from SQLite.

---

## 07. Fine-Tuning & Load Testing

```bash
# Regenerate 600-prompt dataset (then upload training/train_router_colab.ipynb to Colab T4)
python training/generate_dataset.py

# Run 3-minute Locust stress test (50 concurrent users) and export README table in
python -m locust -f load_test/locustfile.py --headless -u 50 -r 5 -t 3m --host http://127.0.0.1:8000
python load_test/export_benchmarks.py
``` 
