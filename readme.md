# SPARC — Semantic Proxy for Adaptive Routing & Caching

[![Python](https://img.shields.io/badge/Python-3.11+-111827?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async-111827?style=flat-square&logo=fastapi&logoColor=009688)](https://fastapi.tiangolo.com/)
[![Redis](https://img.shields.io/badge/Redis_Stack-Vector_Search-111827?style=flat-square&logo=redis&logoColor=DC382D)](https://redis.io/)
[![Ollama](https://img.shields.io/badge/Ollama-Local_SLM-111827?style=flat-square)](https://ollama.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose-111827?style=flat-square&logo=docker&logoColor=2496ED)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-111827?style=flat-square)](LICENSE)

Most AI applications send every incoming prompt straight to expensive frontier LLMs (GPT-4o, Claude, etc.). At scale, this architecture fails in two ways: **overkill** (burning frontier compute on trivial tasks like grammar fixes) and **redundancy** (paying repeatedly for semantically identical questions phrased slightly differently).

**SPARC** is an OpenAI-compatible AI gateway that sits between your application and your models. It intercepts every incoming prompt, serves paraphrased repeats in ~20 ms for **$0** from a Redis vector cache, and runs a lightweight local ML classifier (~10–15 ms) to route simple prompts to a free local SLM while reserving cloud frontier APIs strictly for complex reasoning.

---

## 01. System Architecture

```mermaid
flowchart LR
    U["User App<br/>POST /v1/chat/completions"] --> P["1. FastAPI Proxy<br/>under 5 ms"]
    P --> C{"2. Semantic Cache<br/>BGE-small + Redis<br/>Cosine >= 0.92?"}
    C -->|"HIT (~20 ms, $0)"| U
    C -->|"MISS"| R{"3. ML Router<br/>DeBERTa-v3 Classifier<br/>under 15 ms"}
    R -->|"0 (Simple)"| SLM["4a. Local SLM<br/>Ollama Qwen2.5-7B<br/>$0"]
    R -->|"1 (Complex)"| F["4b. Frontier LLM<br/>Cloud API<br/>$$$"]
    SLM -.->|"Fallback on Timeout/Error"| F
    SLM --> S["5. Background Save to Redis<br/>and Log to SQLite"]
    F --> S
    S --> U
```

### 5-Stage Request Pipeline

| Stage | Component | Latency Budget | Responsibility |
| :--- | :--- | :--- | :--- |
| **1. Intercept** | FastAPI Proxy | `< 5 ms` | Validates OpenAI-style payload and checks cache-bypass rules (time-sensitive or private queries). |
| **2. Semantic Cache** | `BAAI/bge-small-en-v1.5` + Redis Stack | `< 15 ms` | Embeds prompt into a 384-dim vector and runs a Cosine KNN lookup in RAM. Returns immediately on score `>= 0.92`. |
| **3. Complexity Router** | Local Classifier (`DeBERTa-v3-small`) | `< 15 ms` | On a cache miss, classifies prompt complexity as `0` (Simple) or `1` (Complex) without generating text. |
| **4. Adaptive Execution** | Ollama (`qwen2.5:7b`) / Cloud API | Model-bound | Routes simple prompts to the free local SLM and complex tasks to the Frontier API (with automatic failover). |
| **5. Async Persistence** | FastAPI `BackgroundTasks` | `0 ms` (non-blocking) | Writes the new prompt vector + answer to Redis (24h TTL) and logs telemetry to SQLite after returning the response. |

---

## 02. Benchmark Results

*Measured using Locust (`50` concurrent users over 3–5 minutes) with a realistic traffic mix: **40%** repeated/paraphrased queries, **35%** unique simple tasks, and **25%** complex coding/reasoning tasks.*

| Metric | Result | Notes |
| :--- | :--- | :--- |
| **Total Requests Processed** | `XXXX` | Zero unhandled server errors |
| **Cache Hit Rate** | `XX.X%` | Answered directly from Redis RAM ($0) |
| **Local SLM Offload Rate** | `XX.X%` | Handled by local Ollama (`qwen2.5:7b`) ($0) |
| **Frontier API Rate** | `XX.X%` | Reserved strictly for complex reasoning |
| **Estimated Cost Saved** | `XX.X%` | Compared to 100% frontier cloud baseline |
| **Average Cache Hit Latency** | `~XX ms` | Embedding + Redis Vector KNN search |
| **p50 / p95 / p99 Latency** | `XX / XXX / XXX ms` | End-to-end stability under concurrent load |

> Run `python load_test/export_benchmarks.py` after your Locust run and replace the placeholders above with your verified local numbers.

---

## 03. Key Engineering Decisions & Trade-offs

* **Non-Generative Classifier Over an LLM Router**
  Asking a small generative LLM (e.g., GPT-4o-mini) to judge prompt complexity adds 1–2 seconds of latency and extra API cost to every request. A dedicated sequence classifier (`DeBERTa-v3-small`) runs locally in ~10–15 ms because it performs a single forward pass instead of autoregressive token generation.
* **Strict Cosine Similarity Threshold (`0.92`)**
  Thresholds around `0.80` produce false positives (e.g., returning the answer for *"Python sort list"* when a user asks *"Python reverse list"*). Tuning between `0.90` and `0.95` catches genuine paraphrases (*"How do I reset my password?"* vs. *"I forgot my password, help"*) while rejecting distinct intents.
* **Cache Bypass Rules for Freshness & Privacy**
  Prompts containing time-sensitive or personalized signals (e.g., *"today"*, *"current"*, *"stock price"*, *"weather"*, *"my medical"*) automatically bypass the semantic cache so stale or user-specific answers are never served to another user.
* **Zero-Reload Startup (`lifespan`)**
  Both the embedding model and router classifier are loaded once into memory via FastAPI's `lifespan` context manager at boot—never inside request handlers.
* **Graceful Degradation & Automatic Failover**
  * If **Redis** goes down, SPARC logs a warning and degrades cleanly to direct routing rather than returning `500` errors.
  * If **Ollama** times out or is unreachable, traffic automatically fails over to the Frontier API (`routed_to: "frontier_fallback"`).

---

## 04. Tech Stack

| Layer | Tool | Purpose |
| :--- | :--- | :--- |
| **API Gateway** | FastAPI + `httpx` + Pydantic | Fully async non-blocking proxy server with strict schema validation. |
| **Semantic Cache** | Redis Stack + `bge-small-en-v1.5` | In-memory 384-dim vector storage and sub-15 ms Cosine KNN search. |
| **Adaptive Router** | `DeBERTa-v3-small` / Embedding Centroid | Lightweight binary complexity classifier (`0` = Simple, `1` = Complex). |
| **Local SLM** | Ollama (`qwen2.5:7b` / `llama3.2:3b`) | Free local inference exposed via OpenAI-compatible API. |
| **Frontier LLM** | Groq / Gemini / OpenAI API | Cloud fallback & complex reasoning engine via OpenAI-compatible client. |
| **Observability** | SQLite + Streamlit + Plotly | Zero-overhead request telemetry and real-time savings dashboard. |
| **Load Testing** | Locust | Concurrent user simulation for p99 latency and cache hit validation. |

---

## 05. Project Structure

```text
sparc-proxy/
├── app/
│   ├── main.py                  # FastAPI app, lifespan model loader, & endpoints
│   ├── config.py                # Environment config via pydantic-settings
│   ├── schemas.py               # Request/response Pydantic models
│   ├── cache.py                 # BGE-small embeddings + Redis Stack vector search
│   ├── router.py                # Local complexity classifier (DeBERTa-v3 / fallback)
│   ├── llm_clients.py           # Async Ollama & Frontier API clients + failover
│   └── database.py              # SQLite telemetry logger & metrics aggregator
├── training/
│   ├── generate_dataset.py      # Generates balanced 600-prompt training dataset
│   └── train_router_colab.ipynb # Free Google Colab T4 fine-tuning notebook
├── load_test/
│   ├── locustfile.py            # 40/35/25 realistic concurrent traffic simulator
│   └── export_benchmarks.py     # Exports Markdown benchmark table from SQLite
├── dashboard.py                 # Real-time Streamlit + Plotly telemetry UI
├── docker-compose.yml           # One-command Redis Stack + Proxy + Dashboard setup
├── Dockerfile                   # Container definition for SPARC proxy
├── .env.example                 # Environment variable template
└── requirements.txt             # Python dependencies
```

---

## 06. Quickstart

### Prerequisites
* **Python 3.11+**
* **Docker Desktop** (for Redis Stack)
* **Ollama** installed locally with a model pulled:
  ```bash
  ollama pull qwen2.5:7b
  ```
* A free-tier API key from [Groq](https://console.groq.com) or [Google AI Studio](https://aistudio.google.com)

### 1. Clone & Configure Environment
```bash
git clone [https://github.com/](https://github.com/)<your-username>/sparc-proxy.git
cd sparc-proxy
cp .env.example .env
```

Open `.env` and fill in your `FRONTIER_API_KEY`:
```env
OLLAMA_URL=[http://127.0.0.1:11434/v1/chat/completions](http://127.0.0.1:11434/v1/chat/completions)
LOCAL_MODEL=qwen2.5:7b
REDIS_URL=redis://localhost:6379
CACHE_SIMILARITY_THRESHOLD=0.92
CACHE_TTL_SECONDS=86400
FRONTIER_API_URL=[https://api.groq.com/openai/v1/chat/completions](https://api.groq.com/openai/v1/chat/completions)
FRONTIER_API_KEY=your_free_api_key_here
FRONTIER_MODEL=llama-3.3-70b-versatile
```

### 2. Run via Docker Compose (Recommended)
```bash
docker compose up --build
```

### 3. Or Run Locally (Development Mode)
```bash
# Start Redis Stack
docker compose up -d sparc-redis

# Activate virtual environment & install dependencies
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Start the FastAPI proxy
fastapi dev app/main.py

# In a second terminal, launch the live dashboard
streamlit run dashboard.py
```

### Local Endpoints
* **Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`
* **Streamlit Telemetry Dashboard:** `http://127.0.0.1:8501`
* **Redis Insight UI:** `http://localhost:8001`

---

## 07. API Reference

### `POST /v1/chat/completions`
Routes a prompt through the full 5-stage SPARC pipeline.

```bash
curl -X POST [http://127.0.0.1:8000/v1/chat/completions](http://127.0.0.1:8000/v1/chat/completions) \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Fix the grammar: me and him went to store yesterday."}'
```

**Example Response:**
```json
{
  "answer": "He and I went to the store yesterday.",
  "routed_to": "local_slm (qwen2.5:7b)",
  "complexity_score": 0,
  "cache_hit": false,
  "similarity_score": 0.41,
  "latency_ms": 612.4
}
```

### `GET /health`
Checks live connectivity for the FastAPI server, Redis Stack (`connected` / `degraded`), and Ollama.

### `GET /metrics`
Returns real-time aggregated metrics from SQLite: total requests, cache hit rate, local/frontier split, estimated cost saved (`$` and `%`), and `p50`/`p95`/`p99` latencies.

---

## 08. Fine-Tuning the Router (Optional — Free on Colab)

1. Generate the labeled dataset locally:
   ```bash
   python training/generate_dataset.py
   ```
2. Upload `training/train_router_colab.ipynb` and `training/prompts_dataset.csv` to **Google Colab** (select **Runtime -> T4 GPU**).
3. Run all cells to fine-tune `microsoft/deberta-v3-small` for 3 epochs, download the zipped weights, and extract them to `./models/sparc-router`.
4. Restart FastAPI—SPARC automatically detects and loads the fine-tuned model at startup.

---

## 09. Load Testing

```bash
# Run 50 concurrent users for 3 minutes
locust -f load_test/locustfile.py --headless -u 50 -r 5 -t 3m --host [http://127.0.0.1:8000](http://127.0.0.1:8000)

# Print a ready-to-paste Markdown benchmark summary
python load_test/export_benchmarks.py
```

---

## 10. License

MIT License — free to use, modify, and build upon.