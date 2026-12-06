# SPARC Proxy — 90-Second Live Demo Script

**Goal:** Show how SPARC eliminates redundant frontier LLM calls and slashes inference cost in real time using the 2-tab Streamlit dashboard (`http://127.0.0.1:8501`) side-by-side with the running FastAPI proxy.

---

### Pre-Recording Setup (30 seconds before hitting Record)
1. Ensure Ollama (`qwen2.5:7b`) and `docker compose up -d redis` (or full `docker compose up`) are running.
2. Clear stale cache/metrics if you want a clean slate:
   ```powershell
   docker exec sparc-redis redis-cli FLUSHDB
   ```
3. Start FastAPI and Streamlit:
   ```powershell
   .\venv\Scripts\python.exe -m fastapi run app/main.py
   .\venv\Scripts\python.exe -m streamlit run dashboard.py
   ```
4. Open `http://127.0.0.1:8501` in your browser at 1080p, verify the top-right header pills show **`API: ok`**, **`Redis: connected`**, **`Ollama: connected`**, and start on **Tab 2: Live Interactive Tester**.

---

### Recording Timeline (90 Seconds)

#### **0:00 – 0:15 | Hook & System Overview**
* **On Screen:** Start on **Tab 1 (`Live Telemetry & Savings`)** for 3 seconds to show the dark-mode KPIs, then switch to **Tab 2 (`Live Interactive Tester`)**.
* **Voiceover:**
  > "Most AI apps send every prompt straight to expensive cloud models—even basic grammar fixes and repeated FAQ questions. I built **SPARC**, an OpenAI-compatible AI gateway with a 5-stage pipeline: Redis Vector Semantic Caching, a local non-generative ML router, free local SLM inference via Ollama, and cloud frontier failover."

#### **0:15 – 0:38 | Demo 1 — Complex Coding Prompt (`frontier_llm`)**
* **Action:** Click **`🧠 Complex Coding Prompt`** (*"Design a distributed rate limiter in Python using Redis Lua scripts and explain race conditions"*).
* **Point Out:**
  * Route badge: **`frontier_llm`**
  * `Cache Hit: NO`, `Complexity Score: ~0.96`
  * Complete production-ready architectural answer returned from Groq cloud API.
* **Voiceover:**
  > "First, I send a hard distributed-systems design prompt. On a cache miss, SPARC's local ML classifier scores its complexity at `0.96` in under a millisecond and routes it to the Frontier Cloud API for maximum reasoning quality."

#### **0:38 – 0:55 | Demo 2 — Simple Grammar Fix (`local_slm`, `$0`)**
* **Action:** Click **`✍️ Simple Grammar Fix`** (*"Fix the grammar: me and him went to store"*).
* **Point Out:**
  * Route badge: **`local_slm (qwen2.5:7b)`**
  * `Cache Hit: NO`, `Complexity Score: ~0.03`
  * Zero cloud API cost (`$0.00`).
* **Voiceover:**
  > "Next, a trivial grammar fix. Our non-generative router scores its complexity at `0.03` and offloads it to our free local `qwen2.5:7b` model running on Ollama—saving 100% of the cloud token cost."

#### **0:55 – 1:12 | Demo 3 — Paraphrased Repeat (`semantic_cache`, `~20 ms`, `$0`)**
* **Action:** Click **`⚡ Paraphrased Repeat Prompt`** (*"Please fix the grammar: me and him went to store"*).
* **Point Out:**
  * Route badge turns emerald: **`semantic_cache`**
  * `Cache Hit: YES ⚡`, `Similarity Score: ~0.98`, **`Exact Latency: ~15–25 ms`**!
* **Voiceover:**
  > "Now watch what happens when a different user asks the same question phrased slightly differently. `bge-small-en-v1.5` + Redis Stack Vector Search catches the `0.98` cosine similarity match and returns the cached answer in under 25 milliseconds—for zero compute cost."

#### **1:12 – 1:30 | Live Telemetry & Closing Impact**
* **Action:** Switch to **Tab 1 (`Live Telemetry & Savings`)**, click **`🔄 Refresh Now`**, hover briefly over the **Traffic Distribution Donut** and **Latency Across Routes** bar chart, and scroll slightly to the **Recent Requests** table.
* **Voiceover:**
  > "Switching to Live Telemetry, every request is logged asynchronously to SQLite without adding response latency. We can see the exact traffic split, sub-20ms cache latency versus model inference, p99 stability, and over 95% estimated cost savings compared to a 100% GPT-4o baseline. Thanks for watching!"
