# SPARC — Semantic Proxy for Adaptive Routing & Caching

Most AI applications send every user prompt straight to expensive frontier LLMs—wasting compute on trivial tasks and paying repeatedly for semantically identical questions. **SPARC** is an OpenAI-compatible AI gateway that intercepts incoming prompts, serves near-instant answers from a Redis semantic cache (~20 ms, $0), and uses a lightweight local classifier to route simple tasks to a free local SLM while reserving cloud frontier models strictly for complex reasoning.

---

## 🏗 System Architecture

```mermaid
flowchart LR
    U[User App\nPOST /v1/chat/completions] --> P[1. FastAPI Proxy\n< 5 ms]
    P --> C{2. Semantic Cache\nBGE-small + Redis\nCosine ≥ 0.92?}
    C -- HIT (~20 ms | $0) --> U
    C -- MISS --> R{3. ML Router\nDeBERTa-v3 / Classifier\n< 15 ms}
    R -- "0 (Simple)" --> SLM[4a. Local SLM\nOllama Qwen2.5-7B\n$0] R -- "1 (Complex)" --> F[4b. Frontier LLM\nCloud API\n$$$]
    SLM -. Fallback on Error .-> F
    SLM --> S[5. Background Save to Redis\n& Log to SQLite]
    F --> S
    S --> U