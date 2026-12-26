# Mingyue (明月) `v1.0.0`

**Quiet clarity in the dark.** Mingyue is a lightweight, privacy-first, **100% offline** local AI agent backend, terminal CLI, and zero-Node single-file Web UI engineered for **8 GB RAM Windows 11 laptops**.

---

## Design Pillars

1. **Accurate** — Hybrid retrieval combining **SQLite FTS5 BM25** lexical search and **`sqlite-vec` cosine KNN** (`float[384]`) fused with **Reciprocal Rank Fusion** (`RRF_K=60`), minimal source-grounded prompt wrappers, verbatim identifier extraction, and grammar-constrained JSON decoding (`llama-server` `json_schema`) validated strictly by Pydantic.
2. **Efficient (8 GB RAM)** — Single-file SQLite WAL database, lazy-loaded INT8 ONNX Runtime embeddings (`enable_cpu_mem_arena=False`, `enable_mem_pattern=False`, length-sorted `batch_size=6`), `llama-server.exe` with Flash Attention + `Q8_0` KV cache (`-fa on -ctk q8_0 -ctv q8_0 -c 3072 -np 1`), deterministic `0 ms` router pre-gate + fast-path diagnostics, debounced background consolidation (`max_tokens=280`), and low-RAM deferral guard (`450 MB` floor).
3. **Secure (Zero Cloud Leakage)** — Strict `127.0.0.1` loopback binding, enforced offline/no-telemetry environment flags (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `OLLAMA_NO_CLOUD=1`, `DO_NOT_TRACK=1`), process-wide outbound socket & DNS guard, `Host`/`Origin`/`Sec-Fetch-Site` anti-DNS-rebinding middleware, per-response CSP nonce, ephemeral Bearer token auth, pinned ONNX & GGUF SHA-256 digests, allowlisted tools with confirmation-gated file writes, Windows `icacls` user-only ACLs, and rotating local JSONL audit logging.

---

## Architecture & Module Map

```text
mingyue/
├── config.py                      # Offline env guards, APP_VERSION, token budgets, mingyue.local.json loader
├── main.py                        # FastAPI server (127.0.0.1:8000), security middleware, SSE, bg consolidation
├── cli.py                         # Zero-bloat loopback terminal CLI & interactive REPL
├── start_mingyue.ps1              # Managed launcher: verifies GGUF SHA-256, runs llama-server + API, WAL checkpoint
├── start_llama_server.ps1         # Standalone loopback llama-server.exe helper
├── verify_setup.py                # 8-point offline regression suite (no GGUF/ONNX download required)
├── smoke_test_live.py             # Isolated live end-to-end test (uses data/_smoke_test.db)
├── bench_corpus.py                # Step 4A real-corpus stress test & Reranker Decision Gate
├── core/
│   ├── security.py                # Loopback checks, outbound socket/DNS guard, ACLs, SHA-256 cache, AuditLogger
│   ├── database.py                # SQLite WAL, FTS5 triggers, sqlite-vec vec0 tables, prune & hygiene
│   ├── embeddings.py              # Lazy ONNX INT8 embedder (length-sorted, arena disabled) + optional reranker
│   ├── ingestion.py               # Streaming MD/TXT/code/PDF parsers, SHA-256 dedup, missing-file pruning
│   ├── retrieval.py               # Safe FTS5 BM25 + sqlite-vec KNN + RRF + minimal chunk wrappers
│   ├── inference.py               # Loopback llama-server / Ollama / llama-cpp-python adapters + PromptBudgeter
│   ├── memory.py                  # Turn buffer, 2-layer RAG separation, 0.85 cosine dedup, sessions & deletion
│   └── tools.py                   # Incremental sync, fast-path diagnostics, router, TTL approval store
├── static/
│   └── index.html                 # Single-file CSP-nonce Web UI (zero Node, zero external CDNs/fonts)
└── data/
    ├── mingyue.local.example.json # Tracked template for user-specific local overrides
    └── models/README.md           # Offline ONNX & GGUF placement instructions
```

---

## Verified 8 GB RAM Benchmarks

Measured on **11th Gen Intel Core i5-1135G7 (4C/8T), 7.78 GB RAM, Windows 11** with `qwen-1.5b-Q4_K_M.gguf` and INT8 `bge-small-en-v1.5`:

### Real-World Corpus Stress Test (`bench_corpus.py` — 70 files, `mingyue/` + `Quant-LAB/`)

| Metric | Before (batch `16`, arena ON) | **After v1.0.0 (batch `6`, arena OFF, length-sorted)** |
| --- | ---: | ---: |
| **Peak Python RSS** | `939.8 MB` | **`138.3 MB`** (`6.8×` lower) |
| **Swap Delta** | `+1026.1 MB` | **`-45.7 MB`** |
| **Total Ingest Time** | `1005.23 s` | **`282.9 s`** (`3.55×` faster) |
| **Avg Time / File** | `14,360.4 ms` | **`4,041.5 ms`** |
| **No-Op Incremental Rescan (70/70)** | `2,182.79 ms` | **`124.37 ms`** |
| **Total Chunks / Vectors** | `846` | `854` (`0` errors) |
| **Final SQLite `.db` Size** | `3.512 MB` | **`3.535 MB`** |
| **Hybrid RRF p50 / p95 Latency** | `26.14 / 36.62 ms` | **`10.14 / 13.77 ms`** |

### Retrieval Quality (10 corpus-grounded queries)

| Mode | p50 (ms) | p95 (ms) | Top-1 | Top-5 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fts` | `0.69` | `0.85` | `80.0%` | `100.0%` | `0.883` |
| `vec` | `8.28` | `11.34` | `60.0%` | `100.0%` | `0.767` |
| **`hybrid` (RRF)** | **`10.14`** | **`13.77`** | **`90.0%`** | **`100.0%`** | **`0.925`** |

**Reranker Decision Gate:** `KEEP RERANKER OFF` (`Top-5 = 100.0% >= 85%`, `MRR = 0.925 >= 0.70`).

### Live Inference & Latency Highlights (`-fa on -ctk q8_0 -ctv q8_0 -c 3072 -np 1`)
- **Prompt Eval:** `19.84 tok/s` (FP16 baseline) → **`75.3–81.7 tok/s`** (`-fa on`, `q8_0` KV)
- **Generation:** `3.1–3.4 tok/s` → **`5.0–7.1 tok/s`** *(varies with host OS swap pressure)*
- **Cold / Warm TTFT:** `24.49 s` → **`8.9 s`** / **`5.9–7.8 s`**
- **Fast-path `system_diagnostics` routing:** `5279.98 ms` → **`0.08 ms`** (zero KV-cache eviction)
- **Background consolidation (`max_tokens=280`):** `79.5 s` synchronous/uncapped → **`~34.5 s`** debounced non-blocking worker

---

## Quickstart

### 1. Install Minimal Dependencies
```powershell
cd mingyue
pip install -r requirements.txt
```

### 2. Place Local Models (Offline Only)
See [data/models/README.md](data/models/README.md).
- ONNX INT8 embedder (`model_quantized.onnx` + `tokenizer.json`) → `data/models/bge-small-en-v1.5-onnx/`
- Quantized GGUF (`qwen-1.5b-Q4_K_M.gguf` or custom `imatrix` GGUF) configured via `data/mingyue.local.json` or `MINGYUE_LLM_GGUF_PATH`

### 3. Configure Local Overrides (Optional)
Copy [data/mingyue.local.example.json](data/mingyue.local.example.json) to `data/mingyue.local.json` (gitignored). Precedence: **`MINGYUE_*` env vars > `data/mingyue.local.json` > built-in defaults**. Both `gguf_model_path` and `gguf_sha256` can be overridden without editing source code.

### 4. Launch Mingyue (Managed Lifecycle)
```powershell
cd mingyue
.\start_mingyue.ps1
```
- **Local Web UI:** `http://127.0.0.1:8000/`
- **Health Endpoint:** `http://127.0.0.1:8000/health`
- Stop cleanly with `Ctrl+C` (stops managed `llama-server.exe`, deletes ephemeral `.session_token`, and runs `PRAGMA wal_checkpoint(TRUNCATE)`).

### 5. Use the Terminal CLI
```powershell
cd mingyue
python cli.py                                  # interactive REPL
python cli.py --health                         # server, security & model status
python cli.py --sync data/smoke_corpus         # incremental SHA-256 sync + missing-file pruning
python cli.py --sessions                       # list saved sessions
python cli.py --delete-session <id>            # delete turns/state (add --delete-memories to wipe facts)
python cli.py --hygiene                        # prune expired approvals/orphans, optimize & checkpoint WAL
```

### 6. Verify & Maintenance
```powershell
python verify_setup.py                         # offline 8-point suite (no models required)
python smoke_test_live.py --managed            # isolated live end-to-end test (touches _smoke_test.db only)
python bench_corpus.py --root C:\path\to\docs  # isolated corpus stress test & Reranker Decision Gate
```

Manual DB hygiene endpoint (requires Bearer token):
```http
POST http://127.0.0.1:8000/maintenance/hygiene
Authorization: Bearer <token from data/.session_token>
```
