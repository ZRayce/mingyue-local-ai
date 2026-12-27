# Mingyue (明月): Engineering a Privacy-First, Offline Hybrid-RAG Local AI Agent for 8 GB Consumer Laptops

- **Author:** Rayce Manuel E. Fillon (`ZRayce`)
- **Version:** `v1.1.0`
- **Date:** December 28, 2026
- **Repository:** `mingyue-local-ai`

---

## Abstract

Most local AI assistant stacks assume workstation-class hardware (16–32 GB RAM, discrete GPUs) and heavy orchestration layers (Docker containers, standalone vector databases, Node.js frontends, and PyTorch runtimes). On an everyday 8 GB consumer Windows laptop running normal background applications, these stacks exhaust memory, trigger severe swap thrashing, and leak operational complexity.

This paper presents **Mingyue (明月)** `v1.1.0`, a lightweight, 100% offline local AI agent backend, terminal CLI, and zero-CDN single-file Web UI designed specifically for **7.78 GB usable RAM**. Mingyue unifies metadata storage, BM25 full-text search (SQLite FTS5), and cosine vector search (`sqlite-vec`) inside a single WAL-mode SQLite file; runs INT8-quantized 384-dimensional embeddings via ONNX Runtime with CPU memory-arena hoarding disabled; and serves quantized GGUF inference through a loopback-only `llama-server.exe` child process protected by Flash Attention, `Q8_0` KV cache quantization, and a byte-stable KV-cache prefix layout.

Empirical evaluation on an **11th Gen Intel Core i5-1135G7 (4C/8T, 7.78 GB RAM, Windows 11)** demonstrates: (1) Hybrid Reciprocal Rank Fusion (`k=60`) across a real 70-file, 854-chunk corpus achieved **90.0% Top-1**, **100.0% Top-5**, and **0.925 MRR** at **10.14 ms median latency**, justifying keeping a cross-encoder reranker off; (2) disabling ONNX Runtime's CPU memory arena, lowering batch size (`16 → 6`), and length-sorting batches cut bulk-ingestion **peak Python RSS from 939.8 MB to 138.3 MB (6.8× reduction)**, flipped **swap delta from +1026.1 MB to -45.7 MB**, and sped up 70-file ingestion **3.55×** (`1005.23 s → 282.9 s`); (3) an eco CPU profile (`-c 2048 -t 3 -b 256 -ub 128 -ngl 0`) achieved **582.1 ms warm TTFT** and **4.94 s total response time** at **7.11 tok/s**—substantially outperforming Intel Iris Xe Vulkan offload (`9164.2 ms` warm TTFT, `2.53 tok/s`)—with **468.2–763.3 ms** upstream cancellation latency; and (4) a deterministic fast-path cut explicit system-diagnostics routing from **5279.98 ms to 0.08–0.86 ms**. Finally, we document defense-in-depth local security controls (socket/DNS blocking, anti-DNS-rebinding `Host` checks, `Origin`/`Sec-Fetch-Site` enforcement, CSP nonces, ephemeral Bearer tokens, pinned SHA-256 weight verification, TOCTOU-hardened approval gates, and Windows ACLs) and honest limitations of 1.5B-class quantized models.

---

## 1. Introduction & Motivation

Cloud-hosted AI assistants offer strong reasoning quality at the cost of transmitting personal notes, private source code, PDFs, and session history to external servers, introducing privacy exposure, vendor lock-in, and hard internet dependencies. Conversely, many open-source "local RAG" blueprints replicate cloud microservice topologies on a single laptop: Docker Desktop for a vector database, PyTorch + Hugging Face Transformers for embeddings, Node.js/Electron for the interface, and an unconstrained HTTP API bound to `0.0.0.0`.

On an 8 GB Windows 11 laptop where the operating system, browser, and editor routinely consume 6–7 GB of RAM, leaving only 0.4–1.5 GB free, such architectures degrade immediately into disk paging. Mingyue explores a disciplined alternative: **replace distributed infrastructure with carefully engineered local primitives**—SQLite WAL, FTS5, `sqlite-vec`, INT8 ONNX Runtime, loopback `llama.cpp`, and vanilla HTML/JS—backed by verifiable security boundaries and empirical hardware benchmarking.

---

## 2. Design Principles & Hardware Constraints

Mingyue is governed by three non-negotiable mandates:

1. **Accurate:** Retrieval must combine exact lexical matching (code symbols, checksums, identifiers) with semantic similarity (paraphrases), and structured memory extraction must never silently corrupt facts or drift from its schema.
2. **Efficient:** Keep orchestration RSS small (~27–86 MB for FastAPI idle/active), lazy-load and idle-unload the embedding model, use single-slot quantized KV caches (`-np 1 -ctk q8_0 -ctv q8_0`), and avoid `--mlock` on 8 GB systems where pinning weights risks OS starvation.
3. **Zero-Cloud-Leakage Security:** Assume hostile web pages open in the same browser can target `127.0.0.1`, assume proxy environment variables may exist, assume small models can hallucinate file paths or execute unwanted writes if ungated, and enforce offline isolation both by environment flags and at the OS socket layer.

### Reference Test Hardware & Software

| Component | Specification |
| --- | --- |
| CPU | 11th Gen Intel Core i5-1135G7 @ 2.40 GHz (4 cores / 8 logical threads) |
| Integrated GPU | Intel Iris Xe Graphics (`Vulkan0: 3985 MiB` shared system aperture) |
| System RAM | 7.78 GB usable (`7971.3 MB`) |
| OS | Windows 11 (`10.0.26300`) |
| Python & DB | Python `3.13.5`, SQLite `3.49.1`, `sqlite-vec v0.1.9`, FTS5 (`porter unicode61`) |
| Embedding Runtime | ONNX Runtime `1.27.0` (`CPUExecutionProvider`), Rust `tokenizers 0.22.0` |
| LLM Server | `llama-server.exe` `1.2.0-dev` (build `13494`, Clang `22.1.8`, Windows x86_64) |
| Default Weights | `bge-small-en-v1.5` INT8 ONNX (`32.44 MB` + `0.68 MB` tokenizer), `qwen-1.5b-Q4_K_M.gguf` (`940.4 MB`) |

Because tests were executed on a live developer laptop, available RAM ranged from **21.6 MB to 1578.2 MB** and Windows swap usage fluctuated between **2.01 GB and 4.37 GB** depending on concurrent desktop load. All reported latencies explicitly note swap/free-RAM pressure where relevant.

---

## 3. System Architecture

```mermaid
flowchart LR
    UI["Static Web UI\n(<repo>/static/index.html)"] -->|127.0.0.1:8000 SSE + Bearer| API["FastAPI Orchestrator\n(<repo>/main.py)"]
    CLI["Terminal CLI\n(<repo>/cli.py)"] -->|127.0.0.1:8000 SSE + Bearer| API
    API --> SEC["Security Gate\nHost/Origin/CSP + Socket Guard\nAuditLogger + ACLs"]
    API --> TOOL["Deterministic Fast-Path\n& TTL Approval Gate"]
    API --> ING["Ingestion & Sync\nSHA-256 Dedup + Prune"]
    ING --> EMB["ONNX INT8 Embedder\n(batch=6, arena OFF, idle unload)"]
    EMB --> DB[("SQLite WAL\nfiles · chunks · FTS5\nvec_chunks · memory_items\nvec_memories · turn_buffer")]
    API --> RET["Adaptive RAG Gate\n+ Hybrid RRF (k=60)"]
    RET --> DB
    API --> MEM["Debounced BG Memory\n(25s idle, 450 MB RAM floor)"]
    MEM --> DB
    API --> LLM["llama-server.exe\n127.0.0.1:8081 (--offline)\n-fa on -ctk/-ctv q8_0 -np 1"]
    MEM --> LLM
```

### Key Subsystems

- **Unified Storage (`<repo>/core/database.py`):** A single SQLite database in `WAL` mode (`isolation_level=None` with serialized `BEGIN IMMEDIATE` write locks, `foreign_keys=ON`, `synchronous=NORMAL`, `busy_timeout=5000`, `cache_size=-16384`). External-content FTS5 (`porter unicode61`) stays synchronized with `chunks` via `INSERT`, `UPDATE OF content, heading`, and `DELETE` triggers—avoiding needless FTS churn when only `embedding_status` changes. `sqlite-vec` is loaded per connection and `enable_load_extension(False)` is immediately restored afterward. Thread-local connections use `check_same_thread=False` so shutdown (`close_all()`) cleanly checkpoints (`TRUNCATE`) and closes worker-thread handles on Windows without leaving file locks.
- **Ingestion & Incremental Sync (`<repo>/core/ingestion.py`, `<repo>/core/tools.py`):** Streaming local parsers for `.txt`, `.md`/`.rst`, code files, and `.pdf` (`pypdf`), structure-aware ~512-token chunking with 64-token overlap, full-file SHA-256 skip pre-checks, chunk-level SHA-256 deduplication, and atomic deletion pruning (`removed_missing` + `orphans_pruned`) on recursive syncs.
- **ONNX Runtime INT8 Embeddings (`<repo>/core/embeddings.py`):** Lazy-loaded CPU session with `enable_cpu_mem_arena=False` and `enable_mem_pattern=False`, length-sorted dynamic batching (`batch_size=6`) scattered back to original input order, explicit tensor release between batches, attention-mask mean pooling, L2 normalization, little-endian `float32` serialization, and an idle auto-unload reaper (`embedder_idle_unload_s=180.0`) that frees the session and calls `gc.collect()`.
- **Local Inference & KV-Cache Prefix Stability (`<repo>/core/inference.py`):** `LlamaServerBackend` connects strictly over loopback with `trust_env=False` (defeating HTTP proxy hijacking), uses `cache_prompt: true`, and supports grammar-constrained `json_schema` decoding (with `json_object` fallback). `PromptBudgeter` orders messages so turns `0..N-1` remain byte-identical across consecutive turns:
  1. Static system prompt
  2. Stable local memory block (changes only after consolidation)
  3. Prior conversation history (oldest-first trimming near `n_ctx`)
  4. Per-turn retrieved RAG excerpts + current user question at the very end
- **Upstream Stream Cancellation:** On client disconnect, UI **Stop** (`AbortController`), or CLI `Ctrl+C`, `LlamaServerBackend.stream_chat` immediately calls `await resp.aclose()` inside its `finally` block so `llama-server.exe` terminates slot generation in under 1 second rather than burning CPU on an abandoned `-np 1` slot.
- **Dual Minimal Interfaces (`<repo>/cli.py`, `<repo>/static/index.html`):** The CLI forces UTF-8 output, displays a live single-line status indicator cleared on first token (`\r\x1b[K`), supports mid-stream `Ctrl+C` cancellation without exiting the REPL, and exposes `/rag auto|on|off`, `/concise on|off`, `/tools on|off`, `/stats`, `/hygiene`, and `/session delete`. The single-file Web UI ships zero external CDNs or fonts, batches token DOM writes with `requestAnimationFrame`, uses XSS-safe DOM-only Markdown rendering (`createElement`/`textContent`), pauses `/health` polling while streaming or hidden, respects `prefers-reduced-motion`, and gates mutating tool actions behind an interactive Approve/Reject card.

---

## 4. Hybrid Retrieval & The Reranker Decision Gate

Mingyue executes FTS5 BM25 lexical search (with safe query tokenization that strips reserved operators `AND`/`OR`/`NOT`/`NEAR`) alongside `sqlite-vec` cosine KNN (`float[384]`), fusing both 1-indexed ranked lists via **Reciprocal Rank Fusion** ($k=60$):

$$\text{RRF}(d) = \sum_{r \in \{\text{FTS5}, \text{Vec}\}} \frac{1}{k + \text{rank}_r(d)}$$

Chunk headers were simplified from verbose absolute paths to minimal numbered markers (`[1] source: filename` / `[2] source: file.pdf (p1)`), cutting prompt wrapper overhead by ~75 tokens per RAG turn (`656 → 581` tokens at `c=4096`) and helping a 1.5B model attend cleanly to verbatim identifiers.

### Adaptive RAG Gate (`use_rag="auto"`)

In `auto` mode (default), Mingyue runs a deterministic `< 0.1 ms` pre-gate skipping vector embedding and chunk injection when: (a) the index is empty, (b) the prompt is a short greeting/acknowledgment (`hi`, `thanks`, etc.), (c) the turn is a pure personal preference statement without document cues, or (d) a ≤ 3-word message lacks any filename/symbol/document cue. Even when retrieval runs, `has_relevant_hits()` drops low-relevance vector-only noise (`best_sim < 0.38` without a strong BM25 match ≤ `-0.5`) so irrelevant chunks do not waste TTFT.

### Empirical Ablation & Reranker Decision Gate (`<repo>/bench_corpus.py`)

Evaluated across **70 real project files** (`854` chunks, `854` INT8 ONNX vectors) using 10 grounded queries mixing conceptual docs, technical configs, and multi-format lookups:

| Mode | p50 Latency (ms) | p95 Latency (ms) | Top-1 | Top-5 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| FTS5 BM25 only | `0.69` | `0.85` | `80.0%` | `100.0%` | `0.883` |
| `sqlite-vec` cosine only | `8.28` | `11.34` | `60.0%` | `100.0%` | `0.767` |
| **Hybrid RRF (`k=60`)** | **`10.14`** | **`13.77`** | **`90.0%`** | **`100.0%`** | **`0.925`** |

Hybrid RRF outperformed both single modalities on Top-1 (`+10 pp` vs. FTS5, `+30 pp` vs. vector) and MRR (`0.925` vs. `0.883` / `0.767`). Because it cleared the pre-defined gate (**Top-5 ≥ 85%** and **MRR ≥ 0.70**) at **10.14 ms median latency**, the decision is **`KEEP RERANKER OFF`**. An optional lazy-loaded ONNX cross-encoder wrapper remains available in `<repo>/core/embeddings.py`, avoiding hundreds of MB of additional RAM pressure and ~100–300 ms per query on 8 GB laptops.

---

## 5. Memory Consolidation & Structural Anti-Pollution

Mingyue stores ephemeral turns in `turn_buffer` and long-term facts in bi-temporal `memory_items` (`valid_from`, `valid_to`, `superseded_by`) indexed by `vec_memories`.

1. **Zero-LLM Triggering & Idle Debounce:** Consolidation checks turn count (`≥ 6`) or token count (`≥ 1000`) without calling the LLM. When crossed, a debounced background task waits `consolidation_idle_delay_s=25.0` before queuing on the single-worker background loop. Rapid follow-up `/chat` turns cancel the pending timer so live responses never contend with the `-np 1` slot.
2. **Low-RAM Deferral Guard:** Before invoking `llama-server.exe`, the worker checks free system RAM. If free RAM is below `consolidation_min_free_ram_mb=450`, it logs `consolidation_deferred_low_ram`, increments `deferred_low_ram_count` in `/health`, and reschedules (capped at 5 consecutive deferrals per session). Explicit `POST /memory/consolidate` (`force=true`) bypasses deferral.
3. **Grammar-Constrained Extraction & 0.85 Cosine Dedup:** Extraction calls `llama-server` with Pydantic's JSON schema (`max_tokens=280`), eliminating schema drift on Qwen2.5-1.5B. Extracted facts are embedded outside the SQLite write lock and deduplicated inside a single `BEGIN IMMEDIATE` transaction (`≥ 0.97` or normalized exact match skipped; `≥ 0.85` or same normalized key supersedes the previous row via `valid_to` + `superseded_by` while deleting stale `vec_memories` entries).

### Failure Mode Discovered: 1.5B Negative-Prompt Ignoring

Early live testing revealed a critical small-model failure mode: **even when explicitly instructed to "ignore document checksums, verification tokens, and code identifiers," Qwen2.5-1.5B still extracted `LUNAR_RING_CHECKSUM_7F3A` and `PDF_BEACON_OMEGA_42` into `memory_items`** whenever those strings appeared in prior RAG assistant replies inside the extraction transcript.

The fix replaced prompt-only policing with **two structural layers**:
- **Layer 1 (Source-Mode Gating):** `turn_buffer` tags RAG-grounded replies (`source_mode='rag_answer'`) and tool outputs (`'tool_output'`), excluding them completely from the consolidation prompt transcript (plus stripping any `[N] source:` excerpt blocks).
- **Layer 2 (Deterministic Output Filter):** `is_rag_trivia_fact()` deterministically rejects high-entropy identifier/hash values and trivia keys (`checksum`, `beacon`, `integrity_token`, `sha256`, etc.), logging `filtered_rag_trivia` to the audit log.

In subsequent live tests, personal facts (`workspace_goal`, `dislike`, hardware preferences) persisted cleanly with **zero** RAG checksum pollution, and capping `max_tokens=280` cut consolidation compute time from **79.5 s** down to **~34.5–35.8 s** (under normal swap pressure).

---

## 6. Security & Zero-Cloud-Leakage Threat Model

| Threat Vector | Mitigation Implemented in Mingyue `v1.1.0` |
| --- | --- |
| Silent library telemetry / remote fetches | Forced env guards on import (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `OLLAMA_NO_CLOUD=1`, `DO_NOT_TRACK=1`, `ANONYMIZED_TELEMETRY=False`) |
| Outbound sockets / DNS leaks / HTTP proxies | Process-wide monkeypatch blocking non-loopback `socket.connect`, `connect_ex`, and `getaddrinfo`; `httpx.AsyncClient(trust_env=False)` |
| DNS rebinding against `127.0.0.1:8000` | Strict `Host` allowlist (`127.0.0.1:<port>`, `localhost:<port>`, `[::1]:<port>`); invalid hosts return `403` |
| Cross-origin browser CSRF / CORS attacks | Rejects `OPTIONS` / CORS preflights, disallowed `Origin` headers, and non-`same-origin`/`none` `Sec-Fetch-Site` with `403` |
| Unauthorized local API callers | Ephemeral 256-bit Bearer token (`secrets.compare_digest`), required on all routes except `/`, `/health`, and `/favicon.ico`; written with user-only ACL and deleted on shutdown |
| XSS / script injection in Web UI | Per-response random CSP nonce (`script-src 'nonce-...'`, `connect-src 'self'`, `frame-ancestors 'none'`) + DOM-only Markdown rendering (zero `innerHTML`) |
| Tampered local ONNX or GGUF weights | Cached SHA-256 verification on load/startup (`model_quantized.onnx`, `tokenizer.json`, and swappable `gguf_sha256` via `mingyue.local.json`) |
| Path traversal / existence oracle / UNC shares | `validate_local_path()` checks `allowed_ingest_roots` *before* strict symlink resolution, blocks UNC/device paths and sensitive OS/credential dirs, enforces extension & byte limits |
| Unauthorized file writes / TOCTOU races | `write_markdown_note` never executes automatically; creates single-use 300 s TTL approval (`action_id`), re-validates path/symlinks/size on `approve`, returns `404` on replay, logs all transitions |
| Multi-user local file exposure | POSIX `0600` / Windows locale-independent SID DACL (`icacls /inheritance:r /grant:r *SID:F`) on DB, audit log, session token, and written notes |

---

## 7. Empirical Evaluation & Optimization Ablations (Stages 1–7)

### Table 1 — Inference, KV Cache, Vulkan iGPU, and Quantization Progression

*Stage 2–3 measurements come from live `/chat` smoke runs; Stage 7 rows come from the standardized 3-turn workload in `<repo>/bench_latency.py` (cold turn → warm follow-up → RAG blind extraction with excerpts at the end).*

| Configuration | Cold TTFT (ms) | Cold Total (s) | Warm TTFT (ms) | Warm Total (s) | Gen Speed (tok/s) | RAG Total (s) | Blind OK | JSON OK | Cancel (ms) | Peak RSS (MB) | Swap Δ (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: |
| Stage 2 Baseline (`Q4_K_M`, FP16 KV, `-c 4096`) | `24,491.7` | `41.06` | `6,899.6` | `20.65` | `3.12–3.42` | — | False* | True | — | `983.0` | `+193.0` |
| Stage 3 (`Q4_K_M`, `-fa on`, `q8_0` KV, `-c 4096`) | `23,317.1` | `29.51` | — | — | `5.51` | — | False* | — | — | — | — |
| Stage 3 (`Q4_K_M`, `-fa on`, `q8_0` KV, `-c 3072`) | `8,966.8` | `33.77` | `5,929.2` | `28.69` | `5.21`† | — | True | True | — | `965.3` | `+193.0` |
| Stage 7 `baseline_cpu_3072` (`Q4_K_M`, `-t 4 -b 2048 -ub 512`) | `3,826.8` | `15.68` | `1,365.3` | `8.02` | `4.66` | `9.99` | True | — | `468.2` | `997.6` | `+970.2` |
| **Stage 7 `eco_cpu_2048` (`Q4_K_M`, `-t 3 -b 256 -ub 128`, `BelowNormal`)** | `5,785.0` | **`8.91`** | **`582.1`** | **`4.94`** | **`7.11`** | `16.29`‡ | **True** | — | **`763.3`** | `1,097.6` | **`-335.4`** |
| Stage 7 `vulkan_ngl99_eco` (`Q4_K_M`, Iris Xe `-ngl 99`) | `1,438.2` | `18.66` | `9,164.2` | `20.27` | `2.53` | `19.89` | True | — | `555.4` | `139.8`§ | `+19.7` |
| Stage 7 `vulkan_ngl12_eco` (`Q4_K_M`, partial `-ngl 12`) | `6,938.7` | `24.82` | `2,858.8` | `9.93` | `3.96` | `14.45` | True | — | — | `542.4` | `+384.1` |
| Stage 7 `q3km_imatrix_cpu` (`Q3_K_M-imatrix`, `786 MB`, `-t 3`) | `3,981.4` | **`6.67`** | **`629.5`** | **`4.11`** | **`7.19`** | `14.68` | **True** | **True** | — | `1,025.4` | **`-459.2`** |
| Stage 7 `iq3m_imatrix_cpu` (`IQ3_M-imatrix`, `740.7 MB`, `-t 3`) | `3,648.3` | `12.10` | `1,104.4` | `5.16` | `5.18` | `17.48` | True | True | — | **`878.5`** | `-108.6` |

\*Pre-fix literal prompt wording asked for `"the exact value of <TOKEN>"` without `=` assignment in the source; resolved via minimal chunk headers + verbatim extraction system-prompt rule + blind test assertion.  
†Prompt eval jumped from `19.84 tok/s` (FP16) → **`75.30–81.71 tok/s`** (`-fa on`, `q8_0` KV); generation dipped to `2.4–3.4 tok/s` during peak OS swap.  
‡Available system RAM dipped to `375.1 MB` during Turn 3 of `eco_cpu_2048`.  
§Intel Iris Xe maps model buffers into shared system GPU aperture rather than standard process RSS.

**Hardware Finding:** On Tiger Lake CPU (i5-1135G7), CPU-only (`-ngl 0`) substantially outperformed Vulkan on Intel Iris Xe (`582.1 ms` warm TTFT / `7.11 tok/s` vs. `9,164.2 ms` / `2.53 tok/s`). Consequently, Mingyue `v1.1.0` keeps `-ngl 0` as the default while exposing `llama_ngl` in `mingyue.local.json` for discrete-GPU machines. `qwen-1.5b-Q4_K_M.gguf` remains the pinned default, with `qwen-1.5b-Q3_K_M-imatrix.gguf` verified as a faster drop-in option (`4.11 s` warm total, `7.19 tok/s`, blind + JSON passed).

### Table 2 — Bulk Ingestion Memory Breakthrough (70 Real Files)

| Metric | Stage 5 (`batch=16`, ORT arena ON) | Stage 6 `v1.0.0` (`batch=6`, arena OFF, length-sorted, GC) | Delta |
| --- | ---: | ---: | ---: |
| Peak Python RSS | `939.8 MB` | **`138.3 MB`** | **`-85.3%` (`6.8×` lower)** |
| System Swap Delta | `+1026.1 MB` | **`-45.7 MB`** | Zero swap growth |
| Total Ingest Time (70 files) | `1,005.23 s` | **`282.9 s`** | **`-71.9%` (`3.55×` faster)** |
| Avg Time / File | `14,360.4 ms` | **`4,041.5 ms`** | `3.55×` faster |
| No-Op Rescan (70/70 SHA-256 skip) | `2,182.79 ms` | **`124.37 ms`** | **`17.5×` faster** |
| Chunks / Vectors / Errors | `846 / 846 / 0` | `854 / 854 / 0` | Clean |
| Final SQLite `.db` Size | `3.512 MB` | **`3.535 MB`** | Minimal |
| Hybrid RRF p50 / p95 | `26.14 / 36.62 ms` | **`10.14 / 13.77 ms`** | `2.6×` faster |

### Table 3 — Tool Routing Latency & Reliability

| Tool Route | Before | After | Key Engineering Fix |
| --- | ---: | ---: | --- |
| `system_diagnostics` | `5,279.98 ms` (SLM router) | **`0.08–0.86 ms`** | Deterministic fast-path (`is_unambiguous_diagnostics_request`) — zero KV eviction |
| `write_markdown_note` | `13,293.56 ms` (verbose prompt) | `9,434.45–15,303.24 ms`* | Compact router prompt + `extract_explicit_path` verbatim override fixing 1.5B path typos |
| Ordinary Q&A / RAG | — | **`0 ms`** | Heuristic pre-gate keeps warm KV cache untouched |

\*Range reflects varying host OS swap pressure (`2.5–3.3 GB` swap).

### Table 4 — Stage 7 End-to-End Live Smoke Verification (`v1.1.0`, Isolated `_smoke_test.db`)

Measured via `python smoke_test_live.py --managed --idle-delay 6.0` under heavy concurrent desktop load (`swap_used_mb=4367.4` at start, `CPU 90.9%–100.0%`):

| Check | Result | Notes |
| --- | --- | --- |
| Security + `/favicon.ico` + version | PASS | `version="1.1.0"`, `/favicon.ico` `200`, spoofed `Host` `403`, missing token `401` |
| Adaptive RAG greeting skip (`"hi"`) | PASS | `rag_used=False`, `TTFT=7311.2 ms`, `total=12.51 s`, `1.94 tok/s` |
| Adaptive RAG ON + blind extraction | PASS | `rag_used=True`, `TTFT=5074.4 ms`, `3.09 tok/s`, **`cache_n=118`** |
| Debounce cancellation | PASS | `debounce_cancellations: 0 → 1` |
| BG consolidation (RAG separation) | PASS | `112.3 s` wall under 4.37 GB swap, `2` clean personal facts, 0 checksum leaks |
| Fast-path `system_diagnostics` | PASS | **`router_ms=0.86 ms`** (executed cleanly even at `21.6 MB` free RAM) |
| `write_markdown_note` approval gate | PASS | `acl=windows_icacls`, replay `404` |
| `/maintenance/hygiene` & `DELETE /sessions` | PASS | `wal_checkpoint=[0,0,0]`, `db_size_mb=3.16`, repeat `404` |
| Final API RSS / Teardown | PASS | API **`26.8 MB`**, `llama-server` `619.6 MB`, `orphans=[]`, `token_exists=False` |

---

## 8. Lessons Learned, Limitations & Future Work

### Lessons Learned
1. **Disable ORT's CPU Memory Arena on 8 GB Windows:** Default ONNX Runtime memory arenas optimize server throughput by retaining peak tensor allocations indefinitely—catastrophic on constrained laptops. Disabling the arena plus length-sorting eliminated 801 MB of peak RSS.
2. **Never Rely on Negative Prompts Alone for 1.5B Models:** Small quantized models reliably obey grammar schemas (`json_schema`), yet inconsistently follow negative prose constraints. Structural gating (`source_mode`) and deterministic post-filters are essential.
3. **Always Override Small-Model File Paths Verbatim:** Even with constrained JSON decoding, a 1.5B model transposed an underscore in a Windows directory name (`smoke_corpus_`). Extracting explicit user-typed paths deterministically eliminates typo risk before the approval card is even shown.
4. **Defer Priority Lowering Until After Model Load:** Setting `llama-server.exe` to `BelowNormal` *before* reading the 940 MB GGUF starved cold initialization past 45 s on a busy CPU. Loading at normal priority and lowering to `BelowNormal` immediately after `/health` returns `ok` keeps both startup fast and inference responsive.
5. **Measure iGPU Offload Instead of Assuming Gains:** Integrated Vulkan on shared DDR4 RAM lost decisively to CPU AVX-512 on Qwen2.5-1.5B (`2.53` vs. `7.11 tok/s`).

### Limitations
- **Windows Swap Sensitivity:** When desktop apps consume ~7 GB of the 7.78 GB physical RAM, generation speed drops from `7.1–7.7 tok/s` to `1.9–3.1 tok/s` and background consolidation balloons from `~35 s` to `112 s`.
- **Single-Slot `-np 1` Serialization:** Background consolidation and multi-step tool routing serialize against live chat turns. While idle debouncing and fast-path routing minimize collisions, concurrent users are intentionally out of scope.
- **No OCR / Vision / Speech Yet:** Scanned image-only PDFs return empty text under `pypdf`.
- **`psutil.cpu_percent(interval=None)` Tick Artifacts:** On short Windows intervals or tick boundaries, the non-blocking call occasionally reports `0.0%` rather than a multi-sample average.

### Future Work
- Support optional **hybrid audio/OCR ingestion** (local Whisper / Tesseract) behind the same allowlist and offline guards.
- Add **scheduled/watched folder sync** using OS filesystem notifications (`ReadDirectoryChangesW`) throttled by RAM availability.
- Evaluate **Qwen2.5-3B or Qwen3-1.7B `Q4_K_M`/`Q3_K_M-imatrix`** on 16 GB systems and compare multi-turn tool-calling accuracy against the deterministic router.
- Package the single-file Web UI inside a minimal **Tauri v2** desktop shell without requiring a Node runtime at inference time.

---

## Appendix A: Reproducibility & Verification Commands

All commands run locally from `<repo>/` with zero cloud calls:

```powershell
# 1. Offline 8-point regression suite (no GGUF/ONNX download required)
python verify_setup.py

# 2. Real-world corpus stress test & Reranker Decision Gate (isolated DB)
python bench_corpus.py --root <notes_or_repo_dir>

# 3. Hardware, KV-cache, Vulkan, and quantization latency matrix (isolated server)
python bench_latency.py

# 4. Isolated managed live smoke test (spawns start_mingyue.ps1 against _smoke_test.db)
python smoke_test_live.py --managed --idle-delay 6.0

# 5. Launch Mingyue v1.1.0 locally (eco profile, 127.0.0.1:8000)
.\start_mingyue.ps1
```
