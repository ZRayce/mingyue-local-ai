"""Stage 7: Hardware, KV-cache, Vulkan iGPU, and quantization latency benchmark.

Runs a standardized 3-turn workload (cold turn, warm follow-up, RAG blind-extraction turn)
plus an optional JSON consolidation check directly against isolated llama-server.exe
instances on 127.0.0.1:18081 without touching production data/mingyue.db.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import psutil

LLAMA_SERVER = Path(
    r"C:\Users\Acer\AppData\Local\Microsoft\WinGet\Packages"
    r"\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe\llama-server.exe"
)
MODELS_DIR = Path(r"C:\Users\Acer\Desktop\Quant-LAB\models")
BENCH_PORT = 18081
BASE_URL = f"http://127.0.0.1:{BENCH_PORT}"

SYSTEM_PROMPT = (
    "You are Mingyue (明月), a calm, razor-sharp, 100% offline local AI assistant. "
    "Answer concisely and directly unless deep detail is requested. When numbered context "
    "excerpts are provided, copy exact identifiers, codes, and values verbatim before "
    "falling back to saying information is not provided."
)

RAG_EXCERPTS = (
    "Context excerpts (copy exact identifiers, codes, and values verbatim when present):\n\n"
    "[1] source: architecture_notes.md\n"
    "# Mingyue Retrieval Architecture\n"
    "- Primary integrity token: `LUNAR_RING_CHECKSUM_7F3A`\n"
    "- Vector index table: `vec_chunks` (`float[384]`, cosine metric)\n"
    "- Fusion parameter: `RRF_K=60` combining SQLite FTS5 BM25 and `sqlite-vec` KNN.\n\n"
    "[2] source: mingyue_field_manual.pdf (p1)\n"
    "External network egress is refused at the operating system socket layer so no telemetry, "
    "cloud API calls, or remote DNS queries ever escape localhost. "
    "The verification beacon code for the field manual is PDF_BEACON_OMEGA_42."
)

CONSOLIDATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "rolling_summary": {"type": "string"},
        "extracted_facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "memory_key": {"type": "string"},
                    "content": {"type": "string"},
                    "category": {
                        "type": "string",
                        "enum": ["preference", "fact", "project", "constraint", "identity"],
                    },
                    "confidence": {"type": "number"},
                },
                "required": ["memory_key", "content", "category", "confidence"],
                "additionalProperties": False,
            },
        },
        "invalidated_keys": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["rolling_summary", "extracted_facts", "invalidated_keys"],
    "additionalProperties": False,
}


def _stream_turn(
    client: httpx.Client,
    messages: list[dict[str, str]],
    max_tokens: int,
) -> dict[str, Any]:
    body = {
        "model": "bench",
        "messages": messages,
        "stream": True,
        "cache_prompt": True,
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []
    timings: dict[str, Any] = {}
    with client.stream("POST", f"{BASE_URL}/v1/chat/completions", json=body, timeout=120.0) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if raw == "[DONE]":
                break
            data = json.loads(raw)
            if "timings" in data and isinstance(data["timings"], dict):
                timings = data["timings"]
            choices = data.get("choices") or []
            if choices:
                delta = (choices[0].get("delta") or {}).get("content", "")
                if delta:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(str(delta))
    total_s = time.perf_counter() - t0
    text = "".join(chunks)
    gen_n = int(timings.get("predicted_n") or len(chunks))
    pred_ms = float(timings.get("predicted_ms") or 0.0)
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    tok_s = round(gen_n / (pred_ms / 1000.0), 2) if pred_ms > 0 else round(
        len(chunks) / max(0.01, total_s - (ttft_ms or 0.0) / 1000.0), 2
    )
    return {
        "ttft_ms": round(ttft_ms or (total_s * 1000.0), 1),
        "total_s": round(total_s, 2),
        "prompt_eval_ms": round(prompt_ms, 1),
        "cache_n": int(timings.get("cache_n") or 0),
        "prompt_n": int(timings.get("prompt_n") or 0),
        "predicted_n": gen_n,
        "tok_s": tok_s,
        "text": text,
    }


def _check_cancel_latency(client: httpx.Client) -> float | None:
    body = {
        "model": "bench",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Write a detailed 300-word essay on local-first software privacy."},
        ],
        "stream": True,
        "cache_prompt": True,
        "max_tokens": 260,
    }
    t_cancel: float | None = None
    with client.stream("POST", f"{BASE_URL}/v1/chat/completions", json=body, timeout=60.0) as resp:
        resp.raise_for_status()
        seen = 0
        for line in resp.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if raw == "[DONE]":
                break
            data = json.loads(raw)
            delta = ((data.get("choices") or [{}])[0].get("delta") or {}).get("content", "")
            if delta:
                seen += 1
                if seen >= 3:
                    t_cancel = time.perf_counter()
                    break
    if t_cancel is None:
        return None
    # Poll /slots until slot is idle (up to 5s).
    for _ in range(100):
        try:
            slots = client.get(f"{BASE_URL}/slots", timeout=1.0).json()
            if isinstance(slots, list) and all(not s.get("is_processing", False) for s in slots):
                return round((time.perf_counter() - t_cancel) * 1000.0, 1)
        except Exception:
            pass
        time.sleep(0.05)
    return None


def _run_config(spec: dict[str, Any], check_json: bool) -> dict[str, Any]:
    model_path = MODELS_DIR / spec["model"]
    if not model_path.is_file():
        return {"name": spec["name"], "skipped": True, "reason": f"Missing {model_path.name}"}

    cmd = [
        str(LLAMA_SERVER),
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(BENCH_PORT),
        "-c", str(spec["ctx"]),
        "-t", str(spec["threads"]),
        "-b", str(spec["batch"]),
        "-ub", str(spec["ubatch"]),
        "-ngl", str(spec["ngl"]),
        "-np", "1",
        "-fa", spec["fa"],
        "-ctk", spec["ctk"],
        "-ctv", spec["ctv"],
        "--offline",
        "--no-webui",
        "--cache-prompt",
    ]

    print(f"\n=== Testing [{spec['name']}] ({spec['model']}, ngl={spec['ngl']}, ctx={spec['ctx']}, t={spec['threads']}) ===", flush=True)
    swap_before = psutil.swap_memory().used / 1048576
    with tempfile.TemporaryFile("w+") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
        try:
            if spec.get("below_normal"):
                try:
                    psutil.Process(proc.pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
                except Exception:
                    pass
            ready = False
            for _ in range(60):
                if proc.poll() is not None:
                    logf.seek(0)
                    err = logf.read()[-600:]
                    return {"name": spec["name"], "error": f"Exited {proc.returncode}: {err}"}
                try:
                    r = httpx.get(f"{BASE_URL}/health", timeout=1.5, trust_env=False)
                    if r.status_code == 200 and r.json().get("status") == "ok":
                        ready = True
                        break
                except Exception:
                    pass
                time.sleep(0.5)
            if not ready:
                return {"name": spec["name"], "error": "Startup timeout"}

            pinfo = psutil.Process(proc.pid)
            peak_rss_mb = pinfo.memory_info().rss / 1048576

            with httpx.Client(trust_env=False, timeout=120.0) as client:
                max_tok = spec.get("max_tokens", 120)
                # Turn 1: cold
                m1 = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": "Hello Mingyue. Briefly introduce yourself in one sentence."},
                ]
                t1 = _stream_turn(client, m1, max_tokens=max_tok)
                peak_rss_mb = max(peak_rss_mb, pinfo.memory_info().rss / 1048576)

                # Turn 2: warm follow-up (reuses static system + turn 1 KV cache)
                m2 = m1 + [
                    {"role": "assistant", "content": t1["text"]},
                    {"role": "user", "content": "Give me two short tips for staying productive offline."},
                ]
                t2 = _stream_turn(client, m2, max_tokens=max_tok)
                peak_rss_mb = max(peak_rss_mb, pinfo.memory_info().rss / 1048576)

                # Turn 3: RAG blind verbatim extraction (excerpts at END after history)
                m3 = m2 + [
                    {"role": "assistant", "content": t2["text"]},
                    {
                        "role": "user",
                        "content": (
                            f"{RAG_EXCERPTS}\n\n"
                            "Question: What is the primary integrity token and what is the verification beacon code?"
                        ),
                    },
                ]
                t3 = _stream_turn(client, m3, max_tokens=max_tok)
                peak_rss_mb = max(peak_rss_mb, pinfo.memory_info().rss / 1048576)

                blind_ok = (
                    "LUNAR_RING_CHECKSUM_7F3A" in t3["text"]
                    and "PDF_BEACON_OMEGA_42" in t3["text"]
                )

                json_ok: bool | None = None
                if check_json:
                    jr = client.post(
                        f"{BASE_URL}/v1/chat/completions",
                        json={
                            "model": "bench",
                            "messages": [
                                {"role": "system", "content": "Extract personal facts into JSON only."},
                                {
                                    "role": "user",
                                    "content": "user: I prefer concise bullet points and use Windows 11 with 8GB RAM.",
                                },
                            ],
                            "stream": False,
                            "temperature": 0.0,
                            "max_tokens": 220,
                            "response_format": {
                                "type": "json_schema",
                                "json_schema": {
                                    "name": "memory",
                                    "strict": True,
                                    "schema": CONSOLIDATION_SCHEMA,
                                },
                            },
                        },
                        timeout=90.0,
                    )
                    if jr.status_code == 200:
                        content = jr.json()["choices"][0]["message"]["content"]
                        parsed = json.loads(content)
                        json_ok = isinstance(parsed.get("extracted_facts"), list) and len(parsed["extracted_facts"]) >= 1
                    else:
                        json_ok = False

                cancel_ms = _check_cancel_latency(client) if spec.get("test_cancel") else None

            swap_after = psutil.swap_memory().used / 1048576
            res = {
                "name": spec["name"],
                "model": spec["model"],
                "ngl": spec["ngl"],
                "ctx": spec["ctx"],
                "threads": spec["threads"],
                "t1_cold_ttft_ms": t1["ttft_ms"],
                "t1_cold_total_s": t1["total_s"],
                "t1_tok_s": t1["tok_s"],
                "t2_warm_ttft_ms": t2["ttft_ms"],
                "t2_warm_total_s": t2["total_s"],
                "t2_cache_n": t2["cache_n"],
                "t2_tok_s": t2["tok_s"],
                "t3_rag_ttft_ms": t3["ttft_ms"],
                "t3_rag_total_s": t3["total_s"],
                "t3_tok_s": t3["tok_s"],
                "blind_extraction_ok": blind_ok,
                "json_ok": json_ok,
                "cancel_latency_ms": cancel_ms,
                "peak_rss_mb": round(peak_rss_mb, 1),
                "swap_delta_mb": round(swap_after - swap_before, 1),
                "free_ram_mb": round(psutil.virtual_memory().available / 1048576, 1),
            }
            print("  Result:", json.dumps(res), flush=True)
            return res
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            time.sleep(1.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", help="Optional JSON output path")
    parser.add_argument("--only", action="append", help="Run only named configs")
    args = parser.parse_args()

    configs = [
        {
            "name": "baseline_cpu_3072",
            "model": "qwen-1.5b-Q4_K_M.gguf",
            "ctx": 3072,
            "threads": 4,
            "batch": 2048,
            "ubatch": 512,
            "ngl": 0,
            "fa": "on",
            "ctk": "q8_0",
            "ctv": "q8_0",
            "below_normal": False,
            "max_tokens": 120,
            "test_cancel": True,
        },
        {
            "name": "eco_cpu_2048",
            "model": "qwen-1.5b-Q4_K_M.gguf",
            "ctx": 2048,
            "threads": 3,
            "batch": 256,
            "ubatch": 128,
            "ngl": 0,
            "fa": "on",
            "ctk": "q8_0",
            "ctv": "q8_0",
            "below_normal": True,
            "max_tokens": 120,
            "test_cancel": True,
        },
        {
            "name": "vulkan_ngl99_eco",
            "model": "qwen-1.5b-Q4_K_M.gguf",
            "ctx": 2048,
            "threads": 3,
            "batch": 256,
            "ubatch": 128,
            "ngl": 99,
            "fa": "on",
            "ctk": "q8_0",
            "ctv": "q8_0",
            "below_normal": True,
            "max_tokens": 120,
            "test_cancel": True,
        },
        {
            "name": "vulkan_ngl12_eco",
            "model": "qwen-1.5b-Q4_K_M.gguf",
            "ctx": 2048,
            "threads": 3,
            "batch": 256,
            "ubatch": 128,
            "ngl": 12,
            "fa": "on",
            "ctk": "q8_0",
            "ctv": "q8_0",
            "below_normal": True,
            "max_tokens": 120,
            "test_cancel": False,
        },
        {
            "name": "q3km_imatrix_cpu",
            "model": "qwen-1.5b-Q3_K_M-imatrix.gguf",
            "ctx": 2048,
            "threads": 3,
            "batch": 256,
            "ubatch": 128,
            "ngl": 0,
            "fa": "on",
            "ctk": "q8_0",
            "ctv": "q8_0",
            "below_normal": True,
            "max_tokens": 120,
            "check_json": True,
        },
        {
            "name": "iq3m_imatrix_cpu",
            "model": "qwen-1.5b-IQ3_M-imatrix.gguf",
            "ctx": 2048,
            "threads": 3,
            "batch": 256,
            "ubatch": 128,
            "ngl": 0,
            "fa": "on",
            "ctk": "q8_0",
            "ctv": "q8_0",
            "below_normal": True,
            "max_tokens": 120,
            "check_json": True,
        },
    ]

    if args.only:
        allowed = set(args.only)
        configs = [c for c in configs if c["name"] in allowed]

    results = [_run_config(c, check_json=bool(c.get("check_json"))) for c in configs]

    print("\n=== Summary Table ===")
    print("| Config | Cold TTFT (ms) | Warm TTFT (ms) | RAG Total (s) | Warm tok/s | Blind OK | JSON OK | Cancel (ms) | Peak RSS (MB) | Swap Δ (MB) |")
    print("| --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: |")
    for r in results:
        if "error" in r or r.get("skipped"):
            print(f"| {r['name']} | ERR/SKIP | - | - | - | - | - | - | - | - | ({r.get('error') or r.get('reason')})")
            continue
        print(
            f"| {r['name']} | {r['t1_cold_ttft_ms']} | {r['t2_warm_ttft_ms']} | "
            f"{r['t3_rag_total_s']} | {r['t2_tok_s']} | {r['blind_extraction_ok']} | "
            f"{r['json_ok']} | {r['cancel_latency_ms']} | {r['peak_rss_mb']} | {r['swap_delta_mb']} |"
        )

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
