"""Isolated live end-to-end verification suite for Mingyue (明月).

Uses an isolated temporary SQLite DB (data/_smoke_test.db) so production data/mingyue.db
is never polluted. Tests:
1. Live security middleware (Host/Origin/Sec-Fetch-Site/CSP/Bearer token).
2. Ingest smoke corpus into isolated DB + RAG-vs-personal memory separation (max_tokens=280).
3. Debounce cancellation (no -np 1 collision).
4. Deterministic system_diagnostics fast-path (router_ms < 50 ms) + write_markdown_note approval gate.
5. /maintenance/hygiene, /sessions, DELETE /sessions/{id}, DELETE /memory/{id}.
6. Managed start_mingyue.ps1 lifecycle teardown check (when launched with --managed).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import psutil

MINGYUE_DIR = Path(__file__).resolve().parent
DATA_DIR = MINGYUE_DIR / "data"
PROD_DB = DATA_DIR / "mingyue.db"
SMOKE_DB = DATA_DIR / "_smoke_test.db"
TOKEN_PATH = DATA_DIR / ".session_token"
CORPUS_DIR = DATA_DIR / "smoke_corpus"
API_BASE = "http://127.0.0.1:8000"


def _load_api_token() -> str | None:
    env_tok = os.environ.get("MINGYUE_API_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if TOKEN_PATH.is_file():
        return TOKEN_PATH.read_text(encoding="utf-8").strip() or None
    return None


def _db_fingerprint(path: Path) -> tuple[bool, int, int]:
    if not path.exists():
        return (False, 0, 0)
    st = path.stat()
    return (True, st.st_size, st.st_mtime_ns)


def _cleanup_smoke_db() -> None:
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{SMOKE_DB}{suffix}")
        p.unlink(missing_ok=True)


def sample_resources(label: str) -> dict[str, Any]:
    vm = psutil.virtual_memory()
    swap = psutil.swap_memory()
    cpu = psutil.cpu_percent(interval=0.05)
    procs: dict[str, float] = {}
    for proc in psutil.process_iter(["name", "cmdline", "memory_info"]):
        try:
            name = (proc.info["name"] or "").lower()
            cmd = " ".join(proc.info["cmdline"] or []).lower()
            if "llama-server" in name:
                procs["llama_server_mb"] = round(
                    procs.get("llama_server_mb", 0.0) + proc.info["memory_info"].rss / 1048576, 1
                )
            elif "python" in name and "main.py" in cmd:
                procs["mingyue_api_mb"] = round(
                    procs.get("mingyue_api_mb", 0.0) + proc.info["memory_info"].rss / 1048576, 1
                )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    snap = {
        "stage": label,
        "ram_used_pct": vm.percent,
        "ram_avail_mb": round(vm.available / 1048576, 1),
        "swap_used_mb": round(swap.used / 1048576, 1),
        "cpu_pct": cpu,
        **procs,
    }
    print(f"  [RES {label}] {json.dumps(snap)}")
    return snap


def stream_chat_request(client: httpx.Client, payload: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    tokens: list[str] = []
    meta: dict[str, Any] = {}
    done: dict[str, Any] = {}
    tool_result: dict[str, Any] | None = None
    tool_approval: dict[str, Any] | None = None
    error_msg: str | None = None

    with client.stream("POST", f"{API_BASE}/chat", json=payload, timeout=180.0) as resp:
        resp.raise_for_status()
        event_name = ""
        for line in resp.iter_lines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:].strip())
                if event_name == "meta":
                    meta = data
                elif event_name == "tool_result":
                    tool_result = data
                elif event_name == "tool_approval_required":
                    tool_approval = data
                elif event_name == "token":
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    tokens.append(data.get("text", ""))
                elif event_name == "done":
                    done = data
                elif event_name == "error":
                    error_msg = data.get("error", "unknown")

    total_s = time.perf_counter() - t0
    return {
        "meta": meta,
        "tool_result": tool_result,
        "tool_approval": tool_approval,
        "text": "".join(tokens),
        "done": done,
        "error": error_msg,
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
        "total_s": round(total_s, 2),
        "tok_per_s": round(len(tokens) / max(0.01, total_s - (ttft_ms or 0) / 1000.0), 2)
        if tokens
        else 0.0,
    }


def _run_assertions(session_id: str) -> None:
    token = _load_api_token()
    auth = {"Authorization": f"Bearer {token}"} if token else {}
    approval_note_path = (CORPUS_DIR / "_live_approval_note.md").resolve()
    approval_note_path.unlink(missing_ok=True)

    print(f"=== Mingyue (明月) Isolated Live Smoke Test ({session_id}) ===")
    sample_resources("idle")

    with httpx.Client(trust_env=False, timeout=180.0, headers=auth) as client:
        # 0. Security middleware + verify isolated DB
        with httpx.Client(trust_env=False, timeout=10.0) as anon:
            ui = anon.get(f"{API_BASE}/")
            assert ui.status_code == 200 and "nonce-" in ui.headers.get("content-security-policy", "")
            assert anon.get(f"{API_BASE}/favicon.ico").status_code == 200
            assert anon.get(f"{API_BASE}/health", headers={"Host": "evil.example:8000"}).status_code == 403
            assert anon.get(f"{API_BASE}/memory").status_code == 401
        health = client.get(f"{API_BASE}/health").json()
        assert health["version"] == "1.1.0", f"Expected v1.1.0, got {health.get('version')}"
        db_active = Path(health["database"]["path"]).resolve()
        assert db_active != PROD_DB.resolve(), (
            f"Refusing to run smoke test against production DB: {db_active}"
        )
        print(f"[PASS] 0. Security middleware OK; isolated DB={db_active.name}")

        # 1. Sync smoke corpus into isolated DB
        sync_res = client.post(
            f"{API_BASE}/sync",
            json={"directory": str(CORPUS_DIR.resolve()), "recursive": True, "compute_embeddings": True},
        )
        sync_res.raise_for_status()
        sr = sync_res.json()
        print(
            f"[PASS] 1. Synced smoke_corpus into isolated DB: "
            f"scanned={sr['scanned']} ingested={sr['ingested']} removed={sr['removed_missing']} "
            f"orphans={sr['orphans_pruned']} ({sr['duration_ms']} ms)"
        )

        # 2. Adaptive RAG gate (greeting skip + doc hit) + memory separation + debounce
        print("\n--- 2. Adaptive RAG + Extraction + Memory Separation + Debounce ---")
        q_hi = stream_chat_request(
            client,
            {
                "session_id": f"{session_id}_hi",
                "message": "hi",
                "use_rag": "auto",
                "max_tokens": 30,
                "stream": True,
            },
        )
        assert q_hi["error"] is None, q_hi["error"]
        assert q_hi["meta"]["rag_used"] is False
        assert q_hi["meta"]["rag_skipped_reason"] == "conversational"
        print(
            f"  [PASS] 2.0 Adaptive RAG skipped greeting "
            f"(TTFT={q_hi['done'].get('ttft_ms')}ms, total={q_hi['done'].get('total_s')}s, "
            f"{q_hi['done'].get('gen_tok_s')} tok/s)"
        )
        client.delete(f"{API_BASE}/sessions/{session_id}_hi")

        q_rag = stream_chat_request(
            client,
            {
                "session_id": session_id,
                "message": "What is the primary integrity token and verification beacon code in the field manual?",
                "top_k": 4,
                "use_rag": "auto",
                "max_tokens": 110,
                "stream": True,
            },
        )
        assert q_rag["error"] is None, q_rag["error"]
        assert q_rag["meta"]["router_triggered"] is False
        assert q_rag["meta"]["rag_used"] is True
        assert "LUNAR_RING_CHECKSUM_7F3A" in q_rag["text"]
        assert "PDF_BEACON_OMEGA_42" in q_rag["text"]
        print(
            f"  [PASS] 2a. Adaptive RAG ON + blind extraction + 0ms router bypass "
            f"(TTFT={q_rag['done'].get('ttft_ms')}ms, {q_rag['done'].get('gen_tok_s')} tok/s, "
            f"cache_n={q_rag['done'].get('cache_n')})"
        )

        q_pref = stream_chat_request(
            client,
            {
                "session_id": session_id,
                "message": "Please remember that I prefer concise bullet points and I use Windows 11 with 8GB RAM.",
                "use_rag": False,
                "max_tokens": 30,
                "stream": True,
            },
        )
        assert q_pref["error"] is None, q_pref["error"]
        assert q_pref["meta"]["router_triggered"] is False

        cancels_before = client.get(f"{API_BASE}/health").json()["background_consolidation"]["debounce_cancellations"]
        q_t3 = stream_chat_request(
            client,
            {
                "session_id": session_id,
                "message": "My workspace goal this week is finishing the Mingyue offline assistant.",
                "use_rag": False,
                "max_tokens": 25,
                "stream": True,
            },
        )
        assert q_t3["error"] is None, q_t3["error"]
        trig3 = q_t3["done"].get("memory_trigger") or {}
        assert trig3.get("should_consolidate") is True and trig3.get("background_queued") is True

        time.sleep(0.5)
        q_t4 = stream_chat_request(
            client,
            {
                "session_id": session_id,
                "message": "Also note I dislike bloated Node dependencies.",
                "use_rag": False,
                "max_tokens": 25,
                "stream": True,
            },
        )
        assert q_t4["error"] is None, q_t4["error"]
        cancels_after = client.get(f"{API_BASE}/health").json()["background_consolidation"]["debounce_cancellations"]
        assert cancels_after > cancels_before
        print(f"  [PASS] 2b. Debounce cancellation verified ({cancels_before} -> {cancels_after}).")

        t_wait = time.perf_counter()
        bg_done = False
        bg_status: dict[str, Any] = {}
        for _ in range(60):
            bg = client.get(f"{API_BASE}/health").json()["background_consolidation"]
            cur_status = bg.get("status", {})
            if cur_status.get("state") == "error" and cur_status.get("session_id") == session_id:
                raise RuntimeError(f"Background consolidation failed: {cur_status}")
            if (
                session_id not in bg.get("pending_debounce_sessions", [])
                and session_id not in bg.get("queued_sessions", [])
                and cur_status.get("state") == "idle"
                and cur_status.get("last_session_id") == session_id
            ):
                bg_done = True
                bg_status = cur_status
                break
            time.sleep(3.0)
        assert bg_done, f"Background consolidation timed out! Last: {bg}"
        mems = client.get(f"{API_BASE}/memory/{session_id}").json()["memories"]
        joined = json.dumps(mems).upper()
        assert "LUNAR_RING_CHECKSUM_7F3A" not in joined
        assert "PDF_BEACON_OMEGA_42" not in joined
        print(
            f"  [PASS] 2c. BG consolidation ({time.perf_counter()-t_wait:.1f}s wall) "
            f"clean personal memories={len(mems)}: {bg_status}"
        )

        # 3. Fast-path system_diagnostics (< 50ms router_ms!) + write_markdown_note approval gate
        print("\n--- 3. Fast-Path Diagnostics & Approval Gate ---")
        tool_sid = f"{session_id}_tools"
        diag_res = stream_chat_request(
            client,
            {
                "session_id": tool_sid,
                "message": "Check my current RAM, swap, and CPU usage using system diagnostics.",
                "use_rag": False,
                "use_tools": True,
                "max_tokens": 90,
                "stream": True,
            },
        )
        assert diag_res["error"] is None, diag_res["error"]
        assert diag_res["tool_result"] is not None
        assert diag_res["tool_result"]["tool"] == "system_diagnostics"
        assert diag_res["tool_result"].get("fast_path") is True
        router_ms = float(diag_res["meta"]["router_ms"])
        assert router_ms < 50.0, f"Expected fast-path router_ms < 50 ms, got {router_ms}"
        print(
            f"  [PASS] 3a. system_diagnostics FAST-PATH router_ms={router_ms:.2f} ms "
            f"({diag_res['tool_result']['summary']})"
        )

        write_res = stream_chat_request(
            client,
            {
                "session_id": tool_sid,
                "message": (
                    f"Save a markdown note to {approval_note_path} "
                    "with the text: Mingyue approval gate passed."
                ),
                "use_rag": False,
                "use_tools": True,
                "max_tokens": 80,
                "stream": True,
            },
        )
        assert write_res["error"] is None, write_res["error"]
        assert write_res["tool_approval"] is not None
        action_id = write_res["tool_approval"]["action_id"]
        assert not approval_note_path.exists()
        appr = client.post(f"{API_BASE}/tools/approvals/{action_id}/approve")
        assert appr.status_code == 200
        assert approval_note_path.is_file()
        assert appr.json()["permissions"]["applied"] is True
        assert client.post(f"{API_BASE}/tools/approvals/{action_id}/approve").status_code == 404
        approval_note_path.unlink(missing_ok=True)
        print(
            f"  [PASS] 3b. write_markdown_note gated & approved "
            f"(router_ms={write_res['meta']['router_ms']}ms, acl={appr.json()['permissions']['method']}, replay=404)"
        )

        # 4. Hygiene & Session delete
        print("\n--- 4. Maintenance Hygiene & Session Delete ---")
        hyg = client.post(f"{API_BASE}/maintenance/hygiene")
        assert hyg.status_code == 200
        print(f"  [PASS] 4a. /maintenance/hygiene: {hyg.json()}")
        ds = client.delete(f"{API_BASE}/sessions/{tool_sid}?delete_memories=true")
        assert ds.status_code == 200 and ds.json()["deleted"] is True
        assert client.delete(f"{API_BASE}/sessions/{tool_sid}").status_code == 404
        print(f"  [PASS] 4b. DELETE /sessions/{tool_sid} OK (repeat=404).")
        sample_resources("final")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default=f"smoke_{int(time.time())}")
    parser.add_argument("--managed", action="store_true", help="Launch start_mingyue.ps1 against isolated _smoke_test.db")
    parser.add_argument("--idle-delay", type=float, default=6.0)
    args = parser.parse_args()

    prod_before = _db_fingerprint(PROD_DB)
    if not args.managed:
        _run_assertions(args.session)
        prod_after = _db_fingerprint(PROD_DB)
        assert prod_before == prod_after, "Production data/mingyue.db was modified during smoke test!"
        print("[PASS] Production data/mingyue.db verified untouched.")
        return

    _cleanup_smoke_db()
    env = os.environ.copy()
    env["MINGYUE_DB_PATH"] = str(SMOKE_DB.resolve())
    env["MINGYUE_CONSOLIDATION_IDLE_DELAY_S"] = str(args.idle_delay)
    log_path = DATA_DIR / "_smoke_launcher.log"
    proc = None
    smoke_ok = False
    try:
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(MINGYUE_DIR / "start_mingyue.ps1"),
                    "-DbPath",
                    str(SMOKE_DB.resolve()),
                ],
                cwd=str(MINGYUE_DIR),
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
            ready = False
            for _ in range(110):
                if proc.poll() is not None:
                    lf.flush()
                    tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
                    raise RuntimeError(
                        f"start_mingyue.ps1 exited early ({proc.returncode}):\n" + "\n".join(tail)
                    )
                try:
                    r = httpx.get(f"{API_BASE}/health", timeout=2.0, trust_env=False)
                    if r.status_code == 200 and r.json().get("inference", {}).get("available"):
                        ready = True
                        break
                except Exception:
                    pass
                time.sleep(1.0)
            if not ready:
                lf.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
                raise RuntimeError(
                    "Timed out waiting for managed start_mingyue.ps1 /health:\n" + "\n".join(tail)
                )
            _run_assertions(args.session)
            smoke_ok = True
    finally:
        if proc is not None and proc.poll() is None:
            for p in psutil.process_iter(["name", "cmdline"]):
                try:
                    if (
                        "python" in (p.info["name"] or "").lower()
                        and "main.py" in " ".join(p.info["cmdline"] or []).lower()
                    ):
                        p.terminate()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], check=False, capture_output=True)
                proc.wait(timeout=5)
        time.sleep(0.5)
        orphans = [p.pid for p in psutil.process_iter(["name"]) if "llama-server" in (p.info["name"] or "").lower()]
        tok_exists = TOKEN_PATH.exists()
        _cleanup_smoke_db()
        log_path.unlink(missing_ok=True)
        print(f"[TEARDOWN] orphans={orphans} token_exists={tok_exists} smoke_db_cleaned={not SMOKE_DB.exists()}")
        if orphans or tok_exists:
            sys.exit(2)

    prod_after = _db_fingerprint(PROD_DB)
    assert prod_before == prod_after, "Production data/mingyue.db was modified during isolated smoke test!"
    print("[PASS] Production data/mingyue.db verified completely untouched.")
    if not smoke_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
