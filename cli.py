"""Lightweight zero-bloat terminal CLI for Mingyue (明月) v1.1.0 over loopback HTTP/SSE."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

# Force UTF-8 on Windows PowerShell/CMD so 明月 and Unicode render cleanly.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_TOKEN_PATH = Path(__file__).resolve().parent / "data" / ".session_token"


def _load_api_token() -> str | None:
    env_tok = os.environ.get("MINGYUE_API_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if DEFAULT_TOKEN_PATH.is_file():
        tok = DEFAULT_TOKEN_PATH.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    return None


def _assert_loopback(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
        "127.0.0.1",
        "localhost",
        "::1",
    }:
        raise SystemExit(
            f"Refusing non-loopback API URL {url!r}. Mingyue CLI only connects locally."
        )
    return url.rstrip("/")


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _check_server_reachable(client: httpx.Client, base_url: str) -> bool:
    try:
        r = client.get(f"{base_url}/health", timeout=2.0)
        return r.status_code == 200
    except httpx.HTTPError:
        return False


def cmd_health(client: httpx.Client, base_url: str) -> None:
    resp = client.get(f"{base_url}/health")
    resp.raise_for_status()
    data = resp.json()
    db = data["database"]
    sec = data["security"]
    emb = data["embeddings"]
    inf = data["inference"]
    tb = data.get("token_budgets", {})
    print(
        f"Mingyue v{data['version']} | profile={tb.get('profile', 'eco')} "
        f"| status={data['status']} | bind={data['bind']} | n_ctx={tb.get('n_ctx')}"
    )
    print(
        f"  Security : offline_env={sec['enforced']} | socket_guard={sec['outbound_network_guard_active']}"
    )
    print(
        f"  Database : WAL={db['journal_mode']} | fts5={db['fts5_ready']} | "
        f"sqlite-vec={db['sqlite_vec_version']} | files={db['counts']['files']} "
        f"chunks={db['counts']['chunks']} vec={db['counts']['vec_chunks']} "
        f"memories={db['active_memories']}"
    )
    print(
        f"  Embedder : available={emb['available']} | loaded={emb['loaded']} "
        f"| idle_unloads={emb.get('idle_unloads', 0)}"
    )
    print(
        f"  LLM      : backend={inf.get('backend')} | available={inf.get('available')} | "
        f"model={inf.get('configured_model')}"
    )


def cmd_ingest(client: httpx.Client, base_url: str, path: str) -> None:
    resp = client.post(
        f"{base_url}/ingest",
        json={"path": path, "compute_embeddings": True},
        timeout=120.0,
    )
    if resp.status_code >= 400:
        print(f"[ERROR {resp.status_code}] {resp.text}")
        return
    d = resp.json()
    print(
        f"[{d['status']}] {d['path']} | chunks={d['total_chunks']} "
        f"new={len(d['new_chunk_ids'])} reused={len(d['reused_chunk_ids'])} "
        f"embedded={d['embedded_count']} ({d['duration_ms']} ms)"
    )


def cmd_sync(client: httpx.Client, base_url: str, directory: str | None) -> None:
    payload: dict[str, Any] = {"recursive": True, "compute_embeddings": True}
    if directory:
        payload["directory"] = directory
    resp = client.post(f"{base_url}/sync", json=payload, timeout=300.0)
    if resp.status_code >= 400:
        print(f"[ERROR {resp.status_code}] {resp.text}")
        return
    d = resp.json()
    print(
        f"[sync] scanned={d['scanned']} ingested={d['ingested']} updated={d['updated']} "
        f"skipped={d['skipped_unchanged']} removed={d.get('removed_missing', 0)} "
        f"orphans={d.get('orphans_pruned', 0)} errors={len(d['errors'])} ({d['duration_ms']} ms)"
    )
    for err in d.get("errors", []):
        print(f"  ! {err['path']}: {err['error']}")


def cmd_memory(client: httpx.Client, base_url: str, session_id: str) -> None:
    resp = client.get(f"{base_url}/memory/{session_id}")
    resp.raise_for_status()
    d = resp.json()
    sess = d["session"]
    trig = d["pending_trigger"]
    print(
        f"Session '{session_id}' | pending_turns={trig['pending_turns']} "
        f"pending_tokens={trig['pending_tokens']} should_consolidate={trig['should_consolidate']}"
    )
    if sess.get("rolling_summary"):
        print(f"  Summary: {sess['rolling_summary']}")
    mems = d.get("memories", [])
    if not mems:
        print("  (no active durable memories yet)")
        return
    for m in mems:
        print(
            f"  - [#{m['id']} · {m['category']}] {m['memory_key']}: "
            f"{m['content']} (conf={m['confidence']})"
        )


def cmd_delete_memory(client: httpx.Client, base_url: str, memory_id: int) -> None:
    resp = client.delete(f"{base_url}/memory/{memory_id}")
    if resp.status_code >= 400:
        print(f"[ERROR {resp.status_code}] {resp.text}")
        return
    print(f"[deleted] memory #{memory_id}")


def cmd_sessions(client: httpx.Client, base_url: str) -> None:
    resp = client.get(f"{base_url}/sessions")
    resp.raise_for_status()
    d = resp.json()
    if not d["sessions"]:
        print("(no saved sessions yet)")
        return
    for s in d["sessions"]:
        summary = f" | {s['rolling_summary']}" if s["rolling_summary"] else ""
        print(f"  - {s['session_id']} ({s['turn_count']} turns, last={s['last_active_at']}){summary}")


def cmd_delete_session(
    client: httpx.Client,
    base_url: str,
    session_id: str,
    *,
    delete_memories: bool = False,
) -> None:
    resp = client.delete(
        f"{base_url}/sessions/{session_id}",
        params={"delete_memories": str(delete_memories).lower()},
    )
    if resp.status_code >= 400:
        print(f"[ERROR {resp.status_code}] {resp.text}")
        return
    d = resp.json()
    print(
        f"[deleted session] {d['session_id']} | turns={d['turns_deleted']} "
        f"state={d['session_state_deleted']} memories={d['memories_deleted']}"
    )


def cmd_hygiene(client: httpx.Client, base_url: str) -> None:
    resp = client.post(f"{base_url}/maintenance/hygiene", timeout=60.0)
    if resp.status_code >= 400:
        print(f"[ERROR {resp.status_code}] {resp.text}")
        return
    d = resp.json()
    print(
        f"[hygiene] db={d['db_size_mb']} MB | wal_ckpt={d['wal_checkpoint']} | "
        f"orphans={d['orphans_pruned']} stray_vec_chunks={d['stray_vec_chunks_pruned']} "
        f"stray_vec_mems={d['stray_vec_memories_pruned']} "
        f"expired_approvals={d['expired_approvals_pruned']}"
    )
    print(f"  counts={d['counts']}")


def cmd_consolidate(client: httpx.Client, base_url: str, session_id: str, force: bool) -> None:
    resp = client.post(
        f"{base_url}/memory/consolidate",
        json={"session_id": session_id, "force": force},
        timeout=120.0,
    )
    if resp.status_code >= 400:
        print(f"[ERROR {resp.status_code}] {resp.text}")
        return
    d = resp.json()
    print(
        f"[consolidate] triggered={d['triggered']} reason={d['reason']} "
        f"turns={d['processed_turns']} inserted={d['inserted_count']} "
        f"superseded={d['superseded_count']} dedup={d['deduplicated_count']} "
        f"invalidated={d['invalidated_count']} mode={d['dedup_mode']}"
    )
    if d.get("rolling_summary"):
        print(f"  Summary: {d['rolling_summary']}")
    for warn in d.get("warnings", []):
        print(f"  ! {warn}")


def cmd_tool(client: httpx.Client, base_url: str, tool_name: str, raw_args: str) -> None:
    args = json.loads(raw_args) if raw_args.strip() else {}
    resp = client.post(
        f"{base_url}/tools/execute",
        json={"tool": tool_name, "args": args},
        timeout=120.0,
    )
    if resp.status_code >= 400:
        print(f"[ERROR {resp.status_code}] {resp.text}")
        return
    _print_json(resp.json())


def _handle_cli_approval(
    client: httpx.Client,
    base_url: str,
    approval: dict[str, Any],
) -> None:
    print(f"\n[APPROVAL REQUIRED] {approval['tool']} ({approval['mode']}, {approval['byte_size']} bytes)")
    print(f"  Path   : {approval['path']}")
    print(f"  Preview: {approval['content_preview'][:240]!r}")
    try:
        answer = input("  Approve writing this file? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        answer = "n"
    endpoint = "approve" if answer in {"y", "yes"} else "reject"
    resp = client.post(
        f"{base_url}/tools/approvals/{approval['action_id']}/{endpoint}",
        timeout=30.0,
    )
    if resp.status_code >= 400:
        print(f"  [ERROR {resp.status_code}] {resp.text}")
        return
    print(f"  [{endpoint}d] {resp.json()}")


class _StatusLine:
    """Single-line live spinner/phase indicator cleared cleanly on first token."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._label = "Thinking"
        self._t0 = time.perf_counter()
        self._active = False
        self._thread: threading.Thread | None = None
        self._is_tty = sys.stdout.isatty()

    def start(self, label: str = "Searching docs") -> None:
        if not self._is_tty:
            return
        self._label = label
        self._t0 = time.perf_counter()
        self._active = True
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def set_label(self, label: str) -> None:
        self._label = label

    def _loop(self) -> None:
        while not self._stop.is_set():
            elapsed = time.perf_counter() - self._t0
            sys.stdout.write(f"\r\x1b[K\x1b[2m[{self._label} {elapsed:.1f}s...]\x1b[0m")
            sys.stdout.flush()
            self._stop.wait(0.2)

    def clear(self) -> None:
        if not self._active:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        self._active = False
        if self._is_tty:
            sys.stdout.write("\r\x1b[K")
            sys.stdout.flush()


def cmd_chat(
    client: httpx.Client,
    base_url: str,
    session_id: str,
    message: str,
    *,
    top_k: int | None = None,
    use_rag: str = "auto",
    concise: bool = True,
    use_tools: bool = True,
) -> None:
    payload: dict[str, Any] = {
        "session_id": session_id,
        "message": message,
        "use_rag": use_rag,
        "concise": concise,
        "use_tools": use_tools,
        "stream": True,
    }
    if top_k is not None:
        payload["top_k"] = top_k

    meta: dict[str, Any] = {}
    done: dict[str, Any] = {}
    pending_approval: dict[str, Any] | None = None
    status = _StatusLine()
    first_token = False
    t_start = time.perf_counter()
    ttft_ms: float | None = None
    token_chunks = 0

    try:
        status.start("Searching docs" if use_rag != "off" else "Thinking")
        with client.stream("POST", f"{base_url}/chat", json=payload, timeout=180.0) as resp:
            if resp.status_code >= 400:
                status.clear()
                print(f"[ERROR {resp.status_code}] {resp.read().decode('utf-8', errors='replace')}")
                return
            event_name = ""
            for line in resp.iter_lines():
                if line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    data = json.loads(line[5:].strip())
                    if event_name == "meta":
                        meta = data
                        status.set_label("Thinking")
                    elif event_name == "tool_result":
                        status.clear()
                        detail = data.get("summary") or data.get("error") or data.get("status")
                        fp = " fast" if data.get("fast_path") else ""
                        print(f"\x1b[2m  [tool · {data.get('tool')}{fp} ({data.get('router_ms', 0)}ms)] {detail}\x1b[0m")
                        status.start("Thinking")
                    elif event_name == "tool_approval_required":
                        pending_approval = data
                    elif event_name == "token":
                        if not first_token:
                            status.clear()
                            first_token = True
                            ttft_ms = (time.perf_counter() - t_start) * 1000.0
                        token_chunks += 1
                        sys.stdout.write(data.get("text", ""))
                        sys.stdout.flush()
                    elif event_name == "error":
                        status.clear()
                        print(f"\n[ERROR] {data.get('error')}")
                        return
                    elif event_name == "done":
                        done = data
    except KeyboardInterrupt:
        status.clear()
        print("\n[Cancelled]")
        return
    finally:
        status.clear()

    print()
    if pending_approval is not None:
        _handle_cli_approval(client, base_url, pending_approval)
    sources = meta.get("sources") or []
    if sources:
        labels = [
            f"{s['file_path'].split('\\')[-1].split('/')[-1]}"
            + (f"#p{s['page_number']}" if s.get("page_number") else "")
            for s in sources
        ]
        print(f"\x1b[2m  [sources] {', '.join(labels)}\x1b[0m")

    total_s = done.get("total_s")
    if total_s is None:
        total_s = round(time.perf_counter() - t_start, 2)
    eff_ttft_s = round(((done.get("ttft_ms") if done.get("ttft_ms") is not None else ttft_ms) or 0.0) / 1000.0, 2)
    tok_s = done.get("gen_tok_s") or 0.0
    tok_n = done.get("tokens_generated") or token_chunks
    rag_flag = "on" if meta.get("rag_used") else "off"
    cache_tag = " · cache" if done.get("cache_hit_hint") else ""
    trig = done.get("memory_trigger") or {}
    hint = " · /consolidate ready" if trig.get("should_consolidate") else ""
    print(
        f"\x1b[2m  TTFT {eff_ttft_s:.2f}s · {tok_s:.1f} tok/s · {total_s:.1f}s total "
        f"· RAG: {rag_flag} · {tok_n} tok{cache_tag}{hint}\x1b[0m"
    )


def repl(client: httpx.Client, base_url: str, session_id: str) -> None:
    rag_mode = "auto"
    concise_mode = True
    tools_mode = True
    print("Mingyue (明月) v1.1.0 CLI — 100% offline loopback session.")
    print(
        "Commands: /rag auto|on|off, /concise on|off, /tools on|off, /stats, "
        "/ingest <path>, /sync [dir], /sessions, /session <id>, /session delete <id>, "
        "/memory, /memory delete <id>, /consolidate [--force], /hygiene, /health, /exit\n"
    )
    while True:
        try:
            line = input(f"({session_id}) > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in {"/exit", "/quit"}:
            break
        if line == "/health":
            cmd_health(client, base_url)
        elif line == "/stats":
            print(f"  rag={rag_mode} | concise={'on' if concise_mode else 'off'} | tools={'on' if tools_mode else 'off'} | session={session_id}")
            cmd_health(client, base_url)
        elif line.startswith("/rag "):
            val = line[5:].strip().lower()
            if val in {"auto", "on", "off"}:
                rag_mode = val
                print(f"  RAG mode set to: {rag_mode}")
            else:
                print("  Usage: /rag auto|on|off")
        elif line.startswith("/concise "):
            val = line[9:].strip().lower()
            if val in {"on", "off"}:
                concise_mode = val == "on"
                print(f"  Concise mode: {'on' if concise_mode else 'off'}")
            else:
                print("  Usage: /concise on|off")
        elif line.startswith("/tools "):
            val = line[7:].strip().lower()
            if val in {"on", "off"}:
                tools_mode = val == "on"
                print(f"  Tools: {'on' if tools_mode else 'off'}")
            else:
                print("  Usage: /tools on|off")
        elif line.startswith("/ingest "):
            cmd_ingest(client, base_url, line[8:].strip().strip('"'))
        elif line == "/sync" or line.startswith("/sync "):
            target = line[5:].strip().strip('"') or None
            cmd_sync(client, base_url, target)
        elif line == "/hygiene":
            cmd_hygiene(client, base_url)
        elif line == "/sessions":
            cmd_sessions(client, base_url)
        elif line.startswith("/session delete "):
            raw = line[len("/session delete ") :].strip()
            parts = raw.split()
            if parts:
                del_mem = "--memories" in parts[1:]
                cmd_delete_session(client, base_url, parts[0], delete_memories=del_mem)
                if parts[0] == session_id:
                    session_id = "default"
            else:
                print("Usage: /session delete <session_id> [--memories]")
        elif line.startswith("/memory delete "):
            raw_id = line[len("/memory delete ") :].strip()
            if raw_id.isdigit():
                cmd_delete_memory(client, base_url, int(raw_id))
            else:
                print("Usage: /memory delete <integer_id>")
        elif line == "/memory":
            cmd_memory(client, base_url, session_id)
        elif line.startswith("/consolidate"):
            force = "--force" in line
            cmd_consolidate(client, base_url, session_id, force)
        elif line == "/tools":
            resp = client.get(f"{base_url}/tools")
            _print_json(resp.json())
        elif line.startswith("/tool "):
            parts = line[6:].strip().split(" ", 1)
            cmd_tool(client, base_url, parts[0], parts[1] if len(parts) > 1 else "{}")
        elif line.startswith("/session "):
            session_id = line[9:].strip() or "default"
            print(f"Switched session to '{session_id}'.")
        else:
            cmd_chat(
                client,
                base_url,
                session_id,
                line,
                use_rag=rag_mode,
                concise=concise_mode,
                use_tools=tools_mode,
            )
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Mingyue (明月) local loopback CLI")
    parser.add_argument("--url", default=DEFAULT_API_URL, help="Loopback server URL")
    parser.add_argument("--session", default="default", help="Session ID")
    parser.add_argument("--ask", help="Send a single chat prompt and exit")
    parser.add_argument("--rag", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--no-concise", action="store_true")
    parser.add_argument("--ingest", help="Ingest a local file and exit")
    parser.add_argument("--sync", nargs="?", const="", help="Incrementally sync a folder and exit")
    parser.add_argument("--memory", action="store_true", help="Show active memories and exit")
    parser.add_argument("--delete-memory", type=int, help="Delete memory item by integer ID")
    parser.add_argument("--sessions", action="store_true", help="List saved sessions and exit")
    parser.add_argument("--delete-session", help="Delete a session by ID and exit")
    parser.add_argument("--delete-memories", action="store_true")
    parser.add_argument("--hygiene", action="store_true", help="Run DB maintenance hygiene and exit")
    parser.add_argument("--consolidate", action="store_true", help="Trigger memory consolidation")
    parser.add_argument("--force", action="store_true", help="Force consolidation bypass")
    parser.add_argument("--health", action="store_true", help="Print server health and exit")
    args = parser.parse_args()

    base_url = _assert_loopback(args.url)
    token = _load_api_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.Client(trust_env=False, timeout=180.0, headers=headers) as client:
        if not _check_server_reachable(client, base_url):
            raise SystemExit(
                f"Cannot reach Mingyue at {base_url}.\n"
                "Start the local stack first in another PowerShell window:\n"
                "  .\\start_mingyue.ps1"
            )
        if args.health:
            cmd_health(client, base_url)
        elif args.ingest:
            cmd_ingest(client, base_url, args.ingest)
        elif args.sync is not None:
            cmd_sync(client, base_url, args.sync or None)
        elif args.memory:
            cmd_memory(client, base_url, args.session)
        elif args.delete_memory is not None:
            cmd_delete_memory(client, base_url, args.delete_memory)
        elif args.sessions:
            cmd_sessions(client, base_url)
        elif args.delete_session:
            cmd_delete_session(client, base_url, args.delete_session, delete_memories=args.delete_memories)
        elif args.hygiene:
            cmd_hygiene(client, base_url)
        elif args.consolidate:
            cmd_consolidate(client, base_url, args.session, args.force)
        elif args.ask:
            cmd_chat(
                client,
                base_url,
                args.session,
                args.ask,
                use_rag=args.rag,
                concise=not args.no_concise,
            )
        else:
            repl(client, base_url, args.session)


if __name__ == "__main__":
    main()
