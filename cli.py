"""Lightweight zero-bloat terminal CLI for Mingyue (明月) over loopback HTTP/SSE."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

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


def cmd_health(client: httpx.Client, base_url: str) -> None:
    resp = client.get(f"{base_url}/health")
    resp.raise_for_status()
    data = resp.json()
    db = data["database"]
    sec = data["security"]
    emb = data["embeddings"]
    inf = data["inference"]
    print(f"Mingyue {data['version']} | status={data['status']} | bind={data['bind']}")
    print(
        f"  Security : offline_env={sec['enforced']} | socket_guard={sec['outbound_network_guard_active']}"
    )
    print(
        f"  Database : WAL={db['journal_mode']} | fts5={db['fts5_ready']} | "
        f"sqlite-vec={db['sqlite_vec_version']} | files={db['counts']['files']} "
        f"chunks={db['counts']['chunks']} vec={db['counts']['vec_chunks']} "
        f"memories={db['active_memories']}"
    )
    print(f"  Embedder : available={emb['available']} | loaded={emb['loaded']}")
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
        print(f"  - [#{m['id']} · {m['category']}] {m['memory_key']}: {m['content']} (conf={m['confidence']})")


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


def cmd_chat(
    client: httpx.Client,
    base_url: str,
    session_id: str,
    message: str,
    *,
    top_k: int = 5,
    use_rag: bool = True,
    use_tools: bool = True,
) -> None:
    payload = {
        "session_id": session_id,
        "message": message,
        "top_k": top_k,
        "use_rag": use_rag,
        "use_tools": use_tools,
        "stream": True,
    }
    meta: dict[str, Any] = {}
    done: dict[str, Any] = {}
    pending_approval: dict[str, Any] | None = None
    with client.stream("POST", f"{base_url}/chat", json=payload, timeout=180.0) as resp:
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
                    detail = data.get("summary") or data.get("error") or data.get("status")
                    print(f"  [tool · {data.get('tool')} ({data.get('router_ms', 0)}ms)] {detail}")
                elif event_name == "tool_approval_required":
                    pending_approval = data
                elif event_name == "token":
                    sys.stdout.write(data.get("text", ""))
                    sys.stdout.flush()
                elif event_name == "error":
                    print(f"\n[ERROR] {data.get('error')}")
                    return
                elif event_name == "done":
                    done = data
    print()
    if pending_approval is not None:
        _handle_cli_approval(client, base_url, pending_approval)
    sources = meta.get("sources") or []
    tok = meta.get("tokens") or {}
    if sources:
        labels = [
            f"{s['file_path'].split('\\')[-1].split('/')[-1]}"
            + (f"#p{s['page_number']}" if s.get("page_number") else "")
            for s in sources
        ]
        print(f"  [sources · {meta.get('retrieval_mode')}] " + ", ".join(labels))
    trig = done.get("memory_trigger") or {}
    hint = " | /consolidate recommended" if trig.get("should_consolidate") else ""
    if tok:
        r_info = f" router={meta.get('router_ms')}ms" if meta.get("router_triggered") else ""
        print(
            f"  [tokens: prompt={tok.get('total_prompt')} "
            f"ctx={tok.get('retrieved')} mem={tok.get('memory')} "
            f"hist={tok.get('history')} headroom={tok.get('generation_headroom')}{r_info}{hint}]"
        )


def repl(client: httpx.Client, base_url: str, session_id: str) -> None:
    print("Mingyue (明月) CLI — 100% offline loopback session.")
    print(
        "Commands: /ingest <path>, /sync [dir], /sessions, /session <id>, "
        "/session delete <id> [--memories], /memory, /memory delete <id>, "
        "/consolidate [--force], /hygiene, /health, /tools, /tool <name> <json>, /exit\n"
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
            cmd_chat(client, base_url, session_id, line)
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Mingyue (明月) local loopback CLI")
    parser.add_argument("--url", default=DEFAULT_API_URL, help="Loopback server URL")
    parser.add_argument("--session", default="default", help="Session ID")
    parser.add_argument("--ask", help="Send a single chat prompt and exit")
    parser.add_argument("--ingest", help="Ingest a local file and exit")
    parser.add_argument("--sync", nargs="?", const="", help="Incrementally sync a folder and exit")
    parser.add_argument("--memory", action="store_true", help="Show active memories and exit")
    parser.add_argument("--delete-memory", type=int, help="Delete memory item by integer ID")
    parser.add_argument("--sessions", action="store_true", help="List saved sessions and exit")
    parser.add_argument("--delete-session", help="Delete a session by ID and exit")
    parser.add_argument("--delete-memories", action="store_true", help="Also delete session memories when using --delete-session")
    parser.add_argument("--hygiene", action="store_true", help="Run DB maintenance hygiene and exit")
    parser.add_argument("--consolidate", action="store_true", help="Trigger memory consolidation")
    parser.add_argument("--force", action="store_true", help="Force consolidation bypass")
    parser.add_argument("--health", action="store_true", help="Print server health and exit")
    args = parser.parse_args()

    base_url = _assert_loopback(args.url)
    token = _load_api_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.Client(trust_env=False, timeout=180.0, headers=headers) as client:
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
            cmd_delete_session(
                client,
                base_url,
                args.delete_session,
                delete_memories=args.delete_memories,
            )
        elif args.hygiene:
            cmd_hygiene(client, base_url)
        elif args.consolidate:
            cmd_consolidate(client, base_url, args.session, args.force)
        elif args.ask:
            cmd_chat(client, base_url, args.session, args.ask)
        else:
            repl(client, base_url, args.session)


if __name__ == "__main__":
    main()
