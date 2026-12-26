"""Incremental folder sync and deterministic allowlisted local tools."""

from __future__ import annotations

import gc
import logging
import os
import platform
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from config import Settings
from core.inference import InferenceBackend
from core.ingestion import IngestionService
from core.security import (
    AuditLogger,
    SecurityViolationError,
    enforce_tool_allowlist,
    get_offline_env_status,
    restrict_file_permissions,
    validate_local_path,
)

logger = logging.getLogger("mingyue.tools")

_MAX_NOTE_BYTES = 1 * 1024 * 1024
_NOTE_EXTENSIONS: frozenset[str] = frozenset({".md", ".markdown", ".txt"})
_IGNORED_DIR_NAMES: frozenset[str] = frozenset(
    {".git", "__pycache__", "node_modules", ".venv", "venv", "models"}
)

_DIAG_RE = re.compile(
    r"\b(?:system\s+diagnostics?|system\s+stats?|system\s+status|hardware\s+status|"
    r"resource\s+usage|memory\s+usage|free\s+memory|available\s+memory|free\s+space|disk\s+space)\b"
    r"|\b(?:check|show|get|measure|how\s+much|what(?:'s|\s+is)|report|current|free|available)\b"
    r".{0,35}\b(?:ram|swap|cpu|disk|diagnostics?)\b",
    flags=re.IGNORECASE,
)
_WRITE_NOTE_RE = re.compile(
    r"\b(?:write|save|create|append|store)\b.{0,45}\b(?:note|markdown|file|\.md\b|\.txt\b)"
    r"|\b(?:note|markdown|\.md\b|\.txt\b)\b.{0,45}\b(?:write|save|create|append)\b",
    flags=re.IGNORECASE | re.DOTALL,
)
_READ_FILE_RE = re.compile(
    r"\b(?:read|open|inspect|cat|view|contents?\s+of|show\s+(?:me\s+)?(?:the\s+)?file)\b"
    r".{0,60}(?:file|path|script|document|notes?|source|\.[a-z0-9]{1,8}\b)"
    r"|(?:[A-Za-z]:[\\/][^\s\"'<>]+|(?:\.{1,2}[\\/]|data[\\/])[^\s\"'<>]+)",
    flags=re.IGNORECASE | re.DOTALL,
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL | re.IGNORECASE)

_TOOL_ROUTER_SYSTEM_PROMPT = (
    "Classify into JSON action: "
    "read_local_file (read/open file, fill path), "
    "write_markdown_note (save/write/append .md/.txt, fill path, content, mode), "
    "system_diagnostics (live RAM/CPU/swap/disk stats), "
    "or direct_answer (everything else). Leave unused fields empty."
)


class ToolRouteDecision(BaseModel):
    """Flat grammar-constrained routing decision emitted by the local SLM."""

    action: Literal[
        "direct_answer",
        "read_local_file",
        "system_diagnostics",
        "write_markdown_note",
    ] = "direct_answer"
    path: str = Field(default="", max_length=512)
    content: str = Field(default="", max_length=4000)
    mode: Literal["create", "append", "overwrite"] = "create"
    max_chars: int = Field(default=6000, ge=64, le=20000)
    reason: str = Field(default="", max_length=200)


def should_invoke_tool_router(message: str) -> bool:
    """Fast deterministic pre-gate keeping KV cache warm on ordinary Q&A turns."""
    text = message.strip()
    if not text:
        return False
    return bool(_DIAG_RE.search(text) or _WRITE_NOTE_RE.search(text) or _READ_FILE_RE.search(text))


def is_unambiguous_diagnostics_request(message: str) -> bool:
    """Return True when the user clearly asks for system diagnostics with no file/note intent."""
    text = message.strip()
    if not text:
        return False
    return (
        bool(_DIAG_RE.search(text))
        and not bool(_WRITE_NOTE_RE.search(text))
        and not bool(_READ_FILE_RE.search(text))
    )


def parse_tool_route_json(raw_output: str) -> ToolRouteDecision:
    """Extract and validate a ToolRouteDecision JSON object."""
    text = raw_output.strip()
    fence = _JSON_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    import json

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid tool router JSON: {exc}") from exc
    try:
        return ToolRouteDecision.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Tool router JSON failed schema validation: {exc}") from exc


_EXPLICIT_PATH_RE = re.compile(
    r"([A-Za-z]:[\\/][^\s\"'<>]+|(?:\.{1,2}[\\/]|data[\\/])[^\s\"'<>]+)"
)


def extract_explicit_path(message: str) -> str | None:
    """Extract a verbatim local path typed by the user to avoid 1.5B path typos."""
    match = _EXPLICIT_PATH_RE.search(message)
    if not match:
        return None
    return match.group(1).rstrip(".,;:!?)")


async def route_tool_intent(
    message: str,
    *,
    settings: Settings,
    inference: InferenceBackend,
) -> tuple[ToolRouteDecision, float]:
    """Run grammar-constrained tool routing only after passing the pre-gate."""
    t0 = time.perf_counter()
    raw = await inference.generate_json(
        [
            {"role": "system", "content": _TOOL_ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ],
        max_tokens=settings.tool_router_max_tokens,
        temperature=0.0,
        json_schema=ToolRouteDecision.model_json_schema(),
    )
    decision = parse_tool_route_json(raw)
    # Prefer the user's exact verbatim path over a small SLM's re-typed path string.
    if decision.action in {"read_local_file", "write_markdown_note"}:
        verbatim = extract_explicit_path(message)
        if verbatim and verbatim != decision.path:
            decision = decision.model_copy(update={"path": verbatim})
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return decision, elapsed_ms


def resolve_tool_path(raw_path: str, settings: Settings) -> str:
    """Resolve a relative tool path safely against the primary allowed root."""
    cleaned = raw_path.strip().strip('"').strip("'")
    if not cleaned:
        raise ValueError("Missing file path argument.")
    if cleaned.startswith(("\\\\", "//")):
        return cleaned  # let validate_local_path reject UNC explicitly
    candidate = Path(cleaned)
    if not candidate.is_absolute():
        primary_root = settings.allowed_ingest_roots[0]
        candidate = primary_root / candidate
    return str(candidate)


@dataclass(frozen=True, slots=True)
class PendingApproval:
    """Single-use pending confirmation record for a mutating local tool."""

    action_id: str
    session_id: str
    tool: str
    path: str
    content: str
    mode: Literal["create", "append", "overwrite"]
    content_preview: str
    byte_size: int
    created_at_iso: str
    expires_at_iso: str
    expires_at_mono: float


class ApprovalStore:
    """Thread-safe in-memory store for TTL-bounded mutating tool approvals."""

    def __init__(self, ttl_seconds: float = 300.0) -> None:
        self._ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._pending: dict[str, PendingApproval] = {}

    def _prune_expired_unlocked(self, now_mono: float) -> None:
        expired = [aid for aid, rec in self._pending.items() if rec.expires_at_mono <= now_mono]
        for aid in expired:
            del self._pending[aid]

    def create_write_note_approval(
        self,
        settings: Settings,
        *,
        session_id: str,
        path: str,
        content: str,
        mode: Literal["create", "append", "overwrite"] = "create",
        audit_logger: AuditLogger | None = None,
    ) -> PendingApproval:
        """Validate target path & size without writing, then create a single-use approval."""
        encoded = content.encode("utf-8")
        if len(encoded) > _MAX_NOTE_BYTES:
            raise SecurityViolationError(f"Note content exceeds {_MAX_NOTE_BYTES} bytes limit.")
        resolved = validate_local_path(
            path,
            allowed_roots=settings.allowed_ingest_roots,
            allowed_extensions=_NOTE_EXTENSIONS,
            must_exist=False,
        )
        now_utc = datetime.now(timezone.utc)
        now_mono = time.monotonic()
        expires_utc = now_utc + timedelta(seconds=self._ttl_seconds)
        record = PendingApproval(
            action_id=secrets.token_urlsafe(18),
            session_id=session_id,
            tool="write_markdown_note",
            path=str(resolved),
            content=content,
            mode=mode,
            content_preview=content[:400],
            byte_size=len(encoded),
            created_at_iso=now_utc.isoformat().replace("+00:00", "Z"),
            expires_at_iso=expires_utc.isoformat().replace("+00:00", "Z"),
            expires_at_mono=now_mono + self._ttl_seconds,
        )
        with self._lock:
            self._prune_expired_unlocked(now_mono)
            self._pending[record.action_id] = record
        if audit_logger:
            audit_logger.log(
                "tool_approval",
                action="tool_approval_pending",
                outcome="pending",
                details={
                    "action_id": record.action_id,
                    "session_id": session_id,
                    "tool": record.tool,
                    "path": record.path,
                    "mode": record.mode,
                    "byte_size": record.byte_size,
                },
            )
        return record

    def _pop_valid(self, action_id: str) -> PendingApproval | None:
        now_mono = time.monotonic()
        with self._lock:
            self._prune_expired_unlocked(now_mono)
            return self._pending.pop(action_id, None)

    def approve(
        self,
        action_id: str,
        *,
        settings: Settings,
        audit_logger: AuditLogger | None = None,
    ) -> dict[str, Any] | None:
        """Atomically pop, re-validate against TOCTOU/symlinks, and execute write."""
        record = self._pop_valid(action_id)
        if record is None:
            return None
        try:
            written = write_markdown_note_tool(
                settings,
                path=record.path,
                content=record.content,
                mode=record.mode,
                audit_logger=audit_logger,
            )
        except Exception as exc:
            if audit_logger:
                audit_logger.log(
                    "tool_approval",
                    action="tool_approval_failed",
                    outcome="error",
                    details={"action_id": action_id, "error": str(exc)[:240]},
                )
            raise
        if audit_logger:
            audit_logger.log(
                "tool_approval",
                action="tool_approval_approved",
                outcome="ok",
                details={
                    "action_id": action_id,
                    "session_id": record.session_id,
                    "path": written["path"],
                    "bytes_written": written["bytes_written"],
                },
            )
        return {"action_id": action_id, "status": "approved_and_executed", **written}

    def reject(
        self,
        action_id: str,
        *,
        audit_logger: AuditLogger | None = None,
    ) -> dict[str, Any] | None:
        """Atomically pop and reject a pending approval."""
        record = self._pop_valid(action_id)
        if record is None:
            return None
        if audit_logger:
            audit_logger.log(
                "tool_approval",
                action="tool_approval_rejected",
                outcome="rejected",
                details={
                    "action_id": action_id,
                    "session_id": record.session_id,
                    "path": record.path,
                },
            )
        return {"action_id": action_id, "status": "rejected", "path": record.path}

    def prune_expired(self) -> int:
        """Remove expired pending approvals and return count pruned."""
        now_mono = time.monotonic()
        with self._lock:
            before = len(self._pending)
            self._prune_expired_unlocked(now_mono)
            return before - len(self._pending)

    def list_pending(self) -> list[dict[str, Any]]:
        now_mono = time.monotonic()
        with self._lock:
            self._prune_expired_unlocked(now_mono)
            return [
                {
                    "action_id": r.action_id,
                    "session_id": r.session_id,
                    "tool": r.tool,
                    "path": r.path,
                    "mode": r.mode,
                    "byte_size": r.byte_size,
                    "content_preview": r.content_preview,
                    "expires_at": r.expires_at_iso,
                }
                for r in self._pending.values()
            ]


@dataclass(frozen=True, slots=True)
class SyncResult:
    """Summary of an incremental SHA-256-guarded folder sync."""

    roots: list[str]
    scanned: int
    ingested: int
    updated: int
    skipped_unchanged: int
    removed_missing: int
    orphans_pruned: int
    embedded_chunks: int
    errors: list[dict[str, str]] = field(default_factory=list)
    duration_ms: float = 0.0


def sync_folder(
    settings: Settings,
    ingestion: IngestionService,
    *,
    directory: str | Path | None = None,
    recursive: bool = True,
    compute_embeddings: bool = True,
    audit_logger: AuditLogger | None = None,
) -> SyncResult:
    """Incrementally ingest supported files and prune missing DB rows under allowed roots."""
    start = time.perf_counter()
    enforce_tool_allowlist(
        "sync_folder",
        audit_logger,
        details={"directory": str(directory) if directory else "allowed_roots"},
    )

    allowed_roots = [Path(r).expanduser().resolve() for r in settings.allowed_ingest_roots]
    if directory:
        candidate = Path(directory).expanduser().resolve(strict=False)
        inside = False
        for root in allowed_roots:
            try:
                candidate.relative_to(root)
                inside = True
                break
            except ValueError:
                continue
        if not inside:
            raise SecurityViolationError(
                f"Sync directory {candidate} is outside allowed ingest roots "
                f"({', '.join(str(r) for r in allowed_roots)})."
            )
        if not candidate.is_dir():
            raise FileNotFoundError(f"Sync directory not found: {candidate}")
        targets = [candidate]
    else:
        targets = [r for r in allowed_roots if r.is_dir()]

    scanned = 0
    ingested = 0
    updated = 0
    skipped = 0
    removed_missing = 0
    orphans_pruned = 0
    embedded = 0
    since_gc = 0
    errors: list[dict[str, str]] = []

    for base in targets:
        discovered_paths: set[str] = set()
        if recursive:
            walker = os.walk(base, followlinks=False)
        else:
            try:
                entries = list(os.scandir(base))
            except OSError as exc:
                errors.append({"path": str(base), "error": str(exc)})
                continue
            walker = [(str(base), [], [e.name for e in entries if e.is_file(follow_symlinks=False)])]

        for dirpath, dirnames, filenames in walker:
            dirnames[:] = [d for d in dirnames if d not in _IGNORED_DIR_NAMES]
            for name in filenames:
                fpath = Path(dirpath) / name
                if fpath.suffix.lower() not in settings.allowed_file_extensions:
                    continue
                scanned += 1
                discovered_paths.add(str(fpath.resolve(strict=False)))
                try:
                    res = ingestion.ingest_file(
                        fpath,
                        compute_embeddings=compute_embeddings,
                    )
                    if res.status == "ingested":
                        ingested += 1
                        since_gc += 1
                    elif res.status == "updated":
                        updated += 1
                        since_gc += 1
                    else:
                        skipped += 1
                    embedded += res.embedded_count
                    if since_gc >= 10 or res.total_chunks > 20:
                        gc.collect()
                        since_gc = 0
                except Exception as exc:
                    errors.append({"path": str(fpath), "error": f"{type(exc).__name__}: {exc}"})

        # Only prune recursively synced roots so non-recursive scans never drop subdir rows.
        if recursive:
            rem, orph = ingestion.prune_missing_files(base, discovered_paths)
            removed_missing += rem
            orphans_pruned += orph

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    if audit_logger:
        audit_logger.log(
            "sync",
            action="sync_folder",
            outcome="ok",
            details={
                "scanned": scanned,
                "ingested": ingested,
                "updated": updated,
                "skipped_unchanged": skipped,
                "removed_missing": removed_missing,
                "orphans_pruned": orphans_pruned,
                "errors": len(errors),
                "duration_ms": elapsed_ms,
            },
        )
    return SyncResult(
        roots=[str(t) for t in targets],
        scanned=scanned,
        ingested=ingested,
        updated=updated,
        skipped_unchanged=skipped,
        removed_missing=removed_missing,
        orphans_pruned=orphans_pruned,
        embedded_chunks=embedded,
        errors=errors,
        duration_ms=elapsed_ms,
    )


def read_local_file_tool(
    settings: Settings,
    *,
    path: str,
    max_chars: int = 8000,
    audit_logger: AuditLogger | None = None,
) -> dict[str, Any]:
    """Read a bounded excerpt from a validated local file inside allowed roots."""
    enforce_tool_allowlist("read_local_file", audit_logger, details={"path": path})
    resolved = validate_local_path(
        path,
        allowed_roots=settings.allowed_ingest_roots,
        allowed_extensions=settings.allowed_file_extensions,
        must_exist=True,
        max_bytes=settings.max_ingest_file_bytes,
    )
    cap = max(64, min(int(max_chars), 20000))
    with resolved.open("r", encoding="utf-8", errors="replace") as handle:
        content = handle.read(cap + 1)
    truncated = len(content) > cap
    return {
        "path": str(resolved),
        "content": content[:cap],
        "truncated": truncated,
        "returned_chars": min(len(content), cap),
    }


def write_markdown_note_tool(
    settings: Settings,
    *,
    path: str,
    content: str,
    mode: Literal["create", "overwrite", "append"] = "create",
    audit_logger: AuditLogger | None = None,
) -> dict[str, Any]:
    """Write a local Markdown/text note strictly inside allowed ingest roots."""
    enforce_tool_allowlist(
        "write_markdown_note",
        audit_logger,
        details={"path": path, "mode": mode},
    )
    if len(content.encode("utf-8")) > _MAX_NOTE_BYTES:
        raise SecurityViolationError(f"Note content exceeds {_MAX_NOTE_BYTES} bytes limit.")

    resolved = validate_local_path(
        path,
        allowed_roots=settings.allowed_ingest_roots,
        allowed_extensions=_NOTE_EXTENSIONS,
        must_exist=False,
    )
    resolved.parent.mkdir(parents=True, exist_ok=True)
    if mode == "create" and resolved.exists():
        raise FileExistsError(
            f"Note already exists: {resolved}. Use mode='append' or mode='overwrite'."
        )

    open_mode = "a" if mode == "append" else "w"
    with resolved.open(open_mode, encoding="utf-8") as handle:
        handle.write(content)
    perm = restrict_file_permissions(resolved)
    if audit_logger:
        audit_logger.log(
            "tool_write",
            action="write_markdown_note",
            outcome="ok",
            details={"path": str(resolved), "mode": mode, "bytes": len(content.encode("utf-8"))},
        )
    return {
        "path": str(resolved),
        "mode": mode,
        "bytes_written": len(content.encode("utf-8")),
        "permissions": perm,
    }


_PYTHON_VERSION = platform.python_version()
_OS_PLATFORM = platform.platform()
try:
    import psutil as _psutil

    # Prime CPU baseline once at import so the first diagnostics call reports live CPU%.
    _psutil.cpu_percent(interval=None)
except ImportError:
    _psutil = None  # type: ignore[assignment]


def system_diagnostics_tool(
    settings: Settings,
    *,
    audit_logger: AuditLogger | None = None,
) -> dict[str, Any]:
    """Return read-only local RAM, swap, CPU, disk, and offline guard telemetry."""
    enforce_tool_allowlist("system_diagnostics", audit_logger)
    offline = get_offline_env_status()
    diag: dict[str, Any] = {
        "python_version": _PYTHON_VERSION,
        "os": _OS_PLATFORM,
        "offline_enforced": offline["enforced"],
        "outbound_network_guard_active": offline["outbound_network_guard_active"],
        "n_ctx": settings.n_ctx,
        "inference_backend": settings.inference_backend,
    }
    if _psutil is not None:
        vm = _psutil.virtual_memory()
        swap = _psutil.swap_memory()
        disk = _psutil.disk_usage(str(settings.data_dir))
        diag.update(
            {
                "ram_total_mb": round(vm.total / 1048576, 1),
                "ram_avail_mb": round(vm.available / 1048576, 1),
                "ram_used_pct": vm.percent,
                "swap_used_mb": round(swap.used / 1048576, 1),
                "swap_total_mb": round(swap.total / 1048576, 1),
                "cpu_pct": _psutil.cpu_percent(interval=None),
                "disk_free_gb": round(disk.free / (1024**3), 2),
            }
        )
    else:
        diag["psutil_available"] = False
    return diag


TOOL_CATALOG: dict[str, dict[str, Any]] = {
    "read_local_file": {
        "description": "Read a bounded excerpt from a local file inside allowed roots.",
        "args": {"path": "str", "max_chars": "int (optional, default 8000)"},
    },
    "write_markdown_note": {
        "description": "Create, append, or overwrite a .md/.txt note inside allowed roots.",
        "args": {"path": "str", "content": "str", "mode": "create|append|overwrite"},
    },
    "sync_folder": {
        "description": "Incrementally ingest supported files under an allowed folder (SHA-256 skip).",
        "args": {"directory": "str|null", "recursive": "bool", "compute_embeddings": "bool"},
    },
    "system_diagnostics": {
        "description": "Read-only RAM, swap, CPU, disk, and offline guard telemetry.",
        "args": {},
    },
}


def execute_allowlisted_tool(
    tool_name: str,
    args: dict[str, Any],
    *,
    settings: Settings,
    ingestion: IngestionService,
    audit_logger: AuditLogger | None = None,
) -> dict[str, Any]:
    """Dispatch strictly allowlisted local tools with validated arguments."""
    if tool_name == "read_local_file":
        return read_local_file_tool(
            settings,
            path=str(args["path"]),
            max_chars=int(args.get("max_chars", 8000)),
            audit_logger=audit_logger,
        )
    if tool_name == "write_markdown_note":
        mode = str(args.get("mode", "create"))
        if mode not in {"create", "overwrite", "append"}:
            raise ValueError(f"Invalid write mode {mode!r}; expected create, append, or overwrite.")
        return write_markdown_note_tool(
            settings,
            path=str(args["path"]),
            content=str(args["content"]),
            mode=mode,  # type: ignore[arg-type]
            audit_logger=audit_logger,
        )
    if tool_name == "sync_folder":
        res = sync_folder(
            settings,
            ingestion,
            directory=args.get("directory"),
            recursive=bool(args.get("recursive", True)),
            compute_embeddings=bool(args.get("compute_embeddings", True)),
            audit_logger=audit_logger,
        )
        return {
            "roots": res.roots,
            "scanned": res.scanned,
            "ingested": res.ingested,
            "updated": res.updated,
            "skipped_unchanged": res.skipped_unchanged,
            "removed_missing": res.removed_missing,
            "orphans_pruned": res.orphans_pruned,
            "embedded_chunks": res.embedded_chunks,
            "errors": res.errors,
            "duration_ms": res.duration_ms,
        }
    if tool_name == "system_diagnostics":
        return system_diagnostics_tool(settings, audit_logger=audit_logger)

    # Delegate unknown tool names through enforce_tool_allowlist so they are audited & rejected.
    enforce_tool_allowlist(tool_name, audit_logger, details={"args_keys": list(args.keys())})
    raise ValueError(f"Tool {tool_name!r} is allowlisted but not executable via /tools/execute.")
