"""Mingyue (明月) — Offline local AI agent FastAPI server (bound strictly to 127.0.0.1)."""

from __future__ import annotations

import config  # noqa: F401  # Enforce offline env vars before any other imports.

import asyncio
import json
import logging
import secrets
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from config import Settings, get_settings
from core.database import Database
from core.embeddings import EmbeddingService, RerankerService
from core.inference import (
    InferenceBackend,
    InferenceUnavailableError,
    PromptBudgeter,
    create_inference_backend,
)
from core.ingestion import IngestionService
from core.memory import MemoryManager
from core.retrieval import (
    HybridRetriever,
    RetrievedChunk,
    has_relevant_hits,
    pack_context_chunks,
    should_use_rag_auto,
)
from core.tools import (
    TOOL_CATALOG,
    ApprovalStore,
    execute_allowlisted_tool,
    is_unambiguous_diagnostics_request,
    read_local_file_tool,
    resolve_tool_path,
    route_tool_intent,
    should_invoke_tool_router,
    sync_folder,
    system_diagnostics_tool,
)
from core.security import (
    ALLOWED_TOOLS,
    AuditLogger,
    SecurityViolationError,
    enforce_offline_environment,
    enforce_tool_allowlist,
    get_offline_env_status,
    install_outbound_network_guard,
    restrict_file_permissions,
    validate_loopback_host,
    verify_model_checksum,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("mingyue.api")


@dataclass
class AppRuntime:
    """Process-local service container attached to FastAPI app.state."""

    settings: Settings
    audit: AuditLogger
    database: Database
    embeddings: EmbeddingService
    reranker: RerankerService
    ingestion: IngestionService
    retriever: HybridRetriever
    inference: InferenceBackend
    budgeter: PromptBudgeter
    memory: MemoryManager
    api_token: str | None = None
    token_ephemeral: bool = False
    approvals: ApprovalStore = field(default_factory=ApprovalStore)
    consolidation_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    inference_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    chat_idle_event: asyncio.Event = field(default_factory=asyncio.Event)
    active_chats: int = 0
    bg_queue: asyncio.Queue[str] | None = None
    bg_queued_sessions: set[str] = field(default_factory=set)
    bg_debounce_tasks: dict[str, asyncio.Task[None]] = field(default_factory=dict)
    bg_debounce_cancellations: int = 0
    bg_deferred_low_ram_count: int = 0
    bg_deferral_streak: dict[str, int] = field(default_factory=dict)
    bg_worker_task: asyncio.Task[None] | None = None
    embedder_reaper_task: asyncio.Task[None] | None = None
    bg_status: dict[str, Any] = field(default_factory=dict)


class IngestRequest(BaseModel):
    path: str = Field(..., min_length=1, max_length=1024, description="Local file path inside allowed roots.")
    compute_embeddings: bool = Field(
        default=True,
        description="Generate ONNX INT8 embeddings immediately when the local model is present.",
    )


class IngestResponse(BaseModel):
    file_id: int
    path: str
    file_hash: str
    status: str
    total_chunks: int
    new_chunk_ids: list[int]
    reused_chunk_ids: list[int]
    orphaned_chunks_removed: int
    embedded_count: int
    duration_ms: float


class ChatRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=8000)
    top_k: int | None = Field(default=None, ge=0, le=20)
    use_rag: Literal["auto", "on", "off"] | bool = Field(default="auto")
    concise: bool = Field(default=True)
    use_tools: bool = Field(default=True)
    use_reranker: bool = Field(default=True)
    stream: bool = Field(default=True)
    max_tokens: int | None = Field(default=None, ge=16, le=2048)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class MemoryConsolidateRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=128)
    force: bool = Field(
        default=False,
        description="Bypass zero-LLM turn/token thresholds and consolidate immediately.",
    )


class SyncRequest(BaseModel):
    directory: str | None = Field(
        default=None,
        description="Optional subdirectory inside allowed ingest roots; defaults to all allowed roots.",
    )
    recursive: bool = Field(default=True)
    compute_embeddings: bool = Field(default=True)


class ToolExecuteRequest(BaseModel):
    tool: str = Field(..., min_length=1, max_length=64)
    args: dict[str, Any] = Field(default_factory=dict)


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {data}\n\n"


def _serialize_chunk_meta(chunk: RetrievedChunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "file_path": chunk.file_path,
        "heading": chunk.heading,
        "page_number": chunk.page_number,
        "rrf_score": round(chunk.rrf_score, 6),
        "final_score": round(chunk.final_score, 6),
        "bm25_rank": chunk.bm25_rank,
        "vec_rank": chunk.vec_rank,
        "vec_similarity": round(chunk.vec_similarity, 4)
        if chunk.vec_similarity is not None
        else None,
        "rerank_score": round(chunk.rerank_score, 4)
        if chunk.rerank_score is not None
        else None,
    }


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the Mingyue FastAPI application."""
    cfg = settings or get_settings()
    validate_loopback_host(cfg.host)

    def _build_allowed_hosts_and_origins(cfg: Settings) -> tuple[frozenset[str], frozenset[str]]:
        p = cfg.port
        hosts = frozenset(
            {
                f"127.0.0.1:{p}",
                f"localhost:{p}",
                f"[::1]:{p}",
                "127.0.0.1",
                "localhost",
                "[::1]",
            }
        )
        origins = frozenset(
            {
                f"http://127.0.0.1:{p}",
                f"http://localhost:{p}",
                f"http://[::1]:{p}",
            }
        )
        return hosts, origins

    allowed_hosts, allowed_origins = _build_allowed_hosts_and_origins(cfg)

    def _get_available_ram_mb() -> float | None:
        try:
            import psutil

            return float(psutil.virtual_memory().available) / 1048576.0
        except ImportError:
            return None

    async def _background_consolidation_worker(rt: AppRuntime) -> None:
        assert rt.bg_queue is not None
        max_deferrals = 5
        while True:
            session_id = await rt.bg_queue.get()
            should_reschedule = False
            try:
                # Prioritize live chat streams: wait until no chat request is active.
                while rt.active_chats > 0:
                    await rt.chat_idle_event.wait()
                    await asyncio.sleep(0.05)

                # Low-RAM deferral guard: avoid stalling llama-server.exe under heavy paging.
                min_free_mb = rt.settings.consolidation_min_free_ram_mb
                if min_free_mb > 0:
                    avail_mb = _get_available_ram_mb()
                    streak = rt.bg_deferral_streak.get(session_id, 0)
                    if avail_mb is not None and avail_mb < min_free_mb and streak < max_deferrals:
                        rt.bg_deferred_low_ram_count += 1
                        rt.bg_deferral_streak[session_id] = streak + 1
                        rt.bg_status = {
                            "state": "deferred_low_ram",
                            "session_id": session_id,
                            "avail_mb": round(avail_mb, 1),
                            "threshold_mb": min_free_mb,
                            "streak": streak + 1,
                        }
                        rt.audit.log(
                            "memory",
                            action="consolidation_deferred_low_ram",
                            outcome="deferred",
                            details={
                                "session_id": session_id,
                                "avail_mb": round(avail_mb, 1),
                                "threshold_mb": min_free_mb,
                                "streak": streak + 1,
                            },
                        )
                        logger.warning(
                            "Deferring background consolidation for %s (free RAM %.1f MB < %d MB, attempt %d/%d).",
                            session_id,
                            avail_mb,
                            min_free_mb,
                            streak + 1,
                            max_deferrals,
                        )
                        should_reschedule = True
                        continue
                    rt.bg_deferral_streak.pop(session_id, None)

                if rt.consolidation_lock.locked():
                    continue
                async with rt.consolidation_lock:
                    async with rt.inference_lock:
                        if rt.active_chats > 0:
                            should_reschedule = True
                            continue
                        rt.bg_status = {"state": "running", "session_id": session_id}
                        result = await rt.memory.consolidate(session_id, force=False)
                        rt.bg_status = {
                            "state": "idle",
                            "last_session_id": session_id,
                            "triggered": result.triggered,
                            "reason": result.reason,
                            "inserted_count": result.inserted_count,
                            "invalidated_count": result.invalidated_count,
                            "superseded_count": result.superseded_count,
                        }
                        if result.triggered:
                            logger.info(
                                "Background consolidation complete for %s "
                                "(reason=%s, +%d, invalidated=%d, superseded=%d).",
                                session_id,
                                result.reason,
                                result.inserted_count,
                                result.invalidated_count,
                                result.superseded_count,
                            )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                rt.bg_status = {
                    "state": "error",
                    "session_id": session_id,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                logger.warning("Background consolidation failed for %s: %s", session_id, exc)
                rt.audit.log(
                    "memory",
                    action="bg_consolidate",
                    outcome="error",
                    details={"session_id": session_id, "error": str(exc)[:240]},
                )
            finally:
                rt.bg_queued_sessions.discard(session_id)
                rt.bg_queue.task_done()
                if should_reschedule:
                    _schedule_bg_consolidation(rt, session_id)

    def _cancel_debounce(rt: AppRuntime, session_id: str) -> bool:
        pending = rt.bg_debounce_tasks.pop(session_id, None)
        if pending is not None and not pending.done():
            pending.cancel()
            rt.bg_debounce_cancellations += 1
            return True
        return False

    def _schedule_bg_consolidation(rt: AppRuntime, session_id: str) -> bool:
        if not rt.settings.auto_background_consolidation or rt.bg_queue is None:
            return False
        _cancel_debounce(rt, session_id)
        delay = rt.settings.consolidation_idle_delay_s

        async def _delayed_enqueue() -> None:
            try:
                if delay > 0:
                    await asyncio.sleep(delay)
                if rt.bg_queue is None:
                    return
                if session_id not in rt.bg_queued_sessions:
                    rt.bg_queued_sessions.add(session_id)
                    rt.bg_queue.put_nowait(session_id)
            except asyncio.CancelledError:
                raise
            finally:
                if rt.bg_debounce_tasks.get(session_id) is asyncio.current_task():
                    rt.bg_debounce_tasks.pop(session_id, None)

        rt.bg_debounce_tasks[session_id] = asyncio.create_task(_delayed_enqueue())
        return True

    async def _embedder_idle_reaper(rt: AppRuntime) -> None:
        while True:
            await asyncio.sleep(15.0)
            if rt.settings.embedder_idle_unload_s > 0:
                await asyncio.to_thread(rt.embeddings.unload_if_idle)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        enforce_offline_environment()
        if cfg.strict_offline_network_guard:
            install_outbound_network_guard()

        cfg.ensure_directories()
        restrict_file_permissions(cfg.data_dir)

        audit = AuditLogger(cfg.audit_log_path, max_bytes=cfg.audit_log_max_bytes)
        database = Database(cfg, audit_logger=audit)
        database.initialize()

        # Verify local GGUF integrity against pinned SHA-256 checksum if configured.
        gguf_path = cfg.llm_gguf_path
        gguf_hash = cfg.model_checksums.get(gguf_path.name)
        if gguf_hash and gguf_path.is_file():
            try:
                await asyncio.to_thread(verify_model_checksum, gguf_path, gguf_hash)
                logger.info("Verified SHA-256 checksum for %s.", gguf_path.name)
            except SecurityViolationError as exc:
                audit.log("security", action="gguf_checksum", outcome="failed", details={"error": str(exc)})
                raise

        token_ephemeral = False
        api_token = cfg.api_token
        if cfg.require_api_token and not api_token:
            api_token = secrets.token_urlsafe(32)
            token_ephemeral = True
            cfg.session_token_path.parent.mkdir(parents=True, exist_ok=True)
            cfg.session_token_path.write_text(api_token, encoding="utf-8")
            restrict_file_permissions(cfg.session_token_path)

        embeddings = EmbeddingService(cfg)
        reranker = RerankerService(cfg)
        ingestion = IngestionService(cfg, database, embeddings=embeddings, audit_logger=audit)
        retriever = HybridRetriever(
            cfg,
            database,
            embeddings=embeddings,
            reranker=reranker,
            audit_logger=audit,
        )
        inference = create_inference_backend(cfg)
        budgeter = PromptBudgeter(cfg, token_counter=embeddings.count_tokens)
        memory = MemoryManager(
            cfg,
            database,
            embeddings=embeddings,
            inference=inference,
            audit_logger=audit,
        )

        # Surface missing model hints clearly at boot without downloading anything.
        emb_status = embeddings.get_status()
        if not emb_status["available"]:
            logger.warning("Embedding model status: %s", emb_status["setup_hint"])

        chat_idle_event = asyncio.Event()
        chat_idle_event.set()
        bg_queue: asyncio.Queue[str] = asyncio.Queue()

        rt = AppRuntime(
            settings=cfg,
            audit=audit,
            database=database,
            embeddings=embeddings,
            reranker=reranker,
            ingestion=ingestion,
            retriever=retriever,
            inference=inference,
            budgeter=budgeter,
            memory=memory,
            api_token=api_token,
            token_ephemeral=token_ephemeral,
            approvals=ApprovalStore(ttl_seconds=cfg.tool_approval_ttl_s),
            chat_idle_event=chat_idle_event,
            bg_queue=bg_queue,
            bg_status={"state": "idle"},
        )
        rt.bg_worker_task = asyncio.create_task(_background_consolidation_worker(rt))
        rt.embedder_reaper_task = asyncio.create_task(_embedder_idle_reaper(rt))
        app.state.runtime = rt
        audit.log(
            "server",
            action="startup",
            outcome="ok",
            details={
                "host": cfg.host,
                "port": cfg.port,
                "backend": cfg.inference_backend,
                "offline_guard": cfg.strict_offline_network_guard,
                "require_api_token": cfg.require_api_token,
                "n_ctx": cfg.n_ctx,
            },
        )
        logger.info("Mingyue (明月) ready at http://%s:%d (100%% offline mode).", cfg.host, cfg.port)
        try:
            yield
        finally:
            for task in list(rt.bg_debounce_tasks.values()):
                task.cancel()
            for task in list(rt.bg_debounce_tasks.values()):
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            rt.bg_debounce_tasks.clear()
            if rt.embedder_reaper_task is not None:
                rt.embedder_reaper_task.cancel()
                try:
                    await rt.embedder_reaper_task
                except asyncio.CancelledError:
                    pass
            if rt.bg_worker_task is not None:
                rt.bg_worker_task.cancel()
                try:
                    await rt.bg_worker_task
                except asyncio.CancelledError:
                    pass
            await inference.close()
            embeddings.unload()
            reranker.unload()
            database.close_all()
            if token_ephemeral and cfg.session_token_path.exists():
                try:
                    cfg.session_token_path.unlink()
                except OSError:
                    pass
            audit.log("server", action="shutdown", outcome="ok")

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description="Lightweight, privacy-first, 100% offline local AI agent backend.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def security_headers_middleware(request: Request, call_next: Any) -> Response:
        # 1. Defend against DNS rebinding via strict Host allowlist.
        host_hdr = request.headers.get("host", "").strip().lower()
        if host_hdr not in allowed_hosts:
            return JSONResponse(
                status_code=403,
                content={"detail": f"Blocked invalid Host header: {host_hdr!r}"},
            )

        # 2. Defend against cross-origin browser requests / CSRF / CORS preflights.
        if request.method == "OPTIONS" or "access-control-request-method" in request.headers:
            return JSONResponse(
                status_code=403,
                content={"detail": "Cross-origin preflight requests are denied."},
            )
        sec_fetch_site = request.headers.get("sec-fetch-site", "").strip().lower()
        if sec_fetch_site and sec_fetch_site not in {"same-origin", "none"}:
            return JSONResponse(
                status_code=403,
                content={"detail": f"Blocked cross-site request (Sec-Fetch-Site={sec_fetch_site!r})."},
            )
        origin_hdr = request.headers.get("origin", "").strip().lower()
        if origin_hdr and origin_hdr not in allowed_origins:
            return JSONResponse(
                status_code=403,
                content={"detail": f"Blocked disallowed Origin header: {origin_hdr!r}"},
            )

        # 3. Require local bearer token on API endpoints (exempt UI shell and readiness probe).
        path = request.url.path
        rt_opt: AppRuntime | None = getattr(request.app.state, "runtime", None)
        if (
            cfg.require_api_token
            and rt_opt is not None
            and rt_opt.api_token
            and path not in {"/", "/health", "/favicon.ico"}
        ):
            auth_hdr = request.headers.get("authorization", "")
            expected = f"Bearer {rt_opt.api_token}"
            if not secrets.compare_digest(auth_hdr, expected):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Missing or invalid local bearer token."},
                )

        # 4. Generate per-response CSP nonce when serving the single-file Web UI.
        csp_nonce = secrets.token_urlsafe(16)
        request.state.csp_nonce = csp_nonce
        response: Response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            f"default-src 'self'; "
            f"script-src 'nonce-{csp_nonce}'; "
            f"style-src 'self' 'unsafe-inline'; "
            f"connect-src 'self'; "
            f"img-src 'self' data:; "
            f"frame-ancestors 'none'; "
            f"base-uri 'self'; "
            f"form-action 'self'"
        )
        return response

    def _rt(request: Request) -> AppRuntime:
        return request.app.state.runtime

    @app.get("/")
    async def serve_ui(request: Request) -> Response:
        ui_path = cfg.base_dir / "static" / "index.html"
        if not ui_path.is_file():
            return JSONResponse(
                content={"app": cfg.app_name, "status": "ok", "docs": "/docs"}
            )
        rt = _rt(request)
        html = ui_path.read_text(encoding="utf-8")
        nonce = getattr(request.state, "csp_nonce", "")
        token_value = rt.api_token or ""
        html = html.replace("__MINGYUE_NONCE__", nonce).replace("__MINGYUE_TOKEN__", token_value)
        return HTMLResponse(content=html, media_type="text/html; charset=utf-8")

    @app.get("/favicon.ico")
    async def favicon() -> Response:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
            '<rect width="32" height="32" rx="8" fill="#080c16"/>'
            '<path d="M20.5 7.5a9.5 9.5 0 1 0 0 17 7.2 7.2 0 0 1 0-17Z" fill="#dfcfa2"/>'
            "</svg>"
        )
        return Response(content=svg, media_type="image/svg+xml")

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        rt = _rt(request)
        enforce_tool_allowlist("query_health", rt.audit)
        inference_status = await rt.inference.get_status()
        db_stats = rt.database.get_health_stats()
        offline_status = get_offline_env_status()
        return {
            "status": "ok" if db_stats["fts5_ready"] and offline_status["enforced"] else "degraded",
            "app": rt.settings.app_name,
            "version": rt.settings.app_version,
            "bind": f"{rt.settings.host}:{rt.settings.port}",
            "security": {
                **offline_status,
                "host_allowlist": sorted(allowed_hosts),
                "origin_check_enabled": True,
                "api_token_required": rt.settings.require_api_token,
                "allowed_tools": sorted(ALLOWED_TOOLS),
                "allowed_ingest_roots": [str(r) for r in rt.settings.allowed_ingest_roots],
            },
            "database": db_stats,
            "embeddings": rt.embeddings.get_status(),
            "reranker": rt.reranker.get_status(),
            "inference": inference_status,
            "background_consolidation": {
                "enabled": rt.settings.auto_background_consolidation,
                "idle_delay_s": rt.settings.consolidation_idle_delay_s,
                "min_free_ram_mb": rt.settings.consolidation_min_free_ram_mb,
                "deferred_low_ram_count": rt.bg_deferred_low_ram_count,
                "pending_debounce_sessions": sorted(rt.bg_debounce_tasks.keys()),
                "debounce_cancellations": rt.bg_debounce_cancellations,
                "queued_sessions": sorted(rt.bg_queued_sessions),
                "status": rt.bg_status,
            },
            "token_budgets": {
                "profile": rt.settings.performance_profile,
                "n_ctx": rt.settings.n_ctx,
                "chat_max_tokens": rt.settings.chat_max_tokens,
                "rag_top_k": rt.settings.default_retrieval_top_k,
                "system": rt.settings.system_token_budget,
                "memory": rt.settings.memory_token_budget,
                "retrieved": rt.settings.retrieved_token_budget,
                "history": rt.settings.history_token_budget,
                "generation_headroom": rt.settings.generation_headroom_tokens,
            },
        }

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(body: IngestRequest, request: Request) -> IngestResponse:
        rt = _rt(request)
        try:
            enforce_tool_allowlist(
                "ingest_local_file",
                rt.audit,
                details={"path": body.path},
            )
            result = await asyncio.to_thread(
                rt.ingestion.ingest_file,
                body.path,
                compute_embeddings=body.compute_embeddings,
            )
        except SecurityViolationError as exc:
            rt.audit.log("ingest", action="denied", outcome="blocked", details={"error": str(exc)})
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return IngestResponse(
            file_id=result.file_id,
            path=result.path,
            file_hash=result.file_hash,
            status=result.status,
            total_chunks=result.total_chunks,
            new_chunk_ids=result.new_chunk_ids,
            reused_chunk_ids=result.reused_chunk_ids,
            orphaned_chunks_removed=result.orphaned_chunks_removed,
            embedded_count=result.embedded_count,
            duration_ms=result.duration_ms,
        )

    @app.post("/chat")
    async def chat(body: ChatRequest, request: Request) -> Response:
        rt = _rt(request)
        enforce_tool_allowlist(
            "search_knowledge",
            rt.audit,
            details={
                "session_id": body.session_id,
                "use_rag": body.use_rag,
                "use_tools": body.use_tools,
            },
        )
        # Cancel any pending idle consolidation timer for this session immediately so
        # rapid follow-up messages never contend with the single -np 1 LLM slot.
        _cancel_debounce(rt, body.session_id)

        # Fetch prior history before persisting the new user turn to prevent duplication.
        history = await asyncio.to_thread(rt.memory.get_recent_turns, body.session_id, 24)
        memory_block = await asyncio.to_thread(
            rt.memory.format_memory_prompt_block, body.session_id
        )

        # KV-cache-safe heuristic pre-gate + grammar-constrained tool routing.
        router_triggered = False
        router_ms = 0.0
        tool_event_payload: dict[str, Any] | None = None
        approval_payload: dict[str, Any] | None = None
        tool_context_block = ""
        short_circuit_text: str | None = None

        t_route = asyncio.get_running_loop().time()
        if body.use_tools and is_unambiguous_diagnostics_request(body.message):
            # Zero-LLM fast-path: routing finishes in < 1 ms and keeps chat KV cache warm.
            router_ms = round((asyncio.get_running_loop().time() - t_route) * 1000.0, 2)
            t_exec = asyncio.get_running_loop().time()
            diag = await asyncio.to_thread(
                system_diagnostics_tool,
                rt.settings,
                audit_logger=rt.audit,
            )
            tool_exec_ms = round((asyncio.get_running_loop().time() - t_exec) * 1000.0, 2)
            router_triggered = True
            tool_event_payload = {
                "tool": "system_diagnostics",
                "status": "ok",
                "fast_path": True,
                "router_ms": router_ms,
                "tool_exec_ms": tool_exec_ms,
                "summary": (
                    f"RAM {diag.get('ram_used_pct')}% ({diag.get('ram_avail_mb')} MB free), "
                    f"Swap {diag.get('swap_used_mb')} MB, CPU {diag.get('cpu_pct')}%"
                ),
                "result": diag,
            }
            tool_context_block = (
                "Tool output [system_diagnostics]:\n"
                + json.dumps(diag, ensure_ascii=False)
            )
        elif body.use_tools and should_invoke_tool_router(body.message):
            router_triggered = True
            rt.active_chats += 1
            rt.chat_idle_event.clear()
            try:
                async with rt.inference_lock:
                    decision, router_ms = await route_tool_intent(
                        body.message,
                        settings=rt.settings,
                        inference=rt.inference,
                    )
            except InferenceUnavailableError:
                decision = None
            except ValueError as exc:
                logger.warning("Tool router JSON skipped: %s", exc)
                decision = None
            finally:
                rt.active_chats = max(0, rt.active_chats - 1)
                if rt.active_chats == 0:
                    rt.chat_idle_event.set()

            if decision is not None and decision.action == "system_diagnostics":
                diag = await asyncio.to_thread(
                    system_diagnostics_tool,
                    rt.settings,
                    audit_logger=rt.audit,
                )
                tool_event_payload = {
                    "tool": "system_diagnostics",
                    "status": "ok",
                    "router_ms": router_ms,
                    "summary": (
                        f"RAM {diag.get('ram_used_pct')}% ({diag.get('ram_avail_mb')} MB free), "
                        f"Swap {diag.get('swap_used_mb')} MB, CPU {diag.get('cpu_pct')}%"
                    ),
                    "result": diag,
                }
                tool_context_block = (
                    "Tool output [system_diagnostics]:\n"
                    + json.dumps(diag, ensure_ascii=False)
                )
            elif decision is not None and decision.action == "read_local_file":
                try:
                    resolved_str = resolve_tool_path(decision.path, rt.settings)
                    read_out = await asyncio.to_thread(
                        read_local_file_tool,
                        rt.settings,
                        path=resolved_str,
                        max_chars=decision.max_chars,
                        audit_logger=rt.audit,
                    )
                    tool_event_payload = {
                        "tool": "read_local_file",
                        "status": "ok",
                        "router_ms": router_ms,
                        "summary": f"Read {read_out['returned_chars']} chars from {read_out['path']}",
                        "result": {
                            "path": read_out["path"],
                            "returned_chars": read_out["returned_chars"],
                            "truncated": read_out["truncated"],
                        },
                    }
                    tool_context_block = (
                        f"Tool output [read_local_file: {read_out['path']}]:\n"
                        f"{read_out['content']}"
                    )
                except (SecurityViolationError, FileNotFoundError, ValueError) as exc:
                    tool_event_payload = {
                        "tool": "read_local_file",
                        "status": "blocked",
                        "router_ms": router_ms,
                        "error": str(exc),
                    }
                    tool_context_block = f"Tool error [read_local_file]: {exc}"
            elif decision is not None and decision.action == "write_markdown_note":
                try:
                    resolved_str = resolve_tool_path(decision.path, rt.settings)
                    pending = rt.approvals.create_write_note_approval(
                        rt.settings,
                        session_id=body.session_id,
                        path=resolved_str,
                        content=decision.content,
                        mode=decision.mode,
                        audit_logger=rt.audit,
                    )
                    approval_payload = {
                        "action_id": pending.action_id,
                        "tool": pending.tool,
                        "path": pending.path,
                        "mode": pending.mode,
                        "byte_size": pending.byte_size,
                        "content_preview": pending.content_preview,
                        "expires_at": pending.expires_at_iso,
                        "router_ms": router_ms,
                    }
                    short_circuit_text = (
                        f"Approval required before writing note `{pending.path}` "
                        f"({pending.mode}, {pending.byte_size} bytes). "
                        "Approve or reject to proceed — nothing has been written yet."
                    )
                except (SecurityViolationError, ValueError) as exc:
                    tool_event_payload = {
                        "tool": "write_markdown_note",
                        "status": "blocked",
                        "router_ms": router_ms,
                        "error": str(exc),
                    }
                    short_circuit_text = f"Blocked write_markdown_note request: {exc}"

        # Adaptive RAG gate: auto | on | off (also accepts legacy bool true/false)
        if isinstance(body.use_rag, bool):
            rag_mode_req = "on" if body.use_rag else "off"
        else:
            rag_mode_req = body.use_rag
        effective_top_k = (
            rt.settings.default_retrieval_top_k if body.top_k is None else body.top_k
        )
        retrieval_mode = "disabled"
        rag_used = False
        rag_ms = 0.0
        rag_skipped_reason = ""
        packed_sources: list[RetrievedChunk] = []
        retrieved_block = ""

        if short_circuit_text is None and rag_mode_req != "off" and effective_top_k > 0:
            run_rag = True
            if rag_mode_req == "auto":
                total_chunks = int(
                    rt.database.get_connection().execute("SELECT COUNT(*) FROM chunks;").fetchone()[0]
                )
                run_rag, rag_skipped_reason = should_use_rag_auto(body.message, total_chunks)
            if run_rag:
                t_rag = asyncio.get_running_loop().time()
                retrieval = await asyncio.to_thread(
                    rt.retriever.retrieve,
                    body.message,
                    top_k=effective_top_k,
                    use_reranker=body.use_reranker,
                )
                rag_ms = round((asyncio.get_running_loop().time() - t_rag) * 1000.0, 2)
                if rag_mode_req == "auto" and not has_relevant_hits(
                    retrieval, min_vec_similarity=rt.settings.rag_min_vec_similarity
                ):
                    retrieval_mode = "skipped_low_relevance"
                    rag_skipped_reason = "below_relevance_floor"
                elif retrieval.chunks:
                    retrieval_mode = retrieval.mode
                    retrieved_block, packed_sources = pack_context_chunks(
                        retrieval.chunks,
                        max_tokens=rt.settings.retrieved_token_budget,
                    )
                    rag_used = len(packed_sources) > 0
                else:
                    retrieval_mode = "empty"
                    rag_skipped_reason = "no_hits"
            else:
                retrieval_mode = f"skipped_{rag_skipped_reason}"
        elif rag_mode_req == "off":
            rag_skipped_reason = "disabled_by_user"

        combined_context = "\n\n".join(
            part for part in (tool_context_block, retrieved_block) if part
        )
        prepared = rt.budgeter.build_messages(
            user_message=body.message,
            history=history,
            memory_block=memory_block,
            retrieved_block=combined_context,
        )
        user_source_mode = "rag_query" if packed_sources else ("tool_query" if tool_event_payload else "chat")
        assistant_source_mode = "rag_answer" if packed_sources else ("tool_output" if tool_event_payload else "chat")
        await asyncio.to_thread(
            rt.memory.append_turn,
            body.session_id,
            "user",
            body.message,
            source_mode=user_source_mode,
        )

        meta_payload = {
            "session_id": body.session_id,
            "profile": rt.settings.performance_profile,
            "retrieval_mode": retrieval_mode,
            "rag_mode": rag_mode_req,
            "rag_used": rag_used,
            "rag_ms": rag_ms,
            "rag_skipped_reason": rag_skipped_reason,
            "router_triggered": router_triggered,
            "router_ms": router_ms,
            "sources": [_serialize_chunk_meta(c) for c in packed_sources],
            "tokens": {
                "system": prepared.system_tokens,
                "memory": prepared.memory_tokens,
                "retrieved": prepared.retrieved_tokens,
                "history": prepared.history_tokens,
                "user": prepared.user_tokens,
                "trimmed_history_turns": prepared.trimmed_history_turns,
                "total_prompt": prepared.total_prompt_tokens,
                "generation_headroom": prepared.generation_headroom,
            },
        }
        if body.max_tokens is not None:
            max_tokens = min(body.max_tokens, prepared.generation_headroom)
        elif body.concise:
            max_tokens = min(rt.settings.chat_max_tokens, prepared.generation_headroom)
        else:
            max_tokens = prepared.generation_headroom

        if not body.stream:
            timings: dict[str, object] = {}
            t_gen0 = asyncio.get_running_loop().time()
            ttft_ms: float | None = None
            if short_circuit_text is not None:
                answer = short_circuit_text
            else:
                chunks: list[str] = []
                rt.active_chats += 1
                rt.chat_idle_event.clear()
                try:
                    async with rt.inference_lock:
                        async for token in rt.inference.stream_chat(
                            prepared.messages,
                            max_tokens=max_tokens,
                            temperature=body.temperature,
                            timings_out=timings,
                        ):
                            if ttft_ms is None:
                                ttft_ms = round((asyncio.get_running_loop().time() - t_gen0) * 1000.0, 1)
                            chunks.append(token)
                except InferenceUnavailableError as exc:
                    return JSONResponse(
                        status_code=503,
                        content={"error": str(exc), "meta": meta_payload},
                    )
                finally:
                    rt.active_chats = max(0, rt.active_chats - 1)
                    if rt.active_chats == 0:
                        rt.chat_idle_event.set()
                answer = "".join(chunks)
            if answer.strip():
                await asyncio.to_thread(
                    rt.memory.append_turn,
                    body.session_id,
                    "assistant",
                    answer,
                    source_mode=assistant_source_mode,
                )
            trigger = await asyncio.to_thread(
                rt.memory.check_consolidation_trigger, body.session_id
            )
            bg_queued = False
            if trigger.should_consolidate:
                bg_queued = _schedule_bg_consolidation(rt, body.session_id)
            return JSONResponse(
                content={
                    "response": answer,
                    "meta": meta_payload,
                    "tool_result": tool_event_payload,
                    "tool_approval_required": approval_payload,
                    "memory_trigger": {
                        "should_consolidate": trigger.should_consolidate,
                        "reason": trigger.reason,
                        "pending_turns": trigger.pending_turns,
                        "pending_tokens": trigger.pending_tokens,
                        "background_queued": bg_queued,
                        "idle_delay_s": rt.settings.consolidation_idle_delay_s,
                    },
                }
            )

        async def event_stream() -> AsyncIterator[str]:
            cancel_event = asyncio.Event()
            timings: dict[str, object] = {}
            collected: list[str] = []
            t_stream0 = asyncio.get_running_loop().time()
            ttft_ms: float | None = None
            yield _format_sse("meta", meta_payload)
            if tool_event_payload is not None:
                yield _format_sse("tool_result", tool_event_payload)
            if approval_payload is not None:
                yield _format_sse("tool_approval_required", approval_payload)

            if short_circuit_text is not None:
                ttft_ms = 0.0
                collected.append(short_circuit_text)
                yield _format_sse("token", {"text": short_circuit_text})
            else:
                rt.active_chats += 1
                rt.chat_idle_event.clear()
                gen = rt.inference.stream_chat(
                    prepared.messages,
                    max_tokens=max_tokens,
                    temperature=body.temperature,
                    cancel_event=cancel_event,
                    timings_out=timings,
                )
                try:
                    async with rt.inference_lock:
                        async for token in gen:
                            if await request.is_disconnected():
                                cancel_event.set()
                                rt.audit.log(
                                    "chat",
                                    action="client_disconnected",
                                    outcome="cancelled",
                                    details={"session_id": body.session_id},
                                )
                                return
                            if ttft_ms is None:
                                ttft_ms = round((asyncio.get_running_loop().time() - t_stream0) * 1000.0, 1)
                            collected.append(token)
                            yield _format_sse("token", {"text": token})
                except InferenceUnavailableError as exc:
                    rt.audit.log(
                        "chat",
                        action="inference_unavailable",
                        outcome="error",
                        details={"error": str(exc)[:240]},
                    )
                    yield _format_sse("error", {"error": str(exc)})
                    return
                except asyncio.CancelledError:
                    cancel_event.set()
                    raise
                finally:
                    cancel_event.set()
                    try:
                        await gen.aclose()
                    except Exception:
                        pass
                    rt.active_chats = max(0, rt.active_chats - 1)
                    if rt.active_chats == 0:
                        rt.chat_idle_event.set()

            full_answer = "".join(collected)
            total_s = round(asyncio.get_running_loop().time() - t_stream0, 2)
            pred_n = int(timings.get("predicted_n") or len(collected))
            pred_ms = float(timings.get("predicted_ms") or 0.0)
            prompt_eval_ms = round(float(timings.get("prompt_ms") or 0.0), 1)
            cache_n = int(timings.get("cache_n") or 0)
            gen_tok_s = (
                round(pred_n / (pred_ms / 1000.0), 2)
                if pred_ms > 0
                else round(
                    len(collected) / max(0.01, total_s - ((ttft_ms or 0.0) / 1000.0)),
                    2,
                )
            )
            if full_answer.strip():
                await asyncio.to_thread(
                    rt.memory.append_turn,
                    body.session_id,
                    "assistant",
                    full_answer,
                    source_mode=assistant_source_mode,
                )
            trigger = await asyncio.to_thread(
                rt.memory.check_consolidation_trigger, body.session_id
            )
            bg_queued = False
            if trigger.should_consolidate:
                bg_queued = _schedule_bg_consolidation(rt, body.session_id)
            yield _format_sse(
                "done",
                {
                    "session_id": body.session_id,
                    "characters": len(full_answer),
                    "ttft_ms": ttft_ms,
                    "prompt_eval_ms": prompt_eval_ms,
                    "gen_tok_s": gen_tok_s,
                    "tokens_generated": pred_n,
                    "total_s": total_s,
                    "cache_n": cache_n,
                    "cache_hit_hint": cache_n > 0,
                    "rag_used": rag_used,
                    "memory_trigger": {
                        "should_consolidate": trigger.should_consolidate,
                        "reason": trigger.reason,
                        "pending_turns": trigger.pending_turns,
                        "pending_tokens": trigger.pending_tokens,
                        "background_queued": bg_queued,
                        "idle_delay_s": rt.settings.consolidation_idle_delay_s,
                    },
                },
            )

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    @app.get("/memory")
    async def list_all_memories(request: Request, limit: int = 50) -> dict[str, Any]:
        rt = _rt(request)
        enforce_tool_allowlist("list_memories", rt.audit)
        safe_limit = max(1, min(limit, 200))
        memories = await asyncio.to_thread(rt.memory.get_active_memories, None, limit=safe_limit)
        return {"count": len(memories), "memories": memories}

    @app.get("/memory/{session_id}")
    async def get_session_memory(
        session_id: str,
        request: Request,
        limit: int = 50,
    ) -> dict[str, Any]:
        rt = _rt(request)
        enforce_tool_allowlist(
            "list_memories",
            rt.audit,
            details={"session_id": session_id},
        )
        safe_limit = max(1, min(limit, 200))
        state = await asyncio.to_thread(rt.memory.get_session_state, session_id)
        memories = await asyncio.to_thread(
            rt.memory.get_active_memories, session_id, limit=safe_limit
        )
        trigger = await asyncio.to_thread(rt.memory.check_consolidation_trigger, session_id)
        return {
            "session": state,
            "pending_trigger": {
                "should_consolidate": trigger.should_consolidate,
                "reason": trigger.reason,
                "pending_turns": trigger.pending_turns,
                "pending_tokens": trigger.pending_tokens,
            },
            "memories": memories,
        }

    @app.post("/sync")
    async def sync_directory(body: SyncRequest, request: Request) -> dict[str, Any]:
        rt = _rt(request)
        try:
            res = await asyncio.to_thread(
                sync_folder,
                rt.settings,
                rt.ingestion,
                directory=body.directory,
                recursive=body.recursive,
                compute_embeddings=body.compute_embeddings,
                audit_logger=rt.audit,
            )
        except SecurityViolationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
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

    @app.post("/maintenance/hygiene")
    async def maintenance_hygiene(request: Request) -> dict[str, Any]:
        rt = _rt(request)
        enforce_tool_allowlist("query_health", rt.audit, details={"action": "hygiene"})
        expired_approvals = rt.approvals.prune_expired()
        db_report = await asyncio.to_thread(rt.database.run_maintenance_hygiene)
        return {
            "expired_approvals_pruned": expired_approvals,
            **db_report,
        }

    @app.get("/tools")
    async def list_tools() -> dict[str, Any]:
        return {"tools": TOOL_CATALOG, "allowed_tools": sorted(ALLOWED_TOOLS)}

    @app.post("/tools/execute")
    async def execute_tool(body: ToolExecuteRequest, request: Request) -> dict[str, Any]:
        rt = _rt(request)
        try:
            result = await asyncio.to_thread(
                execute_allowlisted_tool,
                body.tool,
                body.args,
                settings=rt.settings,
                ingestion=rt.ingestion,
                audit_logger=rt.audit,
            )
        except SecurityViolationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"tool": body.tool, "result": result}

    @app.get("/sessions")
    async def list_sessions(request: Request, limit: int = 50) -> dict[str, Any]:
        rt = _rt(request)
        enforce_tool_allowlist("list_memories", rt.audit)
        sessions = await asyncio.to_thread(rt.memory.list_sessions, limit)
        return {"count": len(sessions), "sessions": sessions}

    @app.get("/sessions/{session_id}/turns")
    async def get_session_turns(
        session_id: str,
        request: Request,
        limit: int = 100,
    ) -> dict[str, Any]:
        rt = _rt(request)
        enforce_tool_allowlist(
            "list_memories",
            rt.audit,
            details={"session_id": session_id, "view": "turns"},
        )
        turns = await asyncio.to_thread(rt.memory.get_session_turns, session_id, limit)
        return {"session_id": session_id, "count": len(turns), "turns": turns}

    @app.delete("/sessions/{session_id}")
    async def delete_session(
        session_id: str,
        request: Request,
        delete_memories: bool = False,
    ) -> dict[str, Any]:
        rt = _rt(request)
        enforce_tool_allowlist(
            "consolidate_memory",
            rt.audit,
            details={
                "action": "delete_session",
                "session_id": session_id,
                "delete_memories": delete_memories,
            },
        )
        _cancel_debounce(rt, session_id)
        report = await asyncio.to_thread(
            rt.memory.delete_session,
            session_id,
            delete_memories=delete_memories,
        )
        if not report["deleted"]:
            raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found.")
        return report

    @app.delete("/memory/{memory_id}")
    async def delete_memory_item(memory_id: int, request: Request) -> dict[str, Any]:
        rt = _rt(request)
        enforce_tool_allowlist(
            "consolidate_memory",
            rt.audit,
            details={"action": "delete_memory", "memory_id": memory_id},
        )
        deleted = await asyncio.to_thread(rt.memory.delete_memory, memory_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Memory item {memory_id} not found.")
        return {"deleted": True, "memory_id": memory_id}

    @app.get("/tools/approvals")
    async def list_pending_approvals(request: Request) -> dict[str, Any]:
        rt = _rt(request)
        items = rt.approvals.list_pending()
        return {"count": len(items), "approvals": items}

    @app.post("/tools/approvals/{action_id}/approve")
    async def approve_tool_action(action_id: str, request: Request) -> dict[str, Any]:
        rt = _rt(request)
        try:
            outcome = await asyncio.to_thread(
                rt.approvals.approve,
                action_id,
                settings=rt.settings,
                audit_logger=rt.audit,
            )
        except SecurityViolationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if outcome is None:
            raise HTTPException(
                status_code=404,
                detail="Approval action not found, already consumed, or expired.",
            )
        return outcome

    @app.post("/tools/approvals/{action_id}/reject")
    async def reject_tool_action(action_id: str, request: Request) -> dict[str, Any]:
        rt = _rt(request)
        outcome = await asyncio.to_thread(
            rt.approvals.reject,
            action_id,
            audit_logger=rt.audit,
        )
        if outcome is None:
            raise HTTPException(
                status_code=404,
                detail="Approval action not found, already consumed, or expired.",
            )
        return outcome

    @app.post("/memory/consolidate")
    async def consolidate_memory(
        body: MemoryConsolidateRequest,
        request: Request,
    ) -> dict[str, Any]:
        rt = _rt(request)
        enforce_tool_allowlist(
            "consolidate_memory",
            rt.audit,
            details={"session_id": body.session_id, "force": body.force},
        )
        _cancel_debounce(rt, body.session_id)
        try:
            async with rt.consolidation_lock:
                async with rt.inference_lock:
                    result = await rt.memory.consolidate(body.session_id, force=body.force)
        except InferenceUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return {
            "session_id": result.session_id,
            "triggered": result.triggered,
            "reason": result.reason,
            "processed_turns": result.processed_turns,
            "inserted_count": result.inserted_count,
            "superseded_count": result.superseded_count,
            "deduplicated_count": result.deduplicated_count,
            "invalidated_count": result.invalidated_count,
            "rolling_summary": result.rolling_summary,
            "dedup_mode": result.dedup_mode,
            "warnings": result.warnings,
        }

    return app


app = create_app()


if __name__ == "__main__":
    cfg = get_settings()
    validate_loopback_host(cfg.host)
    uvicorn.run(app, host="127.0.0.1", port=cfg.port, server_header=False)
