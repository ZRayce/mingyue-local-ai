"""Quick offline verification suite for Mingyue (明月) — no GGUF/ONNX download required."""

from __future__ import annotations

import config  # noqa: F401  # Enforce offline env vars immediately.

import os
import socket
import tempfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from config import APP_VERSION, OFFLINE_ENV_DEFAULTS, Settings, load_local_config
from core.database import Database
from core.embeddings import EmbeddingService, serialize_vector
from core.ingestion import IngestionService
from core.memory import (
    ExtractedFact,
    MemoryConsolidationPayload,
    MemoryManager,
    is_rag_trivia_fact,
    parse_consolidation_json,
    strip_rag_context_blocks,
)
from core.retrieval import (
    HybridRetriever,
    build_safe_fts_query,
    has_relevant_hits,
    reciprocal_rank_fusion,
    should_use_rag_auto,
)
from core.inference import PromptBudgeter
from core.tools import (
    is_unambiguous_diagnostics_request,
    parse_tool_route_json,
    should_invoke_tool_router,
    sync_folder,
)
from core.security import (
    AuditLogger,
    SecurityViolationError,
    ToolPermissionError,
    enforce_tool_allowlist,
    get_offline_env_status,
    install_outbound_network_guard,
    validate_local_path,
    validate_loopback_host,
    validate_loopback_url,
)
from main import create_app


def _unit_vec(seed: int, dim: int = 384) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _perturbed_vec(base: np.ndarray, noise_scale: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = base + noise_scale * rng.standard_normal(base.shape).astype(np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


def run_checks() -> None:
    print("=== Mingyue (明月) Offline Verification Suite ===")

    # 1. Offline environment guards
    env_status = get_offline_env_status()
    assert env_status["enforced"], f"Offline env mismatch: {env_status['mismatches']}"
    for k, expected in OFFLINE_ENV_DEFAULTS.items():
        assert os.environ.get(k) == expected, f"Expected {k}={expected}"
    print("[PASS] 1. Offline & telemetry environment guards enforced.")

    # 2. Loopback-only binding & outbound network guard
    install_outbound_network_guard()
    assert validate_loopback_host("127.0.0.1") == "127.0.0.1"
    assert validate_loopback_url("http://127.0.0.1:11434") == "http://127.0.0.1:11434"
    for bad_url in ("https://api.openai.com/v1/chat", "http://0.0.0.0:11434"):
        try:
            validate_loopback_url(bad_url)
            raise AssertionError(f"Should have blocked {bad_url}")
        except SecurityViolationError:
            pass
    try:
        socket.getaddrinfo("example.com", 443)
        raise AssertionError("Outbound DNS lookup should have been blocked!")
    except SecurityViolationError:
        pass
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.connect(("8.8.8.8", 53))
        finally:
            sock.close()
        raise AssertionError("Outbound socket connect should have been blocked!")
    except SecurityViolationError:
        pass
    print("[PASS] 2. Loopback validation & outbound socket/DNS guard active.")

    with tempfile.TemporaryDirectory(prefix="mingyue_verify_") as tmp:
        root = Path(tmp).resolve()
        db_path = root / "test_mingyue.db"
        audit_path = root / "test_audit.log"
        notes_dir = root / "notes"
        notes_dir.mkdir()

        cfg = Settings(
            data_dir=root,
            db_path=db_path,
            audit_log_path=audit_path,
            models_dir=root / "models",
            embedding_model_dir=root / "models" / "embed",
            reranker_model_dir=root / "models" / "rerank",
            llm_gguf_path=root / "models" / "model.gguf",
            inference_backend="llama_server",
            llama_server_url="http://127.0.0.1:19999",
            ollama_base_url="http://127.0.0.1:19999",
            allowed_ingest_roots=(notes_dir,),
        )
        audit = AuditLogger(audit_path)

        # 3. Tool allowlist & path traversal defense
        enforce_tool_allowlist("search_knowledge", audit)
        try:
            enforce_tool_allowlist("run_shell_command", audit)
            raise AssertionError("Unapproved tool should be denied")
        except ToolPermissionError:
            pass
        try:
            validate_local_path(r"\\evil-server\share\secret.txt", allowed_roots=(notes_dir,))
            raise AssertionError("UNC path should be blocked")
        except SecurityViolationError:
            pass
        try:
            validate_local_path(root / "outside.txt", allowed_roots=(notes_dir,))
            raise AssertionError("Outside-root path should be blocked")
        except SecurityViolationError:
            pass
        print("[PASS] 3. Tool allowlist, UNC blocking, and ingest root checks OK.")

        # 4. SQLite WAL + PRAGMAs + sqlite-vec + FTS5 triggers
        db = Database(cfg, audit_logger=audit)
        try:
            db.initialize()
            stats = db.get_health_stats()
            assert stats["journal_mode"] == "wal", f"Expected WAL, got {stats['journal_mode']}"
            assert stats["foreign_keys"] is True
            assert stats["busy_timeout_ms"] == 5000
            assert stats["fts5_ready"] is True
            assert stats["sqlite_vec_version"] != "unknown"
            print(
                f"[PASS] 4. SQLite {stats['sqlite_version']} WAL mode + "
                f"sqlite-vec {stats['sqlite_vec_version']} + FTS5 initialized."
            )

            # 5. Ingestion: SHA-256 skip, chunk dedup, FTS5 trigger sync, orphan cleanup
            doc1 = notes_dir / "architecture.md"
            doc2 = notes_dir / "duplicate.md"
            shared_body = (
                "# Security Mandate\n\n"
                "Mingyue operates with zero cloud leakage and binds strictly to 127.0.0.1. "
                "SQLite WAL mode stores chunks, FTS5 BM25 indexes, and sqlite-vec float32 vectors."
            )
            doc1.write_text(shared_body, encoding="utf-8")
            doc2.write_text(shared_body, encoding="utf-8")

            ingestor = IngestionService(cfg, db, embeddings=None, audit_logger=audit)
            r1 = ingestor.ingest_file(doc1, compute_embeddings=False)
            assert r1.status == "ingested" and len(r1.new_chunk_ids) == 1
            r1_skip = ingestor.ingest_file(doc1, compute_embeddings=False)
            assert r1_skip.status == "skipped_unchanged"
            r2_dedup = ingestor.ingest_file(doc2, compute_embeddings=False)
            assert r2_dedup.status == "ingested"
            assert len(r2_dedup.new_chunk_ids) == 0 and len(r2_dedup.reused_chunk_ids) == 1

            # Add a second distinct doc so hybrid ranking has multiple candidates.
            doc3 = notes_dir / "character.py"
            doc3.write_text(
                'def greet():\n    """Quiet clarity in the dark."""\n    return "Mingyue (明月)"\n',
                encoding="utf-8",
            )
            r3 = ingestor.ingest_file(doc3, compute_embeddings=False)
            assert r3.status == "ingested" and len(r3.new_chunk_ids) == 1
            print("[PASS] 5. Ingestion SHA-256 pre-check & chunk deduplication verified.")
            # Step 5: Sync deletion pruning (removed_missing + orphan chunk & vec_chunks cleanup)
            temp_doc = notes_dir / "to_be_deleted.md"
            temp_doc.write_text("# Temp\nUnique deletion token DELETE_SENTINEL_77.", encoding="utf-8")
            s_add = sync_folder(cfg, ingestor, directory=notes_dir, recursive=True, compute_embeddings=False, audit_logger=audit)
            assert s_add.ingested == 1
            temp_doc.unlink()
            s_del = sync_folder(cfg, ingestor, directory=notes_dir, recursive=True, compute_embeddings=False, audit_logger=audit)
            assert s_del.removed_missing == 1 and s_del.orphans_pruned == 1
            assert len(HybridRetriever(cfg, db).search_fts("DELETE_SENTINEL_77")) == 0
            print("[PASS] 5b. sync_folder deletion pruning & orphan FTS5/vec cleanup OK.")

            # Step 5: Local JSON config precedence (MINGYUE_* env > mingyue.local.json > default)
            local_cfg_path = root / "mingyue.local.json"
            custom_gguf = root / "models" / "custom-imatrix.gguf"
            fake_hash = "a" * 64
            local_cfg_path.write_text(
                '{"consolidation_idle_delay_s": 42.5, "n_ctx": 2048, '
                '"embedding_batch_size": 4, "gguf_model_path": "'
                + str(custom_gguf).replace("\\", "\\\\")
                + '", "gguf_sha256": "'
                + fake_hash
                + '", "allowed_ingest_roots": ["'
                + str(notes_dir).replace("\\", "\\\\")
                + '"]}',
                encoding="utf-8",
            )
            os.environ["MINGYUE_LOCAL_CONFIG_PATH"] = str(local_cfg_path)
            os.environ.pop("MINGYUE_CONSOLIDATION_IDLE_DELAY_S", None)
            os.environ.pop("MINGYUE_EMBEDDING_BATCH_SIZE", None)
            os.environ.pop("MINGYUE_LLM_GGUF_SHA256", None)
            os.environ["MINGYUE_N_CTX"] = "3072"
            try:
                assert load_local_config()["consolidation_idle_delay_s"] == 42.5
                prec_cfg = Settings()
                assert prec_cfg.consolidation_idle_delay_s == 42.5  # from local JSON
                assert prec_cfg.embedding_batch_size == 4  # from local JSON
                assert prec_cfg.model_checksums[custom_gguf.name] == fake_hash  # from local JSON
                assert prec_cfg.n_ctx == 3072  # env var overrides local JSON
                assert prec_cfg.allowed_ingest_roots == (notes_dir.resolve(),)
            finally:
                os.environ.pop("MINGYUE_LOCAL_CONFIG_PATH", None)
                os.environ.pop("MINGYUE_N_CTX", None)
            print("[PASS] 5c. data/mingyue.local.json (incl. gguf_sha256 & batch_size) & env precedence OK.")

            # Stage 6: embed_texts length-sorted batching preserves exact input ordering
            class _StubEnc:
                def __init__(self, text: str) -> None:
                    self.ids = [1] * max(1, len(text))
                    self.attention_mask = [1] * len(self.ids)
                    self.type_ids = [0] * len(self.ids)

            class _StubTok:
                def encode_batch(self, batch: list[str]) -> list[_StubEnc]:
                    return [_StubEnc(t) for t in batch]

            class _StubSess:
                def run(self, _out: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
                    lengths = feeds["attention_mask"].sum(axis=1).astype(np.float32)
                    bsz, seq_len = feeds["input_ids"].shape
                    out = np.zeros((bsz, seq_len, 384), dtype=np.float32)
                    for i, L in enumerate(lengths):
                        # Encode original sequence length uniquely into dim 0 (normalized -> [1,0,..] vs [cos,sin,..]).
                        angle = float(L) * 0.05
                        out[i, : int(L), 0] = np.cos(angle)
                        out[i, : int(L), 1] = np.sin(angle)
                    return [out]

            emb_stub = EmbeddingService(Settings(embedding_batch_size=2))
            emb_stub._tokenizer = _StubTok()
            emb_stub._session = _StubSess()
            emb_stub._input_names = frozenset({"input_ids", "attention_mask"})
            mixed = ["a" * 30, "b" * 2, "c" * 18, "d" * 1, "e" * 12]
            vecs = emb_stub.embed_texts(mixed)
            assert vecs is not None and vecs.shape == (len(mixed), 384)
            for idx, txt in enumerate(mixed):
                expected_angle = float(len(txt)) * 0.05
                assert abs(float(vecs[idx, 0]) - np.cos(expected_angle)) < 1e-4
                assert abs(float(vecs[idx, 1]) - np.sin(expected_angle)) < 1e-4
            print("[PASS] 5d. embed_texts length-sorted batching preserves exact input order.")

            # 6. FTS5 sanitization + sqlite-vec KNN + RRF fusion
            assert "OR" in build_safe_fts_query("How does Mingyue's (WAL) AND FTS5?!")
            assert "AND" not in build_safe_fts_query("WAL AND FTS5 OR NOT NEAR")

            vec_sec = _unit_vec(101)
            vec_char = _unit_vec(202)
            db.upsert_chunk_embeddings(
                [
                    (r1.new_chunk_ids[0], serialize_vector(vec_sec)),
                    (r3.new_chunk_ids[0], serialize_vector(vec_char)),
                ]
            )

            retriever = HybridRetriever(cfg, db, audit_logger=audit)
            # In 384-D, isotropic noise norm scales by sqrt(384) ~= 19.6; sigma=0.015 gives cos_sim ~= 0.96.
            res = retriever.retrieve(
                "zero cloud leakage sqlite-vec",
                top_k=2,
                query_vector_override=serialize_vector(_perturbed_vec(vec_sec, 0.015, 303)),
            )
            assert res.mode == "hybrid", f"Expected hybrid mode, got {res.mode}"
            assert res.chunks[0].chunk_id == r1.new_chunk_ids[0]
            assert res.chunks[0].vec_similarity is not None and res.chunks[0].vec_similarity > 0.90, (
                f"Expected vec_similarity > 0.90, got {res.chunks[0].vec_similarity}"
            )

            rrf = reciprocal_rank_fusion([([10, 20], 1.0), ([20, 30], 1.0)], rrf_k=60)
            assert rrf[20] > rrf[10] and rrf[10] > rrf[30]

            # Test FTS5 UPDATE/DELETE trigger sync via updating doc3 and verifying orphan removal.
            doc3.write_text(
                'def farewell():\n    return "Lunar ring hibernating"\n',
                encoding="utf-8",
            )
            r3_upd = ingestor.ingest_file(doc3, compute_embeddings=False)
            assert r3_upd.status == "updated" and r3_upd.orphaned_chunks_removed == 1
            assert len(retriever.search_fts("clarity")) == 0
            assert len(retriever.search_fts("hibernating")) == 1
            print(
                f"[PASS] 6. FTS5 triggers, sqlite-vec cosine KNN "
                f"(sim={res.chunks[0].vec_similarity:.4f}), and RRF hybrid search OK."
            )

            # 7. Memory buffer, zero-LLM trigger check, strict JSON schema, 0.85 cosine dedup
            mem = MemoryManager(cfg, db, audit_logger=audit)
            t1 = mem.append_turn("s1", "user", "My laptop has 8GB RAM on Windows 11.")
            t2 = mem.append_turn("s1", "assistant", "Noted. I will stay lightweight.")
            trig_no = mem.check_consolidation_trigger("s1")
            assert trig_no.should_consolidate is False and trig_no.reason == "not_needed"
            trig_yes = mem.check_consolidation_trigger("s1", force=True)
            assert trig_yes.should_consolidate is True and trig_yes.reason == "explicit"

            parsed = parse_consolidation_json(
                '```json\n{"rolling_summary":"User runs Windows 11 8GB RAM.",'
                '"extracted_facts":[{"memory_key":"hardware_ram","content":"User laptop has 8GB RAM",'
                '"category":"constraint","confidence":0.95}],"invalidated_keys":[]}\n```'
            )
            base_mem_vec = _unit_vec(404)
            c1 = mem.apply_consolidation_payload(
                "s1",
                parsed,
                turn_ids=[t1, t2],
                fact_vectors_override=[serialize_vector(base_mem_vec)],
            )
            assert c1.inserted_count == 1 and c1.dedup_mode == "sqlite_vec"

            # Very similar wording (>0.85, <0.97) -> supersede old fact with valid_to timestamp.
            # Compute a controlled vector with exact cosine similarity ~0.90 to base_mem_vec.
            orth = _unit_vec(505)
            orth = orth - float(np.dot(orth, base_mem_vec)) * base_mem_vec
            orth = orth / np.linalg.norm(orth)
            sim90_vec = (0.90 * base_mem_vec + float(np.sqrt(1.0 - 0.90**2)) * orth).astype(np.float32)

            t3 = mem.append_turn("s1", "user", "Correction: Windows 11 8GB RAM laptop without GPU.")
            upd_payload = MemoryConsolidationPayload(
                rolling_summary="User runs CPU-only Windows 11 laptop with 8GB RAM.",
                extracted_facts=[
                    ExtractedFact(
                        memory_key="hardware_specs",
                        content="User laptop has 8GB RAM on Windows 11 with no discrete GPU",
                        category="constraint",
                        confidence=0.98,
                    )
                ],
                invalidated_keys=[],
            )
            c2 = mem.apply_consolidation_payload(
                "s1",
                upd_payload,
                turn_ids=[t3],
                fact_vectors_override=[serialize_vector(sim90_vec)],
            )
            assert c2.inserted_count == 1 and c2.superseded_count == 1
            active_mems = mem.get_active_memories("s1")
            assert len(active_mems) == 1
            assert "no discrete GPU" in active_mems[0]["content"]
            # Exact duplicate should be skipped.
            c3 = mem.apply_consolidation_payload(
                "s1",
                upd_payload,
                turn_ids=[],
                fact_vectors_override=[serialize_vector(sim90_vec)],
            )
            assert c3.deduplicated_count == 1 and c3.inserted_count == 0
            # Verify old row has valid_to set.
            archived_count = db.get_connection().execute(
                "SELECT COUNT(*) FROM memory_items WHERE valid_to IS NOT NULL;"
            ).fetchone()[0]
            assert int(archived_count) == 1
            print("[PASS] 7. Memory buffer, JSON validation, 0.85 cosine dedup & archiving OK.")
        finally:
            db.close_all()

        # 8. FastAPI endpoint smoke test (zero external network, no LLM required)
        app = create_app(cfg)
        with TestClient(app, base_url="http://127.0.0.1:8000") as client:
            health_resp = client.get("/health")
            assert health_resp.status_code == 200
            fav_resp = client.get("/favicon.ico")
            assert fav_resp.status_code == 200 and "image/svg+xml" in fav_resp.headers["content-type"]
            hdata = health_resp.json()
            assert hdata["bind"] == "127.0.0.1:8000"
            assert hdata["version"] == APP_VERSION == "1.1.0"
            assert hdata["security"]["enforced"] is True
            assert hdata["security"]["api_token_required"] is True
            assert hdata["database"]["journal_mode"] == "wal"
            assert "content-security-policy" in health_resp.headers

            # Anti-DNS-rebinding Host check
            rebind_resp = client.get("/health", headers={"Host": "evil.example:8000"})
            assert rebind_resp.status_code == 403

            # Cross-origin & Sec-Fetch-Site checks
            cors_resp = client.get("/health", headers={"Origin": "https://evil.example"})
            assert cors_resp.status_code == 403
            sfs_resp = client.get("/health", headers={"Sec-Fetch-Site": "cross-site"})
            assert sfs_resp.status_code == 403

            # Missing bearer token check
            no_tok_resp = client.get("/memory/s1")
            assert no_tok_resp.status_code == 401

            tok = app.state.runtime.api_token
            auth = {"Authorization": f"Bearer {tok}"}

            ingest_resp = client.post(
                "/ingest",
                json={"path": str(doc1), "compute_embeddings": False},
                headers=auth,
            )
            assert ingest_resp.status_code == 200
            assert ingest_resp.json()["status"] == "skipped_unchanged"

            bad_ingest = client.post(
                "/ingest",
                json={"path": str(root / "outside.txt")},
                headers=auth,
            )
            assert bad_ingest.status_code == 403

            mem_resp = client.get("/memory/s1", headers=auth)
            assert mem_resp.status_code == 200
            assert len(mem_resp.json()["memories"]) == 1
            assert mem_resp.headers["x-content-type-options"] == "nosniff"

            cons_resp = client.post(
                "/memory/consolidate",
                json={"session_id": "s1", "force": False},
                headers=auth,
            )
            assert cons_resp.status_code == 200
            assert cons_resp.json()["triggered"] is False
            assert cons_resp.json()["reason"] == "empty_buffer"

            # Verify /chat streams meta + graceful error event when no local LLM is running.
            chat_resp = client.post(
                "/chat",
                json={
                    "session_id": "chat_smoke",
                    "message": "Summarize zero cloud leakage",
                    "top_k": 2,
                    "stream": True,
                },
                headers=auth,
            )
            assert chat_resp.status_code == 200
            assert "text/event-stream" in chat_resp.headers["content-type"]
            assert "event: meta" in chat_resp.text
            assert ("event: error" in chat_resp.text) or ("event: done" in chat_resp.text)

            # Step 4C: Sessions & turns API
            sess_resp = client.get("/sessions", headers=auth)
            assert sess_resp.status_code == 200
            sids = [s["session_id"] for s in sess_resp.json()["sessions"]]
            assert "s1" in sids and "chat_smoke" in sids
            turns_resp = client.get("/sessions/s1/turns", headers=auth)
            assert turns_resp.status_code == 200
            assert len(turns_resp.json()["turns"]) >= 3

            # Step 4C: DELETE /memory/{id} removes row + vec_memories entry (and 404 on repeat)
            mem_id = mem_resp.json()["memories"][0]["id"]
            del_resp = client.delete(f"/memory/{mem_id}", headers=auth)
            assert del_resp.status_code == 200 and del_resp.json()["deleted"] is True
            vec_left = app.state.runtime.database.get_connection().execute(
                "SELECT COUNT(*) FROM vec_memories WHERE memory_id = ?;",
                (mem_id,),
            ).fetchone()[0]
            assert int(vec_left) == 0
            del_again = client.delete(f"/memory/{mem_id}", headers=auth)
            assert del_again.status_code == 404

            # Step 4B: Heuristic pre-gate (0ms bypass on Q&A, triggers on tool cues)
            assert should_invoke_tool_router("What is the primary integrity token?") is False
            assert should_invoke_tool_router("Remember I prefer concise bullet points.") is False
            assert should_invoke_tool_router("What is stored in my memory?") is False
            assert should_invoke_tool_router("Please remember that I prefer concise bullet points and I use Windows 11 with 8GB RAM.") is False
            assert should_invoke_tool_router("Check my RAM and CPU usage") is True
            assert is_unambiguous_diagnostics_request("Check my RAM and CPU usage") is True
            assert is_unambiguous_diagnostics_request("Check RAM and save a markdown note to note.md") is False
            assert should_invoke_tool_router("Read data/smoke_corpus/token_budget.py") is True
            assert should_invoke_tool_router("Read data/smoke_corpus/token_budget.py") is True
            assert should_invoke_tool_router("Save a markdown note to note.md saying hi") is True
            parsed_route = parse_tool_route_json(
                '{"action":"system_diagnostics","path":"","content":"","mode":"create","max_chars":6000,"reason":"ram"}'
            )
            assert parsed_route.action == "system_diagnostics"
            assert "LUNAR" not in strip_rag_context_blocks(
                "Context excerpts:\n\n[1] source: doc.md\nLUNAR_RING_CHECKSUM_7F3A"
            )
            # Stage 7: eco/balanced profile defaults
            eco_cfg = Settings(performance_profile="eco", n_ctx=0, default_retrieval_top_k=0)
            bal_cfg = Settings(performance_profile="balanced", n_ctx=0, default_retrieval_top_k=0)
            assert eco_cfg.n_ctx == 2048 and eco_cfg.chat_max_tokens == 220 and eco_cfg.default_retrieval_top_k == 3
            assert bal_cfg.n_ctx == 3072 and bal_cfg.chat_max_tokens == 420 and bal_cfg.default_retrieval_top_k == 4

            # Stage 7: KV-cache-friendly prompt ordering (RAG excerpts placed at END after history)
            budgeter = PromptBudgeter(eco_cfg)
            prep = budgeter.build_messages(
                user_message="What is the token?",
                history=[
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi there."},
                ],
                memory_block="Facts:\n- [fact] os: Windows 11",
                retrieved_block="[1] source: notes.md\nTOKEN_ABC",
            )
            assert prep.messages[0]["role"] == "system"
            assert "Local Memory" in prep.messages[1]["content"]
            assert prep.messages[2]["content"] == "Hello"
            assert prep.messages[3]["content"] == "Hi there."
            assert prep.messages[-1]["role"] == "user"
            assert "TOKEN_ABC" in prep.messages[-1]["content"]
            assert "Question: What is the token?" in prep.messages[-1]["content"]
            # Verify prior prefix (msgs 0..3) is byte-identical when RAG changes
            prep2 = budgeter.build_messages(
                user_message="Another question?",
                history=[
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi there."},
                ],
                memory_block="Facts:\n- [fact] os: Windows 11",
                retrieved_block="[1] source: other.md\nDIFFERENT_EXCERPT",
            )
            assert prep.messages[:4] == prep2.messages[:4]

            # Stage 7: Adaptive RAG gate
            assert should_use_rag_auto("hi", 10)[0] is False
            assert should_use_rag_auto("thanks!", 10)[0] is False
            assert should_use_rag_auto("Remember I prefer concise bullet points", 10)[0] is False
            assert should_use_rag_auto("anything", 0)[0] is False
            assert should_use_rag_auto("What is LUNAR_RING_CHECKSUM_7F3A in the manual?", 10)[0] is True
            print("[PASS] 5e. Profiles, KV-cache prefix ordering, & adaptive RAG gate OK.")

            # Stage 7: ONNX idle auto-unload
            emb_idle = EmbeddingService(Settings(embedder_idle_unload_s=0.05))
            emb_idle._tokenizer = _StubTok()
            emb_idle._session = _StubSess()
            emb_idle._last_used_mono = 0.0
            assert emb_idle.is_loaded is True
            assert emb_idle.unload_if_idle(0.05) is True
            assert emb_idle.is_loaded is False and emb_idle._idle_unloads == 1
            print("[PASS] 5f. ONNX embedder idle auto-unload OK.")
            assert is_rag_trivia_fact(
                ExtractedFact(memory_key="primary_integrity_token", content="LUNAR_RING_CHECKSUM_7F3A")
            ) is True
            assert is_rag_trivia_fact(
                ExtractedFact(memory_key="user_os", content="Windows 11 with 8GB RAM", category="constraint")
            ) is False

            # Step 4B: Approval gate lifecycle (approve writes, reject doesn't, replay=404, no token=401)
            approvals = app.state.runtime.approvals
            note_ok = notes_dir / "approved_note.md"
            note_no = notes_dir / "rejected_note.md"
            rec_ok = approvals.create_write_note_approval(
                cfg,
                session_id="s1",
                path=str(note_ok),
                content="# Approved\nHello offline world.\n",
                mode="create",
                audit_logger=audit,
            )
            assert not note_ok.exists()
            assert (
                client.post(f"/tools/approvals/{rec_ok.action_id}/approve").status_code == 401
            )
            appr_resp = client.post(
                f"/tools/approvals/{rec_ok.action_id}/approve",
                headers=auth,
            )
            assert appr_resp.status_code == 200 and note_ok.is_file()
            replay_resp = client.post(
                f"/tools/approvals/{rec_ok.action_id}/approve",
                headers=auth,
            )
            assert replay_resp.status_code == 404

            rec_no = approvals.create_write_note_approval(
                cfg,
                session_id="s1",
                path=str(note_no),
                content="# Rejected\nShould not exist.\n",
                mode="create",
                audit_logger=audit,
            )
            rej_resp = client.post(
                f"/tools/approvals/{rec_no.action_id}/reject",
                headers=auth,
            )
            assert rej_resp.status_code == 200 and not note_no.exists()
            rej_replay = client.post(
                f"/tools/approvals/{rec_no.action_id}/reject",
                headers=auth,
            )
            assert rej_replay.status_code == 404

            # Step 5: Deterministic system_diagnostics fast-path (< 50 ms, no LLM needed!)
            fast_resp = client.post(
                "/chat",
                json={
                    "session_id": "fast_diag_sess",
                    "message": "Check my current RAM, swap, and CPU usage",
                    "use_rag": False,
                    "use_tools": True,
                    "stream": True,
                },
                headers=auth,
            )
            assert fast_resp.status_code == 200
            assert "event: tool_result" in fast_resp.text
            assert '"fast_path":true' in fast_resp.text
            import json as _json
            for line in fast_resp.text.splitlines():
                if line.startswith("data:") and '"fast_path":true' in line:
                    payload_d = _json.loads(line[5:].strip())
                    assert float(payload_d["router_ms"]) < 50.0, payload_d

            # Step 5: POST /maintenance/hygiene & DELETE /sessions/{id}
            hyg_resp = client.post("/maintenance/hygiene", headers=auth)
            assert hyg_resp.status_code == 200
            assert "wal_checkpoint" in hyg_resp.json()
            assert "db_size_mb" in hyg_resp.json()

            ds_resp = client.delete("/sessions/fast_diag_sess?delete_memories=true", headers=auth)
            assert ds_resp.status_code == 200 and ds_resp.json()["deleted"] is True
            assert client.delete("/sessions/fast_diag_sess", headers=auth).status_code == 404

        # Stage 6: Low-RAM deferral guard skips background inference, while force=True still runs.
        import time as _time
        from core.inference import InferenceUnavailableError

        low_ram_cfg = Settings(
            data_dir=root,
            db_path=root / "low_ram_verify.db",
            audit_log_path=audit_path,
            models_dir=root / "models",
            embedding_model_dir=root / "models" / "embed",
            reranker_model_dir=root / "models" / "rerank",
            llm_gguf_path=root / "models" / "model.gguf",
            inference_backend="llama_server",
            llama_server_url="http://127.0.0.1:19999",
            allowed_ingest_roots=(notes_dir,),
            consolidation_idle_delay_s=5.0,
            consolidation_min_free_ram_mb=999999,
        )
        low_app = create_app(low_ram_cfg)
        with TestClient(low_app, base_url="http://127.0.0.1:8000") as lclient:
            lrt = lclient.app.state.runtime
            lauth = {"Authorization": f"Bearer {lrt.api_token}"}
            calls = {"n": 0}

            async def _fake_gen_json(*_a: object, **_kw: object) -> str:
                calls["n"] += 1
                raise InferenceUnavailableError("stub_called")

            lrt.inference.generate_json = _fake_gen_json  # type: ignore[method-assign]
            for i in range(6):
                lrt.memory.append_turn("low_s", "user" if i % 2 == 0 else "assistant", f"turn {i}")
            lrt.bg_queued_sessions.add("low_s")
            lrt.bg_queue.put_nowait("low_s")
            for _ in range(20):
                if lrt.bg_deferred_low_ram_count >= 1:
                    break
                _time.sleep(0.05)
            lhealth = lclient.get("/health").json()
            assert lhealth["background_consolidation"]["deferred_low_ram_count"] >= 1
            assert lhealth["background_consolidation"]["status"]["state"] == "deferred_low_ram"
            assert calls["n"] == 0, "Background consolidation must NOT invoke inference when low on RAM!"
            # Explicit force=True bypasses low-RAM deferral and reaches inference.
            force_resp = lclient.post(
                "/memory/consolidate",
                json={"session_id": "low_s", "force": True},
                headers=lauth,
            )
            assert force_resp.status_code == 503 and calls["n"] == 1

            # Stage 7: Verify stream_chat closes upstream httpx response immediately on cancel.
            import asyncio as _asyncio
            import httpx as _httpx
            from core.inference import LlamaServerBackend

            closed_flag = {"closed": False}

            class _FakeStreamResp:
                status_code = 200
                async def aiter_lines(self):
                    for i in range(100):
                        yield f'data: {{"choices":[{{"delta":{{"content":"t{i}"}}}}]}}'
                async def aclose(self):
                    closed_flag["closed"] = True

            class _FakeClient:
                is_closed = False
                def build_request(self, *_a, **_kw):
                    return object()
                async def send(self, *_a, **_kw):
                    return _FakeStreamResp()

            be = LlamaServerBackend(low_ram_cfg)
            be._client = _FakeClient()  # type: ignore[assignment]

            async def _test_cancel():
                ev = _asyncio.Event()
                seen = 0
                gen = be.stream_chat([{"role": "user", "content": "hi"}], cancel_event=ev)
                async for _tok in gen:
                    seen += 1
                    if seen == 2:
                        ev.set()
                        break
                await gen.aclose()

            _asyncio.run(_test_cancel())
            assert closed_flag["closed"] is True
        print("[PASS] 8. FastAPI v1.1.0, security, /sessions, DELETE, hygiene, fast-path, approval, low-RAM deferral, & cancel hook OK.")

    print("\nAll 8 offline verification checks passed cleanly!")


if __name__ == "__main__":
    run_checks()
