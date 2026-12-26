"""Ephemeral turn buffer, zero-LLM consolidation triggers, and atomic memory write-back."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from config import Settings
from core.database import Database
from core.embeddings import EmbeddingService, estimate_token_count, serialize_vector
from core.inference import InferenceBackend
from core.security import AuditLogger

logger = logging.getLogger("mingyue.memory")

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL | re.IGNORECASE)
_RAG_BLOCK_RE = re.compile(
    r"(?:Context excerpts[^\n]*:\s*\n)?\[\d+\]\s*source:[^\n]+\n.*?(?=\n\n\[\d+\]\s*source:|\Z)",
    flags=re.DOTALL | re.IGNORECASE,
)

_MEMORY_EXTRACTION_SYSTEM_PROMPT = (
    "You are a strict personal memory extractor. Given the previous rolling summary "
    "and raw user/assistant dialogue turns, output ONLY valid JSON matching the schema.\n"
    "Rules:\n"
    "- Extract ONLY durable personal or session facts: user identity, hardware/OS environment, "
    "user preferences, explicit decisions, and ongoing project goals.\n"
    "- STRICTLY IGNORE document excerpts, file contents, code identifiers, checksums, hashes, "
    "verification codes, beacon tokens, API keys, and reference trivia (those already live in "
    "the document index).\n"
    "- Never turn answers about ingested PDFs/Markdown/code into memory_items.\n"
    "- If the turns contain only document Q&A and no durable personal/session facts, return "
    'an empty "extracted_facts": [] list.\n'
    "- Keep rolling_summary under 50 words."
)


_RAG_TRIVIA_TOKEN_RE = re.compile(
    r"\b(?:[A-Z0-9]{2,}_[A-Z0-9]+_[A-Z0-9_]+|[0-9a-f]{24,})\b"
)
_RAG_TRIVIA_KEY_RE = re.compile(
    r"(?:checksum|beacon|integrity_token|api_key|verification_code|sha256|md5|digest|secret_key|doc_id)",
    flags=re.IGNORECASE,
)


def is_rag_trivia_fact(fact: ExtractedFact) -> bool:
    """Deterministically reject document identifiers, checksums, and hashes from durable memory."""
    if _RAG_TRIVIA_KEY_RE.search(fact.memory_key):
        return True
    if _RAG_TRIVIA_TOKEN_RE.search(fact.content) or _RAG_TRIVIA_TOKEN_RE.search(fact.memory_key):
        return True
    return False


def strip_rag_context_blocks(text: str) -> str:
    """Remove any injected numbered RAG context blocks before memory extraction."""
    cleaned = _RAG_BLOCK_RE.sub("", text)
    cleaned = re.sub(r"\[source:[^\]]+\][^\n]*", "", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


class ExtractedFact(BaseModel):
    """Strict schema for a single atomic memory fact extracted by the local SLM."""

    memory_key: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=1, max_length=600)
    category: Literal["preference", "fact", "project", "constraint", "identity"] = "fact"
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)


class MemoryConsolidationPayload(BaseModel):
    """Strict JSON schema validated before touching SQLite memory_items."""

    rolling_summary: str = Field(..., max_length=1500)
    extracted_facts: list[ExtractedFact] = Field(default_factory=list, max_length=20)
    invalidated_keys: list[str] = Field(default_factory=list, max_length=20)


@dataclass(frozen=True, slots=True)
class TriggerDecision:
    """Result of the zero-LLM memory consolidation trigger check."""

    should_consolidate: bool
    reason: str  # "explicit" | "turn_threshold" | "token_threshold" | "empty_buffer" | "not_needed"
    pending_turns: int
    pending_tokens: int


@dataclass(frozen=True, slots=True)
class ConsolidationResult:
    """Outcome summary of a memory consolidation run."""

    session_id: str
    triggered: bool
    reason: str
    processed_turns: int = 0
    inserted_count: int = 0
    superseded_count: int = 0
    deduplicated_count: int = 0
    invalidated_count: int = 0
    rolling_summary: str = ""
    dedup_mode: str = "none"  # "sqlite_vec" | "key_exact_fallback" | "none"
    warnings: list[str] = field(default_factory=list)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _normalize_key(key: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", key.strip().lower()).strip("_")
    return cleaned or "memory_fact"


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def parse_consolidation_json(raw_output: str) -> MemoryConsolidationPayload:
    """Extract and strictly validate JSON returned by a local SLM."""
    text = raw_output.strip()
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned invalid JSON for memory extraction: {exc}") from exc

    try:
        return MemoryConsolidationPayload.model_validate(parsed)
    except ValidationError as exc:
        raise ValueError(f"Memory extraction JSON failed schema validation: {exc}") from exc


class MemoryManager:
    """Manages ephemeral turns, trigger checks, SLM extraction, and atomic write-back."""

    def __init__(
        self,
        settings: Settings,
        database: Database,
        embeddings: EmbeddingService | None = None,
        inference: InferenceBackend | None = None,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self._settings = settings
        self._db = database
        self._embeddings = embeddings
        self._inference = inference
        self._audit = audit_logger

    def _count_tokens(self, text: str) -> int:
        if self._embeddings is not None:
            return self._embeddings.count_tokens(text)
        return estimate_token_count(text, self._settings.chunk_chars_per_token)

    def append_turn(
        self,
        session_id: str,
        role: Literal["user", "assistant", "system"],
        content: str,
        *,
        token_count: int | None = None,
        source_mode: str = "chat",
    ) -> int:
        """Append one turn to turn_buffer and update session_state counters atomically."""
        clean_content = content.strip()
        tokens = token_count if token_count is not None else self._count_tokens(clean_content)
        now = _utc_now_iso()
        with self._db.write_transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO turn_buffer (session_id, role, content, token_count, source_mode, consolidated)
                VALUES (?, ?, ?, ?, ?, 0);
                """,
                (session_id, role, clean_content, tokens, source_mode),
            )
            turn_id = int(cur.lastrowid)
            conn.execute(
                """
                INSERT INTO session_state (
                    session_id, rolling_summary, turns_since_consolidation,
                    tokens_since_consolidation, updated_at
                )
                VALUES (?, '', 1, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    turns_since_consolidation = turns_since_consolidation + 1,
                    tokens_since_consolidation = tokens_since_consolidation + excluded.tokens_since_consolidation,
                    updated_at = excluded.updated_at;
                """,
                (session_id, tokens, now),
            )
        return turn_id

    def get_session_state(self, session_id: str) -> dict[str, Any]:
        conn = self._db.get_connection()
        row = conn.execute(
            "SELECT * FROM session_state WHERE session_id = ?;",
            (session_id,),
        ).fetchone()
        if row is None:
            return {
                "session_id": session_id,
                "rolling_summary": "",
                "turns_since_consolidation": 0,
                "tokens_since_consolidation": 0,
                "last_consolidated_turn_id": 0,
                "last_consolidated_at": None,
            }
        return dict(row)

    def get_recent_turns(self, session_id: str, limit: int = 20) -> list[dict[str, str]]:
        conn = self._db.get_connection()
        rows = conn.execute(
            """
            SELECT role, content FROM turn_buffer
            WHERE session_id = ? AND role IN ('user', 'assistant')
            ORDER BY id DESC
            LIMIT ?;
            """,
            (session_id, limit),
        ).fetchall()
        return [{"role": str(r["role"]), "content": str(r["content"])} for r in reversed(rows)]

    def get_unconsolidated_turns(self, session_id: str) -> list[dict[str, Any]]:
        conn = self._db.get_connection()
        rows = conn.execute(
            """
            SELECT id, role, content, token_count, source_mode, created_at
            FROM turn_buffer
            WHERE session_id = ? AND consolidated = 0
            ORDER BY id ASC;
            """,
            (session_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_active_memories(
        self,
        session_id: str | None = None,
        *,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        cap = limit if limit is not None else self._settings.max_active_memories_in_prompt
        conn = self._db.get_connection()
        if session_id:
            rows = conn.execute(
                """
                SELECT id, session_id, memory_key, content, category, confidence, valid_from
                FROM memory_items
                WHERE valid_to IS NULL AND (session_id = ? OR session_id IS NULL)
                ORDER BY id DESC
                LIMIT ?;
                """,
                (session_id, cap),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, session_id, memory_key, content, category, confidence, valid_from
                FROM memory_items
                WHERE valid_to IS NULL
                ORDER BY id DESC
                LIMIT ?;
                """,
                (cap,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session_turns(self, session_id: str, limit: int = 100) -> list[dict[str, Any]]:
        """Return ordered conversation turns for UI/CLI session reloading."""
        safe_limit = max(1, min(limit, 500))
        conn = self._db.get_connection()
        rows = conn.execute(
            """
            SELECT id, role, content, token_count, consolidated, created_at
            FROM (
                SELECT id, role, content, token_count, consolidated, created_at
                FROM turn_buffer
                WHERE session_id = ? AND role IN ('user', 'assistant')
                ORDER BY id DESC
                LIMIT ?
            )
            ORDER BY id ASC;
            """,
            (session_id, safe_limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        """List known sessions ordered by most recent activity."""
        safe_limit = max(1, min(limit, 200))
        conn = self._db.get_connection()
        rows = conn.execute(
            """
            WITH all_sessions AS (
                SELECT session_id FROM session_state
                UNION
                SELECT DISTINCT session_id FROM turn_buffer
            ),
            turn_stats AS (
                SELECT
                    session_id,
                    COUNT(*) AS turn_count,
                    MAX(created_at) AS last_turn_at
                FROM turn_buffer
                GROUP BY session_id
            )
            SELECT
                a.session_id,
                COALESCE(ts.turn_count, 0) AS turn_count,
                COALESCE(ts.last_turn_at, ss.updated_at, '') AS last_active_at,
                COALESCE(ss.rolling_summary, '') AS rolling_summary
            FROM all_sessions a
            LEFT JOIN turn_stats ts ON ts.session_id = a.session_id
            LEFT JOIN session_state ss ON ss.session_id = a.session_id
            ORDER BY last_active_at DESC
            LIMIT ?;
            """,
            (safe_limit,),
        ).fetchall()
        return [
            {
                "session_id": str(r["session_id"]),
                "turn_count": int(r["turn_count"]),
                "last_active_at": str(r["last_active_at"]),
                "rolling_summary": str(r["rolling_summary"])[:180],
            }
            for r in rows
        ]

    def delete_session(
        self,
        session_id: str,
        *,
        delete_memories: bool = False,
    ) -> dict[str, Any]:
        """Atomically delete a session's turns/state and optionally its scoped memories."""
        with self._db.write_transaction() as conn:
            turns_cur = conn.execute(
                "DELETE FROM turn_buffer WHERE session_id = ?;",
                (session_id,),
            )
            turns_deleted = int(turns_cur.rowcount or 0)
            state_cur = conn.execute(
                "DELETE FROM session_state WHERE session_id = ?;",
                (session_id,),
            )
            state_deleted = int(state_cur.rowcount or 0)
            memories_deleted = 0
            if delete_memories:
                mem_rows = conn.execute(
                    "SELECT id FROM memory_items WHERE session_id = ?;",
                    (session_id,),
                ).fetchall()
                mem_ids = [int(r["id"]) for r in mem_rows]
                if mem_ids:
                    ph = ",".join("?" for _ in mem_ids)
                    conn.execute(f"DELETE FROM vec_memories WHERE memory_id IN ({ph});", mem_ids)
                    conn.execute(
                        f"UPDATE memory_items SET superseded_by = NULL WHERE superseded_by IN ({ph});",
                        mem_ids,
                    )
                    conn.execute(f"DELETE FROM memory_items WHERE id IN ({ph});", mem_ids)
                    memories_deleted = len(mem_ids)
        existed = (turns_deleted + state_deleted + memories_deleted) > 0
        if existed and self._audit:
            self._audit.log(
                "memory",
                action="delete_session",
                outcome="ok",
                details={
                    "session_id": session_id,
                    "turns_deleted": turns_deleted,
                    "state_deleted": state_deleted,
                    "memories_deleted": memories_deleted,
                },
            )
        return {
            "session_id": session_id,
            "deleted": existed,
            "turns_deleted": turns_deleted,
            "session_state_deleted": state_deleted,
            "memories_deleted": memories_deleted,
        }

    def delete_memory(self, memory_id: int) -> bool:
        """Atomically delete one memory item and its vec_memories vector."""
        with self._db.write_transaction() as conn:
            row = conn.execute(
                "SELECT id, memory_key, session_id FROM memory_items WHERE id = ?;",
                (memory_id,),
            ).fetchone()
            if row is None:
                return False
            conn.execute("DELETE FROM vec_memories WHERE memory_id = ?;", (memory_id,))
            conn.execute(
                "UPDATE memory_items SET superseded_by = NULL WHERE superseded_by = ?;",
                (memory_id,),
            )
            conn.execute("DELETE FROM memory_items WHERE id = ?;", (memory_id,))
        if self._audit:
            self._audit.log(
                "memory",
                action="delete_memory",
                outcome="ok",
                details={
                    "memory_id": memory_id,
                    "memory_key": str(row["memory_key"]),
                    "session_id": row["session_id"],
                },
            )
        return True

    def format_memory_prompt_block(self, session_id: str) -> str:
        """Render rolling summary and active memory items for prompt injection."""
        state = self.get_session_state(session_id)
        memories = self.get_active_memories(
            session_id,
            limit=self._settings.max_active_memories_in_prompt,
        )
        sections: list[str] = []
        if state["rolling_summary"]:
            sections.append(f"Summary: {state['rolling_summary']}")
        if memories:
            lines = [f"- [{m['category']}] {m['memory_key']}: {m['content']}" for m in memories]
            sections.append("Facts:\n" + "\n".join(lines))
        return "\n\n".join(sections)

    def check_consolidation_trigger(
        self,
        session_id: str,
        *,
        force: bool = False,
    ) -> TriggerDecision:
        """Zero-LLM check deciding whether memory consolidation should run."""
        unconsolidated = self.get_unconsolidated_turns(session_id)
        pending_turns = len(unconsolidated)
        pending_tokens = sum(int(t["token_count"]) for t in unconsolidated)

        if pending_turns == 0:
            return TriggerDecision(
                should_consolidate=False,
                reason="empty_buffer",
                pending_turns=0,
                pending_tokens=0,
            )
        if force:
            return TriggerDecision(
                should_consolidate=True,
                reason="explicit",
                pending_turns=pending_turns,
                pending_tokens=pending_tokens,
            )
        if pending_turns >= self._settings.memory_trigger_turn_count:
            return TriggerDecision(
                should_consolidate=True,
                reason="turn_threshold",
                pending_turns=pending_turns,
                pending_tokens=pending_tokens,
            )
        if pending_tokens >= self._settings.memory_trigger_token_count:
            return TriggerDecision(
                should_consolidate=True,
                reason="token_threshold",
                pending_turns=pending_turns,
                pending_tokens=pending_tokens,
            )
        return TriggerDecision(
            should_consolidate=False,
            reason="not_needed",
            pending_turns=pending_turns,
            pending_tokens=pending_tokens,
        )

    def apply_consolidation_payload(
        self,
        session_id: str,
        payload: MemoryConsolidationPayload,
        *,
        turn_ids: list[int],
        trigger_reason: str = "explicit",
        fact_vectors_override: list[bytes] | None = None,
    ) -> ConsolidationResult:
        """Deduplicate facts via sqlite-vec (0.85 cosine threshold) and commit atomically."""
        warnings: list[str] = []
        kept_facts: list[ExtractedFact] = []
        filtered_trivia = 0
        for fact in payload.extracted_facts:
            if is_rag_trivia_fact(fact):
                filtered_trivia += 1
                continue
            kept_facts.append(fact)
        if filtered_trivia:
            warnings.append(f"Filtered {filtered_trivia} document/checksum trivia item(s).")
            if self._audit:
                self._audit.log(
                    "memory",
                    action="filtered_rag_trivia",
                    outcome="ok",
                    details={"session_id": session_id, "count": filtered_trivia},
                )

        fact_texts = [f"{_normalize_key(f.memory_key)}: {f.content.strip()}" for f in kept_facts]

        # Compute embeddings outside the SQLite write lock to keep lock hold time minimal.
        fact_vectors: list[bytes] | None = fact_vectors_override
        if fact_vectors is not None and len(fact_vectors) == len(payload.extracted_facts) and filtered_trivia:
            fact_vectors = [
                v for f, v in zip(payload.extracted_facts, fact_vectors) if not is_rag_trivia_fact(f)
            ]
        if fact_vectors is None and fact_texts and self._embeddings is not None:
            fact_vectors = self._embeddings.embed_to_bytes(fact_texts)
            if fact_vectors is None:
                warnings.append(
                    "Embedding model unavailable; fell back to key/exact deduplication."
                )

        if fact_vectors is not None and len(fact_vectors) != len(kept_facts):
            raise ValueError("fact_vectors_override length must match extracted_facts length.")

        dedup_mode = "sqlite_vec" if fact_vectors is not None else "key_exact_fallback"
        now = _utc_now_iso()
        threshold = self._settings.memory_similarity_threshold
        exact_threshold = self._settings.memory_exact_duplicate_threshold
        source_turn_json = json.dumps(turn_ids)

        inserted = 0
        superseded = 0
        deduplicated = 0
        invalidated = 0

        with self._db.write_transaction() as conn:
            # 1. Archive explicitly invalidated memory keys.
            for raw_key in payload.invalidated_keys:
                norm_key = _normalize_key(raw_key)
                stale_rows = conn.execute(
                    """
                    SELECT id FROM memory_items
                    WHERE valid_to IS NULL AND memory_key = ?
                      AND (session_id = ? OR session_id IS NULL);
                    """,
                    (norm_key, session_id),
                ).fetchall()
                for row in stale_rows:
                    stale_id = int(row["id"])
                    conn.execute(
                        "UPDATE memory_items SET valid_to = ? WHERE id = ?;",
                        (now, stale_id),
                    )
                    conn.execute("DELETE FROM vec_memories WHERE memory_id = ?;", (stale_id,))
                    invalidated += 1

            # 2. Deduplicate and upsert newly extracted facts.
            for idx, fact in enumerate(kept_facts):
                norm_key = _normalize_key(fact.memory_key)
                clean_content = fact.content.strip()
                norm_content = _normalize_text(clean_content)
                vec_bytes = fact_vectors[idx] if fact_vectors is not None else None

                match_id: int | None = None
                match_content: str = ""
                match_similarity: float = 0.0

                if vec_bytes is not None:
                    vec_count = int(conn.execute("SELECT COUNT(*) FROM vec_memories;").fetchone()[0])
                    if vec_count > 0:
                        k = min(5, vec_count)
                        vec_rows = conn.execute(
                            """
                            SELECT v.memory_id, v.distance, m.content, m.valid_to, m.session_id
                            FROM vec_memories v
                            JOIN memory_items m ON m.id = v.memory_id
                            WHERE v.embedding MATCH ? AND k = ?
                            ORDER BY v.distance ASC;
                            """,
                            (vec_bytes, k),
                        ).fetchall()
                        for vrow in vec_rows:
                            if vrow["valid_to"] is not None:
                                continue
                            if vrow["session_id"] not in (session_id, None):
                                continue
                            sim = max(-1.0, min(1.0, 1.0 - float(vrow["distance"])))
                            if sim >= threshold:
                                match_id = int(vrow["memory_id"])
                                match_content = str(vrow["content"])
                                match_similarity = sim
                                break

                # Fallback key check ensures same memory_key stays single-valued even if wording shifted.
                if match_id is None:
                    key_row = conn.execute(
                        """
                        SELECT id, content FROM memory_items
                        WHERE valid_to IS NULL AND memory_key = ?
                          AND (session_id = ? OR session_id IS NULL)
                        ORDER BY id DESC
                        LIMIT 1;
                        """,
                        (norm_key, session_id),
                    ).fetchone()
                    if key_row is not None:
                        match_id = int(key_row["id"])
                        match_content = str(key_row["content"])
                        match_similarity = (
                            1.0 if _normalize_text(match_content) == norm_content else threshold
                        )

                if match_id is not None and (
                    _normalize_text(match_content) == norm_content
                    or match_similarity >= exact_threshold
                ):
                    deduplicated += 1
                    continue

                cur = conn.execute(
                    """
                    INSERT INTO memory_items (
                        session_id, memory_key, content, category, confidence,
                        source_turn_ids, valid_from
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        session_id,
                        norm_key,
                        clean_content,
                        fact.category,
                        fact.confidence,
                        source_turn_json,
                        now,
                    ),
                )
                new_id = int(cur.lastrowid)
                if vec_bytes is not None:
                    conn.execute(
                        "INSERT INTO vec_memories(memory_id, embedding) VALUES (?, ?);",
                        (new_id, vec_bytes),
                    )
                inserted += 1

                if match_id is not None:
                    conn.execute(
                        "UPDATE memory_items SET valid_to = ?, superseded_by = ? WHERE id = ?;",
                        (now, new_id, match_id),
                    )
                    conn.execute("DELETE FROM vec_memories WHERE memory_id = ?;", (match_id,))
                    superseded += 1

            # 3. Mark buffered turns consolidated.
            if turn_ids:
                placeholders = ",".join("?" for _ in turn_ids)
                conn.execute(
                    f"UPDATE turn_buffer SET consolidated = 1 WHERE id IN ({placeholders});",
                    turn_ids,
                )
            max_turn_id = max(turn_ids) if turn_ids else 0

            # 4. Update rolling summary and reset counters.
            conn.execute(
                """
                INSERT INTO session_state (
                    session_id, rolling_summary, turns_since_consolidation,
                    tokens_since_consolidation, last_consolidated_turn_id,
                    last_consolidated_at, updated_at
                )
                VALUES (?, ?, 0, 0, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    rolling_summary = excluded.rolling_summary,
                    turns_since_consolidation = 0,
                    tokens_since_consolidation = 0,
                    last_consolidated_turn_id = MAX(last_consolidated_turn_id, excluded.last_consolidated_turn_id),
                    last_consolidated_at = excluded.last_consolidated_at,
                    updated_at = excluded.updated_at;
                """,
                (session_id, payload.rolling_summary.strip(), max_turn_id, now, now),
            )

        if self._audit:
            self._audit.log(
                "memory",
                action="consolidate",
                outcome="ok",
                details={
                    "session_id": session_id,
                    "reason": trigger_reason,
                    "processed_turns": len(turn_ids),
                    "inserted": inserted,
                    "superseded": superseded,
                    "deduplicated": deduplicated,
                    "invalidated": invalidated,
                    "dedup_mode": dedup_mode,
                },
            )

        return ConsolidationResult(
            session_id=session_id,
            triggered=True,
            reason=trigger_reason,
            processed_turns=len(turn_ids),
            inserted_count=inserted,
            superseded_count=superseded,
            deduplicated_count=deduplicated,
            invalidated_count=invalidated,
            rolling_summary=payload.rolling_summary.strip(),
            dedup_mode=dedup_mode,
            warnings=warnings,
        )

    async def consolidate(
        self,
        session_id: str,
        *,
        force: bool = False,
    ) -> ConsolidationResult:
        """Run zero-LLM trigger check, extract facts with local SLM, and write back atomically."""
        decision = self.check_consolidation_trigger(session_id, force=force)
        if not decision.should_consolidate:
            state = self.get_session_state(session_id)
            return ConsolidationResult(
                session_id=session_id,
                triggered=False,
                reason=decision.reason,
                rolling_summary=state["rolling_summary"],
            )

        if self._inference is None:
            raise RuntimeError("Inference backend is required for SLM memory extraction.")

        state = self.get_session_state(session_id)
        turns = self.get_unconsolidated_turns(session_id)
        turn_ids = [int(t["id"]) for t in turns]
        active = self.get_active_memories(session_id, limit=20)

        transcript_lines: list[str] = []
        for t in turns:
            role = str(t["role"])
            mode = str(t.get("source_mode") or "chat")
            # Layer 1: Exclude document-grounded RAG replies and tool outputs so document trivia
            # never enters the small SLM's memory extraction prompt.
            if role not in {"user", "assistant"} or mode in {"rag_answer", "tool_output"}:
                continue
            cleaned = strip_rag_context_blocks(str(t["content"]))
            if cleaned:
                transcript_lines.append(f"{role}: {cleaned}")
        if not transcript_lines:
            # Nothing personal/non-RAG to extract; mark turns consolidated cleanly with zero LLM call.
            return self.apply_consolidation_payload(
                session_id,
                MemoryConsolidationPayload(
                    rolling_summary=state["rolling_summary"],
                    extracted_facts=[],
                    invalidated_keys=[],
                ),
                turn_ids=turn_ids,
                trigger_reason=f"{decision.reason}_rag_only_skipped",
            )
        transcript = "\n".join(transcript_lines)
        active_lines = "\n".join(
            f"- {m['memory_key']}: {m['content']}" for m in active
        ) or "(none)"
        user_prompt = (
            f"Previous rolling summary:\n{state['rolling_summary'] or '(none)'}\n\n"
            f"Currently active memories:\n{active_lines}\n\n"
            f"Raw conversation turns (ignore any document/code trivia or checksums):\n{transcript}"
        )

        raw_json = await self._inference.generate_json(
            [
                {"role": "system", "content": _MEMORY_EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=self._settings.consolidation_max_tokens,
            temperature=0.0,
            json_schema=MemoryConsolidationPayload.model_json_schema(),
        )
        payload = parse_consolidation_json(raw_json)
        return self.apply_consolidation_payload(
            session_id,
            payload,
            turn_ids=turn_ids,
            trigger_reason=decision.reason,
        )
