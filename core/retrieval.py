"""Hybrid retrieval combining SQLite FTS5 BM25, sqlite-vec cosine KNN, RRF, and reranking."""

from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import Settings
from core.database import Database
from core.embeddings import EmbeddingService, RerankerService, serialize_vector
from core.security import AuditLogger

logger = logging.getLogger("mingyue.retrieval")

_FTS_RESERVED: frozenset[str] = frozenset({"and", "or", "not", "near"})
_TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_CHITCHAT_RE = re.compile(
    r"^(?:hi|hello|hey|yo|sup|thanks|thank\s+you|thx|ok|okay|got\s+it|cool|nice|"
    r"great|sounds\s+good|bye|goodbye|good\s+(?:morning|afternoon|evening|night)|"
    r"who\s+are\s+you|how\s+are\s+you|what\s+can\s+you\s+do|help|"
    r"yes|no|sure|alright|continue|go\s+on|shorter|longer|repeat\s+that|"
    r"summarize\s+that|explain\s+(?:more|that))[.!?,\s]*$",
    flags=re.IGNORECASE,
)
_PERSONAL_STMT_RE = re.compile(
    r"^(?:please\s+)?(?:remember(?:\s+that)?|note(?:\s+that)?|i\s+(?:prefer|use|like|dislike|love|hate|run)|my\s+(?:name|laptop|goal|project|os|ram)\b)",
    flags=re.IGNORECASE,
)
_UPPER_ID_RE = re.compile(r"\b[A-Z]{2,}[0-9_A-Z]{2,}\b")
_DOC_CUE_RE = re.compile(
    r"(?:_[A-Za-z0-9]+|\.[a-z]{1,6}\b|"
    r"\b(?:file|doc|docs|document|pdf|manual|notes?|code|script|repo|source|excerpt|token|beacon|checksum|function|class|config|architecture|readme)\b)",
    flags=re.IGNORECASE,
)


def _has_doc_cue(text: str) -> bool:
    return bool(_DOC_CUE_RE.search(text) or _UPPER_ID_RE.search(text))


def should_use_rag_auto(message: str, total_chunks: int) -> tuple[bool, str]:
    """Fast deterministic adaptive RAG gate returning (should_search, reason)."""
    if total_chunks <= 0:
        return False, "empty_index"
    text = message.strip()
    if not text:
        return False, "empty_query"
    if _CHITCHAT_RE.match(text):
        return False, "conversational"
    if _PERSONAL_STMT_RE.match(text) and not _has_doc_cue(text):
        return False, "personal_statement"
    words = _TOKEN_RE.findall(text)
    if len(words) <= 3 and not _has_doc_cue(text):
        return False, "short_no_cue"
    return True, "query_eligible"


def has_relevant_hits(response: "RetrievalResponse", *, min_vec_similarity: float = 0.38) -> bool:
    """Filter out weak irrelevant RAG hits so useless excerpts never inflate TTFT."""
    if not response.chunks:
        return False
    if response.fts_hits > 0:
        best_bm25 = min(
            (c.bm25_score for c in response.chunks if c.bm25_score is not None),
            default=0.0,
        )
        if best_bm25 <= -0.5:
            return True
    best_sim = max(
        (c.vec_similarity for c in response.chunks if c.vec_similarity is not None),
        default=-1.0,
    )
    return best_sim >= min_vec_similarity


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Grounded retrieval result with source metadata and scoring breakdown."""

    chunk_id: int
    content: str
    heading: str | None
    token_count: int
    file_path: str
    source_paths: list[str]
    page_number: int | None
    chunk_index: int
    rrf_score: float
    final_score: float
    bm25_rank: int | None = None
    bm25_score: float | None = None
    vec_rank: int | None = None
    vec_similarity: float | None = None
    rerank_score: float | None = None


@dataclass(frozen=True, slots=True)
class RetrievalResponse:
    """Hybrid search output including mode and diagnostic counts."""

    query: str
    mode: str  # "hybrid+rerank" | "hybrid" | "fts_only" | "vec_only" | "empty"
    chunks: list[RetrievedChunk] = field(default_factory=list)
    fts_hits: int = 0
    vec_hits: int = 0
    reranked: bool = False


def build_safe_fts_query(raw_query: str, max_terms: int = 16) -> str:
    """Convert arbitrary natural-language input into a safe FTS5 MATCH query."""
    tokens = _TOKEN_RE.findall(raw_query)
    seen: set[str] = set()
    safe_terms: list[str] = []
    for token in tokens:
        lower = token.lower()
        if lower in _FTS_RESERVED or lower in seen:
            continue
        seen.add(lower)
        safe_terms.append(f'"{token}"')
        if len(safe_terms) >= max_terms:
            break
    return " OR ".join(safe_terms)


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[list[int], float]],
    *,
    rrf_k: int = 60,
) -> dict[int, float]:
    """Fuse multiple 1-indexed ranked ID lists using Reciprocal Rank Fusion."""
    scores: dict[int, float] = {}
    for ids, weight in ranked_lists:
        for rank, item_id in enumerate(ids, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + (weight / (rrf_k + rank))
    return scores


def pack_context_chunks(
    chunks: list[RetrievedChunk],
    *,
    max_tokens: int,
) -> tuple[str, list[RetrievedChunk]]:
    """Format grounded context excerpts minimally within a token budget."""
    if not chunks or max_tokens <= 0:
        return "", []
    blocks: list[str] = []
    packed: list[RetrievedChunk] = []
    used_tokens = 0
    for idx, chunk in enumerate(chunks, start=1):
        filename = Path(chunk.file_path).name if chunk.file_path else "unknown"
        if chunk.page_number is not None:
            label = f"{filename} (p{chunk.page_number})"
        else:
            label = filename
        header = f"[{idx}] source: {label}\n"
        # Account roughly for wrapper header tokens alongside chunk token_count.
        estimated = chunk.token_count + max(6, len(header) // 4)
        if packed and used_tokens + estimated > max_tokens:
            break
        if not packed and estimated > max_tokens:
            max_chars = max(120, (max_tokens - 16) * 4)
            excerpt = chunk.content[:max_chars].rstrip() + "..."
            blocks.append(f"{header}{excerpt}")
            packed.append(chunk)
            used_tokens = max_tokens
            break
        blocks.append(f"{header}{chunk.content}")
        packed.append(chunk)
        used_tokens += estimated
    return "\n\n".join(blocks), packed


class HybridRetriever:
    """Fuses FTS5 BM25 lexical search with sqlite-vec cosine KNN via RRF."""

    def __init__(
        self,
        settings: Settings,
        database: Database,
        embeddings: EmbeddingService | None = None,
        reranker: RerankerService | None = None,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self._settings = settings
        self._db = database
        self._embeddings = embeddings
        self._reranker = reranker
        self._audit = audit_logger

    def search_fts(self, query: str, top_k: int | None = None) -> list[tuple[int, float]]:
        """Run BM25 lexical search on chunks_fts (lower bm25 value = stronger match)."""
        limit = top_k if top_k is not None else self._settings.fts_top_k
        match_expr = build_safe_fts_query(query)
        if not match_expr or limit <= 0:
            return []
        conn = self._db.get_connection()
        try:
            rows = conn.execute(
                """
                SELECT rowid AS chunk_id, bm25(chunks_fts, 1.0, 1.5) AS bm25_score
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY bm25_score ASC
                LIMIT ?;
                """,
                (match_expr, limit),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            logger.warning("FTS5 query failed for %r: %s", match_expr, exc)
            return []
        return [(int(row["chunk_id"]), float(row["bm25_score"])) for row in rows]

    def search_vec(
        self,
        query_vector: bytes,
        top_k: int | None = None,
    ) -> list[tuple[int, float]]:
        """Run cosine KNN search on vec_chunks; returns (chunk_id, cosine_similarity)."""
        limit = top_k if top_k is not None else self._settings.vec_top_k
        if limit <= 0:
            return []
        conn = self._db.get_connection()
        count_row = conn.execute("SELECT COUNT(*) FROM vec_chunks;").fetchone()
        if not count_row or int(count_row[0]) == 0:
            return []
        effective_k = min(limit, int(count_row[0]))
        rows = conn.execute(
            """
            SELECT chunk_id, distance
            FROM vec_chunks
            WHERE embedding MATCH ? AND k = ?
            ORDER BY distance ASC;
            """,
            (query_vector, effective_k),
        ).fetchall()
        results: list[tuple[int, float]] = []
        for row in rows:
            similarity = max(-1.0, min(1.0, 1.0 - float(row["distance"])))
            results.append((int(row["chunk_id"]), similarity))
        return results

    def _hydrate_chunks(self, chunk_ids: list[int]) -> dict[int, dict[str, Any]]:
        if not chunk_ids:
            return {}
        conn = self._db.get_connection()
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = conn.execute(
            f"""
            SELECT
                c.id AS chunk_id,
                c.content,
                c.heading,
                c.token_count,
                f.path AS file_path,
                fc.page_number,
                fc.chunk_index
            FROM chunks c
            LEFT JOIN file_chunks fc ON fc.chunk_id = c.id
            LEFT JOIN files f ON f.id = fc.file_id
            WHERE c.id IN ({placeholders})
            ORDER BY c.id, fc.file_id, fc.chunk_index;
            """,
            chunk_ids,
        ).fetchall()

        hydrated: dict[int, dict[str, Any]] = {}
        for row in rows:
            cid = int(row["chunk_id"])
            file_path = str(row["file_path"]) if row["file_path"] else "<unlinked>"
            if cid not in hydrated:
                hydrated[cid] = {
                    "chunk_id": cid,
                    "content": str(row["content"]),
                    "heading": str(row["heading"]) if row["heading"] is not None else None,
                    "token_count": int(row["token_count"]),
                    "file_path": file_path,
                    "source_paths": [file_path],
                    "page_number": int(row["page_number"])
                    if row["page_number"] is not None
                    else None,
                    "chunk_index": int(row["chunk_index"])
                    if row["chunk_index"] is not None
                    else 0,
                }
            elif file_path not in hydrated[cid]["source_paths"]:
                hydrated[cid]["source_paths"].append(file_path)
        return hydrated

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        use_reranker: bool = True,
        query_vector_override: bytes | None = None,
    ) -> RetrievalResponse:
        """Execute hybrid FTS5 + vector retrieval with RRF and optional reranking."""
        clean_query = query.strip()
        final_k = top_k if top_k is not None else self._settings.default_retrieval_top_k
        if not clean_query or final_k <= 0:
            return RetrievalResponse(query=query, mode="empty")

        fts_results = self.search_fts(clean_query, top_k=self._settings.fts_top_k)

        vec_results: list[tuple[int, float]] = []
        vec_bytes = query_vector_override
        if vec_bytes is None and self._embeddings is not None:
            embedded = self._embeddings.embed_one(clean_query)
            if embedded is not None:
                vec_bytes = serialize_vector(embedded)
        if vec_bytes is not None:
            vec_results = self.search_vec(vec_bytes, top_k=self._settings.vec_top_k)

        if not fts_results and not vec_results:
            return RetrievalResponse(query=clean_query, mode="empty")

        fts_ranks = {cid: rank for rank, (cid, _) in enumerate(fts_results, start=1)}
        fts_scores = {cid: score for cid, score in fts_results}
        vec_ranks = {cid: rank for rank, (cid, _) in enumerate(vec_results, start=1)}
        vec_sims = {cid: sim for cid, sim in vec_results}

        ranked_lists: list[tuple[list[int], float]] = []
        if fts_results:
            ranked_lists.append(([cid for cid, _ in fts_results], 1.0))
        if vec_results:
            ranked_lists.append(([cid for cid, _ in vec_results], 1.0))

        rrf_scores = reciprocal_rank_fusion(ranked_lists, rrf_k=self._settings.rrf_k)
        candidate_ids = sorted(
            rrf_scores.keys(),
            key=lambda cid: rrf_scores[cid],
            reverse=True,
        )[: self._settings.rerank_candidates]

        hydrated = self._hydrate_chunks(candidate_ids)
        candidates: list[RetrievedChunk] = []
        for cid in candidate_ids:
            meta = hydrated.get(cid)
            if meta is None:
                continue
            score = rrf_scores[cid]
            candidates.append(
                RetrievedChunk(
                    chunk_id=cid,
                    content=meta["content"],
                    heading=meta["heading"],
                    token_count=meta["token_count"],
                    file_path=meta["file_path"],
                    source_paths=meta["source_paths"],
                    page_number=meta["page_number"],
                    chunk_index=meta["chunk_index"],
                    rrf_score=score,
                    final_score=score,
                    bm25_rank=fts_ranks.get(cid),
                    bm25_score=fts_scores.get(cid),
                    vec_rank=vec_ranks.get(cid),
                    vec_similarity=vec_sims.get(cid),
                )
            )

        reranked = False
        if (
            use_reranker
            and self._reranker is not None
            and len(candidates) > 1
        ):
            rerank_scores = self._reranker.score_pairs(
                clean_query, [c.content for c in candidates]
            )
            if rerank_scores is not None and len(rerank_scores) == len(candidates):
                rescored: list[RetrievedChunk] = []
                for chunk, rscore in zip(candidates, rerank_scores):
                    rescored.append(
                        RetrievedChunk(
                            chunk_id=chunk.chunk_id,
                            content=chunk.content,
                            heading=chunk.heading,
                            token_count=chunk.token_count,
                            file_path=chunk.file_path,
                            source_paths=chunk.source_paths,
                            page_number=chunk.page_number,
                            chunk_index=chunk.chunk_index,
                            rrf_score=chunk.rrf_score,
                            final_score=rscore,
                            bm25_rank=chunk.bm25_rank,
                            bm25_score=chunk.bm25_score,
                            vec_rank=chunk.vec_rank,
                            vec_similarity=chunk.vec_similarity,
                            rerank_score=rscore,
                        )
                    )
                candidates = sorted(rescored, key=lambda c: c.final_score, reverse=True)
                reranked = True

        if fts_results and vec_results:
            mode = "hybrid+rerank" if reranked else "hybrid"
        elif vec_results:
            mode = "vec_only"
        else:
            mode = "fts_only"

        top_results = candidates[:final_k]
        if self._audit:
            self._audit.log(
                "retrieval",
                action="hybrid_search",
                outcome="ok",
                details={
                    "mode": mode,
                    "fts_hits": len(fts_results),
                    "vec_hits": len(vec_results),
                    "returned": len(top_results),
                },
            )
        return RetrievalResponse(
            query=clean_query,
            mode=mode,
            chunks=top_results,
            fts_hits=len(fts_results),
            vec_hits=len(vec_results),
            reranked=reranked,
        )
