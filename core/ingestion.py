"""Streaming local file ingestion, structure-aware chunking, and SHA-256 deduplication."""

from __future__ import annotations

import gc
import hashlib
import logging
import mimetypes
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

from config import Settings
from core.database import Database
from core.embeddings import EmbeddingService, estimate_token_count
from core.security import AuditLogger, sha256_file, validate_local_path

logger = logging.getLogger("mingyue.ingestion")

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_CODE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".rs",
        ".go",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".java",
        ".cs",
        ".sh",
        ".ps1",
        ".sql",
    }
)
_CODE_BOUNDARY_RE = re.compile(
    r"^(?:async\s+def|def|class|export\s+(?:default\s+)?(?:async\s+)?(?:function|class)|"
    r"function|pub\s+(?:async\s+)?fn|fn|func|type\s+\w+|interface\s+\w+)\b"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class DocumentSection:
    """Logical section extracted during streaming file parsing."""

    text: str
    heading: str | None = None
    page_number: int | None = None
    char_start: int = 0
    char_end: int = 0


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    """Normalized chunk prepared for SHA-256 deduplication and insertion."""

    content: str
    content_hash: str
    token_count: int
    heading: str | None
    chunk_index: int
    char_start: int
    char_end: int
    page_number: int | None


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """Summary returned after ingesting a local file."""

    file_id: int
    path: str
    file_hash: str
    status: str  # "ingested" | "updated" | "skipped_unchanged"
    total_chunks: int
    new_chunk_ids: list[int]
    reused_chunk_ids: list[int]
    orphaned_chunks_removed: int
    embedded_count: int
    duration_ms: float


def normalize_text(text: str) -> str:
    """Normalize UTF-8 line endings and strip control/null noise."""
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def hash_text(text: str) -> str:
    """Return canonical SHA-256 hex digest of normalized UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _iter_pdf_sections(path: Path) -> Iterator[DocumentSection]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "PDF ingestion requires pypdf. Install it with: pip install pypdf"
        ) from exc

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except Exception as exc:
            raise ValueError(f"Encrypted PDF cannot be read: {path.name}") from exc
        if decrypted == 0:
            raise ValueError(f"Encrypted PDF requires a password: {path.name}")

    cursor = 0
    for page_idx, page in enumerate(reader.pages, start=1):
        extracted = normalize_text(page.extract_text() or "")
        if not extracted:
            continue
        start = cursor
        end = start + len(extracted)
        cursor = end + 1
        yield DocumentSection(
            text=extracted,
            heading=f"Page {page_idx}",
            page_number=page_idx,
            char_start=start,
            char_end=end,
        )


def _iter_markdown_sections(path: Path) -> Iterator[DocumentSection]:
    current_heading: str | None = None
    buffer: list[str] = []
    section_start = 0
    cursor = 0

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
            line_len = len(line)
            match = _HEADING_RE.match(line.strip())
            if match:
                if buffer:
                    text = normalize_text("".join(buffer))
                    if text:
                        yield DocumentSection(
                            text=text,
                            heading=current_heading,
                            char_start=section_start,
                            char_end=cursor,
                        )
                    buffer.clear()
                current_heading = match.group(2).strip()
                section_start = cursor
                buffer.append(line)
            else:
                buffer.append(line)
            cursor += line_len

    if buffer:
        text = normalize_text("".join(buffer))
        if text:
            yield DocumentSection(
                text=text,
                heading=current_heading,
                char_start=section_start,
                char_end=cursor,
            )


def _iter_code_sections(path: Path) -> Iterator[DocumentSection]:
    buffer: list[str] = []
    current_heading: str | None = path.name
    section_start = 0
    cursor = 0

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
            line_len = len(line)
            is_top_level_boundary = (
                len(line) > 0
                and not line[0].isspace()
                and bool(_CODE_BOUNDARY_RE.match(line))
            )
            if is_top_level_boundary and buffer:
                text = normalize_text("".join(buffer))
                if text:
                    yield DocumentSection(
                        text=text,
                        heading=current_heading,
                        char_start=section_start,
                        char_end=cursor,
                    )
                buffer.clear()
                section_start = cursor
                current_heading = line.strip()[:80]
            elif is_top_level_boundary and not buffer:
                current_heading = line.strip()[:80]
            buffer.append(line)
            cursor += line_len

    if buffer:
        text = normalize_text("".join(buffer))
        if text:
            yield DocumentSection(
                text=text,
                heading=current_heading,
                char_start=section_start,
                char_end=cursor,
            )


def _iter_text_sections(path: Path, block_lines: int = 80) -> Iterator[DocumentSection]:
    buffer: list[str] = []
    section_start = 0
    cursor = 0

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
            buffer.append(line)
            cursor += len(line)
            if len(buffer) >= block_lines and line.strip() == "":
                text = normalize_text("".join(buffer))
                if text:
                    yield DocumentSection(
                        text=text,
                        heading=None,
                        char_start=section_start,
                        char_end=cursor,
                    )
                buffer.clear()
                section_start = cursor

    if buffer:
        text = normalize_text("".join(buffer))
        if text:
            yield DocumentSection(
                text=text,
                heading=None,
                char_start=section_start,
                char_end=cursor,
            )


def iter_document_sections(path: Path) -> Iterator[DocumentSection]:
    """Stream logical document sections according to local file extension."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        yield from _iter_pdf_sections(path)
    elif suffix in {".md", ".markdown", ".rst"}:
        yield from _iter_markdown_sections(path)
    elif suffix in _CODE_EXTENSIONS:
        yield from _iter_code_sections(path)
    else:
        yield from _iter_text_sections(path)


def _split_oversized_unit(
    unit: str,
    max_tokens: int,
    token_counter: Callable[[str], int],
    chars_per_token: int,
) -> list[str]:
    """Recursively break a single oversized block on lines, sentences, then characters."""
    if token_counter(unit) <= max_tokens:
        return [unit]

    # Try newline boundaries first (preserves code structure).
    lines = unit.split("\n")
    if len(lines) > 1:
        pieces: list[str] = []
        current: list[str] = []
        current_tokens = 0
        for line in lines:
            line_tokens = token_counter(line)
            if current and current_tokens + line_tokens > max_tokens:
                pieces.append("\n".join(current).strip())
                current = []
                current_tokens = 0
            if line_tokens > max_tokens:
                pieces.extend(
                    _split_oversized_unit(line, max_tokens, token_counter, chars_per_token)
                )
            else:
                current.append(line)
                current_tokens += line_tokens
        if current:
            pieces.append("\n".join(current).strip())
        return [p for p in pieces if p]

    # Try sentence boundaries next.
    sentences = _SENTENCE_SPLIT_RE.split(unit)
    if len(sentences) > 1:
        pieces = []
        current = []
        current_tokens = 0
        for sent in sentences:
            sent_tokens = token_counter(sent)
            if current and current_tokens + sent_tokens > max_tokens:
                pieces.append(" ".join(current).strip())
                current = []
                current_tokens = 0
            if sent_tokens > max_tokens:
                pieces.extend(
                    _split_oversized_unit(sent, max_tokens, token_counter, chars_per_token)
                )
            else:
                current.append(sent)
                current_tokens += sent_tokens
        if current:
            pieces.append(" ".join(current).strip())
        return [p for p in pieces if p]

    # Hard word/character slice fallback.
    max_chars = max(64, max_tokens * chars_per_token)
    slices: list[str] = []
    start = 0
    length = len(unit)
    while start < length:
        end = min(length, start + max_chars)
        if end < length:
            ws = unit.rfind(" ", start + max_chars // 2, end)
            if ws > start:
                end = ws
        chunk = unit[start:end].strip()
        if chunk:
            slices.append(chunk)
        start = max(end, start + 1)
    return slices


def _extract_overlap_tail(
    text: str,
    overlap_tokens: int,
    token_counter: Callable[[str], int],
    chars_per_token: int,
) -> str:
    """Take a clean word/line-aligned trailing overlap window."""
    if overlap_tokens <= 0 or not text:
        return ""
    if token_counter(text) <= overlap_tokens:
        return text
    approx_chars = overlap_tokens * chars_per_token
    tail = text[-approx_chars:]
    boundary = tail.find("\n")
    if boundary == -1 or boundary > len(tail) // 2:
        boundary = tail.find(" ")
    if 0 <= boundary < len(tail) - 1:
        tail = tail[boundary + 1 :]
    return tail.strip()


def chunk_sections(
    sections: Iterator[DocumentSection],
    *,
    target_tokens: int = 512,
    overlap_tokens: int = 64,
    chars_per_token: int = 4,
    token_counter: Callable[[str], int] | None = None,
) -> list[ChunkDraft]:
    """Split logical sections into ~512-token chunks with 64-token overlap."""
    counter = token_counter or (lambda t: estimate_token_count(t, chars_per_token))
    drafts: list[ChunkDraft] = []
    chunk_index = 0
    prev_tail = ""
    prev_page: int | None = None

    for section in sections:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", section.text) if p.strip()]
        if not paragraphs:
            continue

        # Flatten oversized paragraphs cleanly.
        units: list[str] = []
        for para in paragraphs:
            units.extend(_split_oversized_unit(para, target_tokens, counter, chars_per_token))

        # Reset overlap when crossing PDF page boundaries only if overlap would be huge.
        current_units: list[str] = []
        current_tokens = 0
        if prev_tail and (prev_page is None or section.page_number == prev_page):
            tail_tokens = counter(prev_tail)
            if tail_tokens < target_tokens // 2:
                current_units.append(prev_tail)
                current_tokens = tail_tokens

        local_cursor = section.char_start
        for unit in units:
            unit_tokens = counter(unit)
            if current_units and current_tokens + unit_tokens > target_tokens:
                content = normalize_text("\n\n".join(current_units))
                if content:
                    drafts.append(
                        ChunkDraft(
                            content=content,
                            content_hash=hash_text(content),
                            token_count=counter(content),
                            heading=section.heading,
                            chunk_index=chunk_index,
                            char_start=local_cursor,
                            char_end=min(section.char_end, local_cursor + len(content)),
                            page_number=section.page_number,
                        )
                    )
                    chunk_index += 1
                    prev_tail = _extract_overlap_tail(
                        content, overlap_tokens, counter, chars_per_token
                    )
                    local_cursor = min(section.char_end, local_cursor + len(content))
                current_units = [prev_tail] if prev_tail else []
                current_tokens = counter(prev_tail) if prev_tail else 0

            current_units.append(unit)
            current_tokens += unit_tokens

        if current_units:
            # Flush section tail chunk.
            content = normalize_text("\n\n".join(current_units))
            # Avoid emitting a redundant chunk containing only the carried overlap tail.
            if content and content != prev_tail:
                drafts.append(
                    ChunkDraft(
                        content=content,
                        content_hash=hash_text(content),
                        token_count=counter(content),
                        heading=section.heading,
                        chunk_index=chunk_index,
                        char_start=local_cursor,
                        char_end=section.char_end,
                        page_number=section.page_number,
                    )
                )
                chunk_index += 1
                prev_tail = _extract_overlap_tail(
                    content, overlap_tokens, counter, chars_per_token
                )
                prev_page = section.page_number

    return drafts


class IngestionService:
    """Validates, deduplicates, chunks, and indexes local files atomically."""

    def __init__(
        self,
        settings: Settings,
        database: Database,
        embeddings: EmbeddingService | None = None,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self._settings = settings
        self._db = database
        self._embeddings = embeddings
        self._audit = audit_logger

    def ingest_file(
        self,
        raw_path: str | Path,
        *,
        allowed_roots: tuple[Path, ...] | None = None,
        compute_embeddings: bool = True,
    ) -> IngestionResult:
        """Ingest one local file with SHA-256 pre-check and chunk-level deduplication."""
        start = time.perf_counter()
        roots = allowed_roots if allowed_roots is not None else self._settings.allowed_ingest_roots
        path = validate_local_path(
            raw_path,
            allowed_roots=roots,
            allowed_extensions=self._settings.allowed_file_extensions,
            must_exist=True,
            max_bytes=self._settings.max_ingest_file_bytes,
        )

        stat = path.stat()
        file_hash = sha256_file(path)
        canonical_path = str(path)
        mime_type, _ = mimetypes.guess_type(path.name)

        # Fast SHA-256 pre-check before parsing.
        conn = self._db.get_connection()
        existing_file = conn.execute(
            "SELECT id, file_hash, chunk_count FROM files WHERE path = ?;",
            (canonical_path,),
        ).fetchone()
        if existing_file is not None and str(existing_file["file_hash"]) == file_hash:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if self._audit:
                self._audit.log(
                    "ingest",
                    action="skip_unchanged",
                    outcome="ok",
                    details={"path": canonical_path, "file_hash": file_hash[:12]},
                )
            return IngestionResult(
                file_id=int(existing_file["id"]),
                path=canonical_path,
                file_hash=file_hash,
                status="skipped_unchanged",
                total_chunks=int(existing_file["chunk_count"]),
                new_chunk_ids=[],
                reused_chunk_ids=[],
                orphaned_chunks_removed=0,
                embedded_count=0,
                duration_ms=round(elapsed_ms, 2),
            )

        token_counter: Callable[[str], int] | None = None
        if self._embeddings is not None:
            token_counter = self._embeddings.count_tokens

        sections = iter_document_sections(path)
        drafts = chunk_sections(
            sections,
            target_tokens=self._settings.chunk_target_tokens,
            overlap_tokens=self._settings.chunk_overlap_tokens,
            chars_per_token=self._settings.chunk_chars_per_token,
            token_counter=token_counter,
        )

        new_chunk_ids: list[int] = []
        reused_chunk_ids: list[int] = []
        orphaned_removed = 0
        status = "updated" if existing_file is not None else "ingested"

        with self._db.write_transaction() as wconn:
            if existing_file is not None:
                file_id = int(existing_file["id"])
                wconn.execute(
                    """
                    UPDATE files
                    SET file_hash = ?, file_size = ?, mime_type = ?, mtime_ns = ?,
                        chunk_count = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                    WHERE id = ?;
                    """,
                    (file_hash, stat.st_size, mime_type, stat.st_mtime_ns, len(drafts), file_id),
                )
                wconn.execute("DELETE FROM file_chunks WHERE file_id = ?;", (file_id,))
            else:
                cur = wconn.execute(
                    """
                    INSERT INTO files (path, file_hash, file_size, mime_type, mtime_ns, chunk_count)
                    VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (canonical_path, file_hash, stat.st_size, mime_type, stat.st_mtime_ns, len(drafts)),
                )
                file_id = int(cur.lastrowid)

            # Deduplicate chunks via SHA-256 content_hash.
            seen_new: set[int] = set()
            seen_reused: set[int] = set()
            for draft in drafts:
                row = wconn.execute(
                    "SELECT id FROM chunks WHERE content_hash = ?;",
                    (draft.content_hash,),
                ).fetchone()
                if row is not None:
                    chunk_id = int(row["id"])
                    if chunk_id not in seen_new and chunk_id not in seen_reused:
                        reused_chunk_ids.append(chunk_id)
                        seen_reused.add(chunk_id)
                else:
                    cur = wconn.execute(
                        """
                        INSERT INTO chunks (content_hash, content, token_count, heading, embedding_status)
                        VALUES (?, ?, ?, ?, 'pending');
                        """,
                        (draft.content_hash, draft.content, draft.token_count, draft.heading),
                    )
                    chunk_id = int(cur.lastrowid)
                    new_chunk_ids.append(chunk_id)
                    seen_new.add(chunk_id)

                wconn.execute(
                    """
                    INSERT INTO file_chunks (file_id, chunk_id, chunk_index, char_start, char_end, page_number)
                    VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (
                        file_id,
                        chunk_id,
                        draft.chunk_index,
                        draft.char_start,
                        draft.char_end,
                        draft.page_number,
                    ),
                )

            # Clean up orphan chunks left behind when a file was updated.
            if existing_file is not None:
                orphaned_removed = self._db.prune_orphan_chunks(conn=wconn)

        embedded_count = 0
        if compute_embeddings and self._embeddings is not None and new_chunk_ids:
            embedded_count = self.embed_chunk_ids(new_chunk_ids)
        total_chunks_count = len(drafts)
        if total_chunks_count > 20:
            del drafts
            gc.collect()

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if self._audit:
            self._audit.log(
                "ingest",
                action=status,
                outcome="ok",
                details={
                    "path": canonical_path,
                    "file_hash": file_hash[:12],
                    "total_chunks": total_chunks_count,
                    "new_chunks": len(new_chunk_ids),
                    "reused_chunks": len(reused_chunk_ids),
                    "orphaned_removed": orphaned_removed,
                    "embedded_count": embedded_count,
                },
            )

        return IngestionResult(
            file_id=file_id,
            path=canonical_path,
            file_hash=file_hash,
            status=status,
            total_chunks=total_chunks_count,
            new_chunk_ids=new_chunk_ids,
            reused_chunk_ids=reused_chunk_ids,
            orphaned_chunks_removed=orphaned_removed,
            embedded_count=embedded_count,
            duration_ms=round(elapsed_ms, 2),
        )

    def prune_missing_files(
        self,
        target_root: Path,
        discovered_paths: set[str],
    ) -> tuple[int, int]:
        """Remove DB file rows under target_root absent from discovered_paths and prune orphans."""
        resolved_root = target_root.expanduser().resolve(strict=False)
        norm_discovered = {os.path.normcase(str(Path(p).resolve(strict=False))) for p in discovered_paths}
        removed_ids: list[int] = []
        removed_paths: list[str] = []

        with self._db.write_transaction() as wconn:
            rows = wconn.execute("SELECT id, path FROM files;").fetchall()
            for row in rows:
                stored_path = Path(str(row["path"])).resolve(strict=False)
                try:
                    stored_path.relative_to(resolved_root)
                except ValueError:
                    continue
                if os.path.normcase(str(stored_path)) not in norm_discovered:
                    removed_ids.append(int(row["id"]))
                    removed_paths.append(str(row["path"]))

            if removed_ids:
                placeholders = ",".join("?" for _ in removed_ids)
                wconn.execute(f"DELETE FROM files WHERE id IN ({placeholders});", removed_ids)
            orphans_pruned = self._db.prune_orphan_chunks(conn=wconn) if removed_ids else 0

        if removed_ids and self._audit:
            self._audit.log(
                "sync",
                action="prune_missing_files",
                outcome="ok",
                details={
                    "root": str(resolved_root),
                    "removed_missing": len(removed_ids),
                    "orphans_pruned": orphans_pruned,
                },
            )
        return len(removed_ids), orphans_pruned

    def embed_chunk_ids(self, chunk_ids: list[int]) -> int:
        """Embed specific chunk IDs via ONNX Runtime and persist to vec_chunks."""
        if not chunk_ids or self._embeddings is None:
            return 0
        rows = self._db.get_chunks_by_ids(chunk_ids)
        if not rows:
            return 0
        ids = [cid for cid, _ in rows]
        texts = [content for _, content in rows]
        try:
            vectors = self._embeddings.embed_to_bytes(texts)
        except Exception as exc:
            logger.error("Embedding generation failed for %d chunks: %s", len(ids), exc)
            self._db.mark_chunks_embedding_failed(ids)
            return 0
        if vectors is None:
            return 0
        return self._db.upsert_chunk_embeddings(list(zip(ids, vectors)))

    def embed_pending_chunks(self, limit: int = 256) -> int:
        """Backfill embeddings for any previously pending chunks."""
        if self._embeddings is None:
            return 0
        pending = self._db.get_pending_chunks(limit=limit)
        if not pending:
            return 0
        ids = [cid for cid, _ in pending]
        texts = [content for _, content in pending]
        vectors = self._embeddings.embed_to_bytes(texts)
        if vectors is None:
            return 0
        return self._db.upsert_chunk_embeddings(list(zip(ids, vectors)))
