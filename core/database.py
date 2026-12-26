"""SQLite WAL database manager with FTS5 triggers and sqlite-vec integration."""

from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import sqlite_vec

from config import Settings
from core.security import AuditLogger, restrict_file_permissions

logger = logging.getLogger("mingyue.database")


def _build_schema_sql(embedding_dim: int) -> str:
    if embedding_dim <= 0:
        raise ValueError("embedding_dim must be positive.")
    return f"""
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE,
    file_hash TEXT NOT NULL,
    file_size INTEGER NOT NULL,
    mime_type TEXT,
    mtime_ns INTEGER,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    ingested_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_files_hash ON files(file_hash);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content_hash TEXT NOT NULL UNIQUE,
    content TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    heading TEXT,
    embedding_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (embedding_status IN ('pending', 'ready', 'failed')),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_chunks_status ON chunks(embedding_status);

CREATE TABLE IF NOT EXISTS file_chunks (
    file_id INTEGER NOT NULL,
    chunk_id INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    char_start INTEGER,
    char_end INTEGER,
    page_number INTEGER,
    PRIMARY KEY (file_id, chunk_index),
    FOREIGN KEY (file_id) REFERENCES files(id) ON DELETE CASCADE,
    FOREIGN KEY (chunk_id) REFERENCES chunks(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_file_chunks_chunk ON file_chunks(chunk_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content,
    heading,
    content='chunks',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, content, heading)
    VALUES (new.id, new.content, COALESCE(new.heading, ''));
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content, heading)
    VALUES ('delete', old.id, old.content, COALESCE(old.heading, ''));
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE OF content, heading ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content, heading)
    VALUES ('delete', old.id, old.content, COALESCE(old.heading, ''));
    INSERT INTO chunks_fts(rowid, content, heading)
    VALUES (new.id, new.content, COALESCE(new.heading, ''));
END;

CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
    chunk_id INTEGER PRIMARY KEY,
    embedding float[{embedding_dim}] distance_metric=cosine
);

CREATE TABLE IF NOT EXISTS turn_buffer (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    source_mode TEXT NOT NULL DEFAULT 'chat',
    consolidated INTEGER NOT NULL DEFAULT 0 CHECK (consolidated IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_turn_buffer_session
    ON turn_buffer(session_id, consolidated, id);

CREATE TABLE IF NOT EXISTS memory_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    memory_key TEXT NOT NULL,
    content TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'fact',
    confidence REAL NOT NULL DEFAULT 1.0,
    source_turn_ids TEXT,
    valid_from TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    valid_to TEXT,
    superseded_by INTEGER,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    FOREIGN KEY (superseded_by) REFERENCES memory_items(id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_active ON memory_items(valid_to, memory_key);
CREATE INDEX IF NOT EXISTS idx_memory_session ON memory_items(session_id, valid_to);

CREATE VIRTUAL TABLE IF NOT EXISTS vec_memories USING vec0(
    memory_id INTEGER PRIMARY KEY,
    embedding float[{embedding_dim}] distance_metric=cosine
);

CREATE TABLE IF NOT EXISTS session_state (
    session_id TEXT PRIMARY KEY,
    rolling_summary TEXT NOT NULL DEFAULT '',
    turns_since_consolidation INTEGER NOT NULL DEFAULT 0,
    tokens_since_consolidation INTEGER NOT NULL DEFAULT 0,
    last_consolidated_turn_id INTEGER NOT NULL DEFAULT 0,
    last_consolidated_at TEXT,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
"""


class Database:
    """Thread-safe SQLite manager with WAL mode, FTS5 sync, and sqlite-vec."""

    def __init__(
        self,
        settings: Settings,
        *,
        db_path: Path | None = None,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self._settings = settings
        self._db_path = Path(db_path).resolve() if db_path else settings.db_path
        self._audit = audit_logger
        self._embedding_dim = settings.embedding_dim
        self._local = threading.local()
        self._connections_lock = threading.Lock()
        self._connections: list[sqlite3.Connection] = []
        self._write_lock = threading.RLock()
        self._vec_version: str = "unknown"
        self._initialized = False

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def vec_version(self) -> str:
        return self._vec_version

    def _open_connection(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None gives explicit transaction control (BEGIN IMMEDIATE).
        # Each connection is thread-local during active use; check_same_thread=False
        # lets close_all() cleanly close worker-thread handles during shutdown on Windows.
        conn = sqlite3.connect(
            str(self._db_path),
            timeout=self._settings.sqlite_busy_timeout_ms / 1000.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row

        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)

        conn.execute(f"PRAGMA busy_timeout={self._settings.sqlite_busy_timeout_ms};")
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute(f"PRAGMA cache_size=-{self._settings.sqlite_cache_size_kib};")

        row = conn.execute("SELECT vec_version() AS version;").fetchone()
        self._vec_version = str(row["version"]) if row else "unknown"

        with self._connections_lock:
            self._connections.append(conn)
        return conn

    def get_connection(self) -> sqlite3.Connection:
        """Return the current thread's SQLite connection (lazily opened)."""
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._open_connection()
            self._local.conn = conn
        return conn

    def initialize(self) -> None:
        """Create schema, verify pragmas, and harden database file permissions."""
        with self._write_lock:
            if self._initialized:
                return
            conn = self.get_connection()
            schema_sql = _build_schema_sql(self._embedding_dim)
            conn.executescript(schema_sql)
            # Lightweight forward-compatible migration for existing DBs.
            tb_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(turn_buffer);").fetchall()
            }
            if "source_mode" not in tb_cols:
                conn.execute(
                    "ALTER TABLE turn_buffer ADD COLUMN source_mode TEXT NOT NULL DEFAULT 'chat';"
                )
            # Re-verify foreign_keys/WAL after executescript.
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA journal_mode=WAL;")
            self._harden_db_files()
            self._initialized = True
            logger.info(
                "Database initialized at %s (SQLite %s, sqlite-vec %s, WAL mode).",
                self._db_path,
                sqlite3.sqlite_version,
                self._vec_version,
            )
            if self._audit:
                self._audit.log(
                    "database",
                    action="initialize",
                    outcome="ok",
                    details={
                        "db_path": str(self._db_path),
                        "sqlite_version": sqlite3.sqlite_version,
                        "sqlite_vec_version": self._vec_version,
                    },
                )

    def _harden_db_files(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(f"{self._db_path}{suffix}")
            if candidate.exists():
                restrict_file_permissions(candidate)

    @contextmanager
    def write_transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute statements atomically inside a serialized BEGIN IMMEDIATE transaction."""
        with self._write_lock:
            conn = self.get_connection()
            conn.execute("BEGIN IMMEDIATE;")
            try:
                yield conn
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            else:
                if conn.in_transaction:
                    conn.execute("COMMIT;")

    def upsert_chunk_embeddings(self, items: list[tuple[int, bytes]]) -> int:
        """Atomically persist serialized float32 embeddings and mark chunks ready."""
        if not items:
            return 0
        with self.write_transaction() as conn:
            for chunk_id, vec_bytes in items:
                conn.execute("DELETE FROM vec_chunks WHERE chunk_id = ?;", (chunk_id,))
                conn.execute(
                    "INSERT INTO vec_chunks(chunk_id, embedding) VALUES (?, ?);",
                    (chunk_id, vec_bytes),
                )
                conn.execute(
                    "UPDATE chunks SET embedding_status = 'ready' WHERE id = ?;",
                    (chunk_id,),
                )
        if self._audit:
            self._audit.log(
                "database",
                action="upsert_chunk_embeddings",
                outcome="ok",
                details={"count": len(items)},
            )
        return len(items)

    def mark_chunks_embedding_failed(self, chunk_ids: list[int]) -> None:
        """Mark chunk IDs as failed embedding without breaking ingestion."""
        if not chunk_ids:
            return
        with self.write_transaction() as conn:
            placeholders = ",".join("?" for _ in chunk_ids)
            conn.execute(
                f"UPDATE chunks SET embedding_status = 'failed' WHERE id IN ({placeholders});",
                chunk_ids,
            )

    def get_pending_chunks(self, limit: int = 256) -> list[tuple[int, str]]:
        """Fetch chunks awaiting embedding generation."""
        conn = self.get_connection()
        rows = conn.execute(
            "SELECT id, content FROM chunks WHERE embedding_status = 'pending' ORDER BY id LIMIT ?;",
            (limit,),
        ).fetchall()
        return [(int(row["id"]), str(row["content"])) for row in rows]

    def get_chunks_by_ids(self, chunk_ids: list[int]) -> list[tuple[int, str]]:
        """Fetch (chunk_id, content) pairs for specific chunk IDs."""
        if not chunk_ids:
            return []
        conn = self.get_connection()
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = conn.execute(
            f"SELECT id, content FROM chunks WHERE id IN ({placeholders}) ORDER BY id;",
            chunk_ids,
        ).fetchall()
        return [(int(row["id"]), str(row["content"])) for row in rows]

    def prune_orphan_chunks(self, conn: sqlite3.Connection | None = None) -> int:
        """Delete chunks (and vec_chunks) no longer linked in file_chunks."""

        def _run(c: sqlite3.Connection) -> int:
            orphan_rows = c.execute(
                """
                SELECT c.id FROM chunks c
                LEFT JOIN file_chunks fc ON fc.chunk_id = c.id
                WHERE fc.chunk_id IS NULL;
                """
            ).fetchall()
            orphan_ids = [int(r["id"]) for r in orphan_rows]
            if not orphan_ids:
                return 0
            placeholders = ",".join("?" for _ in orphan_ids)
            c.execute(f"DELETE FROM vec_chunks WHERE chunk_id IN ({placeholders});", orphan_ids)
            c.execute(f"DELETE FROM chunks WHERE id IN ({placeholders});", orphan_ids)
            return len(orphan_ids)

        if conn is not None:
            return _run(conn)
        with self.write_transaction() as wconn:
            return _run(wconn)

    def run_maintenance_hygiene(self) -> dict[str, Any]:
        """Clean orphan chunks/vectors, run PRAGMA optimize, and truncate WAL."""
        with self.write_transaction() as conn:
            orphans_pruned = self.prune_orphan_chunks(conn=conn)
            stray_vec_chunks = conn.execute(
                "SELECT chunk_id FROM vec_chunks WHERE chunk_id NOT IN (SELECT id FROM chunks);"
            ).fetchall()
            if stray_vec_chunks:
                ids = [int(r[0]) for r in stray_vec_chunks]
                ph = ",".join("?" for _ in ids)
                conn.execute(f"DELETE FROM vec_chunks WHERE chunk_id IN ({ph});", ids)
            stray_vec_mems = conn.execute(
                "SELECT memory_id FROM vec_memories WHERE memory_id NOT IN (SELECT id FROM memory_items);"
            ).fetchall()
            if stray_vec_mems:
                ids = [int(r[0]) for r in stray_vec_mems]
                ph = ",".join("?" for _ in ids)
                conn.execute(f"DELETE FROM vec_memories WHERE memory_id IN ({ph});", ids)
            conn.execute("PRAGMA optimize;")

        conn = self.get_connection()
        ckpt_row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
        ckpt_tuple = [int(x) for x in ckpt_row] if ckpt_row is not None else []
        stats = self.get_health_stats()
        size_bytes = int(stats["size_bytes"])
        result = {
            "orphans_pruned": orphans_pruned,
            "stray_vec_chunks_pruned": len(stray_vec_chunks),
            "stray_vec_memories_pruned": len(stray_vec_mems),
            "wal_checkpoint": ckpt_tuple,
            "db_size_bytes": size_bytes,
            "db_size_mb": round(size_bytes / 1048576, 3),
            "counts": stats["counts"],
        }
        if self._audit:
            self._audit.log("database", action="maintenance_hygiene", outcome="ok", details=result)
        return result

    def get_health_stats(self) -> dict[str, Any]:
        """Collect SQLite pragma verification, extension info, and table row counts."""
        conn = self.get_connection()
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        foreign_keys = bool(conn.execute("PRAGMA foreign_keys;").fetchone()[0])
        synchronous = conn.execute("PRAGMA synchronous;").fetchone()[0]
        busy_timeout = conn.execute("PRAGMA busy_timeout;").fetchone()[0]

        counts: dict[str, int] = {}
        for table in (
            "files",
            "chunks",
            "file_chunks",
            "vec_chunks",
            "turn_buffer",
            "memory_items",
            "vec_memories",
            "session_state",
        ):
            counts[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0])

        pending_embeddings = int(
            conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE embedding_status = 'pending';"
            ).fetchone()[0]
        )
        active_memories = int(
            conn.execute(
                "SELECT COUNT(*) FROM memory_items WHERE valid_to IS NULL;"
            ).fetchone()[0]
        )
        fts_ok = False
        try:
            conn.execute("SELECT COUNT(*) FROM chunks_fts;").fetchone()
            fts_ok = True
        except sqlite3.Error:
            fts_ok = False

        db_size = self._db_path.stat().st_size if self._db_path.exists() else 0
        return {
            "path": str(self._db_path),
            "size_bytes": db_size,
            "sqlite_version": sqlite3.sqlite_version,
            "sqlite_vec_version": self._vec_version,
            "journal_mode": str(journal_mode).lower(),
            "foreign_keys": foreign_keys,
            "synchronous": int(synchronous),
            "busy_timeout_ms": int(busy_timeout),
            "fts5_ready": fts_ok,
            "counts": counts,
            "pending_embeddings": pending_embeddings,
            "active_memories": active_memories,
        }

    def close_all(self) -> None:
        """Checkpoint WAL gently and close every open SQLite connection."""
        with self._connections_lock:
            for conn in self._connections:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK;")
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                except sqlite3.Error as exc:
                    logger.debug("WAL checkpoint skipped during close: %s", exc)
                try:
                    conn.close()
                except sqlite3.Error as exc:
                    logger.warning("Failed to close SQLite connection: %s", exc)
            self._connections.clear()
        self._local = threading.local()
        self._initialized = False
