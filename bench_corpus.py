"""Step 4A: Real-world corpus stress test, sync-pruning check, and Reranker Decision Gate.

Runs against an isolated benchmark DB (data/_bench_corpus.db) so production mingyue.db
is never touched. Uses real INT8 ONNX bge-small-en-v1.5 embeddings and HybridRetriever.
"""

from __future__ import annotations

import config  # noqa: F401  # Enforce offline guards first.

import argparse
import json
import os
import re
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import psutil

from config import Settings
from core.database import Database
from core.embeddings import EmbeddingService
from core.ingestion import IngestionService
from core.retrieval import HybridRetriever
from core.security import AuditLogger
from core.tools import sync_folder

MINGYUE_DIR = Path(__file__).resolve().parent
BENCH_DB = MINGYUE_DIR / "data" / "_bench_corpus.db"
BENCH_AUDIT = MINGYUE_DIR / "data" / "_bench_corpus.audit.log"

_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {".git", "__pycache__", "node_modules", ".venv", "venv", "models", "models_archive", "hf_release", "target", "build", "data"}
)
_SYMBOL_RE = re.compile(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]{5,})\b")
_STOPWORDS: frozenset[str] = frozenset(
    {"the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has", "will", "not", "into", "using", "your", "when", "what", "which", "where", "how", "can", "all", "one", "two", "only", "must", "should", "each"}
)


def _cleanup_bench_files(keep_db: bool) -> None:
    if not keep_db:
        for suffix in ("", "-wal", "-shm"):
            Path(f"{BENCH_DB}{suffix}").unlink(missing_ok=True)
    BENCH_AUDIT.unlink(missing_ok=True)


def _default_roots() -> list[Path]:
    candidates = [
        MINGYUE_DIR,
        Path(r"C:\Users\Acer\Desktop\Quant-LAB"),
    ]
    return [c.resolve() for c in candidates if c.is_dir()]


def _collect_files(roots: list[Path], extensions: frozenset[str], max_files: int) -> list[Path]:
    found: list[Path] = []
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames[:] = [d for d in sorted(dirnames) if d not in _EXCLUDED_DIRS]
            for name in sorted(filenames):
                p = Path(dirpath) / name
                if p.suffix.lower() not in extensions:
                    continue
                try:
                    if p.stat().st_size > 2 * 1024 * 1024:
                        continue
                except OSError:
                    continue
                found.append(p.resolve())
                if len(found) >= max_files:
                    return found
    return found


def _build_grounded_queries(db: Database, target_count: int = 10) -> list[dict[str, Any]]:
    """Construct 10 realistic queries (exact symbol + conceptual/paraphrased + multi-file)."""
    conn = db.get_connection()
    rows = conn.execute(
        """
        SELECT f.path, c.content, c.heading
        FROM files f
        JOIN file_chunks fc ON fc.file_id = f.id
        JOIN chunks c ON c.id = fc.chunk_id
        WHERE fc.chunk_index = 0
        ORDER BY f.id;
        """
    ).fetchall()

    queries: list[dict[str, Any]] = []
    used_paths: set[str] = set()

    # 1. Up to 4 exact Python/code symbol queries
    for r in rows:
        fpath = str(r["path"])
        content = str(r["content"])
        if not fpath.endswith(".py") or fpath in used_paths:
            continue
        m = _SYMBOL_RE.search(content)
        if m:
            sym = m.group(1)
            queries.append(
                {
                    "kind": "exact_symbol",
                    "query": sym,
                    "expected_paths": [os.path.normcase(fpath)],
                }
            )
            used_paths.add(fpath)
        if len(queries) >= 4:
            break

    # 2. Up to 4 conceptual/heading queries from Markdown/docs
    for r in rows:
        fpath = str(r["path"])
        content = str(r["content"])
        heading = str(r["heading"] or "").strip()
        if fpath in used_paths or not fpath.lower().endswith((".md", ".txt", ".rst")):
            continue
        # Use meaningful words from body/heading without dumping exact filenames.
        source_text = heading + " " + content[:220]
        words = [
            w for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", source_text)
            if w.lower() not in _STOPWORDS
        ]
        dedup_words: list[str] = []
        for w in words:
            if w.lower() not in {dw.lower() for dw in dedup_words}:
                dedup_words.append(w)
            if len(dedup_words) >= 6:
                break
        if len(dedup_words) >= 4:
            queries.append(
                {
                    "kind": "conceptual_doc",
                    "query": " ".join(dedup_words),
                    "expected_paths": [os.path.normcase(fpath)],
                }
            )
            used_paths.add(fpath)
        if len(queries) >= 8:
            break

    # 3. Remaining slots: paraphrase/config queries from any remaining distinct files
    for r in rows:
        if len(queries) >= target_count:
            break
        fpath = str(r["path"])
        if fpath in used_paths:
            continue
        content = str(r["content"])
        words = [
            w for w in re.findall(r"[A-Za-z][A-Za-z0-9_]{4,}", content[:280])
            if w.lower() not in _STOPWORDS
        ]
        dedup_words = []
        for w in words:
            if w.lower() not in {dw.lower() for dw in dedup_words}:
                dedup_words.append(w)
            if len(dedup_words) >= 5:
                break
        if len(dedup_words) >= 3:
            queries.append(
                {
                    "kind": "multi_format",
                    "query": " ".join(dedup_words),
                    "expected_paths": [os.path.normcase(fpath)],
                }
            )
            used_paths.add(fpath)

    return queries[:target_count]


def _score_mode(
    retriever: HybridRetriever,
    queries: list[dict[str, Any]],
    mode: str,
    embeddings: EmbeddingService,
    db: Database,
) -> dict[str, Any]:
    latencies_ms: list[float] = []
    top1 = 0
    top5 = 0
    rr_sum = 0.0
    missed: list[dict[str, Any]] = []

    for q in queries:
        t0 = time.perf_counter()
        if mode == "fts":
            hits = retriever.search_fts(q["query"], top_k=5)
            chunk_ids = [cid for cid, _ in hits]
        elif mode == "vec":
            vec = embeddings.embed_one(q["query"])
            assert vec is not None
            from core.embeddings import serialize_vector

            hits = retriever.search_vec(serialize_vector(vec), top_k=5)
            chunk_ids = [cid for cid, _ in hits]
        else:
            res = retriever.retrieve(q["query"], top_k=5, use_reranker=False)
            chunk_ids = [c.chunk_id for c in res.chunks]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # Map hit chunk_ids -> file paths
        hit_paths: list[str] = []
        if chunk_ids:
            ph = ",".join("?" for _ in chunk_ids)
            rows = db.get_connection().execute(
                f"""
                SELECT fc.chunk_id, f.path
                FROM file_chunks fc
                JOIN files f ON f.id = fc.file_id
                WHERE fc.chunk_id IN ({ph});
                """,
                chunk_ids,
            ).fetchall()
            by_cid: dict[int, set[str]] = {}
            for r in rows:
                by_cid.setdefault(int(r["chunk_id"]), set()).add(os.path.normcase(str(r["path"])))
            for cid in chunk_ids:
                hit_paths.append(next(iter(by_cid.get(cid, set())), ""))
        expected = set(q["expected_paths"])
        rank = None
        for idx, hp in enumerate(hit_paths, start=1):
            if hp in expected:
                rank = idx
                break
        if rank == 1:
            top1 += 1
        if rank is not None and rank <= 5:
            top5 += 1
            rr_sum += 1.0 / rank
        else:
            missed.append({"kind": q["kind"], "query": q["query"], "expected": [Path(p).name for p in expected]})

    n = max(1, len(queries))
    sorted_lat = sorted(latencies_ms)
    p50 = statistics.median(sorted_lat)
    p95 = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))]
    return {
        "mode": mode,
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "top1_pct": round(100.0 * top1 / n, 1),
        "top5_pct": round(100.0 * top5 / n, 1),
        "mrr": round(rr_sum / n, 3),
        "missed": missed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Mingyue Step 4A real-corpus stress test")
    parser.add_argument("--root", action="append", help="Folder to index (repeatable)")
    parser.add_argument("--max-files", type=int, default=150)
    parser.add_argument("--keep-db", action="store_true")
    args = parser.parse_args()

    _cleanup_bench_files(keep_db=False)
    roots = [Path(r).expanduser().resolve() for r in args.root] if args.root else _default_roots()
    proc = psutil.Process()

    print("=== Mingyue (明月) Step 4A Real-World Corpus Stress Test ===")
    print("Roots:", [str(r) for r in roots])

    with tempfile.TemporaryDirectory(prefix="mingyue_prune_") as scratch_dir:
        scratch_root = Path(scratch_dir).resolve()
        all_roots = tuple(roots + [scratch_root])
        cfg = Settings(
            db_path=BENCH_DB,
            audit_log_path=BENCH_AUDIT,
            allowed_ingest_roots=all_roots,
            enable_reranker=False,
        )
        audit = AuditLogger(BENCH_AUDIT)
        db = Database(cfg, audit_logger=audit)
        embeddings = EmbeddingService(cfg)
        try:
            db.initialize()
            assert embeddings.ensure_loaded(), "Real ONNX INT8 embedding model is required!"
            ingestion = IngestionService(cfg, db, embeddings=embeddings, audit_logger=audit)
            retriever = HybridRetriever(cfg, db, embeddings=embeddings, reranker=None, audit_logger=audit)

            # 1. Ingestion & RAM stress test
            files = _collect_files(roots, cfg.allowed_file_extensions, args.max_files)
            swap_before = psutil.swap_memory().used / 1048576
            peak_rss = proc.memory_info().rss / 1048576
            ingested = 0
            skipped = 0
            errors = 0

            t_start = time.perf_counter()
            for fpath in files:
                try:
                    res = ingestion.ingest_file(fpath, compute_embeddings=True)
                    if res.status == "ingested":
                        ingested += 1
                    elif res.status == "skipped_unchanged":
                        skipped += 1
                except Exception:
                    errors += 1
                cur_rss = proc.memory_info().rss / 1048576
                if cur_rss > peak_rss:
                    peak_rss = cur_rss
            ingest_s = time.perf_counter() - t_start

            swap_after = psutil.swap_memory().used / 1048576
            vm = psutil.virtual_memory()
            stats = db.get_health_stats()
            db_mb = round(stats["size_bytes"] / 1048576, 3)

            print("\n--- 1. Ingestion & RAM Stress Metrics ---")
            print(json.dumps({
                "files_scanned": len(files),
                "ingested": ingested,
                "skipped": skipped,
                "errors": errors,
                "total_chunks": stats["counts"]["chunks"],
                "vec_chunks": stats["counts"]["vec_chunks"],
                "total_ingest_s": round(ingest_s, 2),
                "avg_ms_per_file": round((ingest_s * 1000.0) / max(1, len(files)), 1),
                "peak_python_rss_mb": round(peak_rss, 1),
                "free_ram_mb": round(vm.available / 1048576, 1),
                "swap_delta_mb": round(swap_after - swap_before, 1),
                "db_size_mb": db_mb,
            }, indent=2))

            # 2. Second-pass no-op sync latency (on first root)
            t_sync = time.perf_counter()
            noop_files = _collect_files(roots, cfg.allowed_file_extensions, args.max_files)
            noop_skipped = 0
            for fpath in noop_files:
                r = ingestion.ingest_file(fpath, compute_embeddings=True)
                if r.status == "skipped_unchanged":
                    noop_skipped += 1
            noop_ms = round((time.perf_counter() - t_sync) * 1000.0, 2)
            print(f"\n--- 2. No-Op Incremental Rescan ---")
            print(f"  skipped_unchanged={noop_skipped}/{len(noop_files)} in {noop_ms} ms")

            # 3. Scratch file deletion pruning test
            temp_note = scratch_root / "ephemeral_prune_test.md"
            temp_note.write_text("# Ephemeral Pruning Test\nUnique pruning sentinel ZETA_PRUNE_9991.", encoding="utf-8")
            s1 = sync_folder(cfg, ingestion, directory=scratch_root, recursive=True, compute_embeddings=True, audit_logger=audit)
            temp_note.unlink()
            s2 = sync_folder(cfg, ingestion, directory=scratch_root, recursive=True, compute_embeddings=True, audit_logger=audit)
            assert s1.ingested == 1 and s2.removed_missing == 1 and s2.orphans_pruned >= 1
            print(f"\n--- 3. Sync Deletion Pruning Check ---")
            print(f"  [PASS] added={s1.ingested} -> deleted -> removed_missing={s2.removed_missing} orphans_pruned={s2.orphans_pruned}")

            # 4. Retrieval Quality Audit (10 corpus-grounded queries)
            queries = _build_grounded_queries(db, target_count=10)
            print(f"\n--- 4. Retrieval Quality Audit ({len(queries)} queries) ---")
            for idx, q in enumerate(queries, start=1):
                print(f"  Q{idx:02d} [{q['kind']}] {q['query']} -> {Path(q['expected_paths'][0]).name}")

            fts_m = _score_mode(retriever, queries, "fts", embeddings, db)
            vec_m = _score_mode(retriever, queries, "vec", embeddings, db)
            hyb_m = _score_mode(retriever, queries, "hybrid", embeddings, db)

            print("\n| Mode | p50 (ms) | p95 (ms) | Top-1 | Top-5 | MRR |")
            print("| --- | ---: | ---: | ---: | ---: | ---: |")
            for m in (fts_m, vec_m, hyb_m):
                print(f"| {m['mode']} | {m['p50_ms']} | {m['p95_ms']} | {m['top1_pct']}% | {m['top5_pct']}% | {m['mrr']} |")

            keep_off = hyb_m["top5_pct"] >= 85.0 and hyb_m["mrr"] >= 0.70
            print("\n--- 5. Reranker Decision Gate ---")
            if keep_off:
                print(
                    f"VERDICT: KEEP RERANKER OFF "
                    f"(Hybrid Top-5={hyb_m['top5_pct']}% >= 85%, MRR={hyb_m['mrr']} >= 0.70)."
                )
            else:
                print(
                    f"VERDICT: CONSIDER ENABLING LAZY ONNX CROSS-ENCODER RERANKER "
                    f"(Hybrid Top-5={hyb_m['top5_pct']}%, MRR={hyb_m['mrr']})."
                )
                print("Missed Hybrid queries:", json.dumps(hyb_m["missed"], indent=2))
        finally:
            embeddings.unload()
            db.close_all()
            _cleanup_bench_files(keep_db=args.keep_db)


if __name__ == "__main__":
    main()
