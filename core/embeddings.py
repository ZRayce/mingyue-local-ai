"""Lazy-loaded ONNX Runtime INT8 embedding and optional cross-encoder reranker."""

from __future__ import annotations

import gc
import logging
import math
import threading
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from config import Settings
from core.security import verify_model_checksum

logger = logging.getLogger("mingyue.embeddings")

_CANDIDATE_ONNX_FILES: tuple[str, ...] = (
    "model_quantized.onnx",
    "model_int8.onnx",
    "model.onnx",
)


def serialize_vector(vector: np.ndarray | Sequence[float]) -> bytes:
    """Serialize a 1D vector as little-endian float32 bytes for sqlite-vec."""
    arr = np.asarray(vector, dtype="<f4")
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D vector for serialization, got shape {arr.shape}.")
    return arr.tobytes()


def deserialize_vector(blob: bytes) -> np.ndarray:
    """Deserialize little-endian float32 bytes back into a numpy vector."""
    return np.frombuffer(blob, dtype="<f4").copy()


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization with zero-norm protection."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.clip(norms, a_min=1e-12, a_max=None)
    return matrix / norms


def mean_pool(hidden_states: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """Compute attention-mask-weighted mean pooling over token embeddings."""
    if hidden_states.ndim == 2:
        return hidden_states.astype(np.float32, copy=False)
    if hidden_states.ndim != 3:
        raise ValueError(
            f"Unexpected ONNX output shape {hidden_states.shape}; expected 2D or 3D."
        )
    mask = attention_mask.astype(np.float32)[..., None]
    summed = np.sum(hidden_states.astype(np.float32) * mask, axis=1)
    denom = np.clip(np.sum(mask, axis=1), a_min=1e-9, a_max=None)
    return summed / denom


def _discover_onnx_assets(model_dir: Path) -> tuple[Path | None, Path | None]:
    if not model_dir.exists() or not model_dir.is_dir():
        return None, None
    onnx_path: Path | None = None
    for filename in _CANDIDATE_ONNX_FILES:
        candidate = model_dir / filename
        if candidate.is_file():
            onnx_path = candidate
            break
    tokenizer_path = model_dir / "tokenizer.json"
    if not tokenizer_path.is_file():
        tokenizer_path = None
    return onnx_path, tokenizer_path


def estimate_token_count(text: str, chars_per_token: int = 4) -> int:
    """Fast dependency-free fallback token estimate (~4 chars/token)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / chars_per_token))


class EmbeddingService:
    """Lazy-loaded CPU ONNX Runtime INT8 embedder with Rust tokenizers."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.RLock()
        self._session = None
        self._tokenizer = None
        self._input_names: frozenset[str] = frozenset()
        self._model_path: Path | None = None
        self._tokenizer_path: Path | None = None
        self._load_error: str | None = None
        self._missing_logged = False
        self._last_used_mono: float = 0.0
        self._idle_unloads: int = 0

    @property
    def dimension(self) -> int:
        return self._settings.embedding_dim

    @property
    def is_loaded(self) -> bool:
        return self._session is not None and self._tokenizer is not None

    def get_status(self) -> dict[str, object]:
        onnx_path, tok_path = _discover_onnx_assets(self._settings.embedding_model_dir)
        files_present = onnx_path is not None and tok_path is not None
        return {
            "available": files_present and self._load_error is None,
            "loaded": self.is_loaded,
            "idle_unload_s": self._settings.embedder_idle_unload_s,
            "idle_unloads": self._idle_unloads,
            "model_dir": str(self._settings.embedding_model_dir),
            "model_file": str(onnx_path) if onnx_path else None,
            "tokenizer_file": str(tok_path) if tok_path else None,
            "dimension": self._settings.embedding_dim,
            "error": self._load_error,
            "setup_hint": None
            if files_present
            else (
                f"Place an INT8 ONNX embedding model ({' or '.join(_CANDIDATE_ONNX_FILES)}) "
                f"and tokenizer.json inside {self._settings.embedding_model_dir}. "
                "No runtime download will be attempted (offline mode enforced)."
            ),
        }

    def ensure_loaded(self) -> bool:
        """Lazily initialize ONNX Runtime session and tokenizer. Returns True if ready."""
        with self._lock:
            if self.is_loaded:
                return True
            onnx_path, tok_path = _discover_onnx_assets(self._settings.embedding_model_dir)
            if onnx_path is None or tok_path is None:
                if not self._missing_logged:
                    logger.warning(
                        "Local embedding model not found in %s. Place %s + tokenizer.json "
                        "there to enable vector indexing and semantic search. "
                        "Falling back to FTS5 BM25 only until provided.",
                        self._settings.embedding_model_dir,
                        " / ".join(_CANDIDATE_ONNX_FILES),
                    )
                    self._missing_logged = True
                return False

            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer

                verify_model_checksum(
                    onnx_path,
                    self._settings.model_checksums.get(onnx_path.name),
                )
                verify_model_checksum(
                    tok_path,
                    self._settings.model_checksums.get(tok_path.name),
                )

                tokenizer = Tokenizer.from_file(str(tok_path))
                tokenizer.no_padding()
                tokenizer.enable_truncation(max_length=self._settings.embedding_max_length)

                sess_opts = ort.SessionOptions()
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                sess_opts.intra_op_num_threads = self._settings.onnx_intra_op_threads
                sess_opts.inter_op_num_threads = self._settings.onnx_inter_op_threads
                # Return peak activation buffers to Windows instead of hoarding in the CPU arena.
                sess_opts.enable_cpu_mem_arena = False
                sess_opts.enable_mem_pattern = False
                sess_opts.log_severity_level = 3

                session = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                input_names = frozenset(inp.name for inp in session.get_inputs())

                self._tokenizer = tokenizer
                self._session = session
                self._input_names = input_names
                self._model_path = onnx_path
                self._tokenizer_path = tok_path
                self._load_error = None
                self._last_used_mono = time.monotonic()
                logger.info(
                    "Loaded ONNX embedding model %s (inputs=%s, threads=%d).",
                    onnx_path.name,
                    sorted(input_names),
                    self._settings.onnx_intra_op_threads,
                )
                return True
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                logger.error("Failed to load ONNX embedding model: %s", self._load_error)
                return False

    def count_tokens(self, text: str) -> int:
        """Count tokens using the Rust tokenizer when loaded, otherwise fast heuristic."""
        if not text:
            return 0
        if self._tokenizer is not None:
            encoded = self._tokenizer.encode(text)
            return len(encoded.ids)
        return estimate_token_count(text, self._settings.chunk_chars_per_token)

    def _pad_batch(self, encodings: list[object]) -> dict[str, np.ndarray]:
        pad_id = 0
        max_len = max((len(enc.ids) for enc in encodings), default=1)  # type: ignore[attr-defined]
        max_len = max(1, min(max_len, self._settings.embedding_max_length))
        batch_size = len(encodings)

        input_ids = np.full((batch_size, max_len), pad_id, dtype=np.int64)
        attention_mask = np.zeros((batch_size, max_len), dtype=np.int64)
        token_type_ids = np.zeros((batch_size, max_len), dtype=np.int64)

        for row_idx, enc in enumerate(encodings):
            ids = enc.ids[:max_len]  # type: ignore[attr-defined]
            mask = enc.attention_mask[:max_len]  # type: ignore[attr-defined]
            length = len(ids)
            input_ids[row_idx, :length] = ids
            attention_mask[row_idx, :length] = mask
            if hasattr(enc, "type_ids") and enc.type_ids:  # type: ignore[attr-defined]
                token_type_ids[row_idx, :length] = enc.type_ids[:max_len]  # type: ignore[attr-defined]

        feeds: dict[str, np.ndarray] = {}
        if "input_ids" in self._input_names:
            feeds["input_ids"] = input_ids
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = attention_mask
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = token_type_ids
        return feeds

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray | None:
        """Compute L2-normalized float32 embeddings with length-sorted dynamic batching.

        Sorts indices by length to minimize padding waste, then scatters results back
        into the exact original input order. Returns None if the local model is missing.
        """
        n = len(texts)
        if n == 0:
            return np.empty((0, self._settings.embedding_dim), dtype=np.float32)
        if not self.ensure_loaded():
            return None

        assert self._session is not None
        assert self._tokenizer is not None

        batch_size = max(1, self._settings.embedding_batch_size)
        order = sorted(range(n), key=lambda i: len(texts[i]))
        result = np.empty((n, self._settings.embedding_dim), dtype=np.float32)

        with self._lock:
            self._last_used_mono = time.monotonic()
            for start in range(0, n, batch_size):
                batch_indices = order[start : start + batch_size]
                batch_texts = [texts[idx] if texts[idx] else " " for idx in batch_indices]
                encodings = self._tokenizer.encode_batch(batch_texts)
                feeds = self._pad_batch(encodings)
                outputs = self._session.run(None, feeds)
                raw_hidden = np.asarray(outputs[0], dtype=np.float32)
                attn_mask = feeds.get("attention_mask")
                if attn_mask is None:
                    attn_mask = np.ones(raw_hidden.shape[:2], dtype=np.int64)
                pooled = mean_pool(raw_hidden, attn_mask)
                normalized = l2_normalize(pooled).astype(np.float32, copy=False)

                if normalized.shape[1] != self._settings.embedding_dim:
                    raise ValueError(
                        f"Embedding model returned dim={normalized.shape[1]}, "
                        f"expected {self._settings.embedding_dim}."
                    )
                for row_pos, orig_idx in enumerate(batch_indices):
                    result[orig_idx] = normalized[row_pos]

                # Explicitly release intermediate activation/token buffers between batches.
                del encodings, feeds, outputs, raw_hidden, attn_mask, pooled, normalized, batch_texts

        return result

    def embed_one(self, text: str) -> np.ndarray | None:
        """Embed a single text string into a 1D L2-normalized float32 array."""
        matrix = self.embed_texts([text])
        if matrix is None:
            return None
        return matrix[0]

    def embed_to_bytes(self, texts: Sequence[str]) -> list[bytes] | None:
        """Embed texts and serialize each row to little-endian float32 bytes."""
        matrix = self.embed_texts(texts)
        if matrix is None:
            return None
        return [serialize_vector(row) for row in matrix]

    def unload_if_idle(self, idle_seconds: float | None = None) -> bool:
        """Release ONNX session & tokenizer if idle beyond idle_seconds."""
        limit = self._settings.embedder_idle_unload_s if idle_seconds is None else idle_seconds
        if limit <= 0:
            return False
        with self._lock:
            if not self.is_loaded:
                return False
            if (time.monotonic() - self._last_used_mono) < limit:
                return False
            self._session = None
            self._tokenizer = None
            self._input_names = frozenset()
            self._idle_unloads += 1
        gc.collect()
        logger.info("Idle-unloaded ONNX embedding session (returning RAM to OS).")
        return True

    def unload(self) -> None:
        """Release ONNX session and tokenizer memory."""
        with self._lock:
            self._session = None
            self._tokenizer = None
            self._input_names = frozenset()
        gc.collect()


class RerankerService:
    """Optional lazy-loaded ONNX cross-encoder reranker."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.RLock()
        self._session = None
        self._tokenizer = None
        self._input_names: frozenset[str] = frozenset()
        self._load_error: str | None = None
        self._missing_logged = False
        self._last_used_mono: float = 0.0
        self._idle_unloads: int = 0

    @property
    def is_loaded(self) -> bool:
        return self._session is not None and self._tokenizer is not None

    def get_status(self) -> dict[str, object]:
        onnx_path, tok_path = _discover_onnx_assets(self._settings.reranker_model_dir)
        files_present = onnx_path is not None and tok_path is not None
        return {
            "enabled": self._settings.enable_reranker,
            "available": self._settings.enable_reranker and files_present and self._load_error is None,
            "loaded": self.is_loaded,
            "model_dir": str(self._settings.reranker_model_dir),
            "error": self._load_error,
            "setup_hint": None
            if files_present or not self._settings.enable_reranker
            else (
                f"Optional: place cross-encoder ONNX model ({' or '.join(_CANDIDATE_ONNX_FILES)}) "
                f"and tokenizer.json inside {self._settings.reranker_model_dir}."
            ),
        }

    def ensure_loaded(self) -> bool:
        if not self._settings.enable_reranker:
            return False
        with self._lock:
            if self.is_loaded:
                return True
            onnx_path, tok_path = _discover_onnx_assets(self._settings.reranker_model_dir)
            if onnx_path is None or tok_path is None:
                if not self._missing_logged:
                    logger.info(
                        "Optional ONNX reranker not found in %s; using RRF ranking directly.",
                        self._settings.reranker_model_dir,
                    )
                    self._missing_logged = True
                return False
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer

                verify_model_checksum(
                    onnx_path,
                    self._settings.model_checksums.get(onnx_path.name),
                )
                verify_model_checksum(
                    tok_path,
                    self._settings.model_checksums.get(tok_path.name),
                )

                tokenizer = Tokenizer.from_file(str(tok_path))
                tokenizer.no_padding()
                tokenizer.enable_truncation(max_length=self._settings.embedding_max_length)

                sess_opts = ort.SessionOptions()
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                sess_opts.intra_op_num_threads = self._settings.onnx_intra_op_threads
                sess_opts.inter_op_num_threads = self._settings.onnx_inter_op_threads
                sess_opts.enable_cpu_mem_arena = False
                sess_opts.enable_mem_pattern = False
                sess_opts.log_severity_level = 3

                session = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                self._tokenizer = tokenizer
                self._session = session
                self._input_names = frozenset(inp.name for inp in session.get_inputs())
                self._load_error = None
                logger.info("Loaded optional ONNX reranker %s.", onnx_path.name)
                return True
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Failed to load optional ONNX reranker: %s", self._load_error)
                return False

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float] | None:
        """Score (query, passage) pairs into [0, 1] relevance scores, or None if unavailable."""
        if not passages:
            return []
        if not self.ensure_loaded():
            return None

        assert self._session is not None
        assert self._tokenizer is not None

        scores: list[float] = []
        batch_size = min(8, self._settings.embedding_batch_size)

        with self._lock:
            for start in range(0, len(passages), batch_size):
                pairs = [(query, p) for p in passages[start : start + batch_size]]
                encodings = self._tokenizer.encode_batch(pairs)
                max_len = max((len(enc.ids) for enc in encodings), default=1)
                max_len = max(1, min(max_len, self._settings.embedding_max_length))
                bsz = len(encodings)

                input_ids = np.zeros((bsz, max_len), dtype=np.int64)
                attention_mask = np.zeros((bsz, max_len), dtype=np.int64)
                token_type_ids = np.zeros((bsz, max_len), dtype=np.int64)

                for i, enc in enumerate(encodings):
                    ids = enc.ids[:max_len]
                    length = len(ids)
                    input_ids[i, :length] = ids
                    attention_mask[i, :length] = enc.attention_mask[:max_len]
                    if hasattr(enc, "type_ids") and enc.type_ids:
                        token_type_ids[i, :length] = enc.type_ids[:max_len]

                feeds: dict[str, np.ndarray] = {}
                if "input_ids" in self._input_names:
                    feeds["input_ids"] = input_ids
                if "attention_mask" in self._input_names:
                    feeds["attention_mask"] = attention_mask
                if "token_type_ids" in self._input_names:
                    feeds["token_type_ids"] = token_type_ids

                logits = np.asarray(self._session.run(None, feeds)[0], dtype=np.float32)
                if logits.ndim == 2 and logits.shape[1] == 2:
                    # 2-class logits -> probability of class 1 (relevant)
                    shifted = logits - np.max(logits, axis=1, keepdims=True)
                    exps = np.exp(shifted)
                    probs = exps[:, 1] / np.sum(exps, axis=1)
                    scores.extend(float(x) for x in probs)
                else:
                    flat = np.clip(logits.reshape(-1), -50.0, 50.0)
                    probs = 1.0 / (1.0 + np.exp(-flat))
                    scores.extend(float(x) for x in probs)

        return scores

    def unload(self) -> None:
        with self._lock:
            self._session = None
            self._tokenizer = None
            self._input_names = frozenset()
