"""Mingyue (明月) configuration and offline environment enforcement.

Offline and telemetry-disabling environment variables are enforced immediately
when this module is imported so no downstream library can trigger outbound
network calls or telemetry.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

# Enforce zero-cloud, zero-telemetry environment guards immediately on import.
OFFLINE_ENV_DEFAULTS: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "OLLAMA_NO_CLOUD": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
    "ANONYMIZED_TELEMETRY": "False",
    "SCARF_NO_ANALYTICS": "1",
    "POSTHOG_DISABLED": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def apply_offline_env_guards() -> dict[str, str]:
    """Force all offline and no-telemetry environment flags in-process."""
    for key, value in OFFLINE_ENV_DEFAULTS.items():
        os.environ[key] = value
    return {key: os.environ[key] for key in OFFLINE_ENV_DEFAULTS}


apply_offline_env_guards()

APP_VERSION: str = "1.1.0"
BASE_DIR: Path = Path(__file__).resolve().parent

SYSTEM_PROMPT: str = (
    "You are Mingyue (明月), a calm, razor-sharp, 100% offline local AI assistant. "
    "Answer concisely and directly unless the user asks for deep detail. When numbered "
    "context excerpts are provided, answer from them and cite their filename inline "
    "(e.g., [notes.md]). Quote or report exact identifiers, codes, keys, and values "
    "verbatim whenever they appear in an excerpt, even if the user names them in the "
    "question. Only say information is not provided if it genuinely does not appear "
    "in any excerpt."
)

ALLOWED_FILE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".rst",
        ".pdf",
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".sql",
        ".sh",
        ".ps1",
        ".rs",
        ".go",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".java",
        ".cs",
        ".html",
        ".css",
    }
)


def _get_local_config_path() -> Path:
    raw = os.environ.get("MINGYUE_LOCAL_CONFIG_PATH", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return (BASE_DIR / "data" / "mingyue.local.json").resolve()


def load_local_config(path: Path | None = None) -> dict[str, Any]:
    """Load optional persistent local user defaults from data/mingyue.local.json."""
    target = path if path is not None else _get_local_config_path()
    if not target.is_file():
        return {}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _parse_int_env(name: str, default: int, minimum: int = 1, local_key: str | None = None) -> int:
    raw = os.environ.get(name)
    if raw is not None and raw.strip():
        value = int(raw.strip())
    elif local_key and local_key in load_local_config():
        value = int(load_local_config()[local_key])
    else:
        value = default
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _parse_float_env(name: str, default: float, local_key: str | None = None) -> float:
    raw = os.environ.get(name)
    if raw is not None and raw.strip():
        return float(raw.strip())
    if local_key and local_key in load_local_config():
        return float(load_local_config()[local_key])
    return default


def _parse_str_env(name: str, default: str, local_key: str | None = None) -> str:
    raw = os.environ.get(name)
    if raw is not None and raw.strip():
        return raw.strip()
    if local_key and local_key in load_local_config():
        val = str(load_local_config()[local_key]).strip()
        if val:
            return val
    return default


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_allowed_roots() -> tuple[Path, ...]:
    raw = os.environ.get("MINGYUE_ALLOWED_INGEST_ROOTS", "").strip()
    if raw:
        entries = raw.split(os.pathsep)
    else:
        local_roots = load_local_config().get("allowed_ingest_roots")
        if isinstance(local_roots, list):
            entries = [str(e) for e in local_roots]
        elif isinstance(local_roots, str) and local_roots.strip():
            entries = local_roots.split(os.pathsep)
        else:
            return (BASE_DIR.resolve(),)
    roots: list[Path] = []
    for entry in entries:
        cleaned = entry.strip()
        if cleaned:
            roots.append(Path(cleaned).expanduser().resolve())
    return tuple(roots) if roots else (BASE_DIR.resolve(),)


def _parse_profile() -> Literal["eco", "balanced"]:
    raw = _parse_str_env("MINGYUE_PROFILE", "eco", local_key="performance_profile").lower()
    if raw not in {"eco", "balanced"}:
        raise ValueError(
            f"Unsupported MINGYUE_PROFILE={raw!r}. Expected 'eco' or 'balanced'."
        )
    return raw  # type: ignore[return-value]


PROFILE_PRESETS: dict[str, dict[str, Any]] = {
    "eco": {
        "n_ctx": 2048,
        "llama_threads": 3,
        "chat_max_tokens": 220,
        "rag_context_budget": 550,
        "rag_top_k": 3,
        "llama_process_priority": "BelowNormal",
        "llama_batch_size": 256,
        "llama_ubatch_size": 128,
    },
    "balanced": {
        "n_ctx": 3072,
        "llama_threads": 3,
        "chat_max_tokens": 420,
        "rag_context_budget": 950,
        "rag_top_k": 4,
        "llama_process_priority": "BelowNormal",
        "llama_batch_size": 256,
        "llama_ubatch_size": 128,
    },
}


def _parse_backend() -> Literal["ollama", "llama_cpp", "llama_server"]:
    raw = _parse_str_env("MINGYUE_INFERENCE_BACKEND", "llama_server", local_key="inference_backend").lower()
    if raw not in {"ollama", "llama_cpp", "llama_server"}:
        raise ValueError(
            f"Unsupported MINGYUE_INFERENCE_BACKEND={raw!r}. "
            "Expected 'llama_server', 'ollama', or 'llama_cpp'."
        )
    return raw  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable runtime settings tailored for an 8GB RAM Windows 11 laptop."""

    # Identity & server (strictly loopback)
    app_name: str = "Mingyue (明月)"
    app_version: str = APP_VERSION
    host: str = "127.0.0.1"
    port: int = field(default_factory=lambda: _parse_int_env("MINGYUE_PORT", 8000))

    # Paths
    base_dir: Path = BASE_DIR
    data_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("MINGYUE_DATA_DIR", str(BASE_DIR / "data"))
        )
        .expanduser()
        .resolve()
    )
    db_path: Path = field(
        default_factory=lambda: Path(
            _parse_str_env("MINGYUE_DB_PATH", str(BASE_DIR / "data" / "mingyue.db"), local_key="db_path")
        )
        .expanduser()
        .resolve()
    )
    audit_log_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("MINGYUE_AUDIT_LOG_PATH", str(BASE_DIR / "data" / "audit.log"))
        )
        .expanduser()
        .resolve()
    )
    models_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("MINGYUE_MODELS_DIR", str(BASE_DIR / "data" / "models"))
        )
        .expanduser()
        .resolve()
    )
    embedding_model_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "MINGYUE_EMBEDDING_MODEL_DIR",
                str(BASE_DIR / "data" / "models" / "bge-small-en-v1.5-onnx"),
            )
        )
        .expanduser()
        .resolve()
    )
    reranker_model_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "MINGYUE_RERANKER_MODEL_DIR",
                str(BASE_DIR / "data" / "models" / "bge-reranker-base-onnx"),
            )
        )
        .expanduser()
        .resolve()
    )
    llm_gguf_path: Path = field(
        default_factory=lambda: Path(
            _parse_str_env(
                "MINGYUE_LLM_GGUF_PATH",
                (
                    r"C:\Users\Acer\Desktop\Quant-LAB\models\qwen-1.5b-Q4_K_M.gguf"
                    if Path(r"C:\Users\Acer\Desktop\Quant-LAB\models\qwen-1.5b-Q4_K_M.gguf").is_file()
                    else str(BASE_DIR / "data" / "models" / "model.gguf")
                ),
                local_key="gguf_model_path",
            )
        )
        .expanduser()
        .resolve()
    )

    # Verified SHA-256 checksums for local model integrity checks (filename -> hex digest).
    model_checksums: dict[str, str] = field(
        default_factory=lambda: {
            "model_quantized.onnx": "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4",
            "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
            "qwen-1.5b-Q4_K_M.gguf": "e0388a02d822c6ceda089b6f941894f69e906f2752a577598b301f47b72fde46",
        }
    )

    # Static system prompt (kept immutable for KV-cache prefix reuse)
    system_prompt: str = SYSTEM_PROMPT

    # Performance profile (eco default for 8GB RAM laptops, or balanced)
    performance_profile: Literal["eco", "balanced"] = field(default_factory=_parse_profile)
    chat_max_tokens: int = 220
    llama_process_priority: str = "BelowNormal"
    llama_batch_size: int = 256
    llama_ubatch_size: int = 128
    llama_ngl: int = field(
        default_factory=lambda: _parse_int_env("MINGYUE_LLAMA_NGL", 0, 0, local_key="llama_ngl")
    )

    # Context window budget splits (profile-aware; scaled proportionally if overridden)
    n_ctx: int = field(default_factory=lambda: _parse_int_env("MINGYUE_N_CTX", 0, 0, local_key="n_ctx"))
    system_token_budget: int = 400
    memory_token_budget: int = 400
    retrieved_token_budget: int = 1200
    history_token_budget: int = 1300
    generation_headroom_tokens: int = 796

    # Chunking & ingestion
    chunk_target_tokens: int = 512
    chunk_overlap_tokens: int = 64
    chunk_chars_per_token: int = 4
    max_ingest_file_bytes: int = 25 * 1024 * 1024
    allowed_ingest_roots: tuple[Path, ...] = field(default_factory=_parse_allowed_roots)
    allowed_file_extensions: frozenset[str] = ALLOWED_FILE_EXTENSIONS

    # Embeddings & reranking (ONNX Runtime INT8 CPU-friendly)
    embedding_dim: int = 384
    embedding_batch_size: int = field(
        default_factory=lambda: _parse_int_env(
            "MINGYUE_EMBEDDING_BATCH_SIZE", 6, 1, local_key="embedding_batch_size"
        )
    )
    embedding_max_length: int = 512
    onnx_intra_op_threads: int = field(
        default_factory=lambda: _parse_int_env("MINGYUE_ONNX_THREADS", 2)
    )
    onnx_inter_op_threads: int = 1
    embedder_idle_unload_s: float = field(
        default_factory=lambda: max(
            0.0,
            _parse_float_env(
                "MINGYUE_EMBEDDER_IDLE_UNLOAD_S", 180.0, local_key="embedder_idle_unload_s"
            ),
        )
    )
    enable_reranker: bool = field(
        default_factory=lambda: _parse_bool_env("MINGYUE_ENABLE_RERANKER", True)
    )

    # Hybrid retrieval (FTS5 BM25 + sqlite-vec KNN + RRF)
    fts_top_k: int = 20
    vec_top_k: int = 20
    rrf_k: int = 60
    rerank_candidates: int = 20
    default_retrieval_top_k: int = 0
    rag_min_vec_similarity: float = 0.38

    # Local inference backend
    inference_backend: Literal["ollama", "llama_cpp", "llama_server"] = field(
        default_factory=_parse_backend
    )
    llama_server_url: str = field(
        default_factory=lambda: _parse_str_env(
            "MINGYUE_LLAMA_SERVER_URL", "http://127.0.0.1:8081", local_key="llama_server_url"
        )
    )
    llama_server_model: str = field(
        default_factory=lambda: os.environ.get(
            "MINGYUE_LLAMA_SERVER_MODEL", "qwen-1.5b-Q4_K_M"
        ).strip()
    )
    ollama_base_url: str = field(
        default_factory=lambda: _parse_str_env(
            "MINGYUE_OLLAMA_BASE_URL", "http://127.0.0.1:11434", local_key="ollama_base_url"
        )
    )
    ollama_model: str = field(
        default_factory=lambda: _parse_str_env(
            "MINGYUE_OLLAMA_MODEL", "qwen2.5:3b-instruct-q4_K_M", local_key="ollama_model"
        )
    )
    ollama_keep_alive: str = field(
        default_factory=lambda: os.environ.get("MINGYUE_OLLAMA_KEEP_ALIVE", "5m").strip()
    )
    llama_cpp_threads: int = field(
        default_factory=lambda: _parse_int_env("MINGYUE_LLAMA_THREADS", 3, local_key="llama_threads")
    )
    llama_cpp_n_gpu_layers: int = field(
        default_factory=lambda: _parse_int_env("MINGYUE_LLAMA_GPU_LAYERS", 0, minimum=0)
    )
    inference_temperature: float = field(
        default_factory=lambda: _parse_float_env("MINGYUE_TEMPERATURE", 0.2)
    )
    inference_top_p: float = field(
        default_factory=lambda: _parse_float_env("MINGYUE_TOP_P", 0.9)
    )
    inference_timeout_seconds: float = field(
        default_factory=lambda: _parse_float_env("MINGYUE_INFERENCE_TIMEOUT", 120.0)
    )

    # Memory consolidation
    memory_similarity_threshold: float = 0.85
    memory_exact_duplicate_threshold: float = 0.97
    memory_trigger_turn_count: int = 6
    memory_trigger_token_count: int = 1000
    max_active_memories_in_prompt: int = 12
    consolidation_max_tokens: int = field(
        default_factory=lambda: _parse_int_env(
            "MINGYUE_CONSOLIDATION_MAX_TOKENS", 280, 64, local_key="consolidation_max_tokens"
        )
    )
    consolidation_idle_delay_s: float = field(
        default_factory=lambda: max(
            0.0,
            _parse_float_env(
                "MINGYUE_CONSOLIDATION_IDLE_DELAY_S", 25.0, local_key="consolidation_idle_delay_s"
            ),
        )
    )
    consolidation_min_free_ram_mb: int = field(
        default_factory=lambda: _parse_int_env(
            "MINGYUE_CONSOLIDATION_MIN_FREE_RAM_MB",
            450,
            0,
            local_key="consolidation_min_free_ram_mb",
        )
    )
    tool_approval_ttl_s: float = field(
        default_factory=lambda: max(
            5.0, _parse_float_env("MINGYUE_TOOL_APPROVAL_TTL_S", 300.0)
        )
    )
    tool_router_max_tokens: int = 160

    # Security
    strict_offline_network_guard: bool = field(
        default_factory=lambda: _parse_bool_env("MINGYUE_STRICT_NETWORK_GUARD", True)
    )
    require_api_token: bool = field(
        default_factory=lambda: _parse_bool_env("MINGYUE_REQUIRE_API_TOKEN", True)
    )
    api_token: str | None = field(
        default_factory=lambda: os.environ.get("MINGYUE_API_TOKEN", "").strip() or None
    )
    session_token_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get(
                "MINGYUE_SESSION_TOKEN_PATH",
                str(BASE_DIR / "data" / ".session_token"),
            )
        )
        .expanduser()
        .resolve()
    )
    auto_background_consolidation: bool = field(
        default_factory=lambda: _parse_bool_env("MINGYUE_AUTO_CONSOLIDATE", True)
    )
    audit_log_max_bytes: int = 5 * 1024 * 1024
    sqlite_busy_timeout_ms: int = 5000
    sqlite_cache_size_kib: int = 16384

    def __post_init__(self) -> None:
        if self.host != "127.0.0.1":
            raise ValueError(f"Mingyue must bind strictly to 127.0.0.1, got {self.host!r}")
        # Apply eco/balanced profile defaults unless explicitly overridden.
        preset = PROFILE_PRESETS.get(self.performance_profile, PROFILE_PRESETS["eco"])
        if self.n_ctx <= 0:
            object.__setattr__(self, "n_ctx", int(preset["n_ctx"]))
        if self.default_retrieval_top_k <= 0:
            object.__setattr__(self, "default_retrieval_top_k", int(preset["rag_top_k"]))
        object.__setattr__(self, "chat_max_tokens", int(preset["chat_max_tokens"]))
        object.__setattr__(self, "llama_process_priority", str(preset["llama_process_priority"]))
        object.__setattr__(self, "llama_batch_size", int(preset["llama_batch_size"]))
        object.__setattr__(self, "llama_ubatch_size", int(preset["llama_ubatch_size"]))
        if self.retrieved_token_budget == 1200:
            object.__setattr__(self, "retrieved_token_budget", int(preset["rag_context_budget"]))
        # Support overriding the active GGUF SHA-256 via env var or data/mingyue.local.json.
        gguf_hash_override = _parse_str_env("MINGYUE_LLM_GGUF_SHA256", "", local_key="gguf_sha256")
        if gguf_hash_override:
            merged_checksums = dict(self.model_checksums)
            merged_checksums[self.llm_gguf_path.name] = gguf_hash_override.lower()
            object.__setattr__(self, "model_checksums", merged_checksums)
        total_budget = (
            self.system_token_budget
            + self.memory_token_budget
            + self.retrieved_token_budget
            + self.history_token_budget
            + self.generation_headroom_tokens
        )
        if total_budget > self.n_ctx:
            scale = self.n_ctx / total_budget
            sys_b = max(120, int(self.system_token_budget * scale))
            mem_b = max(100, int(self.memory_token_budget * scale))
            ret_b = max(256, int(self.retrieved_token_budget * scale))
            hist_b = max(128, int(self.history_token_budget * scale))
            gen_b = max(64, self.n_ctx - (sys_b + mem_b + ret_b + hist_b))
            object.__setattr__(self, "system_token_budget", sys_b)
            object.__setattr__(self, "memory_token_budget", mem_b)
            object.__setattr__(self, "retrieved_token_budget", ret_b)
            object.__setattr__(self, "history_token_budget", hist_b)
            object.__setattr__(self, "generation_headroom_tokens", gen_b)
        if not (0.0 < self.memory_similarity_threshold <= 1.0):
            raise ValueError("memory_similarity_threshold must be in (0, 1].")
        if self.chunk_overlap_tokens >= self.chunk_target_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_target_tokens.")

    def ensure_directories(self) -> None:
        """Create local runtime directories if missing."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)


SETTINGS = Settings()


def get_settings() -> Settings:
    """Return the process-wide immutable settings instance."""
    return SETTINGS
