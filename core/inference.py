"""Local inference adapters (loopback Ollama or llama-cpp-python) and context budgeting."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncIterator, Callable, Sequence

import httpx

from config import Settings
from core.embeddings import estimate_token_count
from core.security import validate_loopback_url, verify_model_checksum

logger = logging.getLogger("mingyue.inference")


class InferenceUnavailableError(RuntimeError):
    """Raised when the configured local LLM backend is unreachable or missing."""


@dataclass(frozen=True, slots=True)
class PreparedPrompt:
    """Budget-trimmed chat messages preserving static system prompt prefix."""

    messages: list[dict[str, str]]
    system_tokens: int
    memory_tokens: int
    retrieved_tokens: int
    history_tokens: int
    user_tokens: int
    trimmed_history_turns: int
    total_prompt_tokens: int
    generation_headroom: int


def _truncate_to_token_budget(
    text: str,
    max_tokens: int,
    token_counter: Callable[[str], int],
    chars_per_token: int = 4,
) -> str:
    if max_tokens <= 0 or not text:
        return ""
    if token_counter(text) <= max_tokens:
        return text
    target_chars = max(32, max_tokens * chars_per_token)
    clipped = text[:target_chars].rstrip()
    while clipped and token_counter(clipped) > max_tokens:
        target_chars = int(target_chars * 0.85)
        if target_chars < 16:
            return ""
        clipped = text[:target_chars].rstrip()
    return clipped


class PromptBudgeter:
    """Enforces strict n_ctx budgets while keeping system prompt prefix static."""

    def __init__(
        self,
        settings: Settings,
        token_counter: Callable[[str], int] | None = None,
    ) -> None:
        self._settings = settings
        self._counter = token_counter or (
            lambda text: estimate_token_count(text, settings.chunk_chars_per_token)
        )

    def build_messages(
        self,
        *,
        user_message: str,
        history: Sequence[dict[str, str]],
        memory_block: str = "",
        retrieved_block: str = "",
    ) -> PreparedPrompt:
        """Assemble prompt with byte-stable prefix for --cache-prompt KV reuse:
        1. Static System Prompt (never changes)
        2. Stable Local Memory block (changes only on consolidation)
        3. Prior Conversation History (trimmed oldest-first only near n_ctx)
        4. Per-turn Retrieved RAG Excerpts + Current User Message at the very end
        """
        s = self._settings
        messages: list[dict[str, str]] = [{"role": "system", "content": s.system_prompt}]
        system_tokens = self._counter(s.system_prompt) + 4

        memory_tokens = 0
        clipped_memory = _truncate_to_token_budget(
            memory_block.strip(),
            s.memory_token_budget,
            self._counter,
            s.chunk_chars_per_token,
        )
        if clipped_memory:
            mem_msg = f"## Local Memory\n{clipped_memory}"
            messages.append({"role": "system", "content": mem_msg})
            memory_tokens = self._counter(mem_msg) + 4

        retrieved_tokens = 0
        clipped_retrieved = _truncate_to_token_budget(
            retrieved_block.strip(),
            s.retrieved_token_budget,
            self._counter,
            s.chunk_chars_per_token,
        )
        if clipped_retrieved:
            final_user_content = (
                "Context excerpts (copy exact identifiers, codes, and values verbatim when present):\n\n"
                f"{clipped_retrieved}\n\n"
                f"Question: {user_message}"
            )
            retrieved_tokens = self._counter(clipped_retrieved) + 16
            user_tokens = self._counter(user_message) + 4
        else:
            final_user_content = user_message
            user_tokens = self._counter(user_message) + 4

        max_prompt_tokens = s.n_ctx - s.generation_headroom_tokens
        available_for_history = min(
            s.history_token_budget,
            max(0, max_prompt_tokens - system_tokens - memory_tokens - retrieved_tokens - user_tokens),
        )

        kept_reversed: list[dict[str, str]] = []
        used_history = 0
        for turn in reversed(history):
            role = turn.get("role", "user")
            content = turn.get("content", "")
            if role not in {"user", "assistant"} or not content:
                continue
            turn_tokens = self._counter(content) + 4
            if used_history + turn_tokens > available_for_history:
                break
            kept_reversed.append({"role": role, "content": content})
            used_history += turn_tokens

        kept_history = list(reversed(kept_reversed))
        trimmed_count = max(
            0,
            len([t for t in history if t.get("role") in {"user", "assistant"}]) - len(kept_history),
        )
        messages.extend(kept_history)
        messages.append({"role": "user", "content": final_user_content})

        total_prompt = system_tokens + memory_tokens + retrieved_tokens + used_history + user_tokens
        return PreparedPrompt(
            messages=messages,
            system_tokens=system_tokens,
            memory_tokens=memory_tokens,
            retrieved_tokens=retrieved_tokens,
            history_tokens=used_history,
            user_tokens=user_tokens,
            trimmed_history_turns=trimmed_count,
            total_prompt_tokens=total_prompt,
            generation_headroom=max(0, s.n_ctx - total_prompt),
        )


class InferenceBackend(ABC):
    """Abstract local-only inference adapter."""

    @property
    @abstractmethod
    def backend_name(self) -> str: ...

    @abstractmethod
    async def get_status(self) -> dict[str, object]: ...

    @abstractmethod
    async def stream_chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        cancel_event: asyncio.Event | None = None,
        timings_out: dict[str, object] | None = None,
    ) -> AsyncIterator[str]: ...

    @abstractmethod
    async def generate_json(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = 768,
        temperature: float = 0.0,
        json_schema: dict[str, object] | None = None,
    ) -> str: ...

    async def close(self) -> None:
        return None


class OllamaBackend(InferenceBackend):
    """Loopback-only Ollama HTTP client (trust_env=False prevents proxy hijacking)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._base_url = validate_loopback_url(settings.ollama_base_url).rstrip("/")
        self._model = settings.ollama_model
        self._client: httpx.AsyncClient | None = None

    @property
    def backend_name(self) -> str:
        return "ollama"

    def _get_client(self) -> httpx.AsyncClient:
        validate_loopback_url(self._base_url)
        if self._client is None or self._client.is_closed:
            timeout = httpx.Timeout(
                connect=3.0,
                read=self._settings.inference_timeout_seconds,
                write=10.0,
                pool=5.0,
            )
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=timeout,
                trust_env=False,
            )
        return self._client

    async def get_status(self) -> dict[str, object]:
        validate_loopback_url(self._base_url)
        try:
            async with httpx.AsyncClient(
                base_url=self._base_url,
                timeout=httpx.Timeout(1.5),
                trust_env=False,
            ) as client:
                resp = await client.get("/api/tags")
                resp.raise_for_status()
                payload = resp.json()
                models = [str(m.get("name", "")) for m in payload.get("models", [])]
                model_present = any(
                    m == self._model or m.startswith(self._model.split(":")[0])
                    for m in models
                )
                return {
                    "backend": "ollama",
                    "available": True,
                    "base_url": self._base_url,
                    "configured_model": self._model,
                    "model_installed": model_present,
                    "installed_models": models,
                    "setup_hint": None
                    if model_present
                    else f"Run locally: ollama pull {self._model} (with OLLAMA_NO_CLOUD=1).",
                }
        except Exception as exc:
            return {
                "backend": "ollama",
                "available": False,
                "base_url": self._base_url,
                "configured_model": self._model,
                "model_installed": False,
                "error": f"{type(exc).__name__}: {exc}",
                "setup_hint": (
                    f"Start Ollama bound to 127.0.0.1:11434 with OLLAMA_NO_CLOUD=1 "
                    f"and ensure model {self._model!r} is available locally."
                ),
            }

    async def stream_chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        cancel_event: asyncio.Event | None = None,
        timings_out: dict[str, object] | None = None,
    ) -> AsyncIterator[str]:
        _ = timings_out
        client = self._get_client()
        options: dict[str, object] = {
            "num_ctx": self._settings.n_ctx,
            "temperature": (
                self._settings.inference_temperature if temperature is None else temperature
            ),
            "top_p": self._settings.inference_top_p,
        }
        if max_tokens is not None and max_tokens > 0:
            options["num_predict"] = max_tokens

        body = {
            "model": self._model,
            "messages": list(messages),
            "stream": True,
            "keep_alive": self._settings.ollama_keep_alive,
            "options": options,
        }
        try:
            async with client.stream("POST", "/api/chat", json=body) as resp:
                if resp.status_code >= 400:
                    err_text = (await resp.aread()).decode("utf-8", errors="replace")
                    raise InferenceUnavailableError(
                        f"Ollama returned HTTP {resp.status_code}: {err_text[:300]}"
                    )
                async for line in resp.aiter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    if not line:
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise InferenceUnavailableError(f"Ollama error: {data['error']}")
                    token = data.get("message", {}).get("content", "")
                    if token:
                        yield str(token)
                    if data.get("done"):
                        break
        except httpx.HTTPError as exc:
            raise InferenceUnavailableError(
                f"Cannot reach loopback Ollama at {self._base_url}: {exc}. "
                f"Ensure Ollama is running locally with model {self._model!r}."
            ) from exc

    async def generate_json(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = 768,
        temperature: float = 0.0,
        json_schema: dict[str, object] | None = None,
    ) -> str:
        _ = json_schema
        client = self._get_client()
        body = {
            "model": self._model,
            "messages": list(messages),
            "stream": False,
            "format": "json",
            "keep_alive": self._settings.ollama_keep_alive,
            "options": {
                "num_ctx": self._settings.n_ctx,
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }
        try:
            resp = await client.post("/api/chat", json=body)
            if resp.status_code >= 400:
                raise InferenceUnavailableError(
                    f"Ollama JSON request failed (HTTP {resp.status_code}): {resp.text[:300]}"
                )
            data = resp.json()
            return str(data.get("message", {}).get("content", ""))
        except httpx.HTTPError as exc:
            raise InferenceUnavailableError(
                f"Cannot reach loopback Ollama at {self._base_url}: {exc}"
            ) from exc

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None


class LlamaCppBackend(InferenceBackend):
    """Optional in-process llama-cpp-python backend for quantized GGUF models."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.RLock()
        self._llm = None
        self._load_error: str | None = None

    @property
    def backend_name(self) -> str:
        return "llama_cpp"

    def _ensure_loaded(self) -> None:
        with self._lock:
            if self._llm is not None:
                return
            model_path = self._settings.llm_gguf_path
            if not model_path.is_file():
                raise InferenceUnavailableError(
                    f"Local GGUF model not found at {model_path}. "
                    "Place a quantized Q4_K_M / Q5_K_M GGUF file there or switch "
                    "MINGYUE_INFERENCE_BACKEND=ollama."
                )
            try:
                from llama_cpp import Llama
            except ImportError as exc:
                raise InferenceUnavailableError(
                    "llama-cpp-python is not installed. Install it optionally or use "
                    "MINGYUE_INFERENCE_BACKEND=ollama."
                ) from exc

            verify_model_checksum(
                model_path,
                self._settings.model_checksums.get(model_path.name),
            )
            try:
                self._llm = Llama(
                    model_path=str(model_path),
                    n_ctx=self._settings.n_ctx,
                    n_threads=self._settings.llama_cpp_threads,
                    n_gpu_layers=self._settings.llama_cpp_n_gpu_layers,
                    verbose=False,
                )
                self._load_error = None
                logger.info("Loaded GGUF model %s via llama-cpp-python.", model_path.name)
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                raise InferenceUnavailableError(
                    f"Failed to load GGUF model {model_path}: {self._load_error}"
                ) from exc

    async def get_status(self) -> dict[str, object]:
        model_exists = self._settings.llm_gguf_path.is_file()
        pkg_installed = False
        try:
            import importlib.util

            pkg_installed = importlib.util.find_spec("llama_cpp") is not None
        except Exception:
            pkg_installed = False
        return {
            "backend": "llama_cpp",
            "available": model_exists and pkg_installed and self._load_error is None,
            "loaded": self._llm is not None,
            "model_path": str(self._settings.llm_gguf_path),
            "model_exists": model_exists,
            "package_installed": pkg_installed,
            "error": self._load_error,
            "setup_hint": None
            if (model_exists and pkg_installed)
            else (
                f"Install llama-cpp-python and place a quantized GGUF at "
                f"{self._settings.llm_gguf_path}."
            ),
        }

    async def stream_chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        cancel_event: asyncio.Event | None = None,
        timings_out: dict[str, object] | None = None,
    ) -> AsyncIterator[str]:
        _ = timings_out
        self._ensure_loaded()
        assert self._llm is not None

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | BaseException | None] = asyncio.Queue()
        stop_flag = threading.Event()
        temp = self._settings.inference_temperature if temperature is None else temperature
        limit = max_tokens if max_tokens and max_tokens > 0 else self._settings.generation_headroom_tokens

        def _producer() -> None:
            try:
                with self._lock:
                    stream = self._llm.create_chat_completion(
                        messages=list(messages),
                        max_tokens=limit,
                        temperature=temp,
                        top_p=self._settings.inference_top_p,
                        stream=True,
                    )
                    for chunk in stream:
                        if stop_flag.is_set():
                            break
                        delta = chunk.get("choices", [{}])[0].get("delta", {})
                        token = delta.get("content", "")
                        if token:
                            loop.call_soon_threadsafe(queue.put_nowait, str(token))
            except BaseException as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        thread = threading.Thread(target=_producer, daemon=True)
        thread.start()
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    stop_flag.set()
                    break
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop_flag.set()

    async def generate_json(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = 768,
        temperature: float = 0.0,
        json_schema: dict[str, object] | None = None,
    ) -> str:
        _ = json_schema
        self._ensure_loaded()
        assert self._llm is not None

        def _run() -> str:
            with self._lock:
                response = self._llm.create_chat_completion(
                    messages=list(messages),
                    max_tokens=max_tokens,
                    temperature=temperature,
                    response_format={"type": "json_object"},
                )
                return str(response["choices"][0]["message"]["content"])

        return await asyncio.to_thread(_run)

    async def close(self) -> None:
        with self._lock:
            self._llm = None


class LlamaServerBackend(InferenceBackend):
    """Loopback-only llama.cpp llama-server HTTP client (OpenAI-compatible API)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._base_url = validate_loopback_url(settings.llama_server_url).rstrip("/")
        self._model = settings.llama_server_model
        self._client: httpx.AsyncClient | None = None

    @property
    def backend_name(self) -> str:
        return "llama_server"

    def _get_client(self) -> httpx.AsyncClient:
        validate_loopback_url(self._base_url)
        if self._client is None or self._client.is_closed:
            timeout = httpx.Timeout(
                connect=3.0,
                read=self._settings.inference_timeout_seconds,
                write=10.0,
                pool=5.0,
            )
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=timeout,
                trust_env=False,
            )
        return self._client

    async def get_status(self) -> dict[str, object]:
        validate_loopback_url(self._base_url)
        checksum_verified: bool | None = None
        model_path = self._settings.llm_gguf_path
        expected_hash = self._settings.model_checksums.get(model_path.name)
        if expected_hash and model_path.is_file():
            try:
                verify_model_checksum(model_path, expected_hash)
                checksum_verified = True
            except Exception as exc:
                return {
                    "backend": "llama_server",
                    "available": False,
                    "base_url": self._base_url,
                    "configured_model": self._model,
                    "model_path": str(model_path),
                    "checksum_verified": False,
                    "error": str(exc),
                    "setup_hint": "Local GGUF SHA-256 verification failed; refusing to use unverified weights.",
                }
        try:
            async with httpx.AsyncClient(
                base_url=self._base_url,
                timeout=httpx.Timeout(1.5),
                trust_env=False,
            ) as client:
                resp = await client.get("/health")
                data = resp.json() if resp.content else {}
                ok = resp.status_code == 200 and data.get("status") == "ok"
                return {
                    "backend": "llama_server",
                    "available": ok,
                    "base_url": self._base_url,
                    "configured_model": self._model,
                    "model_path": str(model_path),
                    "checksum_verified": checksum_verified,
                    "server_status": data.get("status", f"http_{resp.status_code}"),
                    "setup_hint": None
                    if ok
                    else "Wait for llama-server to finish loading or start it via .\\start_mingyue.ps1.",
                }
        except Exception as exc:
            return {
                "backend": "llama_server",
                "available": False,
                "base_url": self._base_url,
                "configured_model": self._model,
                "model_path": str(model_path),
                "checksum_verified": checksum_verified,
                "error": f"{type(exc).__name__}: {exc}",
                "setup_hint": (
                    f"Run .\\start_mingyue.ps1 to serve {model_path} "
                    f"strictly on {self._base_url} (--offline --cache-prompt)."
                ),
            }

    async def stream_chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        cancel_event: asyncio.Event | None = None,
        timings_out: dict[str, object] | None = None,
    ) -> AsyncIterator[str]:
        client = self._get_client()
        body: dict[str, object] = {
            "model": self._model,
            "messages": list(messages),
            "stream": True,
            "cache_prompt": True,
            "temperature": (
                self._settings.inference_temperature if temperature is None else temperature
            ),
            "top_p": self._settings.inference_top_p,
        }
        if max_tokens is not None and max_tokens > 0:
            body["max_tokens"] = max_tokens

        resp: httpx.Response | None = None
        try:
            req = client.build_request("POST", "/v1/chat/completions", json=body)
            resp = await client.send(req, stream=True)
            if resp.status_code >= 400:
                err_text = (await resp.aread()).decode("utf-8", errors="replace")
                raise InferenceUnavailableError(
                    f"llama-server returned HTTP {resp.status_code}: {err_text[:300]}"
                )
            async for line in resp.aiter_lines():
                if cancel_event is not None and cancel_event.is_set():
                    break
                if not line or not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    break
                data = json.loads(payload_str)
                if timings_out is not None and isinstance(data.get("timings"), dict):
                    timings_out.update(data["timings"])
                choices = data.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                token = delta.get("content", "")
                if token:
                    yield str(token)
        except httpx.HTTPError as exc:
            raise InferenceUnavailableError(
                f"Cannot reach loopback llama-server at {self._base_url}: {exc}. "
                "Start it via .\\start_mingyue.ps1."
            ) from exc
        finally:
            if resp is not None:
                try:
                    await resp.aclose()
                except Exception:
                    pass

    async def generate_json(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = 768,
        temperature: float = 0.0,
        json_schema: dict[str, object] | None = None,
    ) -> str:
        client = self._get_client()
        response_format: dict[str, object] = (
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "mingyue_output",
                    "strict": True,
                    "schema": json_schema,
                },
            }
            if json_schema
            else {"type": "json_object"}
        )
        body: dict[str, object] = {
            "model": self._model,
            "messages": list(messages),
            "stream": False,
            "cache_prompt": True,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "response_format": response_format,
        }
        try:
            resp = await client.post("/v1/chat/completions", json=body)
            # Fall back to plain json_object if server rejects strict json_schema format.
            if resp.status_code == 400 and json_schema is not None:
                body["response_format"] = {"type": "json_object"}
                resp = await client.post("/v1/chat/completions", json=body)
            if resp.status_code >= 400:
                raise InferenceUnavailableError(
                    f"llama-server JSON request failed (HTTP {resp.status_code}): {resp.text[:300]}"
                )
            data = resp.json()
            return str(data["choices"][0]["message"]["content"])
        except httpx.HTTPError as exc:
            raise InferenceUnavailableError(
                f"Cannot reach loopback llama-server at {self._base_url}: {exc}"
            ) from exc

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None


def create_inference_backend(settings: Settings) -> InferenceBackend:
    """Instantiate the configured local-only inference backend."""
    if settings.inference_backend == "llama_server":
        return LlamaServerBackend(settings)
    if settings.inference_backend == "llama_cpp":
        return LlamaCppBackend(settings)
    return OllamaBackend(settings)
