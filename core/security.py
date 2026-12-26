"""Offline security enforcement, permission hardening, allowlists, and audit logging."""

from __future__ import annotations

import getpass
import hashlib
import ipaddress
import json
import logging
import os
import socket
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

from config import OFFLINE_ENV_DEFAULTS, apply_offline_env_guards

logger = logging.getLogger("mingyue.security")

ALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "read_local_file",
        "write_markdown_note",
        "search_knowledge",
        "ingest_local_file",
        "sync_folder",
        "consolidate_memory",
        "list_memories",
        "query_health",
        "system_diagnostics",
    }
)

_FORBIDDEN_PATH_PARTS: frozenset[str] = frozenset(
    {
        ".ssh",
        ".gnupg",
        ".aws",
        ".kube",
        "system32",
        "syswow64",
    }
)

_FORBIDDEN_FILENAMES: frozenset[str] = frozenset(
    {
        "ntuser.dat",
        "sam",
        "security",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
    }
)

_GUARD_LOCK = threading.Lock()
_GUARD_INSTALLED = False
_ORIGINAL_CONNECT = socket.socket.connect
_ORIGINAL_CONNECT_EX = socket.socket.connect_ex
_ORIGINAL_GETADDRINFO = socket.getaddrinfo


class SecurityViolationError(PermissionError):
    """Raised when an operation violates Mingyue's local-only security policy."""


class ToolPermissionError(SecurityViolationError):
    """Raised when an unapproved tool invocation is attempted."""


def enforce_offline_environment() -> dict[str, str]:
    """Re-apply and return all offline and zero-telemetry environment guards."""
    return apply_offline_env_guards()


def get_offline_env_status() -> dict[str, Any]:
    """Report whether all required offline environment flags are actively set."""
    current = {key: os.environ.get(key) for key in OFFLINE_ENV_DEFAULTS}
    mismatches = {
        key: {"expected": expected, "actual": current[key]}
        for key, expected in OFFLINE_ENV_DEFAULTS.items()
        if current[key] != expected
    }
    return {
        "enforced": len(mismatches) == 0,
        "flags": current,
        "mismatches": mismatches,
        "outbound_network_guard_active": is_outbound_guard_active(),
    }


def is_loopback_host(host: str | None) -> bool:
    """Return True strictly for loopback host literals."""
    if host is None:
        return True
    cleaned = host.strip().strip("[]").lower()
    if cleaned in {"", "localhost"}:
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def validate_loopback_host(host: str) -> str:
    """Validate that a server bind host is strictly loopback."""
    if not is_loopback_host(host):
        raise SecurityViolationError(
            f"Refusing non-loopback host binding {host!r}. Only 127.0.0.1 / ::1 allowed."
        )
    return host


def validate_loopback_url(url: str) -> str:
    """Validate that an HTTP URL targets loopback only with no embedded credentials."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise SecurityViolationError(
            f"Refusing URL scheme {parsed.scheme!r}; only http/https loopback allowed."
        )
    if parsed.username or parsed.password:
        raise SecurityViolationError("Refusing URL with embedded credentials.")
    if not parsed.hostname or not is_loopback_host(parsed.hostname):
        raise SecurityViolationError(
            f"Blocked non-loopback URL target {url!r}. Zero cloud leakage policy enforced."
        )
    return url


def _assert_socket_address_loopback(address: Any, family: int) -> None:
    if family not in (socket.AF_INET, socket.AF_INET6):
        return
    if not isinstance(address, tuple) or not address:
        return
    host = address[0]
    if isinstance(host, bytes):
        host = host.decode("ascii", errors="replace")
    if not isinstance(host, str) or not is_loopback_host(host):
        raise SecurityViolationError(
            f"Blocked outbound network connection to non-loopback target {host!r}."
        )


def _guarded_connect(self: socket.socket, address: Any) -> Any:
    _assert_socket_address_loopback(address, self.family)
    return _ORIGINAL_CONNECT(self, address)


def _guarded_connect_ex(self: socket.socket, address: Any) -> Any:
    _assert_socket_address_loopback(address, self.family)
    return _ORIGINAL_CONNECT_EX(self, address)


def _guarded_getaddrinfo(
    host: Any,
    port: Any,
    family: int = 0,
    type: int = 0,
    proto: int = 0,
    flags: int = 0,
) -> Any:
    if host is not None:
        host_str = host.decode("ascii", errors="replace") if isinstance(host, bytes) else str(host)
        if not is_loopback_host(host_str):
            raise SecurityViolationError(
                f"Blocked DNS resolution for non-loopback host {host_str!r}."
            )
    return _ORIGINAL_GETADDRINFO(host, port, family, type, proto, flags)


def install_outbound_network_guard() -> bool:
    """Block all non-loopback socket connections and DNS lookups process-wide."""
    global _GUARD_INSTALLED
    with _GUARD_LOCK:
        if _GUARD_INSTALLED:
            return False
        socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[method-assign]
        socket.getaddrinfo = _guarded_getaddrinfo  # type: ignore[assignment]
        _GUARD_INSTALLED = True
        logger.info("Outbound network guard installed (loopback-only).")
        return True


def is_outbound_guard_active() -> bool:
    """Return True when socket-level loopback enforcement is active."""
    return _GUARD_INSTALLED


def _get_windows_current_sid() -> str | None:
    """Fetch current Windows user SID via whoami (locale-independent)."""
    try:
        proc = subprocess.run(
            ["whoami", "/user", "/fo", "csv", "/nh"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            shell=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip().strip('"') for p in proc.stdout.strip().split(",")]
            if len(parts) >= 2 and parts[-1].startswith("S-1-"):
                return parts[-1]
    except OSError:
        return None
    return None


def restrict_file_permissions(path: Path) -> dict[str, Any]:
    """Restrict file/directory permissions to the current user (0600 / Windows ACL)."""
    target = Path(path)
    if not target.exists():
        return {"applied": False, "method": "none", "reason": "path_missing"}

    if os.name != "nt":
        mode = 0o700 if target.is_dir() else 0o600
        try:
            os.chmod(target, mode)
            return {"applied": True, "method": "posix_chmod", "mode": oct(mode)}
        except OSError as exc:
            logger.warning("Could not chmod %s: %s", target, exc)
            return {"applied": False, "method": "posix_chmod", "reason": str(exc)}

    # Windows: os.chmod only toggles read-only; apply user-only DACL via icacls.
    sid = _get_windows_current_sid()
    principal = f"*{sid}" if sid else getpass.getuser()
    perm = "(OI)(CI)F" if target.is_dir() else "F"
    try:
        proc = subprocess.run(
            ["icacls", str(target), "/inheritance:r", "/grant:r", f"{principal}:{perm}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            shell=False,
        )
        if proc.returncode == 0:
            return {"applied": True, "method": "windows_icacls", "principal": principal}
        logger.warning(
            "icacls failed for %s (code %d): %s",
            target,
            proc.returncode,
            proc.stderr.strip() or proc.stdout.strip(),
        )
        return {
            "applied": False,
            "method": "windows_icacls",
            "reason": proc.stderr.strip() or proc.stdout.strip(),
        }
    except OSError as exc:
        logger.warning("Unable to apply Windows ACL on %s: %s", target, exc)
        return {"applied": False, "method": "windows_icacls", "reason": str(exc)}


def sha256_file(path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest using bounded-memory streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


_CHECKSUM_CACHE: dict[tuple[str, int, int], str] = {}
_CHECKSUM_LOCK = threading.Lock()


def verify_model_checksum(path: Path, expected_sha256: str | None) -> bool:
    """Verify a local model file against an optional expected SHA-256 digest (cached)."""
    if not expected_sha256:
        return True
    resolved = path.resolve()
    stat = resolved.stat()
    cache_key = (str(resolved), stat.st_size, stat.st_mtime_ns)
    with _CHECKSUM_LOCK:
        actual = _CHECKSUM_CACHE.get(cache_key)
    if actual is None:
        actual = sha256_file(resolved)
        with _CHECKSUM_LOCK:
            _CHECKSUM_CACHE[cache_key] = actual
    if actual.lower() != expected_sha256.strip().lower():
        raise SecurityViolationError(
            f"Model checksum mismatch for {path.name}: "
            f"expected {expected_sha256}, got {actual}."
        )
    return True


def _is_unc_or_remote_path(raw_path: str) -> bool:
    normalized = raw_path.strip()
    if normalized.startswith(("\\\\", "//")):
        # Disallow UNC network shares (\\server\share) and raw device paths.
        return True
    return False


def validate_local_path(
    raw_path: str | Path,
    *,
    allowed_roots: Iterable[Path],
    allowed_extensions: frozenset[str] | None = None,
    must_exist: bool = True,
    max_bytes: int | None = None,
) -> Path:
    """Validate that a local file path is safe, non-network, and inside allowed roots."""
    text_path = str(raw_path)
    if "\x00" in text_path:
        raise SecurityViolationError("Path contains null byte.")
    if _is_unc_or_remote_path(text_path):
        raise SecurityViolationError(
            f"Refusing UNC or device path {text_path!r} (local files only)."
        )

    candidate = Path(text_path).expanduser()
    roots = [Path(root).expanduser().resolve(strict=False) for root in allowed_roots]

    def _assert_inside_roots(target: Path) -> None:
        for root in roots:
            try:
                target.relative_to(root)
                return
            except ValueError:
                continue
        formatted_roots = ", ".join(str(r) for r in roots)
        raise SecurityViolationError(
            f"Path {target} is outside allowed ingest roots ({formatted_roots}). "
            "Set MINGYUE_ALLOWED_INGEST_ROOTS to permit additional local directories."
        )

    # First check lexical/resolved path without probing existence (prevents oracle leaks).
    prelim = candidate.resolve(strict=False)
    _assert_inside_roots(prelim)

    lower_parts = {part.lower() for part in prelim.parts}
    if lower_parts & _FORBIDDEN_PATH_PARTS or prelim.name.lower() in _FORBIDDEN_FILENAMES:
        raise SecurityViolationError(
            f"Access denied to protected system/credential path: {prelim}"
        )

    try:
        resolved = candidate.resolve(strict=must_exist)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"File not found: {text_path}") from exc

    # Re-verify after strict symlink resolution.
    _assert_inside_roots(resolved)
    lower_parts = {part.lower() for part in resolved.parts}
    if lower_parts & _FORBIDDEN_PATH_PARTS or resolved.name.lower() in _FORBIDDEN_FILENAMES:
        raise SecurityViolationError(
            f"Access denied to protected system/credential path: {resolved}"
        )

    if must_exist and not resolved.is_file():
        raise SecurityViolationError(f"Target path is not a regular file: {resolved}")

    if allowed_extensions is not None and resolved.suffix.lower() not in allowed_extensions:
        raise SecurityViolationError(
            f"Unsupported file extension {resolved.suffix!r}. "
            f"Allowed: {sorted(allowed_extensions)}"
        )

    if must_exist and max_bytes is not None:
        size = resolved.stat().st_size
        if size > max_bytes:
            raise SecurityViolationError(
                f"File {resolved.name} ({size} bytes) exceeds max limit ({max_bytes} bytes)."
            )

    return resolved


class AuditLogger:
    """Thread-safe local JSONL audit logger with automatic size rotation."""

    def __init__(self, log_path: Path, max_bytes: int = 5 * 1024 * 1024) -> None:
        self._log_path = Path(log_path)
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self._log_path.exists():
            self._log_path.touch()
        restrict_file_permissions(self._log_path)

    @property
    def log_path(self) -> Path:
        return self._log_path

    def log(
        self,
        event: str,
        *,
        action: str,
        outcome: str = "ok",
        details: dict[str, Any] | None = None,
    ) -> None:
        record = {
            "ts": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "event": event,
            "action": action,
            "outcome": outcome,
            "details": details or {},
        }
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._lock:
            self._rotate_if_needed()
            with self._log_path.open("a", encoding="utf-8") as handle:
                handle.write(line)

    def _rotate_if_needed(self) -> None:
        try:
            if self._log_path.exists() and self._log_path.stat().st_size >= self._max_bytes:
                backup = self._log_path.with_suffix(self._log_path.suffix + ".1")
                if backup.exists():
                    backup.unlink()
                self._log_path.replace(backup)
                self._log_path.touch()
                restrict_file_permissions(self._log_path)
        except OSError as exc:
            logger.warning("Audit log rotation failed: %s", exc)


def enforce_tool_allowlist(
    tool_name: str,
    audit_logger: AuditLogger | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    """Permit only explicitly allowlisted local tools and log every attempt."""
    if tool_name not in ALLOWED_TOOLS:
        if audit_logger is not None:
            audit_logger.log(
                "tool_guard",
                action=tool_name,
                outcome="denied",
                details=details,
            )
        raise ToolPermissionError(f"Tool {tool_name!r} is not on the strict allowlist.")
    if audit_logger is not None:
        audit_logger.log(
            "tool_guard",
            action=tool_name,
            outcome="allowed",
            details=details,
        )
