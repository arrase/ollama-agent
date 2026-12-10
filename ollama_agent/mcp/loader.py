"""MCP server initialization and loading routines."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import math
import os
import re
from collections.abc import AsyncIterator, Iterable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal, TextIO, cast
from urllib.parse import urlsplit, urlunsplit

import langchain_mcp_adapters.sessions
import mcp.client.stdio
from langchain_mcp_adapters.client import MultiServerMCPClient

from ..i18n import _
from ..settings import MCP_LOG_PATH, MCP_PATH, SubAgentMCPServer

_log = logging.getLogger(__name__)
_URL_ENV_RE = re.compile(r"\$\{([^}]+)\}")
_ENV_RE = re.compile(r"\$\{([^}]+)\}|%([A-Za-z_]\w*)%", re.ASCII)
_EMBEDDED_URL_RE = re.compile(r"""(?:https?|wss?)://[^\s'"<>),]+""")
_KNOWN_TRANSPORTS = {"sse", "websocket", "http", "streamable_http", "streamable-http"}
DEFAULT_MCP_TIMEOUT: float = 10.0

_orig_stdio_client = mcp.client.stdio.stdio_client
_stdio_patch_depth = 0


@dataclass(slots=True)
class MCPServerStatus:
    """Status snapshot of an MCP server connection."""

    name: str
    transport: str
    target: str
    status: Literal["active", "failed"]
    tools: list[str]
    error: str


_status_sink: ContextVar[list[MCPServerStatus] | None] = ContextVar("_status_sink", default=None)


@contextlib.contextmanager
def capture_mcp_statuses() -> Iterator[list[MCPServerStatus]]:
    """Collect statuses of MCP servers loaded within this block without re-probing them."""
    statuses: list[MCPServerStatus] = []
    token = _status_sink.set(statuses)
    try:
        yield statuses
    finally:
        _status_sink.reset(token)


def _open_mcp_log() -> TextIO:
    MCP_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    return MCP_LOG_PATH.open("a", encoding="utf-8")


@contextlib.asynccontextmanager
async def _mcp_stdio_client(server: Any, errlog: Any = None) -> AsyncIterator[Any]:  # noqa: ANN401
    """Redirect stdio MCP server stderr to mcp.log to keep the TUI pristine."""
    _ = errlog
    with _open_mcp_log() as f:
        async with _orig_stdio_client(server, errlog=f) as streams:
            yield streams


@contextlib.contextmanager
def _patched_stdio_client() -> Iterator[None]:
    global _stdio_patch_depth
    if _stdio_patch_depth == 0:
        mcp.client.stdio.stdio_client = _mcp_stdio_client
        langchain_mcp_adapters.sessions.stdio_client = _mcp_stdio_client  # type: ignore[attr-defined]
    _stdio_patch_depth += 1
    try:
        yield
    finally:
        _stdio_patch_depth -= 1
        if _stdio_patch_depth == 0:
            mcp.client.stdio.stdio_client = _orig_stdio_client
            langchain_mcp_adapters.sessions.stdio_client = _orig_stdio_client  # type: ignore[attr-defined]


def _wrap_tool_stdio(tool: Any) -> None:  # noqa: ANN401
    orig_coro = tool.coroutine
    if orig_coro is not None:

        @functools.wraps(orig_coro)
        async def _patched_coro(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            with _patched_stdio_client():
                return await orig_coro(*args, **kwargs)

        tool.coroutine = _patched_coro


class MCPConfigError(RuntimeError):
    """Raised when the MCP configuration is unreadable or invalid."""


def _resolve_env_str(value: str, server_name: str, *, pattern: re.Pattern[str] = _ENV_RE) -> str:
    """Resolve environment variable placeholders in *value* against ``os.environ``."""

    def _replace(match: re.Match[str]) -> str:
        var = next(group for group in match.groups() if group is not None)
        try:
            return os.environ[var]
        except KeyError as exc:
            raise MCPConfigError(
                _(
                    "MCP server '{name}': missing environment variable '{var}'",
                    name=server_name,
                    var=var,
                )
            ) from exc

    return pattern.sub(_replace, value)


def _resolve_env(env: dict[str, str], server_name: str) -> dict[str, str]:
    """Resolve ``${VAR}`` and ``%VAR%`` patterns against ``os.environ``.

    Raises MCPConfigError when a required environment variable is missing.
    """
    return {key: _resolve_env_str(str(value), server_name) for key, value in env.items()}


def _sanitize_url_target(raw_url: str) -> str:
    """Return a display-safe URL with userinfo and query parameter values redacted."""
    parts = urlsplit(raw_url)
    netloc = parts.netloc
    if "@" in netloc:
        _, host = netloc.rsplit("@", 1)
        netloc = f"***@{host}"
    query = parts.query
    if query:
        redacted = [f"{param.split('=', 1)[0]}=***" if "=" in param else "***" for param in query.split("&")]
        query = "&".join(redacted)
    return urlunsplit((parts.scheme, netloc, parts.path, query, ""))


def _flatten_exceptions(exc: BaseException) -> list[BaseException]:
    if isinstance(exc, BaseExceptionGroup):
        leaves: list[BaseException] = []
        for sub in exc.exceptions:
            leaves.extend(_flatten_exceptions(sub))
        return leaves
    return [exc]


def _format_exception(exc: BaseException) -> str:
    return "; ".join(str(leaf) or type(leaf).__name__ for leaf in _flatten_exceptions(exc))


def _redact_embedded_url(match: re.Match[str]) -> str:
    raw = match.group(0)
    trimmed = raw.rstrip(".,;:")
    return _sanitize_url_target(trimmed) + raw[len(trimmed) :]


def _redact_error_urls(message: str, conn: Mapping[str, Any], *, display_target: str | None = None) -> str:
    raw_url = conn.get("url")
    if isinstance(raw_url, str) and raw_url:
        replacement = display_target or _sanitize_url_target(raw_url)
        message = message.replace(raw_url, replacement)
    return _EMBEDDED_URL_RE.sub(_redact_embedded_url, message)


def format_mcp_target(cfg: Mapping[str, Any], conn: Mapping[str, Any]) -> str:
    """Format a display-safe command or URL target without revealing resolved secrets."""
    if "command" in conn:
        return f"{conn['command']} {' '.join(conn['args'])}".strip()
    raw_url = str(cfg["url"] if "url" in cfg else cfg["httpUrl"])
    return _sanitize_url_target(raw_url)


def _build_stdio_connection(server_name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    command = cfg["command"]
    if not isinstance(command, str) or not command.strip():
        raise MCPConfigError(_("MCP server '{name}': 'command' must be a non-empty string", name=server_name))
    args: list[Any]
    if "args" in cfg:
        args = cfg["args"]
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            # Otherwise a non-string element raises a bare TypeError from subprocess
            # argument handling, escaping the MCPConfigError contract.
            raise MCPConfigError(_("MCP server '{name}': 'args' must be a list of strings", name=server_name))
    else:
        args = []
    out: dict[str, Any] = {
        "transport": "stdio",
        "command": command,
        "args": args,
    }
    if "cwd" in cfg:
        out["cwd"] = cfg["cwd"]
    if "env" in cfg:
        if not isinstance(cfg["env"], dict):
            raise MCPConfigError(_("MCP server '{name}': 'env' must be an object", name=server_name))
        out["env"] = _resolve_env(cfg["env"], server_name)
    return out


def _parse_positive_timeout(value: Any, *, server_name: str, field: str) -> float:  # noqa: ANN401
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value <= 0:
        raise MCPConfigError(
            _("MCP server '{name}': '{field}' must be a positive number", name=server_name, field=field)
        )
    return float(value)


def _resolve_url_transport(server_name: str, cfg: dict[str, Any]) -> str:
    if "transport" in cfg:
        transport = cfg["transport"]
    elif "type" in cfg:
        transport = cfg["type"]
    else:
        return "http"
    if not isinstance(transport, str) or transport not in _KNOWN_TRANSPORTS:
        raise MCPConfigError(
            _(
                "MCP server '{name}': unsupported transport '{transport}'",
                name=server_name,
                transport=transport,
            )
        )
    return transport


def _validate_websocket_options(server_name: str, cfg: dict[str, Any]) -> None:
    for field in ("headers", "sse_read_timeout"):
        if field in cfg:
            raise MCPConfigError(
                _(
                    "MCP server '{name}': '{field}' is not supported for websocket transport",
                    name=server_name,
                    field=field,
                )
            )


def _apply_http_options(server_name: str, cfg: dict[str, Any], out: dict[str, Any]) -> None:
    if "headers" in cfg:
        if not isinstance(cfg["headers"], dict):
            raise MCPConfigError(_("MCP server '{name}': 'headers' must be an object", name=server_name))
        out["headers"] = {str(k): _resolve_env_str(str(v), server_name) for k, v in cfg["headers"].items()}
    if "sse_read_timeout" in cfg:
        out["sse_read_timeout"] = _parse_positive_timeout(
            cfg["sse_read_timeout"], server_name=server_name, field="sse_read_timeout"
        )


def _build_url_connection(server_name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    url = cfg["url"] if "url" in cfg else cfg["httpUrl"]
    if not isinstance(url, str) or not url.strip():
        raise MCPConfigError(_("MCP server '{name}': 'url' must be a non-empty string", name=server_name))
    transport = _resolve_url_transport(server_name, cfg)
    out: dict[str, Any] = {"transport": transport, "url": _resolve_env_str(url, server_name, pattern=_URL_ENV_RE)}
    if transport == "websocket":
        _validate_websocket_options(server_name, cfg)
    else:
        _apply_http_options(server_name, cfg, out)
    if "timeout" in cfg:
        out["timeout"] = _parse_positive_timeout(cfg["timeout"], server_name=server_name, field="timeout")
    if "session_kwargs" in cfg:
        if not isinstance(cfg["session_kwargs"], dict):
            raise MCPConfigError(_("MCP server '{name}': 'session_kwargs' must be an object", name=server_name))
        out["session_kwargs"] = cfg["session_kwargs"]
    return out


def build_mcp_connection(server_name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Build a MultiServerMCPClient connection dict from a server config.

    Raises MCPConfigError when the config entry is malformed or declares an
    unsupported transport.
    """
    if "command" in cfg:
        return _build_stdio_connection(server_name, cfg)
    if "url" in cfg or "httpUrl" in cfg:
        return _build_url_connection(server_name, cfg)
    raise MCPConfigError(_("MCP server '{name}': requires either 'command' or 'url'", name=server_name))


async def read_main_config() -> dict[str, dict[str, Any]]:
    """Read and validate the canonical ``mcp.json`` configuration.

    Returns the ``mcpServers`` mapping (empty when the file does not exist).
    Raises MCPConfigError when the file exists but is unreadable or invalid.
    """
    try:
        raw_json = await asyncio.to_thread(MCP_PATH.read_text, encoding="utf-8")
        data = json.loads(raw_json)
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MCPConfigError(
            _("Failed to load MCP config {config_path}: {exc}", config_path=MCP_PATH, exc=exc)
        ) from exc

    if not isinstance(data, dict):
        raise MCPConfigError(_("Invalid MCP config {config_path}: expected a JSON object", config_path=MCP_PATH))

    if "mcpServers" not in data:
        return {}

    servers_cfg = data["mcpServers"]
    if not isinstance(servers_cfg, dict):
        raise MCPConfigError(
            _("Invalid MCP config {config_path}: 'mcpServers' must be an object", config_path=MCP_PATH)
        )
    # Validate the shape here so every consumer (not just the loader) sees
    # MCPConfigError rather than a bare TypeError from indexing a non-dict entry.
    for name, cfg in servers_cfg.items():
        if not isinstance(cfg, dict):
            raise MCPConfigError(
                _(
                    "Invalid MCP config {config_path}: server '{name}' must map to an object",
                    config_path=MCP_PATH,
                    name=name,
                )
            )
    return cast(dict[str, dict[str, Any]], servers_cfg)


def _client_connection(conn: dict[str, Any]) -> dict[str, Any]:
    if conn["transport"] in {"stdio", "websocket"} and "timeout" in conn:
        return {k: v for k, v in conn.items() if k != "timeout"}
    return conn


async def connect_and_load(
    name: str,
    conn: dict[str, Any],
    *,
    display_target: str | None = None,
) -> list[Any]:
    """Connect to a single MCP server and return its tools.

    Raises MCPConfigError when the connection or tool loading fails.
    """
    timeout_s = (
        _parse_positive_timeout(conn["timeout"], server_name=name, field="timeout")
        if "timeout" in conn
        else DEFAULT_MCP_TIMEOUT
    )
    is_stdio = conn["transport"] == "stdio"
    client_conn = _client_connection(conn)
    stdio_ctx = _patched_stdio_client() if is_stdio else contextlib.nullcontext()
    try:
        with stdio_ctx:
            async with asyncio.timeout(timeout_s):
                client = MultiServerMCPClient({name: client_conn})  # type: ignore[dict-item]
                tools = await client.get_tools()
    except TimeoutError as exc:
        # str(TimeoutError()) is empty, so the generic handler would report no reason.
        raise MCPConfigError(
            _(
                "Connection to MCP server '{name}' timed out ({timeout}s)",
                name=name,
                timeout=timeout_s,
            )
        ) from exc
    except Exception as exc:
        detail = _redact_error_urls(_format_exception(exc), conn, display_target=display_target)
        raise MCPConfigError(_("Failed to load tools from MCP server '{name}': {exc}", name=name, exc=detail)) from exc
    if is_stdio:
        for tool in tools:
            _wrap_tool_stdio(tool)
    _log.info("Loaded %d MCP tools from server '%s'", len(tools), name)
    return tools


def _build_connections(
    entries: Iterable[tuple[str, dict[str, Any]]],
    *,
    label_suffix: str = "",
) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[str, str]]]:
    connections: dict[str, dict[str, Any]] = {}
    display_meta: dict[str, tuple[str, str]] = {}
    for name, cfg in entries:
        conn = build_mcp_connection(name, cfg)
        connections[name] = conn
        display_meta[name] = (f"{name}{label_suffix}", format_mcp_target(cfg, conn))
    return connections, display_meta


async def _load_tools_from_connections(
    connections: dict[str, dict[str, Any]],
    *,
    display_meta: Mapping[str, tuple[str, str]],
) -> list[Any]:
    """Connect to multiple MCP servers concurrently and return all discovered tools."""
    items = list(connections.items())
    results = await asyncio.gather(
        *(connect_and_load(name, conn, display_target=display_meta[name][1]) for name, conn in items),
        return_exceptions=True,
    )
    # Report every failing server, not just whichever task finished first, so the
    # user can fix all of them in one pass.
    failures: list[MCPConfigError] = []
    tools: list[Any] = []
    sink = _status_sink.get()
    for (name, conn), res in zip(items, results, strict=True):
        if isinstance(res, MCPConfigError):
            failures.append(res)
        elif isinstance(res, BaseException):
            raise res
        else:
            tools.extend(res)
            if sink is not None:
                display_name, target = display_meta[name]
                sink.append(
                    MCPServerStatus(
                        name=display_name,
                        transport=conn["transport"],
                        target=target,
                        status="active",
                        tools=[t.name for t in res],
                        error="",
                    )
                )
    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise MCPConfigError(
            _(
                "Failed to load {count} MCP server(s): {details}",
                count=len(failures),
                details="; ".join(str(e) for e in failures),
            )
        )
    return tools


async def load_main_mcp_tools() -> list[Any]:
    """Load flat MCP tools for the main agent from mcp.json.

    Raises MCPConfigError when the config is unreadable, malformed, or any
    server fails to connect.
    """
    servers_cfg = await read_main_config()
    connections, display_meta = _build_connections(servers_cfg.items())
    return await _load_tools_from_connections(connections, display_meta=display_meta)


def validate_subagent_mcp_servers(
    subagent_name: str,
    mcp_servers: list[SubAgentMCPServer],
) -> list[tuple[str, dict[str, Any]]]:
    """Validate subagent MCP server names and return ``(name, connection_config)`` pairs."""
    seen_names: set[str] = set()
    entries: list[tuple[str, dict[str, Any]]] = []
    for srv in mcp_servers:
        name = srv.name.strip()
        if not name:
            raise MCPConfigError(
                _("Subagent '{subagent_name}': MCP server name cannot be empty", subagent_name=subagent_name)
            )
        if name in seen_names:
            raise MCPConfigError(
                _(
                    "Subagent '{subagent_name}': duplicate MCP server name '{name}'",
                    subagent_name=subagent_name,
                    name=name,
                )
            )
        seen_names.add(name)
        entries.append((name, srv.to_connection_config()))
    return entries


async def load_subagent_mcp_tools(
    subagent_name: str,
    mcp_servers: list[SubAgentMCPServer],
) -> list[Any]:
    """Load MCP tools for a subagent's MCP servers (one client per server).

    Raises MCPConfigError when any server entry is malformed or fails to connect.
    """
    entries = validate_subagent_mcp_servers(subagent_name, mcp_servers)
    connections, display_meta = _build_connections(entries, label_suffix=f" ({subagent_name})")
    tools = await _load_tools_from_connections(connections, display_meta=display_meta)
    _log.info("Subagent '%s': loaded %d MCP tools", subagent_name, len(tools))
    return tools
