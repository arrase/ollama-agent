"""Tool-call middleware for the DeepAgents runtime.

Extracted from :mod:`~ollama_agent.agent.agent` to keep that module focused
on agent initialisation and the main inference workflow.

The public entry point is :data:`stream_tool_events_mw`, a wrapped middleware
compatible with DeepAgents' ``middleware=`` parameter.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Mapping
from typing import Any, cast

from deepagents.middleware.memory import MemoryMiddleware, MemoryState, MemoryStateUpdate
from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphBubbleUp
from langgraph.runtime import Runtime
from langgraph.types import Command

from ..core import summarize_tool_args
from ..i18n import _
from .builtin_tools import get_tool_timeout

_EXECUTE_TIMEOUT_BUFFER_S = 5.0


def _compute_output_len(result: object) -> int:
    content = getattr(result, "content", None)
    if content is None and isinstance(result, Command) and isinstance(result.update, dict):
        messages = result.update.get("messages")
        if messages:
            content = getattr(messages[-1], "content", None)
    if content is None:
        return len(result) if isinstance(result, str) else 0
    return len(str(content))


def _is_tool_error(result: object) -> bool:
    if getattr(result, "status", None) == "error":
        return True
    if isinstance(result, Command) and isinstance(result.update, dict):
        messages = result.update.get("messages")
        if messages and getattr(messages[-1], "status", None) == "error":
            return True
    return False


def _resolve_tool_timeout(tool_name: str, args: dict[str, Any]) -> int | float:
    timeout_s: int | float = get_tool_timeout()
    if tool_name == "execute":
        requested = args.get("timeout")
        if (
            isinstance(requested, (int, float))
            and not isinstance(requested, bool)
            and math.isfinite(requested)
            and requested > 0
        ):
            return max(timeout_s, float(requested) + _EXECUTE_TIMEOUT_BUFFER_S)
    return timeout_s


async def _invoke_with_timeout(
    request: Any,  # noqa: ANN401
    handler: Any,  # noqa: ANN401
    tool_name: str,
    tool_call_id: str,
    args: dict[str, Any],
) -> Any:  # noqa: ANN401
    if tool_name == "task":
        return await handler(request)

    timeout_s = _resolve_tool_timeout(tool_name, args)
    try:
        async with asyncio.timeout(timeout_s) as timer:
            return await handler(request)
    except TimeoutError:
        # Since 3.11 asyncio.TimeoutError is TimeoutError, so a TimeoutError raised by
        # the tool itself would otherwise be misreported as our own deadline expiring.
        if not timer.expired():
            raise
        return ToolMessage(
            content=_("Tool '{tool_name}' timed out after {timeout_s}s", tool_name=tool_name, timeout_s=timeout_s),
            tool_call_id=tool_call_id,
            name=tool_name,
            status="error",
        )


def _emit_tool_output(
    request: Any,  # noqa: ANN401
    *,
    tool_name: str,
    tool_call_id: str,
    agent_name: str | None,
    output_len: int,
    started: float,
    is_error: bool,
) -> None:
    out_event: dict[str, Any] = {
        "type": "tool_output",
        "name": tool_name,
        "output_len": output_len,
        "duration_ms": int((time.monotonic() - started) * 1000),
        "is_error": is_error,
    }
    if tool_call_id:
        out_event["call_id"] = tool_call_id
    if agent_name:
        out_event["agent_name"] = agent_name
    request.runtime.stream_writer(out_event)


def _effective_tool_call(request: Any) -> tuple[str, str, dict[str, Any]]:  # noqa: ANN401
    tool_call = request.tool_call
    tool_name = tool_call["name"]
    tool_call_id = tool_call["id"]
    args = tool_call["args"]
    if tool_call_id and isinstance(request.state, Mapping):
        edited_map = request.state.get("hitl_edited_tool_calls")
        if isinstance(edited_map, Mapping) and tool_call_id in edited_map:
            edited = edited_map[tool_call_id]
            tool_name = edited["name"]
            args = edited["args"]
    return tool_name, tool_call_id, args


async def _stream_tool_events(request: Any, handler: Any) -> Any:  # noqa: ANN401
    """Emit tool_call / tool_output events and enforce tool timeout."""
    tool_name, tool_call_id, args = _effective_tool_call(request)
    if tool_name == "task" and "subagent_type" in args:
        agent_name = args["subagent_type"]
    else:
        metadata = request.runtime.config["metadata"]
        agent_name = metadata["lc_agent_name"] if "lc_subagent_tool_call_id" in metadata else None

    event: dict[str, Any] = {"type": "tool_call", "name": tool_name}
    if tool_call_id:
        event["call_id"] = tool_call_id
    summary = summarize_tool_args(tool_name, args)
    if summary:
        event["summary"] = summary
    if agent_name:
        event["agent_name"] = agent_name
    request.runtime.stream_writer(event)

    started = time.monotonic()
    try:
        result = await _invoke_with_timeout(request, handler, tool_name, tool_call_id, args)
    except GraphBubbleUp:
        raise
    except Exception:
        _emit_tool_output(
            request,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            agent_name=agent_name,
            output_len=0,
            started=started,
            is_error=True,
        )
        raise

    _emit_tool_output(
        request,
        tool_name=tool_name,
        tool_call_id=tool_call_id,
        agent_name=agent_name,
        output_len=_compute_output_len(result),
        started=started,
        is_error=_is_tool_error(result),
    )
    return result


#: Ready-to-use DeepAgents middleware that wraps :func:`_stream_tool_events`.
stream_tool_events_mw: Any = wrap_tool_call(_stream_tool_events)


class LiveMemoryMiddleware(MemoryMiddleware):
    """Reload memory files from disk on every turn instead of freezing them in checkpoints."""

    @property
    def name(self) -> str:
        return "MemoryMiddleware"

    def before_agent(  # type: ignore[override]
        self,
        state: MemoryState,  # noqa: ARG002
        runtime: Runtime[Any],
        config: RunnableConfig,
    ) -> MemoryStateUpdate | None:
        return super().before_agent(cast(MemoryState, {}), runtime, config)

    async def abefore_agent(  # type: ignore[override]
        self,
        state: MemoryState,  # noqa: ARG002
        runtime: Runtime[Any],
        config: RunnableConfig,
    ) -> MemoryStateUpdate | None:
        return await super().abefore_agent(cast(MemoryState, {}), runtime, config)
