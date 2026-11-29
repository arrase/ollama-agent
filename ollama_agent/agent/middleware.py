"""Tool-call middleware for the DeepAgents runtime.

Extracted from :mod:`~ollama_agent.agent.agent` to keep that module focused
on agent initialisation and the main inference workflow.

The public entry point is :data:`stream_tool_events_mw`, a wrapped middleware
compatible with DeepAgents' ``middleware=`` parameter.
"""

from __future__ import annotations

import asyncio
from typing import Any, cast

from deepagents.middleware.memory import MemoryMiddleware, MemoryState, MemoryStateUpdate
from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from langgraph.types import Command

from ..i18n import _
from .builtin_tools import get_tool_timeout


def _compute_output_len(result: object) -> int:
    content = getattr(result, "content", None)
    if content is None and isinstance(result, Command) and isinstance(result.update, dict):
        messages = result.update.get("messages")
        if messages:
            content = getattr(messages[-1], "content", None)
    if content is None:
        return len(result) if isinstance(result, str) else 0
    return len(str(content))


async def _invoke_with_timeout(
    request: Any,  # noqa: ANN401
    handler: Any,  # noqa: ANN401
    tool_name: str,
    tool_call_id: str,
) -> Any:  # noqa: ANN401
    if tool_name == "task":
        return await handler(request)

    timeout_s = get_tool_timeout()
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


async def _stream_tool_events(request: Any, handler: Any) -> Any:  # noqa: ANN401
    """Emit tool_call / tool_output events and enforce tool timeout."""
    tool_call = request.tool_call
    tool_name = tool_call["name"]
    tool_call_id = tool_call["id"]
    args = tool_call["args"]
    if "subagent_type" in args:
        agent_name = args["subagent_type"]
    else:
        metadata = request.runtime.config["metadata"]
        agent_name = metadata["lc_agent_name"] if "lc_subagent_tool_call_id" in metadata else None

    event: dict[str, Any] = {"type": "tool_call", "name": tool_name}
    if agent_name:
        event["agent_name"] = agent_name
    request.runtime.stream_writer(event)

    result = await _invoke_with_timeout(request, handler, tool_name, tool_call_id)

    out_event: dict[str, Any] = {"type": "tool_output", "output_len": _compute_output_len(result)}
    if agent_name:
        out_event["agent_name"] = agent_name
    request.runtime.stream_writer(out_event)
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
        return super().before_agent(cast("MemoryState", {}), runtime, config)

    async def abefore_agent(  # type: ignore[override]
        self,
        state: MemoryState,  # noqa: ARG002
        runtime: Runtime[Any],
        config: RunnableConfig,
    ) -> MemoryStateUpdate | None:
        return await super().abefore_agent(cast("MemoryState", {}), runtime, config)
