"""Build subagent specifications for create_deep_agent."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

from ..core import create_ollama_chat_model, ensure_model_supports_tools, render_prompt_template
from ..i18n import _
from ..mcp.loader import load_subagent_mcp_tools
from ..settings import (
    ModelSettings,
    SubAgentSettings,
)
from .builtin_tools import BUILTIN_TOOLS, ask_user, get_rag_manager, rag_search
from .environment import SKILL_ROOTS, environment_block
from .hitl import build_interrupt_config, is_ask_user_enabled
from .middleware import stream_tool_events_mw

__all__ = ["build_interrupt_config", "build_subagents"]

_EMPTY_OVERRIDES: Mapping[str, bool | Sequence[str]] = MappingProxyType({})


async def build_subagents(
    subagent_settings: list[SubAgentSettings],
    *,
    model_settings: ModelSettings,
    should_interrupt_tool: Callable[[Any], bool],
    should_interrupt_ask_user: Callable[[Any], bool] | None = None,
    hitl_tools: Mapping[str, bool | Sequence[str]] = _EMPTY_OVERRIDES,
    interactive: bool = True,
    fs_interrupt_configs: Mapping[str, Any] | None = None,
    paused_tool_call_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Convert ``SubAgentSettings`` into dicts for ``create_deep_agent(subagents=...)``."""
    return [
        await _build_spec(
            sa,
            model_settings=model_settings,
            should_interrupt_tool=should_interrupt_tool,
            should_interrupt_ask_user=should_interrupt_ask_user,
            hitl_tools=hitl_tools,
            interactive=interactive,
            fs_interrupt_configs=fs_interrupt_configs,
            paused_tool_call_ids=paused_tool_call_ids,
        )
        for sa in subagent_settings
    ]


async def _build_spec(
    sa: SubAgentSettings,
    *,
    model_settings: ModelSettings,
    should_interrupt_tool: Callable[[Any], bool],
    should_interrupt_ask_user: Callable[[Any], bool] | None = None,
    hitl_tools: Mapping[str, bool | Sequence[str]] = _EMPTY_OVERRIDES,
    interactive: bool = True,
    fs_interrupt_configs: Mapping[str, Any] | None = None,
    paused_tool_call_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Build a single subagent spec dict."""
    if not sa.name:
        raise ValueError(_("Subagent configuration error: name cannot be empty"))
    if not sa.description:
        raise ValueError(_("Subagent '{name}' configuration error: description cannot be empty", name=sa.name))
    if not sa.system_prompt:
        raise ValueError(_("Subagent '{name}' configuration error: system_prompt cannot be empty", name=sa.name))

    rendered_prompt = render_prompt_template(
        sa.system_prompt,
        {"subagent": sa, "model_settings": model_settings},
    )

    spec: dict[str, Any] = {
        "name": sa.name,
        "description": sa.description,
        "system_prompt": rendered_prompt + environment_block(include_cwd=False),
        "middleware": [stream_tool_events_mw],
    }

    if sa.model and sa.model != model_settings.name:
        await ensure_model_supports_tools(sa.model, model_settings.base_url)

    spec["model"] = await create_ollama_chat_model(
        model=sa.model or model_settings.name,
        base_url=model_settings.base_url,
        context_window=sa.context_window or model_settings.context_window,
        reasoning_effort=model_settings.reasoning_effort,
        temperature=model_settings.temperature,
        top_p=model_settings.top_p,
        top_k=model_settings.top_k,
        min_p=model_settings.min_p,
        presence_penalty=model_settings.presence_penalty,
        repeat_penalty=model_settings.repeat_penalty,
    )
    spec["skills"] = SKILL_ROOTS

    tools = await load_subagent_mcp_tools(sa.name, sa.mcp_servers) if sa.mcp_servers else []
    rag_mgr = get_rag_manager()
    rag_tools = [rag_search] if rag_mgr and rag_mgr.current_database else []
    merged_overrides: dict[str, bool | Sequence[str]] = {**hitl_tools, **sa.interrupt_on}
    ask_enabled = is_ask_user_enabled(interactive, merged_overrides)
    interactive_tools = [ask_user] if ask_enabled else []
    spec["tools"] = [*BUILTIN_TOOLS, *interactive_tools, *rag_tools, *tools]
    spec["interrupt_on"] = build_interrupt_config(
        tools,
        should_interrupt_tool,
        should_interrupt_ask_user=should_interrupt_ask_user,
        tool_overrides=merged_overrides,
        include_ask_user=ask_enabled,
        fs_interrupt_configs=fs_interrupt_configs,
        paused_tool_call_ids=paused_tool_call_ids,
    )

    return spec
