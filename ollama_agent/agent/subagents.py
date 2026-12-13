"""Build subagent specifications for create_deep_agent."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ..core import ensure_model_supports_tools, render_prompt_template
from ..i18n import _
from ..mcp.loader import load_subagent_mcp_tools
from ..settings import (
    ModelSettings,
    SubAgentSettings,
    build_model_from_settings,
)
from .builtin_tools import BUILTIN_TOOLS, ask_user, rag_search
from .environment import SKILL_ROOTS, environment_block
from .hitl import build_interrupt_config, is_ask_user_enabled
from .middleware import RAGMiddleware, stream_tool_events_mw

if TYPE_CHECKING:
    from ..core.models import ExtendedShowResponse

__all__ = ["build_subagents"]

_EMPTY_OVERRIDES: Mapping[str, bool | Sequence[str]] = MappingProxyType({})


async def _close_models(models: Sequence[Any]) -> None:
    async with contextlib.AsyncExitStack() as stack:
        for model in models:
            aclose = getattr(model, "aclose", None)
            if inspect.iscoroutinefunction(aclose):
                stack.push_async_callback(aclose)


async def _close_completed_task_models(tasks: Sequence[asyncio.Task[dict[str, Any]]]) -> None:
    orphan_models = [
        task.result()["model"] for task in tasks if task.done() and not task.cancelled() and task.exception() is None
    ]
    await _close_models(orphan_models)


def _validate_subagent(sa: SubAgentSettings) -> None:
    if not sa.name:
        raise ValueError(_("Subagent configuration error: name cannot be empty"))
    if not sa.description:
        raise ValueError(_("Subagent '{name}' configuration error: description cannot be empty", name=sa.name))
    if not sa.system_prompt:
        raise ValueError(_("Subagent '{name}' configuration error: system_prompt cannot be empty", name=sa.name))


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
    show_info: ExtendedShowResponse | None = None,
    rag_default_top_k: int = 5,
) -> list[dict[str, Any]]:
    """Convert ``SubAgentSettings`` into dicts for ``create_deep_agent(subagents=...)``."""
    if not subagent_settings:
        return []
    tasks: list[asyncio.Task[dict[str, Any]]] = []
    try:
        async with asyncio.TaskGroup() as tg:
            for sa in subagent_settings:
                task = tg.create_task(
                    _build_spec(
                        sa,
                        model_settings=model_settings,
                        should_interrupt_tool=should_interrupt_tool,
                        should_interrupt_ask_user=should_interrupt_ask_user,
                        hitl_tools=hitl_tools,
                        interactive=interactive,
                        fs_interrupt_configs=fs_interrupt_configs,
                        paused_tool_call_ids=paused_tool_call_ids,
                        show_info=show_info,
                        rag_default_top_k=rag_default_top_k,
                    )
                )
                tasks.append(task)
    except BaseException as exc:
        await _close_completed_task_models(tasks)
        if isinstance(exc, ExceptionGroup):
            raise exc.exceptions[0] from None
        raise
    return [task.result() for task in tasks]


async def _build_spec(
    sa: SubAgentSettings,
    *,
    model_settings: ModelSettings,
    should_interrupt_tool: Callable[[Any], bool],
    should_interrupt_ask_user: Callable[[Any], bool] | None,
    hitl_tools: Mapping[str, bool | Sequence[str]],
    interactive: bool,
    fs_interrupt_configs: Mapping[str, Any] | None,
    paused_tool_call_ids: set[str] | None,
    show_info: ExtendedShowResponse | None,
    rag_default_top_k: int,
) -> dict[str, Any]:
    """Build a single subagent spec dict."""
    _validate_subagent(sa)
    rendered_prompt = render_prompt_template(
        sa.system_prompt,
        {"subagent": sa, "model_settings": model_settings},
    )

    custom_model = bool(sa.model and sa.model != model_settings.name)
    sub_model = await build_model_from_settings(
        model_settings,
        name=sa.model or None,
        context_window=sa.context_window or None,
        show_info=None if custom_model else show_info,
    )
    try:
        if custom_model:
            await ensure_model_supports_tools(sa.model, model_settings.base_url, show_info=sub_model.show_info)

        tools = await load_subagent_mcp_tools(sa.name, sa.mcp_servers) if sa.mcp_servers else []
        rag_tools = [rag_search] if sa.use_rag else []
        middleware: list[Any] = [stream_tool_events_mw]
        if sa.use_rag:
            middleware.append(RAGMiddleware(default_top_k=rag_default_top_k))
        merged_overrides: dict[str, bool | Sequence[str]] = {**hitl_tools, **sa.interrupt_on}
        ask_enabled = is_ask_user_enabled(interactive, merged_overrides)
        interactive_tools = [ask_user] if ask_enabled else []

        return {
            "name": sa.name,
            "description": sa.description,
            "system_prompt": rendered_prompt + environment_block(include_cwd=False),
            "middleware": middleware,
            "model": sub_model,
            "skills": SKILL_ROOTS,
            "tools": [*BUILTIN_TOOLS, *interactive_tools, *rag_tools, *tools],
            "interrupt_on": build_interrupt_config(
                tools,
                should_interrupt_tool,
                should_interrupt_ask_user=should_interrupt_ask_user,
                tool_overrides=merged_overrides,
                include_ask_user=ask_enabled,
                fs_interrupt_configs=fs_interrupt_configs,
                paused_tool_call_ids=paused_tool_call_ids,
            ),
        }
    except BaseException:
        await _close_models([sub_model])
        raise
