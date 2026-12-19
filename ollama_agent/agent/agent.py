"""Agent runtime boundary — CUD-inspired architecture."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import inspect
import logging
import uuid
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field
from typing import Any, Self, cast

import yaml
from deepagents import FilesystemPermission, create_deep_agent
from deepagents.backends.protocol import BackendProtocol
from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT
from deepagents.middleware.summarization import create_summarization_tool_middleware
from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command, Interrupt, StateSnapshot

from ..core import (
    REASONING_HIDE_VALUES,
    OllamaChatModel,
    PromptProcessingError,
    ThinkTagParser,
    ensure_model_supports_tools,
    parse_context_window_input,
    process_prompt_mentions,
    render_prompt_template,
    validate_reasoning_effort,
)
from ..i18n import _
from ..mcp.loader import MCPConfigError, load_main_mcp_tools
from ..settings import (
    HISTORY_DB_PATH,
    SETTINGS_PATH,
    Settings,
    build_model_from_settings,
    load_instructions,
    load_settings,
    save_settings,
    validate_sampling_param,
)
from .backends import (
    build_backends_and_memory,
    collect_paused_tool_call_ids,
    ensure_agent_dirs,
    extract_root_interrupts,
    locate_agents_files,
)
from .builtin_tools import (
    BUILTIN_TOOLS,
    ask_user,
    rag_search,
    set_active_thread_id,
    set_effective_context_window,
    set_stealth_mode,
)
from .environment import SKILL_ROOTS, environment_block
from .hitl import (
    build_interrupt_config,
    is_ask_user_enabled,
    is_denied_write_call,
    is_safe_command,
)
from .middleware import LiveMemoryMiddleware, RAGMiddleware, stream_tool_events_mw
from .subagents import build_subagents

_log = logging.getLogger(__name__)


def _prepare_instructions(
    settings: Settings,
    *,
    interactive: bool = True,
) -> str:
    base_instructions = load_instructions()
    context = {
        "settings": settings,
        "runtime": settings.runtime,
        "rag": settings.rag,
        "model": settings.model,
        "rag_active": False,
        "rag_database": "",
        "interactive": interactive,
    }
    instructions = render_prompt_template(base_instructions, context)
    os_info = environment_block(include_cwd=True)
    return instructions + os_info


def _assemble_subagents(
    subagents: list[dict[str, Any]],
    memory_mw: LiveMemoryMiddleware,
    rag_mw: RAGMiddleware,
) -> list[dict[str, Any]]:
    for sa_spec in subagents:
        sa_spec["middleware"].append(memory_mw)
    if not any(sa_spec["name"] == "general-purpose" for sa_spec in subagents):
        subagents.append(
            {
                **GENERAL_PURPOSE_SUBAGENT,
                "middleware": [stream_tool_events_mw, rag_mw, memory_mw],
                "skills": SKILL_ROOTS,
            }
        )
    return subagents


@dataclass(slots=True)
class AgentRuntime:
    """Stateful agent runtime wrapping DeepAgents create_deep_agent."""

    settings: Settings = field(default_factory=Settings)
    thread_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    yolo_mode: bool = field(default=False)
    stealth_mode: bool = field(default=False)
    interactive: bool = field(default=True)
    auto_approved_tools: set[str] = field(default_factory=set)
    persisted_settings: Settings | None = field(default=None)
    last_context_tokens: int = field(default=0, init=False)
    effective_context_window: int = field(default=0, init=False)
    effective_model_params: dict[str, tuple[Any, str]] = field(default_factory=dict, init=False)
    model: OllamaChatModel | None = field(default=None, init=False, repr=False)
    graph: Any = field(default=None, init=False, repr=False)
    _paused_tool_call_ids: set[str] = field(default_factory=set, init=False, repr=False)
    _owned_models: list[OllamaChatModel] = field(default_factory=list, init=False, repr=False)
    _checkpointer: AsyncSqliteSaver | None = field(default=None, init=False, repr=False)
    _memory_checkpointer: MemorySaver | None = field(default=None, init=False, repr=False)
    _checkpointer_stack: contextlib.AsyncExitStack = field(
        default_factory=contextlib.AsyncExitStack, init=False, repr=False
    )
    _init_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def reset_session_approvals(self) -> None:
        """Clear per-session auto-approvals and paused interrupt tracking."""
        self.auto_approved_tools.clear()
        self._paused_tool_call_ids.clear()

    def _should_interrupt_tool(
        self,
        request: Any,  # noqa: ANN401
        permissions: Sequence[FilesystemPermission],
        backend: BackendProtocol,
    ) -> bool:
        tool_call = request.tool_call
        tool_call_id = tool_call.get("id")
        if tool_call_id and tool_call_id in self._paused_tool_call_ids:
            return True
        tool_name = tool_call["name"]
        args = tool_call.get("args", {})
        if is_denied_write_call(tool_name, args, permissions, backend):
            return False
        if self.yolo_mode or tool_name in self.auto_approved_tools:
            return False
        if tool_name == "execute" and is_safe_command(
            str(args.get("command", "")),
            self.settings.hitl.safe_commands,
        ):
            return False
        if tool_call_id:
            self._paused_tool_call_ids.add(tool_call_id)
        return True

    def _should_interrupt_ask_user(self, request: Any) -> bool:  # noqa: ANN401
        tool_call_id = request.tool_call.get("id")
        if tool_call_id and tool_call_id in self._paused_tool_call_ids:
            return True
        if self.yolo_mode:
            return False
        if tool_call_id:
            self._paused_tool_call_ids.add(tool_call_id)
        return True

    @staticmethod
    async def _close_models(models: Sequence[OllamaChatModel]) -> None:
        async with contextlib.AsyncExitStack() as stack:
            for model in models:
                aclose = getattr(model, "aclose", None)
                if inspect.iscoroutinefunction(aclose):
                    stack.push_async_callback(aclose)

    async def _close_completed_task_models(
        self,
        model_task: asyncio.Task[OllamaChatModel] | None,
        subagents_task: asyncio.Task[list[dict[str, Any]]] | None,
    ) -> None:
        orphan_models: list[OllamaChatModel] = []
        if (
            model_task is not None
            and model_task.done()
            and not model_task.cancelled()
            and model_task.exception() is None
        ):
            orphan_models.append(model_task.result())
        if (
            subagents_task is not None
            and subagents_task.done()
            and not subagents_task.cancelled()
            and subagents_task.exception() is None
        ):
            orphan_models.extend(sa["model"] for sa in subagents_task.result() if "model" in sa)
        await self._close_models(orphan_models)

    async def _build_and_verify_model(self) -> OllamaChatModel:
        ms = self.settings.model
        built = await build_model_from_settings(ms)
        try:
            await ensure_model_supports_tools(ms.name, ms.base_url, show_info=built.show_info)
        except BaseException:
            await self._close_models([built])
            raise
        return built

    async def reload(self, *, refresh_subagents: bool = False) -> None:
        """Tear down existing resources and rebuild the agent graph.

        Serialised on ``_init_lock`` because ``/model``, ``/effort``, ``/context``,
        and ``/stealth`` all rebuild concurrently with lazy initialisation.
        """
        async with self._init_lock:
            if not refresh_subagents:
                self.graph = await self._build_graph()
                return
            try:
                disk = await asyncio.to_thread(load_settings)
            except (OSError, ValueError, yaml.YAMLError) as exc:
                raise MCPConfigError(
                    _("Failed to load MCP config {config_path}: {exc}", config_path=SETTINGS_PATH, exc=exc)
                ) from exc
            prev_subagents = self.settings.subagents
            self.settings.subagents = disk.subagents
            try:
                self.graph = await self._build_graph()
            except BaseException:
                self.settings.subagents = prev_subagents
                raise
            if self.persisted_settings is not None:
                self.persisted_settings.subagents = copy.deepcopy(self.settings.subagents)

    async def _build_graph(self) -> Any:  # noqa: ANN401
        ms = self.settings.model
        ask_enabled = is_ask_user_enabled(self.interactive, self.settings.hitl.tools)
        instructions = await asyncio.to_thread(
            _prepare_instructions,
            self.settings,
            interactive=ask_enabled,
        )

        # Filesystem probes run off the event loop so reloads never stall the UI.
        has_global_agents, project_agents = await asyncio.to_thread(locate_agents_files)
        bundle = build_backends_and_memory(
            allow_traversal=self.settings.runtime.allow_traversal,
            inherit_env=self.settings.runtime.inherit_env,
            has_global_agents=has_global_agents,
            project_agents=project_agents,
            hitl_settings=self.settings.hitl,
        )

        def should_interrupt_tool(request: Any) -> bool:  # noqa: ANN401
            return self._should_interrupt_tool(request, bundle.permissions, bundle.backend)

        async def _build_subagents_after_model(model_task: asyncio.Task[OllamaChatModel]) -> list[dict[str, Any]]:
            resolved_model = await model_task
            return await build_subagents(
                self.settings.subagents,
                model_settings=ms,
                should_interrupt_tool=should_interrupt_tool,
                should_interrupt_ask_user=self._should_interrupt_ask_user,
                hitl_tools=self.settings.hitl.tools,
                interactive=self.interactive,
                fs_interrupt_configs=bundle.fs_interrupt_configs,
                paused_tool_call_ids=self._paused_tool_call_ids,
                show_info=resolved_model.show_info,
                rag_default_top_k=self.settings.rag.default_top_k,
            )

        # TaskGroup cancels siblings when one fails: a bad main model or subagent
        # config must not leave MCP stdio subprocesses starting up in the background.
        model_task: asyncio.Task[OllamaChatModel] | None = None
        subagents_task: asyncio.Task[list[dict[str, Any]]] | None = None
        try:
            async with asyncio.TaskGroup() as tg:
                model_task = tg.create_task(self._build_and_verify_model())
                mcp_task = tg.create_task(load_main_mcp_tools())
                subagents_task = tg.create_task(_build_subagents_after_model(model_task))
        except BaseException as exc:
            await self._close_completed_task_models(model_task, subagents_task)
            if isinstance(exc, ExceptionGroup):
                raise exc.exceptions[0] from None
            raise

        model, mcp_tools, subagents = model_task.result(), mcp_task.result(), subagents_task.result()
        new_models: list[OllamaChatModel] = [model, *(sa["model"] for sa in subagents if "model" in sa)]
        try:
            await asyncio.to_thread(ensure_agent_dirs)
            checkpointer = self._get_memory_checkpointer() if self.stealth_mode else await self._sqlite_checkpointer()

            interrupt_on = build_interrupt_config(
                mcp_tools,
                should_interrupt_tool,
                should_interrupt_ask_user=self._should_interrupt_ask_user,
                tool_overrides=self.settings.hitl.tools,
                include_ask_user=ask_enabled,
                fs_interrupt_configs=bundle.fs_interrupt_configs,
                paused_tool_call_ids=self._paused_tool_call_ids,
            )

            interactive_tools = [ask_user] if ask_enabled else []
            tools: list[Any] = [*BUILTIN_TOOLS, *interactive_tools, rag_search, *mcp_tools]
            rag_mw = RAGMiddleware(default_top_k=self.settings.rag.default_top_k)
            middleware: list[AgentMiddleware[Any, Any, Any]] = [
                create_summarization_tool_middleware(model, bundle.backend),
                stream_tool_events_mw,
                bundle.memory_mw,
                rag_mw,
            ]
            graph = create_deep_agent(
                model=model,
                tools=tools,
                system_prompt=instructions,
                backend=bundle.backend,
                memory=bundle.memory_sources,
                skills=cast(Any, SKILL_ROOTS),
                permissions=bundle.permissions,
                checkpointer=checkpointer,
                middleware=middleware,
                name="ollama-agent",
                interrupt_on=interrupt_on,
                subagents=cast(Any, _assemble_subagents(subagents, bundle.memory_mw, rag_mw)),
            )
        except BaseException:
            await self._close_models(new_models)
            raise

        previous_models = self._owned_models
        self.model = model
        self._owned_models = new_models
        self.effective_context_window = model.num_ctx
        self.effective_model_params = model.effective_params
        await self._close_models(previous_models)
        return graph

    def _get_memory_checkpointer(self) -> MemorySaver:
        if self._memory_checkpointer is None:
            self._memory_checkpointer = MemorySaver()
        return self._memory_checkpointer

    async def _sqlite_checkpointer(self) -> AsyncSqliteSaver:
        if self._checkpointer is None:
            await asyncio.to_thread(HISTORY_DB_PATH.parent.mkdir, parents=True, exist_ok=True)
            stack = contextlib.AsyncExitStack()
            try:
                saver = AsyncSqliteSaver.from_conn_string(str(HISTORY_DB_PATH))
                checkpointer = await stack.enter_async_context(saver)
                await checkpointer.setup()
            except BaseException:
                await stack.aclose()
                raise
            self._checkpointer_stack = stack
            self._checkpointer = checkpointer
        return self._checkpointer

    # -------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------

    async def ensure_graph(self) -> Any:  # noqa: ANN401
        """Lazily build and return the agent graph."""
        async with self._init_lock:
            if self.graph is None:
                self.graph = await self._build_graph()
        return self.graph

    def _prepare_stream_inputs(
        self,
        prompt: str | Command[Any],
        *,
        pinned_skills: Sequence[str] = (),
    ) -> tuple[dict[str, Any] | Command[Any], list[str]]:
        if isinstance(prompt, Command):
            return prompt, []

        mentions_cfg = self.settings.mentions
        processed_prompt, attachments, mention_warnings = process_prompt_mentions(
            prompt,
            max_file_size=mentions_cfg.max_file_size,
            max_files=mentions_cfg.max_files,
            max_total_size=mentions_cfg.max_total_size,
            allow_traversal=self.settings.runtime.allow_traversal,
        )

        for warning in mention_warnings:
            _log.warning(warning)

        if attachments:
            user_msg: dict[str, Any] = {
                "role": "user",
                "content": [{"type": "text", "text": processed_prompt}, *attachments],
            }
        else:
            user_msg = {"role": "user", "content": processed_prompt}

        inputs: dict[str, Any] = {
            "messages": [user_msg],
            "skills_metadata": None,
        }
        if pinned_skills:
            inputs["pinned_skills"] = list(pinned_skills)
        return inputs, mention_warnings

    def _handle_stream_event(
        self,
        ns: tuple[str, ...],
        mode: str,
        event: Any,  # noqa: ANN401
        parser: ThinkTagParser,
        *,
        hide_reasoning: bool,
    ) -> list[dict[str, Any]]:
        if mode == "custom":
            flushed = parser.flush(hide_reasoning=hide_reasoning) if event["type"] == "tool_call" else []
            return [*flushed, event]
        if mode == "messages" and not ns:
            chunk, _ = event
            meta = chunk.response_metadata
            prompt_tokens = meta.get("prompt_eval_count")
            if prompt_tokens is not None:
                self.last_context_tokens = int(meta.get("eval_count") or 0) + int(prompt_tokens)
            return parser.process_chunk(chunk, hide_reasoning=hide_reasoning)
        return []

    async def run_streamed(
        self,
        prompt: str | Command[Any],
        *,
        pinned_skills: Sequence[str] = (),
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Stream agent events for the given prompt."""
        graph = await self.ensure_graph()
        target_thread = self.thread_id
        config: dict[str, Any] = {"configurable": {"thread_id": target_thread}}
        set_active_thread_id(target_thread)
        set_stealth_mode(self.stealth_mode)
        if self.effective_context_window > 0:
            set_effective_context_window(self.effective_context_window)
        hide_reasoning = self.settings.model.reasoning_effort.lower() in REASONING_HIDE_VALUES

        if not isinstance(prompt, Command):
            self._paused_tool_call_ids.clear()

        try:
            inputs, mention_warnings = await asyncio.to_thread(
                self._prepare_stream_inputs, prompt, pinned_skills=pinned_skills
            )
        except PromptProcessingError as exc:
            yield {"type": "error", "content": str(exc)}
            return

        for warning in mention_warnings:
            yield {"type": "warning", "content": warning}

        parser = ThinkTagParser()
        pending_interrupts: list[Any] = []
        async for ns, mode, event in graph.astream(
            inputs,
            config,
            stream_mode=["messages", "custom", "updates"],
            subgraphs=True,
        ):
            pending_interrupts.extend(extract_root_interrupts(ns, mode, event))
            for result in self._handle_stream_event(ns, mode, event, parser, hide_reasoning=hide_reasoning):
                yield result

        for result in parser.flush(hide_reasoning=hide_reasoning):
            yield result

        if pending_interrupts:
            yield {"type": "interrupt", "interrupts": tuple(pending_interrupts)}
        else:
            self._paused_tool_call_ids.clear()

    async def get_pending_interrupts(self, thread_id: str) -> tuple[Interrupt[Any], ...]:
        """Return pending interrupts for *thread_id* and seed paused tool-call IDs."""
        graph = await self.ensure_graph()
        state: StateSnapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        if state.interrupts:
            self._paused_tool_call_ids.update(
                await collect_paused_tool_call_ids(state, thread_id=thread_id, checkpointer=graph.checkpointer)
            )
        return state.interrupts

    async def get_thread_messages(self, thread_id: str) -> list[Any]:
        """Return the raw stored messages for a thread (empty when unknown)."""
        graph = await self.ensure_graph()
        state = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        return list(state.values.get("messages", []))

    async def count_effective_tokens(self, thread_id: str) -> int:
        """Count tokens of the effective context for a thread."""
        graph = await self.ensure_graph()
        state = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        values = state.values
        messages = list(values.get("messages", []))
        event = values.get("_summarization_event")
        if event and "summary_message" in event and "cutoff_index" in event:
            cutoff = event["cutoff_index"]
            if 0 <= cutoff <= len(messages):
                messages = [event["summary_message"], *messages[cutoff:]]
        return count_tokens_approximately(messages)

    async def _update_model_setting(self, field_name: str, value: Any) -> None:  # noqa: ANN401
        async with self._init_lock:
            previous = getattr(self.settings.model, field_name)
            setattr(self.settings.model, field_name, value)
            try:
                self.graph = await self._build_graph()
            except BaseException:
                setattr(self.settings.model, field_name, previous)
                raise
            target = self.persisted_settings if self.persisted_settings is not None else self.settings
            prev_persisted = getattr(target.model, field_name)
            setattr(target.model, field_name, value)
            try:
                await asyncio.to_thread(save_settings, target)
            except BaseException:
                if self.persisted_settings is not None:
                    setattr(self.persisted_settings.model, field_name, prev_persisted)
                raise

    async def set_model(self, model_name: str) -> None:
        await self._update_model_setting("name", model_name)

    async def set_reasoning_effort(self, effort: str) -> None:
        validated = validate_reasoning_effort(effort)
        await self._update_model_setting("reasoning_effort", validated)

    async def set_context_window(self, context_window: int | str) -> None:
        validated = parse_context_window_input(context_window)
        await self._update_model_setting("context_window", validated)

    async def set_model_param(self, param: str, value: float | int) -> None:
        norm_name, validated = validate_sampling_param(param, value)
        await self._update_model_setting(norm_name, validated)

    async def aclose(self) -> None:
        async with self._init_lock:
            stack = self._checkpointer_stack
            models = self._owned_models
            self._checkpointer_stack = contextlib.AsyncExitStack()
            self._owned_models = []
            self._checkpointer = None
            self._memory_checkpointer = None
            self.model = None
            self.graph = None
            self._paused_tool_call_ids = set()
            self.last_context_tokens = 0
            self.effective_context_window = 0
            self.effective_model_params = {}
            try:
                await self._close_models(models)
            finally:
                await stack.aclose()
