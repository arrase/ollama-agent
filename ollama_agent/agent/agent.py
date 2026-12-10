"""Agent runtime boundary — CUD-inspired architecture."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from deepagents import FilesystemPermission, create_deep_agent
from deepagents.backends import CompositeBackend, FilesystemBackend, LocalShellBackend
from deepagents.backends.protocol import BackendProtocol
from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT
from deepagents.middleware.summarization import create_summarization_tool_middleware
from langchain.agents.middleware import InterruptOnConfig
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command, Interrupt, StateSnapshot

from ..core import (
    REASONING_HIDE_VALUES,
    OllamaChatModel,
    PromptProcessingError,
    ThinkTagParser,
    create_ollama_chat_model,
    ensure_model_supports_tools,
    process_prompt_mentions,
    render_prompt_template,
    validate_reasoning_effort,
)
from ..mcp.loader import load_main_mcp_tools
from ..settings import (
    AGENTS_PATH,
    BUILTIN_SKILLS_DIR,
    HISTORY_DB_PATH,
    MEMORY_PATH,
    SKILLS_DIR,
    TASKS_DIR,
    HITLSettings,
    Settings,
    ensure_memory_file,
    find_agents_file,
    load_instructions,
    save_settings,
)
from .builtin_tools import (
    BUILTIN_TOOLS,
    ask_user,
    get_rag_manager,
    get_tool_timeout,
    rag_search,
    set_active_thread_id,
)
from .environment import SKILL_ROOTS, environment_block
from .hitl import (
    build_fs_interrupt_configs,
    build_interrupt_config,
    expand_read_only_patterns,
    is_ask_user_enabled,
    is_denied_write_call,
    is_safe_command,
)
from .middleware import LiveMemoryMiddleware, stream_tool_events_mw
from .subagents import build_subagents

_log = logging.getLogger(__name__)


def _ensure_agent_dirs() -> None:
    """Create the agent-owned directories and seed MEMORY.md (blocking I/O)."""
    SKILLS_DIR.mkdir(parents=True, exist_ok=True)
    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_memory_file(MEMORY_PATH)


def _locate_agents_files() -> tuple[bool, Path | None]:
    """Return (global AGENTS.md exists, nearest project AGENTS.md) (blocking I/O)."""
    return AGENTS_PATH.is_file(), find_agents_file(Path.cwd())


def _build_backends_and_memory(
    *,
    allow_traversal: bool,
    inherit_env: bool,
    has_global_agents: bool,
    project_agents: Path | None,
    hitl_settings: HITLSettings,
) -> tuple[
    CompositeBackend,
    list[str],
    list[FilesystemPermission],
    LiveMemoryMiddleware,
    dict[str, InterruptOnConfig],
]:
    """Assemble the agent CompositeBackend, memory sources, permissions, LiveMemoryMiddleware, and FS interrupts."""
    cwd = Path.cwd().resolve()
    default_backend = LocalShellBackend(
        root_dir=cwd,
        timeout=get_tool_timeout(),
        virtual_mode=not allow_traversal,
        inherit_env=inherit_env,
    )
    routes: dict[str, Any] = {
        "/agent/": FilesystemBackend(root_dir=MEMORY_PATH.parent, virtual_mode=True),
        "/system_skills/": FilesystemBackend(root_dir=BUILTIN_SKILLS_DIR, virtual_mode=True),
        "/skills/": FilesystemBackend(root_dir=SKILLS_DIR, virtual_mode=True),
        "/tasks/": FilesystemBackend(root_dir=TASKS_DIR, virtual_mode=True),
    }

    memory_sources: list[str] = ["/agent/MEMORY.md"]
    read_only_paths: list[str] = ["/system_skills/**", "/agent/AGENTS.md"]
    if has_global_agents:
        memory_sources.append("/agent/AGENTS.md")

    if project_agents is not None:
        if project_agents.parent == cwd:
            memory_sources.append(project_agents.as_posix() if allow_traversal else f"/{project_agents.name}")
        else:
            routes["/project/"] = FilesystemBackend(root_dir=project_agents.parent, virtual_mode=True)
            memory_sources.append(f"/project/{project_agents.name}")
            read_only_paths.append("/project/**")

    backend = CompositeBackend(default=default_backend, routes=routes, artifacts_root="/agent/artifacts")
    permissions = [
        FilesystemPermission(operations=["write"], paths=expand_read_only_patterns(read_only_paths), mode="deny"),
    ]
    fs_interrupt_configs = build_fs_interrupt_configs(hitl_settings, tuple(routes), backend)
    memory_mw = LiveMemoryMiddleware(backend=backend, sources=memory_sources, add_cache_control=True)
    return backend, memory_sources, permissions, memory_mw, fs_interrupt_configs


def _prepare_instructions(settings: Settings, *, interactive: bool = True) -> str:
    base_instructions = load_instructions()
    rag_mgr = get_rag_manager()
    rag_db_name = rag_mgr.current_database if rag_mgr is not None else None
    context = {
        "settings": settings,
        "runtime": settings.runtime,
        "rag": settings.rag,
        "model": settings.model,
        "rag_active": rag_db_name is not None,
        "rag_database": rag_db_name or "",
        "interactive": interactive,
    }
    instructions = render_prompt_template(base_instructions, context)
    os_info = environment_block(include_cwd=True)
    return instructions + os_info


def _extract_root_interrupts(ns: tuple[str, ...], mode: str, event: Any) -> tuple[Any, ...]:  # noqa: ANN401
    if mode == "updates" and not ns and isinstance(event, dict) and "__interrupt__" in event:
        return tuple(event["__interrupt__"])
    return ()


def _interrupted_action_keys(interrupts: Sequence[Interrupt[Any]]) -> list[tuple[str, Any]]:
    return [
        (req["name"], req["args"])
        for intr in interrupts
        if isinstance(intr.value, dict) and "action_requests" in intr.value
        for req in intr.value["action_requests"]
    ]


def _matching_paused_tool_call_ids(
    messages: Sequence[Any],
    action_keys: Sequence[tuple[str, Any]],
) -> set[str]:
    if not action_keys:
        return set()
    answered = {msg.tool_call_id for msg in messages if isinstance(msg, ToolMessage)}
    return {
        tc_id
        for msg in messages
        if isinstance(msg, AIMessage)
        for tc in msg.tool_calls
        if (tc_id := tc["id"]) and tc_id not in answered and (tc["name"], tc["args"]) in action_keys
    }


async def _collect_paused_tool_call_ids(
    snapshot: StateSnapshot,
    *,
    thread_id: str,
    checkpointer: BaseCheckpointSaver[Any],
) -> set[str]:
    ids = _matching_paused_tool_call_ids(
        snapshot.values.get("messages", ()),
        _interrupted_action_keys(snapshot.interrupts),
    )
    for task in snapshot.tasks:
        if isinstance(task.state, StateSnapshot):
            ids.update(
                await _collect_paused_tool_call_ids(
                    task.state,
                    thread_id=thread_id,
                    checkpointer=checkpointer,
                )
            )
        elif task.interrupts:
            cp = await checkpointer.aget_tuple(
                {"configurable": {"thread_id": thread_id, "checkpoint_ns": f"{task.name}:{task.id}"}}
            )
            if cp is not None:
                msgs = cp.checkpoint["channel_values"].get("messages", ())
                ids.update(_matching_paused_tool_call_ids(msgs, _interrupted_action_keys(task.interrupts)))
    return ids


@dataclass(slots=True)
class AgentRuntime:
    """Stateful agent runtime wrapping DeepAgents create_deep_agent."""

    settings: Settings = field(default_factory=Settings)
    thread_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    yolo_mode: bool = field(default=False)
    stealth_mode: bool = field(default=False)
    interactive: bool = field(default=True)
    auto_approved_tools: set[str] = field(default_factory=set)
    last_context_tokens: int = field(default=0, init=False)
    effective_context_window: int = field(default=0, init=False)
    effective_model_params: dict[str, tuple[Any, str]] = field(default_factory=dict, init=False)
    model: OllamaChatModel | None = field(default=None, init=False, repr=False)
    graph: Any = field(default=None, init=False, repr=False)
    _paused_tool_call_ids: set[str] = field(default_factory=set, init=False, repr=False)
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

    async def reload(self) -> None:
        """Tear down existing resources and rebuild the agent graph.

        Serialised on ``_init_lock`` because ``/model``, ``/effort``, ``/context``,
        ``/stealth`` and ``/rag`` all rebuild concurrently with lazy initialisation.
        """
        async with self._init_lock:
            self.graph = await self._build_graph()

    async def _build_graph(self) -> Any:  # noqa: ANN401
        ms = self.settings.model
        ask_enabled = is_ask_user_enabled(self.interactive, self.settings.hitl.tools)
        instructions = await asyncio.to_thread(_prepare_instructions, self.settings, interactive=ask_enabled)

        # The filesystem probes run off the event loop: _build_graph re-runs on every
        # reload (/model, /effort, /ctx, /rag load) and a cold FS would visibly stall the UI.
        has_global_agents, project_agents = await asyncio.to_thread(_locate_agents_files)
        backend, memory_sources, permissions, memory_mw, fs_interrupt_configs = _build_backends_and_memory(
            allow_traversal=self.settings.runtime.allow_traversal,
            inherit_env=self.settings.runtime.inherit_env,
            has_global_agents=has_global_agents,
            project_agents=project_agents,
            hitl_settings=self.settings.hitl,
        )

        def should_interrupt_tool(request: Any) -> bool:  # noqa: ANN401
            return self._should_interrupt_tool(request, permissions, backend)

        # TaskGroup (not gather) cancels the siblings when one fails: a bad subagent
        # config must not leave MCP stdio subprocesses starting up in the background.
        try:
            async with asyncio.TaskGroup() as tg:
                model_task = tg.create_task(
                    create_ollama_chat_model(
                        model=ms.name,
                        base_url=ms.base_url,
                        context_window=ms.context_window,
                        reasoning_effort=ms.reasoning_effort,
                        temperature=ms.temperature,
                        top_p=ms.top_p,
                        top_k=ms.top_k,
                        min_p=ms.min_p,
                        presence_penalty=ms.presence_penalty,
                        repeat_penalty=ms.repeat_penalty,
                    )
                )
                mcp_task = tg.create_task(load_main_mcp_tools())
                subagents_task = tg.create_task(
                    build_subagents(
                        self.settings.subagents,
                        model_settings=self.settings.model,
                        should_interrupt_tool=should_interrupt_tool,
                        should_interrupt_ask_user=self._should_interrupt_ask_user,
                        hitl_tools=self.settings.hitl.tools,
                        interactive=self.interactive,
                        fs_interrupt_configs=fs_interrupt_configs,
                        paused_tool_call_ids=self._paused_tool_call_ids,
                    )
                )
        except ExceptionGroup as eg:
            raise eg.exceptions[0] from None

        model, mcp_tools, subagents = model_task.result(), mcp_task.result(), subagents_task.result()
        await asyncio.to_thread(_ensure_agent_dirs)
        checkpointer = self._get_memory_checkpointer() if self.stealth_mode else await self._sqlite_checkpointer()
        await ensure_model_supports_tools(
            ms.name,
            ms.base_url,
            show_info=model.show_info,
        )

        self.model = model
        self.effective_context_window = model.num_ctx
        self.effective_model_params = model.effective_params

        interrupt_on = build_interrupt_config(
            mcp_tools,
            should_interrupt_tool,
            should_interrupt_ask_user=self._should_interrupt_ask_user,
            tool_overrides=self.settings.hitl.tools,
            include_ask_user=ask_enabled,
            fs_interrupt_configs=fs_interrupt_configs,
            paused_tool_call_ids=self._paused_tool_call_ids,
        )

        rag_mgr = get_rag_manager()
        rag_tools = [rag_search] if rag_mgr and rag_mgr.current_database else []
        interactive_tools = [ask_user] if ask_enabled else []
        tools: list[Any] = [*BUILTIN_TOOLS, *interactive_tools, *rag_tools, *mcp_tools]
        for sa_spec in subagents:
            sa_spec["middleware"].append(memory_mw)
        if not any(sa_spec["name"] == "general-purpose" for sa_spec in subagents):
            subagents.append(
                {
                    **GENERAL_PURPOSE_SUBAGENT,
                    "middleware": [stream_tool_events_mw, memory_mw],
                    "skills": SKILL_ROOTS,
                }
            )

        summarization_tool_mw = create_summarization_tool_middleware(model, backend)

        kwargs: dict[str, Any] = {
            "model": model,
            "tools": tools,
            "system_prompt": instructions,
            "backend": backend,
            "memory": memory_sources,
            "skills": SKILL_ROOTS,
            "permissions": permissions,
            "checkpointer": checkpointer,
            "middleware": [
                summarization_tool_mw,
                stream_tool_events_mw,
                memory_mw,
            ],
            "name": "ollama-agent",
            "interrupt_on": interrupt_on,
            "subagents": subagents,
        }

        return create_deep_agent(**kwargs)

    def _get_memory_checkpointer(self) -> MemorySaver:
        if self._memory_checkpointer is None:
            self._memory_checkpointer = MemorySaver()
        return self._memory_checkpointer

    async def _sqlite_checkpointer(self) -> AsyncSqliteSaver:
        if self._checkpointer is None:
            HISTORY_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            saver = AsyncSqliteSaver.from_conn_string(str(HISTORY_DB_PATH))
            checkpointer = await self._checkpointer_stack.enter_async_context(saver)
            await checkpointer.setup()
            self._checkpointer = checkpointer
        return self._checkpointer

    async def _ensure_graph(self) -> Any:  # noqa: ANN401
        """Lazily build and return the agent graph."""
        async with self._init_lock:
            if self.graph is None:
                self.graph = await self._build_graph()
        return self.graph

    # -------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------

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
            if "prompt_eval_count" in meta:
                self.last_context_tokens = int(meta.get("eval_count", 0)) + int(meta["prompt_eval_count"])
            return parser.process_chunk(chunk, hide_reasoning=hide_reasoning)
        return []

    async def run_streamed(
        self,
        prompt: str | Command[Any],
        *,
        pinned_skills: Sequence[str] = (),
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Stream agent events for the given prompt."""
        graph = await self._ensure_graph()
        target_thread = self.thread_id
        config: dict[str, Any] = {"configurable": {"thread_id": target_thread}}
        set_active_thread_id(target_thread)
        hide_reasoning = self.settings.model.reasoning_effort.lower() in REASONING_HIDE_VALUES

        if not isinstance(prompt, Command):
            self._paused_tool_call_ids.clear()

        try:
            inputs, mention_warnings = self._prepare_stream_inputs(prompt, pinned_skills=pinned_skills)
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
            pending_interrupts.extend(_extract_root_interrupts(ns, mode, event))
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
        graph = await self._ensure_graph()
        state: StateSnapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}}, subgraphs=True)
        if state.interrupts:
            self._paused_tool_call_ids.update(
                await _collect_paused_tool_call_ids(state, thread_id=thread_id, checkpointer=graph.checkpointer)
            )
        return state.interrupts

    async def get_thread_messages(self, thread_id: str) -> list[Any]:
        """Return the raw stored messages for a thread (empty when unknown)."""
        graph = await self._ensure_graph()
        state = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        return list(state.values.get("messages", []))

    async def count_effective_tokens(self, thread_id: str) -> int:
        """Count tokens of the effective context for a thread."""
        graph = await self._ensure_graph()
        state = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        values = state.values
        messages = list(values.get("messages", []))
        event = values.get("_summarization_event")
        if event and "summary_message" in event and "cutoff_index" in event:
            cutoff = event["cutoff_index"]
            if 0 <= cutoff <= len(messages):
                messages = [event["summary_message"], *messages[cutoff:]]
        return count_tokens_approximately(messages)

    async def set_model(self, model_name: str) -> None:
        self.settings.model.name = model_name
        await asyncio.to_thread(save_settings, self.settings)
        await self.reload()

    async def set_reasoning_effort(self, effort: str) -> None:
        validated = validate_reasoning_effort(effort)
        self.settings.model.reasoning_effort = validated
        await asyncio.to_thread(save_settings, self.settings)
        await self.reload()

    async def set_context_window(self, context_window: int | str) -> None:
        self.settings.model.context_window = context_window
        await asyncio.to_thread(save_settings, self.settings)
        await self.reload()

    async def aclose(self) -> None:
        await self._checkpointer_stack.aclose()
        self._checkpointer_stack = contextlib.AsyncExitStack()
        self._checkpointer = None
        self._memory_checkpointer = None
        self.model = None
        self.graph = None
