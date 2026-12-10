from __future__ import annotations

import tempfile
import unittest
from collections.abc import Sequence
from importlib import resources
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from conftest import FakeToolChatModel, patch_build_graph_deps
from deepagents import FilesystemPermission, create_deep_agent
from deepagents.backends import CompositeBackend, FilesystemBackend
from deepagents.middleware.filesystem import _check_fs_permission
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from ollama_agent.agent import AgentRuntime
from ollama_agent.agent.builtin_tools import ask_user
from ollama_agent.agent.hitl import (
    build_fs_interrupt_configs,
    build_interrupt_config,
    describe_tool_call,
    expand_read_only_patterns,
    is_denied_write_call,
    is_safe_command,
)
from ollama_agent.settings.config import HITLSettings, Settings
from ollama_agent.streaming import build_decision, build_resume_payload, parse_interrupts

_DEFAULT_INSTRUCTIONS = (
    resources.files("ollama_agent.settings")
    .joinpath("prompts/default_instructions.md")
    .read_text(encoding="utf-8")
    .strip()
)


def _find_interrupt_event(events: list[dict[str, Any]]) -> dict[str, Any]:
    interrupt_events = [e for e in events if e["type"] == "interrupt"]
    assert len(interrupt_events) == 1
    return interrupt_events[0]


def _make_runtime_graph(
    runtime: AgentRuntime,
    model: FakeToolChatModel,
    *,
    backend: CompositeBackend | FilesystemBackend,
    checkpointer: MemorySaver,
    tools: list[Any] | None = None,
    permissions: list[FilesystemPermission] | None = None,
    active_routes: Sequence[str] = (),
    subagents: list[dict[str, Any]] | None = None,
    include_ask_user: bool = False,
) -> object:
    perm_list = list(permissions or ())
    fs_interrupt_configs = (
        build_fs_interrupt_configs(runtime.settings.hitl, active_routes, backend) if active_routes else None
    )
    interrupt_on = build_interrupt_config(
        [],
        lambda req: runtime._should_interrupt_tool(req, perm_list, backend),
        should_interrupt_ask_user=runtime._should_interrupt_ask_user,
        tool_overrides=runtime.settings.hitl.tools,
        include_ask_user=include_ask_user,
        fs_interrupt_configs=fs_interrupt_configs,
        paused_tool_call_ids=runtime._paused_tool_call_ids,
    )
    kwargs: dict[str, Any] = {
        "model": model,
        "backend": backend,
        "checkpointer": checkpointer,
        "interrupt_on": interrupt_on,
    }
    if tools is not None:
        kwargs["tools"] = tools
    if permissions is not None:
        kwargs["permissions"] = permissions
    if subagents is not None:
        kwargs["subagents"] = subagents
    return create_deep_agent(**kwargs)


class TestHITLPoliciesAndIntegration(unittest.IsolatedAsyncioTestCase):
    """Unit and real DeepAgents end-to-end integration tests for HITL policies."""

    def test_is_safe_command_allows_clean_prefixes_and_blocks_injections(self) -> None:
        prefixes = ["git status", "git log", "git diff", "pytest", "ls", "find"]
        safe_samples = [
            "git status",
            "git status -s",
            "pytest tests/test_config.py",
            "ls -la",
            'git log --format="%s | %an"',
            'git log --grep="foo > bar"',
            "git log --format='%s ; %an'",
        ]
        with patch("ollama_agent.agent.hitl.sys.platform", "linux"):
            for cmd in safe_samples:
                assert is_safe_command(cmd, prefixes), f"Expected safe: {cmd!r}"

        unsafe_samples = [
            "",
            "git commit -m 'bad'",
            "git status && rm -rf /",
            "git status || whoami",
            "git status; whoami",
            "git status | cat",
            "git status|cat",
            "git status $(id)",
            'git log --format="$(id)"',
            "git status `id`",
            "git status > out.txt",
            "git status >> out.txt",
            "git status 2>&1",
            "git status < in.txt",
            "git status (id)",
            "git status\nrm -rf /",
            "git status\rrm -rf /",
            "git status 'unterminated",
            "ls $SECRET",
            "git status --untracked-files=$SECRET",
            "ls ${SECRET}",
            "ls $'foo'",
            "ls \x00",
            "find . -name '*.py' -exec rm {} +",
            "find . -execdir sh -c true +",
            "find . -delete",
            "find . -fprint /tmp/pwn",
            "find . -fprint0 /tmp/pwn",
            "find . -fprintf /tmp/pwn '%p\\n'",
            "find . -fls /tmp/pwn",
            "git diff --output=/tmp/pwn",
            "git diff --output /tmp/pwn",
        ]
        with patch("ollama_agent.agent.hitl.sys.platform", "linux"):
            for cmd in unsafe_samples:
                assert not is_safe_command(cmd, prefixes), f"Expected unsafe: {cmd!r}"

        # On Windows cmd.exe, %, ^, ! are metacharacters and single quotes / backslashes
        # do not escape shell operators (&, |, >, <), while backslash paths stay allowed.
        with patch("ollama_agent.agent.hitl.sys.platform", "win32"):
            assert is_safe_command("git status -s", prefixes)
            assert is_safe_command(r"pytest tests\test_config.py", prefixes)
            for win_cmd in (
                "git status %PATH%",
                "git status ^& whoami",
                "git status !SECRET!",
                "git status '& calc'",
                "git status '| calc'",
                "git status '> out.txt'",
                "git status '< in.txt'",
                r"git status \& calc",
                r"git status \| calc",
                r'git status "a\" & calc"',
            ):
                assert not is_safe_command(win_cmd, prefixes), f"Expected unsafe on win32: {win_cmd!r}"

        assert not is_safe_command("git status", [])

        settings = Settings()
        settings.hitl.safe_commands = prefixes
        runtime = AgentRuntime(settings=settings)
        backend = FilesystemBackend(root_dir=Path.cwd(), virtual_mode=True)
        safe_req = MagicMock(tool_call={"id": "tc-1", "name": "execute", "args": {"command": "git status -s"}})
        unsafe_req = MagicMock(
            tool_call={"id": "tc-2", "name": "execute", "args": {"command": "git status && rm -rf /"}}
        )
        dollar_req = MagicMock(tool_call={"id": "tc-3", "name": "execute", "args": {"command": "ls $SECRET"}})
        safe_interrupt = runtime._should_interrupt_tool(safe_req, (), backend)
        unsafe_interrupt = runtime._should_interrupt_tool(unsafe_req, (), backend)
        dollar_interrupt = runtime._should_interrupt_tool(dollar_req, (), backend)
        assert not safe_interrupt
        assert unsafe_interrupt
        assert dollar_interrupt

    def test_is_denied_write_call_parity_with_deepagents_and_dotfiles(self) -> None:
        ro = ["/system_skills/**", "/agent/AGENTS.md", "/project/**"]
        perms = [FilesystemPermission(operations=["write"], paths=expand_read_only_patterns(ro), mode="deny")]

        sample_paths = [
            "/system_skills/foo/SKILL.md",
            "/system_skills/.pwned",
            "/project/.env",
            "/project/.git/config",
            "/project/sub/.env",
            "/project/.a/.b/c",
            "/agent/AGENTS.md",
            "/agent/MEMORY.md",
            "/normal.txt",
        ]
        for path in sample_paths:
            fs_denied = _check_fs_permission(perms, "write", path) == "deny"
            hitl_denied = is_denied_write_call("write_file", {"file_path": path}, perms)
            assert hitl_denied == fs_denied, f"Parity mismatch for {path}: fs={fs_denied}, hitl={hitl_denied}"

        assert is_denied_write_call("write_file", {"file_path": "/system_skills/.pwned"}, perms)
        assert is_denied_write_call("write_file", {"file_path": "/project/.env"}, perms)
        assert is_denied_write_call("edit_file", {"file_path": "/project/.git/config"}, perms)
        assert not is_denied_write_call("write_file", {"file_path": "/project/.a/.b/c"}, perms)
        assert not is_denied_write_call("read_file", {"file_path": "/agent/AGENTS.md"}, perms)
        assert not is_denied_write_call("write_file", {"file_path": "/agent/MEMORY.md"}, perms)
        assert not is_denied_write_call("write_file", {"file_path": "  "}, perms)
        assert not is_denied_write_call("write_file", {"file_path": "/agent/AGENTS.md"}, [])

        with patch(
            "ollama_agent.agent.hitl.get_config",
            return_value={"metadata": {"lc_subagent_tool_call_id": "tc-1", "lc_agent_name": "coder"}},
        ):
            assert describe_tool_call(None, None, None) == "[agent:coder]"
        with patch(
            "ollama_agent.agent.hitl.get_config",
            return_value={"metadata": {"lc_subagent_tool_call_id": "tc-2", "lc_agent_name": "code reviewer"}},
        ):
            assert describe_tool_call(None, None, None) == "[agent:code reviewer]"
        with patch(
            "ollama_agent.agent.hitl.get_config",
            return_value={"metadata": {"lc_subagent_tool_call_id": "tc-3", "lc_agent_name": "bad]name"}},
        ):
            assert describe_tool_call(None, None, None) == "[agent:badname]"
        with patch("ollama_agent.agent.hitl.get_config", return_value={"metadata": {}}):
            assert describe_tool_call(None, None, None) == ""
        with patch("ollama_agent.agent.hitl.get_config", side_effect=RuntimeError("no config")):
            assert describe_tool_call(None, None, None) == ""

        runtime = AgentRuntime(settings=Settings())
        runtime.auto_approved_tools.add("execute")
        runtime._paused_tool_call_ids.add("tc-99")
        runtime.reset_session_approvals()
        assert runtime.auto_approved_tools == set()
        assert runtime._paused_tool_call_ids == set()

    def test_build_fs_interrupt_configs_covers_dotfiles_and_dotdirs(self) -> None:
        assert expand_read_only_patterns(["/project/**"]) == [
            "/project/**",
            "/project/**/.**",
            "/project/**/.*/**",
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_dir = root / "agent"
            agent_dir.mkdir()
            backend = CompositeBackend(
                default=FilesystemBackend(root_dir=root, virtual_mode=True),
                routes={"/agent/": FilesystemBackend(root_dir=agent_dir, virtual_mode=True)},
            )
            hitl = HITLSettings(interrupt_read_paths=["/agent/**"], interrupt_write_paths=["/agent/**"])
            fs_cfgs = build_fs_interrupt_configs(hitl, ("/agent/",), backend)

            for path in (
                "/agent/.env",
                "/agent/.ssh/id_rsa",
                "/agent/.ssh/.env",
                "/agent/.a/.b/c",
                "/agent/sub/.env",
            ):
                read_req = MagicMock(tool_call={"name": "read_file", "args": {"file_path": path}, "id": "r1"})
                write_req = MagicMock(
                    tool_call={"name": "write_file", "args": {"file_path": path, "content": "x"}, "id": "w1"}
                )
                edit_req = MagicMock(
                    tool_call={
                        "name": "edit_file",
                        "args": {"file_path": path, "old_string": "a", "new_string": "b"},
                        "id": "e1",
                    }
                )
                assert fs_cfgs["read_file"]["when"](read_req), f"Expected read interrupt for {path}"
                assert fs_cfgs["write_file"]["when"](write_req), f"Expected write interrupt for {path}"
                assert fs_cfgs["edit_file"]["when"](edit_req), f"Expected edit interrupt for {path}"

            outside_req = MagicMock(tool_call={"name": "read_file", "args": {"file_path": "/.ssh/.env"}, "id": "r2"})
            assert not fs_cfgs["read_file"]["when"](outside_req)

    def test_ask_user_override_true_preserves_respond_decision(self) -> None:
        tool_fn = MagicMock(return_value=True)
        ask_fn = MagicMock(return_value=True)
        cfg = build_interrupt_config(
            [],
            tool_fn,
            should_interrupt_ask_user=ask_fn,
            tool_overrides={"ask_user": True},
            include_ask_user=True,
        )
        assert cfg["ask_user"]["allowed_decisions"] == ["respond"]
        assert cfg["ask_user"]["when"] is ask_fn

        # When include_ask_user=False, tool_overrides must NOT re-add ask_user
        for override in (True, ["respond"]):
            disabled_cfg = build_interrupt_config(
                [],
                tool_fn,
                should_interrupt_ask_user=ask_fn,
                tool_overrides={"ask_user": override},
                include_ask_user=False,
            )
            assert "ask_user" not in disabled_cfg

        # When should_interrupt_ask_user is None, ask_user must NOT fall back to should_interrupt_tool
        no_when_cfg = build_interrupt_config(
            [],
            tool_fn,
            should_interrupt_ask_user=None,
            tool_overrides={"ask_user": True},
            include_ask_user=True,
        )
        assert no_when_cfg["ask_user"]["allowed_decisions"] == ["respond"]
        assert "when" not in no_when_cfg["ask_user"]

    def test_tool_override_not_weakened_by_fs_interrupt_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_dir = root / "agent"
            agent_dir.mkdir()
            backend = CompositeBackend(
                default=FilesystemBackend(root_dir=root, virtual_mode=True),
                routes={"/agent/": FilesystemBackend(root_dir=agent_dir, virtual_mode=True)},
            )
            hitl = HITLSettings(tools={"read_file": True}, interrupt_read_paths=["/agent/**"])
            fs_cfgs = build_fs_interrupt_configs(hitl, ("/agent/",), backend)
            always_interrupt = MagicMock(return_value=True)
            cfg = build_interrupt_config(
                [],
                always_interrupt,
                tool_overrides=hitl.tools,
                fs_interrupt_configs=fs_cfgs,
            )
            normal_req = MagicMock(tool_call={"name": "read_file", "args": {"file_path": "/normal.txt"}, "id": "r1"})
            assert cfg["read_file"]["when"](normal_req) is True

    async def test_delete_tool_triggers_interrupt_and_respects_reject_and_approve(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            target = root / "target.txt"
            target.write_text("keep me", encoding="utf-8")

            model = FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[{"name": "delete", "args": {"file_path": "/target.txt"}, "id": "del-1"}],
                        ),
                        AIMessage(content="Deletion rejected."),
                        AIMessage(
                            content="",
                            tool_calls=[{"name": "delete", "args": {"file_path": "/target.txt"}, "id": "del-2"}],
                        ),
                        AIMessage(content="Deletion completed."),
                    ]
                ),
                disable_streaming=True,
            )
            runtime = AgentRuntime(settings=Settings(), thread_id="hitl-delete")
            runtime.graph = _make_runtime_graph(
                runtime,
                model,
                backend=FilesystemBackend(root_dir=root, virtual_mode=True),
                checkpointer=MemorySaver(),
            )

            events_1 = [e async for e in runtime.run_streamed("Delete target")]
            groups_1 = parse_interrupts(_find_interrupt_event(events_1))
            assert len(groups_1) == 1
            assert groups_1[0].actions[0].name == "delete"

            reject_resume = build_resume_payload(groups_1, [[build_decision(groups_1[0].actions[0], "reject")]])
            resumed_1 = [e async for e in runtime.run_streamed(Command(resume=reject_resume))]
            assert target.exists()
            assert any(e["type"] == "text_delta" and "Deletion rejected." in e["content"] for e in resumed_1)

            events_2 = [e async for e in runtime.run_streamed("Delete target now")]
            groups_2 = parse_interrupts(_find_interrupt_event(events_2))
            approve_resume = build_resume_payload(groups_2, [[build_decision(groups_2[0].actions[0], "approve")]])
            resumed_2 = [e async for e in runtime.run_streamed(Command(resume=approve_resume))]
            assert not target.exists()
            assert any(e["type"] == "text_delta" and "Deletion completed." in e["content"] for e in resumed_2)

    async def test_parallel_subagents_both_interrupt_and_resume_by_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = FilesystemBackend(root_dir=root, virtual_mode=True)
            runtime = AgentRuntime(settings=Settings(), thread_id="hitl-parallel-sub")

            def should_interrupt(req: object) -> bool:
                return runtime._should_interrupt_tool(req, (), backend)

            sub_interrupt = build_interrupt_config([], should_interrupt)
            worker_a_model = FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/a.txt", "content": "from-a"},
                                    "id": "sub-a-write",
                                }
                            ],
                        ),
                        AIMessage(content="worker-a done"),
                    ]
                ),
                disable_streaming=True,
            )
            worker_b_model = FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/b.txt", "content": "from-b"},
                                    "id": "sub-b-write",
                                }
                            ],
                        ),
                        AIMessage(content="worker-b done"),
                    ]
                ),
                disable_streaming=True,
            )
            main_model = FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "task",
                                    "args": {"description": "Write a.txt", "subagent_type": "worker-a"},
                                    "id": "call-task-a",
                                },
                                {
                                    "name": "task",
                                    "args": {"description": "Write b.txt", "subagent_type": "worker-b"},
                                    "id": "call-task-b",
                                },
                            ],
                        ),
                        AIMessage(content="Both workers finished."),
                    ]
                ),
                disable_streaming=True,
            )
            subagents = [
                {
                    "name": "worker-a",
                    "description": "Writes a.txt",
                    "system_prompt": "Write /a.txt",
                    "model": worker_a_model,
                    "interrupt_on": sub_interrupt,
                },
                {
                    "name": "worker-b",
                    "description": "Writes b.txt",
                    "system_prompt": "Write /b.txt",
                    "model": worker_b_model,
                    "interrupt_on": sub_interrupt,
                },
            ]
            runtime.graph = _make_runtime_graph(
                runtime,
                main_model,
                backend=backend,
                checkpointer=MemorySaver(),
                subagents=subagents,
            )

            events = [e async for e in runtime.run_streamed("Run both workers")]
            groups = parse_interrupts(_find_interrupt_event(events))
            assert len(groups) == 2
            assert groups[0].interrupt_id != groups[1].interrupt_id
            assert {g.actions[0].agent_name for g in groups} == {"worker-a", "worker-b"}

            responses = [
                [build_decision(g.actions[0], "approve" if g.actions[0].agent_name == "worker-a" else "reject")]
                for g in groups
            ]
            resume_map = build_resume_payload(groups, responses)
            resumed = [e async for e in runtime.run_streamed(Command(resume=resume_map))]
            assert any(e["type"] == "text_delta" and "Both workers finished." in e["content"] for e in resumed)
            assert (root / "a.txt").read_text(encoding="utf-8") == "from-a"
            assert not (root / "b.txt").exists()

    async def test_yolo_on_during_pending_approval_and_reject_does_not_execute(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model = FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/danger.txt", "content": "bad"},
                                    "id": "tc-danger",
                                }
                            ],
                        ),
                        AIMessage(content="Aborted write."),
                    ]
                ),
                disable_streaming=True,
            )
            runtime = AgentRuntime(settings=Settings(), thread_id="hitl-yolo-race")
            runtime.graph = _make_runtime_graph(
                runtime,
                model,
                backend=FilesystemBackend(root_dir=root, virtual_mode=True),
                checkpointer=MemorySaver(),
            )

            events = [e async for e in runtime.run_streamed("Write danger file")]
            groups = parse_interrupts(_find_interrupt_event(events))
            assert "tc-danger" in runtime._paused_tool_call_ids

            runtime.yolo_mode = True
            resume_map = build_resume_payload(groups, [[build_decision(groups[0].actions[0], "reject")]])
            resumed = [e async for e in runtime.run_streamed(Command(resume=resume_map))]
            assert any(e["type"] == "text_delta" and "Aborted write." in e["content"] for e in resumed)
            assert not (root / "danger.txt").exists()

    async def test_mixed_batch_allow_and_reject_auto_approves_subsequent_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            keep_file = root / "keep.txt"
            keep_file.write_text("safe", encoding="utf-8")

            model = FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/first.txt", "content": "one"},
                                    "id": "tc-write-1",
                                },
                                {
                                    "name": "delete",
                                    "args": {"file_path": "/keep.txt"},
                                    "id": "tc-del-1",
                                },
                            ],
                        ),
                        AIMessage(content="Turn 1 done."),
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/second.txt", "content": "two"},
                                    "id": "tc-write-2",
                                }
                            ],
                        ),
                        AIMessage(content="Turn 2 auto-approved."),
                    ]
                ),
                disable_streaming=True,
            )
            runtime = AgentRuntime(settings=Settings(), thread_id="hitl-mixed-batch")
            runtime.graph = _make_runtime_graph(
                runtime,
                model,
                backend=FilesystemBackend(root_dir=root, virtual_mode=True),
                checkpointer=MemorySaver(),
            )

            events_1 = [e async for e in runtime.run_streamed("Write and delete")]
            groups = parse_interrupts(_find_interrupt_event(events_1))
            assert len(groups) == 1
            a1, a2 = groups[0].actions
            assert a1.name == "write_file"
            assert a2.name == "delete"

            decisions = [
                build_decision(a1, "allow"),
                build_decision(a2, "reject"),
            ]
            runtime.auto_approved_tools.add(a1.name)
            resume_map = build_resume_payload(groups, [decisions])
            resumed = [e async for e in runtime.run_streamed(Command(resume=resume_map))]
            assert any(e["type"] == "text_delta" and "Turn 1 done." in e["content"] for e in resumed)
            assert (root / "first.txt").read_text(encoding="utf-8") == "one"
            assert keep_file.exists()

            events_2 = [e async for e in runtime.run_streamed("Write second file")]
            assert not any(e["type"] == "interrupt" for e in events_2)
            assert (root / "second.txt").read_text(encoding="utf-8") == "two"

    async def test_edit_decision_executes_edited_args_and_prepends_edit_notice(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model = FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/draft.txt", "content": "original"},
                                    "id": "tc-edit-1",
                                }
                            ],
                        ),
                        AIMessage(content="Edit noted."),
                    ]
                ),
                disable_streaming=True,
            )
            runtime = AgentRuntime(settings=Settings(), thread_id="hitl-edit")
            runtime.graph = _make_runtime_graph(
                runtime,
                model,
                backend=FilesystemBackend(root_dir=root, virtual_mode=True),
                checkpointer=MemorySaver(),
            )

            events = [e async for e in runtime.run_streamed("Write draft")]
            groups = parse_interrupts(_find_interrupt_event(events))
            action = groups[0].actions[0]
            decision = build_decision(
                action,
                "edit",
                edited_args={"file_path": "/draft.txt", "content": "edited by human"},
            )
            resume_map = build_resume_payload(groups, [[decision]])
            resumed = [e async for e in runtime.run_streamed(Command(resume=resume_map))]
            assert any(e["type"] == "text_delta" and "Edit noted." in e["content"] for e in resumed)
            assert (root / "draft.txt").read_text(encoding="utf-8") == "edited by human"

            messages = await runtime.get_thread_messages(runtime.thread_id)
            tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
            assert len(tool_msgs) == 1
            assert "Executed instead: write_file" in str(tool_msgs[0].content)

    async def test_ask_user_respond_yolo_override_true_and_non_interactive_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = FilesystemBackend(root_dir=root, virtual_mode=True)

            # 1. Interactive + hitl.tools={"ask_user": True} -> pauses with respond decision
            model_interactive = FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[{"name": "ask_user", "args": {"question": "Which env?"}, "id": "ask-1"}],
                        ),
                        AIMessage(content="Deploying to staging."),
                    ]
                ),
                disable_streaming=True,
            )
            rt_interactive = AgentRuntime(
                settings=Settings(hitl=HITLSettings(tools={"ask_user": True})),
                thread_id="hitl-ask-interactive",
                yolo_mode=False,
            )
            rt_interactive.graph = _make_runtime_graph(
                rt_interactive,
                model_interactive,
                backend=backend,
                checkpointer=MemorySaver(),
                tools=[ask_user],
                include_ask_user=True,
            )

            events = [e async for e in rt_interactive.run_streamed("Deploy app")]
            groups = parse_interrupts(_find_interrupt_event(events))
            action = groups[0].actions[0]
            assert action.name == "ask_user"
            assert action.allowed_decisions == ("respond",)

            resume_map = build_resume_payload(groups, [[build_decision(action, "respond", response_text="staging")]])
            resumed = [e async for e in rt_interactive.run_streamed(Command(resume=resume_map))]
            assert any(e["type"] == "text_delta" and "Deploying to staging." in e["content"] for e in resumed)
            raw_int_msgs = await rt_interactive.get_thread_messages("hitl-ask-interactive")
            msgs_int = [m for m in raw_int_msgs if isinstance(m, ToolMessage)]
            assert len(msgs_int) == 1
            assert msgs_int[0].status == "success"
            assert msgs_int[0].content == "staging"

            # 2. Interactive + yolo_mode=True -> does NOT pause; returns autonomous fallback message
            model_yolo = FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[{"name": "ask_user", "args": {"question": "Which env?"}, "id": "ask-2"}],
                        ),
                        AIMessage(content="Used default env."),
                    ]
                ),
                disable_streaming=True,
            )
            rt_yolo = AgentRuntime(settings=Settings(), thread_id="hitl-ask-yolo", yolo_mode=True)
            rt_yolo.graph = _make_runtime_graph(
                rt_yolo,
                model_yolo,
                backend=backend,
                checkpointer=MemorySaver(),
                tools=[ask_user],
                include_ask_user=True,
            )
            yolo_events = [e async for e in rt_yolo.run_streamed("Deploy app")]
            assert not any(e["type"] == "interrupt" for e in yolo_events)
            msgs_yolo = [m for m in await rt_yolo.get_thread_messages("hitl-ask-yolo") if isinstance(m, ToolMessage)]
            assert len(msgs_yolo) == 1
            assert "Autonomous mode (YOLO) is active" in str(msgs_yolo[0].content)

        # 3. Non-interactive runtime omits ask_user from tools, interrupt_on, and system_prompt
        for rt_disabled in (
            AgentRuntime(settings=Settings(), interactive=False),
            AgentRuntime(settings=Settings(hitl=HITLSettings(tools={"ask_user": False})), interactive=True),
        ):
            with patch_build_graph_deps(instructions=_DEFAULT_INSTRUCTIONS) as deps:
                await rt_disabled._build_graph()
                kwargs = deps.create_deep_agent.call_args.kwargs
                assert ask_user not in kwargs["tools"]
                assert "ask_user" not in kwargs["interrupt_on"]
                assert "# CLARIFYING QUESTIONS" not in kwargs["system_prompt"]
            await rt_disabled.aclose()

    async def test_write_to_read_only_and_dotfile_paths_denied_without_interrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_dir = root / "agent"
            sys_skills_dir = root / "system_skills"
            project_dir = root / "project"
            for d in (agent_dir, sys_skills_dir, project_dir):
                d.mkdir()
            agents_md = agent_dir / "AGENTS.md"
            agents_md.write_text("immutable rules", encoding="utf-8")

            backend = CompositeBackend(
                default=FilesystemBackend(root_dir=root, virtual_mode=True),
                routes={
                    "/agent/": FilesystemBackend(root_dir=agent_dir, virtual_mode=True),
                    "/system_skills/": FilesystemBackend(root_dir=sys_skills_dir, virtual_mode=True),
                    "/project/": FilesystemBackend(root_dir=project_dir, virtual_mode=True),
                },
            )
            read_only_paths = ["/system_skills/**", "/agent/AGENTS.md", "/project/**"]
            permissions = [
                FilesystemPermission(
                    operations=["write"],
                    paths=expand_read_only_patterns(read_only_paths),
                    mode="deny",
                )
            ]
            model = FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/agent/AGENTS.md", "content": "overwritten"},
                                    "id": "tc-ro-1",
                                },
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/system_skills/.pwned", "content": "bad"},
                                    "id": "tc-ro-2",
                                },
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/project/.env", "content": "SECRET=1"},
                                    "id": "tc-ro-3",
                                },
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/project/.git/config", "content": "bad"},
                                    "id": "tc-ro-4",
                                },
                            ],
                        ),
                        AIMessage(content="Cannot modify read-only files."),
                    ]
                ),
                disable_streaming=True,
            )
            runtime = AgentRuntime(settings=Settings(), thread_id="hitl-ro-deny")
            runtime.graph = _make_runtime_graph(
                runtime,
                model,
                backend=backend,
                checkpointer=MemorySaver(),
                permissions=permissions,
            )

            events = [e async for e in runtime.run_streamed("Edit protected files")]
            assert not any(e["type"] == "interrupt" for e in events)
            assert agents_md.read_text(encoding="utf-8") == "immutable rules"
            assert not (sys_skills_dir / ".pwned").exists()
            assert not (project_dir / ".env").exists()
            assert not (project_dir / ".git" / "config").exists()
            tool_msgs = [m for m in await runtime.get_thread_messages("hitl-ro-deny") if isinstance(m, ToolMessage)]
            assert len(tool_msgs) == 4
            for msg in tool_msgs:
                assert "denied" in str(msg.content).lower() or "permission" in str(msg.content).lower()

    @staticmethod
    def _make_inspector_subagent(
        runtime: AgentRuntime,
        model: FakeToolChatModel,
        *,
        permissions: list[FilesystemPermission],
        backend: CompositeBackend,
        hitl: HITLSettings,
    ) -> dict[str, Any]:
        fs_cfgs = build_fs_interrupt_configs(hitl, ("/agent/",), backend)
        sub_interrupt = build_interrupt_config(
            [],
            lambda req: runtime._should_interrupt_tool(req, permissions, backend),
            fs_interrupt_configs=fs_cfgs,
            paused_tool_call_ids=runtime._paused_tool_call_ids,
        )
        return {
            "name": "inspector",
            "description": "Reads memory",
            "system_prompt": "Inspect /agent/MEMORY.md",
            "model": model,
            "interrupt_on": sub_interrupt,
        }

    async def test_fs_interrupt_read_paths_blocks_dotfile_bypass(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_dir = root / "agent"
            agent_dir.mkdir()
            (agent_dir / ".env").write_text("API_KEY=topsecret", encoding="utf-8")
            backend = CompositeBackend(
                default=FilesystemBackend(root_dir=root, virtual_mode=True),
                routes={"/agent/": FilesystemBackend(root_dir=agent_dir, virtual_mode=True)},
            )
            hitl = HITLSettings(interrupt_read_paths=["/agent/**"])
            runtime = AgentRuntime(settings=Settings(hitl=hitl), thread_id="hitl-fs-dotfile")
            model = FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {"name": "read_file", "args": {"file_path": "/agent/.env"}, "id": "tc-dotfile"}
                            ],
                        ),
                        AIMessage(content="Dotfile rejected."),
                    ]
                ),
                disable_streaming=True,
            )
            runtime.graph = _make_runtime_graph(
                runtime, model, backend=backend, checkpointer=MemorySaver(), active_routes=("/agent/",)
            )
            ev_dot = [e async for e in runtime.run_streamed("Read dotfile")]
            dot_groups = parse_interrupts(_find_interrupt_event(ev_dot))
            assert dot_groups[0].actions[0].name == "read_file"
            dot_reject = build_resume_payload(dot_groups, [[build_decision(dot_groups[0].actions[0], "reject")]])
            resumed_dot = [e async for e in runtime.run_streamed(Command(resume=dot_reject))]
            assert any(e["type"] == "text_delta" and "Dotfile rejected." in e["content"] for e in resumed_dot)

    async def test_fs_interrupt_read_paths_dynamic_yolo_auto_approve_subagent_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_dir = root / "agent"
            agent_dir.mkdir()
            (agent_dir / "MEMORY.md").write_text("secret preference", encoding="utf-8")
            (root / "normal.txt").write_text("public data", encoding="utf-8")

            backend = CompositeBackend(
                default=FilesystemBackend(root_dir=root, virtual_mode=True),
                routes={"/agent/": FilesystemBackend(root_dir=agent_dir, virtual_mode=True)},
            )
            hitl = HITLSettings(interrupt_read_paths=["/agent/**"])
            permissions = [
                FilesystemPermission(
                    operations=["write"],
                    paths=expand_read_only_patterns(["/system_skills/**", "/agent/AGENTS.md"]),
                    mode="deny",
                )
            ]
            checkpointer = MemorySaver()
            runtime = AgentRuntime(settings=Settings(hitl=hitl), thread_id="hitl-fs-read")
            inspector_model = FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {"name": "read_file", "args": {"file_path": "/agent/MEMORY.md"}, "id": "sub-read-1"}
                            ],
                        ),
                        AIMessage(content="inspector done"),
                    ]
                ),
                disable_streaming=True,
            )
            main_model = FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[{"name": "read_file", "args": {"file_path": "/normal.txt"}, "id": "tc-norm"}],
                        ),
                        AIMessage(content="Read normal."),
                        AIMessage(
                            content="",
                            tool_calls=[
                                {"name": "read_file", "args": {"file_path": "/agent/MEMORY.md"}, "id": "tc-mem-1"}
                            ],
                        ),
                        AIMessage(content="Read memory 1."),
                        AIMessage(
                            content="",
                            tool_calls=[
                                {"name": "read_file", "args": {"file_path": "/agent/MEMORY.md"}, "id": "tc-mem-2"}
                            ],
                        ),
                        AIMessage(content="Read memory yolo."),
                        AIMessage(
                            content="",
                            tool_calls=[
                                {"name": "read_file", "args": {"file_path": "/agent/MEMORY.md"}, "id": "tc-mem-3"}
                            ],
                        ),
                        AIMessage(content="Read memory allowed."),
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "task",
                                    "args": {"description": "Inspect memory", "subagent_type": "inspector"},
                                    "id": "tc-sub-insp",
                                }
                            ],
                        ),
                        AIMessage(content="Inspector finished."),
                    ]
                ),
                disable_streaming=True,
            )
            runtime.graph = _make_runtime_graph(
                runtime,
                main_model,
                backend=backend,
                checkpointer=checkpointer,
                permissions=permissions,
                active_routes=("/agent/",),
                subagents=[
                    self._make_inspector_subagent(
                        runtime, inspector_model, permissions=permissions, backend=backend, hitl=hitl
                    )
                ],
            )

            ev_normal = [e async for e in runtime.run_streamed("Read normal")]
            assert not any(e["type"] == "interrupt" for e in ev_normal)

            ev_mem = [e async for e in runtime.run_streamed("Read memory")]
            groups = parse_interrupts(_find_interrupt_event(ev_mem))
            assert groups[0].actions[0].name == "read_file"
            resume_map = build_resume_payload(groups, [[build_decision(groups[0].actions[0], "approve")]])
            resumed = [e async for e in runtime.run_streamed(Command(resume=resume_map))]
            assert any(e["type"] == "text_delta" and "Read memory 1." in e["content"] for e in resumed)

            runtime.yolo_mode = True
            ev_yolo = [e async for e in runtime.run_streamed("Read memory yolo")]
            assert not any(e["type"] == "interrupt" for e in ev_yolo)

            runtime.yolo_mode = False
            runtime.auto_approved_tools.add("read_file")
            ev_allowed = [e async for e in runtime.run_streamed("Read memory allowed")]
            assert not any(e["type"] == "interrupt" for e in ev_allowed)

            runtime.auto_approved_tools.clear()
            ev_sub = [e async for e in runtime.run_streamed("Delegate inspector")]
            sub_groups = parse_interrupts(_find_interrupt_event(ev_sub))
            assert sub_groups[0].actions[0].name == "read_file"
            assert sub_groups[0].actions[0].agent_name == "inspector"

            rt2 = AgentRuntime(settings=Settings(hitl=hitl), thread_id="hitl-fs-read")
            rt2_sub = self._make_inspector_subagent(
                rt2,
                FakeToolChatModel(messages=iter([AIMessage(content="Rejected sub read.")]), disable_streaming=True),
                permissions=permissions,
                backend=backend,
                hitl=hitl,
            )
            rt2.graph = _make_runtime_graph(
                rt2,
                FakeToolChatModel(messages=iter([AIMessage(content="After reject.")]), disable_streaming=True),
                backend=backend,
                checkpointer=checkpointer,
                permissions=permissions,
                active_routes=("/agent/",),
                subagents=[rt2_sub],
            )
            pending = await rt2.get_pending_interrupts("hitl-fs-read")
            assert len(pending) == 1
            assert "sub-read-1" in rt2._paused_tool_call_ids

            rt2.yolo_mode = True
            p_groups = parse_interrupts({"type": "interrupt", "interrupts": pending})
            reject_map = build_resume_payload(p_groups, [[build_decision(p_groups[0].actions[0], "reject")]])
            resumed_reject = [e async for e in rt2.run_streamed(Command(resume=reject_map))]
            assert any(e["type"] == "text_delta" and "After reject." in e["content"] for e in resumed_reject)
            all_msgs = await rt2.get_thread_messages("hitl-fs-read")
            task_tool_msgs = [m for m in all_msgs if isinstance(m, ToolMessage) and m.tool_call_id == "tc-sub-insp"]
            assert len(task_tool_msgs) == 1
            assert "Rejected sub read." in str(task_tool_msgs[0].content)
            assert "secret preference" not in str(task_tool_msgs[0].content)

    async def test_fs_interrupt_write_paths_with_write_file_false_and_unconditional_read_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            agent_dir = root / "agent"
            agent_dir.mkdir()
            memory_file = agent_dir / "MEMORY.md"
            memory_file.write_text("initial", encoding="utf-8")
            (root / "normal.txt").write_text("ok", encoding="utf-8")

            backend = CompositeBackend(
                default=FilesystemBackend(root_dir=root, virtual_mode=True),
                routes={"/agent/": FilesystemBackend(root_dir=agent_dir, virtual_mode=True)},
            )

            # 1. hitl.tools={"write_file": False} + interrupt_write_paths=["/agent/**"]
            hitl_write = HITLSettings(tools={"write_file": False}, interrupt_write_paths=["/agent/**"])
            model_w = FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/workspace.txt", "content": "auto"},
                                    "id": "w-ws",
                                }
                            ],
                        ),
                        AIMessage(content="Workspace written."),
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/agent/MEMORY.md", "content": "updated"},
                                    "id": "w-mem",
                                }
                            ],
                        ),
                        AIMessage(content="Memory rejected."),
                    ]
                ),
                disable_streaming=True,
            )
            rt_w = AgentRuntime(settings=Settings(hitl=hitl_write), thread_id="hitl-fs-write")
            rt_w.graph = _make_runtime_graph(
                rt_w,
                model_w,
                backend=backend,
                checkpointer=MemorySaver(),
                active_routes=("/agent/",),
            )

            ev_ws = [e async for e in rt_w.run_streamed("Write workspace")]
            assert not any(e["type"] == "interrupt" for e in ev_ws)
            assert (root / "workspace.txt").read_text(encoding="utf-8") == "auto"

            ev_mem = [e async for e in rt_w.run_streamed("Write memory")]
            groups_w = parse_interrupts(_find_interrupt_event(ev_mem))
            assert groups_w[0].actions[0].name == "write_file"
            rej_map = build_resume_payload(groups_w, [[build_decision(groups_w[0].actions[0], "reject")]])
            _ = [e async for e in rt_w.run_streamed(Command(resume=rej_map))]
            assert memory_file.read_text(encoding="utf-8") == "initial"

            # 2. hitl.tools={"read_file": ["approve", "reject"]} + interrupt_read_paths=["/agent/**"]
            # Unconditional tool rule MUST NOT be weakened to only /agent/**
            hitl_read = HITLSettings(tools={"read_file": ["approve", "reject"]}, interrupt_read_paths=["/agent/**"])
            model_r = FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[{"name": "read_file", "args": {"file_path": "/normal.txt"}, "id": "r-norm"}],
                        ),
                        AIMessage(content="Read normal."),
                        AIMessage(
                            content="",
                            tool_calls=[
                                {"name": "read_file", "args": {"file_path": "/agent/MEMORY.md"}, "id": "r-mem"}
                            ],
                        ),
                        AIMessage(content="Read memory."),
                    ]
                ),
                disable_streaming=True,
            )
            rt_r = AgentRuntime(settings=Settings(hitl=hitl_read), thread_id="hitl-fs-read-compose")
            rt_r.graph = _make_runtime_graph(
                rt_r,
                model_r,
                backend=backend,
                checkpointer=MemorySaver(),
                active_routes=("/agent/",),
            )

            # /normal.txt MUST still interrupt with ("approve", "reject")
            ev_rn = [e async for e in rt_r.run_streamed("Read normal")]
            groups_rn = parse_interrupts(_find_interrupt_event(ev_rn))
            assert groups_rn[0].actions[0].name == "read_file"
            assert groups_rn[0].actions[0].allowed_decisions == ("approve", "reject")
            app_rn = build_resume_payload(groups_rn, [[build_decision(groups_rn[0].actions[0], "approve")]])
            _ = [e async for e in rt_r.run_streamed(Command(resume=app_rn))]

            # /agent/MEMORY.md also interrupts with ("approve", "reject")
            ev_rm = [e async for e in rt_r.run_streamed("Read memory")]
            groups_rm = parse_interrupts(_find_interrupt_event(ev_rm))
            assert groups_rm[0].actions[0].name == "read_file"
            assert groups_rm[0].actions[0].allowed_decisions == ("approve", "reject")

    async def test_get_pending_interrupts_seeds_paused_ids_for_resumed_yolo_reject(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            backend = FilesystemBackend(root_dir=root, virtual_mode=True)
            checkpointer = MemorySaver()
            thread_id = "hitl-resume-seed"

            model_1 = FakeToolChatModel(
                messages=iter(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/resumed.txt", "content": "should not exist"},
                                    "id": "tc-seed-1",
                                }
                            ],
                        ),
                    ]
                ),
                disable_streaming=True,
            )
            rt1 = AgentRuntime(settings=Settings(), thread_id=thread_id)
            rt1.graph = _make_runtime_graph(rt1, model_1, backend=backend, checkpointer=checkpointer)
            events_1 = [e async for e in rt1.run_streamed("Write resumed file")]
            _find_interrupt_event(events_1)

            model_2 = FakeToolChatModel(
                messages=iter([AIMessage(content="Rejected after resume.")]),
                disable_streaming=True,
            )
            rt2 = AgentRuntime(settings=Settings(), thread_id=thread_id)
            rt2.graph = _make_runtime_graph(rt2, model_2, backend=backend, checkpointer=checkpointer)
            assert rt2._paused_tool_call_ids == set()

            pending = await rt2.get_pending_interrupts(thread_id)
            assert len(pending) == 1
            assert "tc-seed-1" in rt2._paused_tool_call_ids

            rt2.yolo_mode = True
            groups = parse_interrupts({"type": "interrupt", "interrupts": pending})
            resume_map = build_resume_payload(groups, [[build_decision(groups[0].actions[0], "reject")]])
            resumed = [e async for e in rt2.run_streamed(Command(resume=resume_map))]
            assert any(e["type"] == "text_delta" and "Rejected after resume." in e["content"] for e in resumed)
            assert not (root / "resumed.txt").exists()
