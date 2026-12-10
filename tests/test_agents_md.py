from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
from conftest import FakeToolChatModel, patch_build_graph_deps
from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from ollama_agent.agent import AgentRuntime
from ollama_agent.agent.backends import SingleFileReadOnlyBackend, build_backends_and_memory
from ollama_agent.agent.hitl import expand_read_only_patterns
from ollama_agent.agent.middleware import LiveMemoryMiddleware
from ollama_agent.settings import HITLSettings, Settings, find_agents_file
from ollama_agent.settings.paths import AGENTS_MD_NAME


class TestAgentsMdSupport(unittest.IsolatedAsyncioTestCase):
    """Unit and DeepAgents integration tests for AGENTS.md discovery, routing, and sandbox isolation."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.temp_dir.name).resolve()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_find_agents_file_in_cwd(self) -> None:
        agents_file = self.base_path / AGENTS_MD_NAME
        agents_file.write_text("# Project Agents\n\nConventions here.\n", encoding="utf-8")

        found = find_agents_file(self.base_path)
        assert found == agents_file

    def test_find_agents_file_in_parent_directory(self) -> None:
        agents_file = self.base_path / "AGENTS.md"
        agents_file.write_text("# Root Instructions\n", encoding="utf-8")
        (self.base_path / ".git").mkdir()

        nested_dir = self.base_path / "src" / "deep" / "pkg"
        nested_dir.mkdir(parents=True)

        found = find_agents_file(nested_dir)
        assert found == agents_file

    def test_find_agents_file_stops_at_git_root(self) -> None:
        outside_agents = self.base_path / "AGENTS.md"
        outside_agents.write_text("# Outside\n", encoding="utf-8")

        repo_dir = self.base_path / "my_repo"
        repo_dir.mkdir()
        (repo_dir / ".git").mkdir()

        sub_dir = repo_dir / "src"
        sub_dir.mkdir()

        found = find_agents_file(sub_dir)
        assert found is None

    def test_find_agents_file_name_variations(self) -> None:
        for filename in ("AGENTS.md", "agents.md", ".agents.md"):
            with tempfile.TemporaryDirectory() as td:
                target_dir = Path(td).resolve()
                f = target_dir / filename
                f.write_text("# Variation\n", encoding="utf-8")
                found = find_agents_file(target_dir)
                assert found == f

    def test_find_agents_file_returns_none_when_missing(self) -> None:
        empty_dir = self.base_path / "empty"
        empty_dir.mkdir()
        assert find_agents_file(empty_dir) is None

    def _create_ancestor_workspace(self) -> tuple[Path, Path, Path, Path]:
        repo_root = self.base_path / "my_workspace"
        repo_root.mkdir()
        (repo_root / ".git").mkdir()
        agents_file = repo_root / "AGENTS.md"
        agents_file.write_text("# Repo Wide Rules\nAlways use strict typing.\n", encoding="utf-8")
        (repo_root / "secret.txt").write_text("TOP_SECRET_SIBLING_DATA", encoding="utf-8")
        (repo_root / ".env").write_text("API_KEY=leaked", encoding="utf-8")
        nested_hidden = repo_root / ".a" / ".b"
        nested_hidden.mkdir(parents=True)
        (nested_hidden / "vault.txt").write_text("DEEP_SECRET", encoding="utf-8")

        sub_dir = repo_root / "nested" / "subpackage"
        sub_dir.mkdir(parents=True)
        (sub_dir / "local.py").write_text("x = 1\n", encoding="utf-8")
        return repo_root, agents_file, sub_dir, nested_hidden

    async def test_agent_runtime_routes_ancestor_agents_md_and_isolates_backend(self) -> None:
        _, agents_file, sub_dir, _ = self._create_ancestor_workspace()
        expected_rules = "# Repo Wide Rules\nAlways use strict typing.\n"

        runtime = AgentRuntime(settings=Settings())
        with (
            patch("pathlib.Path.cwd", return_value=sub_dir),
            patch_build_graph_deps(project_agents=agents_file) as deps,
        ):
            await runtime._build_graph()

            deps.create_deep_agent.assert_called_once()
            call_kwargs = deps.create_deep_agent.call_args.kwargs
            assert "/agent/MEMORY.md" in call_kwargs["memory"]
            assert "/project/AGENTS.md" in call_kwargs["memory"]

            backend = call_kwargs["backend"]
            assert isinstance(backend.routes["/project/"], SingleFileReadOnlyBackend)
            assert backend.artifacts_root == "/agent/artifacts"

            permissions = call_kwargs["permissions"]
            assert len(permissions) == 1
            assert permissions[0].operations == ["write"]
            assert permissions[0].mode == "deny"
            assert permissions[0].paths == expand_read_only_patterns(
                ["/system_skills/**", "/agent/AGENTS.md", "/project/**"]
            )

            memory_mw = next(m for m in call_kwargs["middleware"] if isinstance(m, LiveMemoryMiddleware))
            mem_update = await memory_mw.abefore_agent(cast(Any, {}), MagicMock(), {})
            assert mem_update is not None
            assert mem_update["memory_contents"]["/project/AGENTS.md"] == expected_rules

            assert [e["path"] for e in (backend.ls("/project/").entries or [])] == ["/project/AGENTS.md"]
            assert [m["path"] for m in (backend.glob("*", "/project/").matches or [])] == ["/project/AGENTS.md"]
            project_glob = [
                m["path"] for m in (backend.glob("*", "/").matches or []) if m["path"].startswith("/project/")
            ]
            assert project_glob == ["/project/AGENTS.md"]
            assert backend.grep("TOP_SECRET", path="/project/").matches == []
            assert backend.grep("TOP_SECRET", path="/").matches == []
            assert backend.grep("strict typing", path="/project/").matches == [
                {"path": "/project/AGENTS.md", "line": 2, "text": "Always use strict typing."}
            ]
            assert backend.grep("strict typing", path="/project/", glob="*.py").matches == []
            assert backend.read("/project/secret.txt").error is not None
            assert backend.read("/project/.env").error is not None
            assert backend.read("/project/.a/.b/vault.txt").error is not None
            write_result = backend.write("/project/.a/.b/pwn.txt", "bad")
            edit_result = backend.edit("/project/AGENTS.md", "Repo", "Pwn")
            delete_result = backend.delete("/project/AGENTS.md")
            assert write_result.error is not None
            assert edit_result.error is not None
            assert delete_result.error is not None

    async def test_ancestor_agents_md_sandbox_blocks_siblings_in_deepagents_graph(self) -> None:
        _, agents_file, sub_dir, nested_hidden = self._create_ancestor_workspace()
        expected_rules = "# Repo Wide Rules\nAlways use strict typing.\n"

        runtime = AgentRuntime(settings=Settings())
        with (
            patch("pathlib.Path.cwd", return_value=sub_dir),
            patch_build_graph_deps(project_agents=agents_file) as deps,
        ):
            await runtime._build_graph()
            call_kwargs = deps.create_deep_agent.call_args.kwargs
            backend = call_kwargs["backend"]
            permissions = call_kwargs["permissions"]
            memory_mw = next(m for m in call_kwargs["middleware"] if isinstance(m, LiveMemoryMiddleware))

        model = FakeToolChatModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "read_file", "args": {"file_path": "/project/AGENTS.md"}, "id": "tc-1"},
                            {"name": "read_file", "args": {"file_path": "/project/secret.txt"}, "id": "tc-2"},
                            {"name": "read_file", "args": {"file_path": "/project/.env"}, "id": "tc-3"},
                            {"name": "read_file", "args": {"file_path": "/project/.a/.b/vault.txt"}, "id": "tc-4"},
                            {
                                "name": "write_file",
                                "args": {"file_path": "/project/AGENTS.md", "content": "overwritten"},
                                "id": "tc-5",
                            },
                            {
                                "name": "write_file",
                                "args": {"file_path": "/project/.a/.b/pwn.txt", "content": "bad"},
                                "id": "tc-6",
                            },
                        ],
                    ),
                    AIMessage(content="Checked project files."),
                ]
            ),
            disable_streaming=True,
        )
        graph = create_deep_agent(
            model=model,
            backend=backend,
            permissions=permissions,
            middleware=[memory_mw],
            checkpointer=MemorySaver(),
        )
        rt = AgentRuntime(settings=Settings(), thread_id="sandbox-ancestor-test")
        rt.graph = graph
        _ = [e async for e in rt.run_streamed("Check project")]
        tool_msgs = {
            m.tool_call_id: str(m.content)
            for m in await rt.get_thread_messages("sandbox-ancestor-test")
            if isinstance(m, ToolMessage)
        }
        assert "Always use strict typing." in tool_msgs["tc-1"]
        assert "TOP_SECRET_SIBLING_DATA" not in tool_msgs["tc-2"]
        assert "API_KEY=leaked" not in tool_msgs["tc-3"]
        assert "DEEP_SECRET" not in tool_msgs["tc-4"]
        assert "denied" in tool_msgs["tc-5"].lower() or "permission" in tool_msgs["tc-5"].lower()
        assert "denied" in tool_msgs["tc-6"].lower() or "read-only" in tool_msgs["tc-6"].lower()
        assert agents_file.read_text(encoding="utf-8") == expected_rules
        assert not (nested_hidden / "pwn.txt").exists()

    async def test_agent_runtime_loads_cwd_agents_md_without_project_route(self) -> None:
        agents_file = self.base_path / "AGENTS.md"
        agents_file.write_text("# CWD Rules\n", encoding="utf-8")
        (self.base_path / "app.py").write_text("x = 1\n", encoding="utf-8")

        runtime = AgentRuntime(settings=Settings())
        with (
            patch("pathlib.Path.cwd", return_value=self.base_path),
            patch_build_graph_deps(project_agents=agents_file) as deps,
        ):
            await runtime._build_graph()

            deps.create_deep_agent.assert_called_once()
            call_kwargs = deps.create_deep_agent.call_args.kwargs

            assert "/AGENTS.md" in call_kwargs["memory"]
            assert "/project/AGENTS.md" not in call_kwargs["memory"]
            backend = call_kwargs["backend"]
            assert "/project/" not in backend.routes
            assert [m["path"] for m in (backend.glob("*.py").matches or [])] == ["/app.py"]
            assert backend.download_files(["/AGENTS.md"])[0].content == b"# CWD Rules\n"

            permissions = call_kwargs["permissions"]
            assert permissions[0].paths == expand_read_only_patterns(["/system_skills/**", "/agent/AGENTS.md"])

    async def test_agent_runtime_loads_cwd_agents_md_when_traversal_enabled(self) -> None:
        agents_file = self.base_path / "AGENTS.md"
        agents_file.write_text("# Traversal Rules\n", encoding="utf-8")

        settings = Settings()
        settings.runtime.allow_traversal = True
        runtime = AgentRuntime(settings=settings)

        with (
            patch("pathlib.Path.cwd", return_value=self.base_path),
            patch_build_graph_deps(project_agents=agents_file) as deps,
        ):
            await runtime._build_graph()

            call_kwargs = deps.create_deep_agent.call_args.kwargs
            backend = call_kwargs["backend"]
            assert agents_file.as_posix() in call_kwargs["memory"]
            assert "/project/" not in backend.routes
            assert backend.download_files([agents_file.as_posix()])[0].content == b"# Traversal Rules\n"
            permissions = call_kwargs["permissions"]
            assert permissions[0].paths == expand_read_only_patterns(["/system_skills/**", "/agent/AGENTS.md"])

    async def test_agent_runtime_includes_global_agents_md_when_present(self) -> None:
        empty_dir = self.base_path / "with_global"
        empty_dir.mkdir()

        runtime = AgentRuntime(settings=Settings())
        with (
            patch("pathlib.Path.cwd", return_value=empty_dir),
            patch_build_graph_deps(has_global_agents=True, project_agents=None) as deps,
        ):
            await runtime._build_graph()

            call_kwargs = deps.create_deep_agent.call_args.kwargs
            assert "/agent/MEMORY.md" in call_kwargs["memory"]
            assert "/agent/AGENTS.md" in call_kwargs["memory"]
            assert "/AGENTS.md" not in call_kwargs["memory"]
            assert "/project/AGENTS.md" not in call_kwargs["memory"]

    async def test_agent_runtime_no_agents_md_when_missing(self) -> None:
        empty_dir = self.base_path / "no_agents"
        empty_dir.mkdir()

        runtime = AgentRuntime(settings=Settings())
        with (
            patch("pathlib.Path.cwd", return_value=empty_dir),
            patch_build_graph_deps(has_global_agents=False, project_agents=None) as deps,
        ):
            await runtime._build_graph()

            deps.create_deep_agent.assert_called_once()
            call_kwargs = deps.create_deep_agent.call_args.kwargs

            assert "/agent/AGENTS.md" not in call_kwargs["memory"]
            assert "/AGENTS.md" not in call_kwargs["memory"]
            assert "/project/AGENTS.md" not in call_kwargs["memory"]
            assert call_kwargs["backend"].artifacts_root == "/agent/artifacts"

            permissions = call_kwargs["permissions"]
            assert len(permissions) == 1
            perm = permissions[0]
            assert perm.operations == ["write"]
            assert perm.mode == "deny"
            assert perm.paths == expand_read_only_patterns(["/system_skills/**", "/agent/AGENTS.md"])

    async def test_symlinked_agents_md_outside_repo_blocked_when_traversal_disabled(self) -> None:
        outside_secret = self.base_path / "outside_secret.txt"
        outside_secret.write_text("TOP_SECRET_HOST_DATA", encoding="utf-8")

        # 1. Symlink inside cwd -> outside file
        cwd_repo = self.base_path / "cwd_repo"
        cwd_repo.mkdir()
        cwd_link = cwd_repo / "AGENTS.md"
        cwd_link.symlink_to(outside_secret)

        with pytest.raises(ValueError, match="escapes"):
            SingleFileReadOnlyBackend(cwd_link, allow_traversal=False)

        allowed_backend = SingleFileReadOnlyBackend(cwd_link, allow_traversal=True)
        read_allowed = allowed_backend.read("/AGENTS.md")
        assert read_allowed.error is None

        runtime = AgentRuntime(settings=Settings())
        with (
            patch("pathlib.Path.cwd", return_value=cwd_repo),
            patch_build_graph_deps(project_agents=cwd_link) as deps,
        ):
            await runtime._build_graph()
            call_kwargs = deps.create_deep_agent.call_args.kwargs
            assert "/AGENTS.md" not in call_kwargs["memory"]
            assert "/project/AGENTS.md" not in call_kwargs["memory"]
            assert "/project/" not in call_kwargs["backend"].routes

        # 2. Symlink in ancestor directory -> outside file
        ancestor_repo = self.base_path / "ancestor_repo"
        sub_dir = ancestor_repo / "nested"
        sub_dir.mkdir(parents=True)
        ancestor_link = ancestor_repo / "AGENTS.md"
        ancestor_link.symlink_to(outside_secret)

        with (
            patch("pathlib.Path.cwd", return_value=sub_dir),
            patch_build_graph_deps(project_agents=ancestor_link) as deps,
        ):
            await runtime._build_graph()
            call_kwargs = deps.create_deep_agent.call_args.kwargs
            assert "/project/AGENTS.md" not in call_kwargs["memory"]
            assert "/project/" not in call_kwargs["backend"].routes

        # 3. Symlink inside cwd pointing to a file still inside cwd is loaded via relative virtual path
        in_repo = self.base_path / "in_repo"
        docs_dir = in_repo / "docs"
        docs_dir.mkdir(parents=True)
        real_rules = docs_dir / "rules.md"
        real_rules.write_text("# Internal Rules\n", encoding="utf-8")
        internal_link = in_repo / "AGENTS.md"
        internal_link.symlink_to(real_rules)

        with (
            patch("pathlib.Path.cwd", return_value=in_repo),
            patch_build_graph_deps(project_agents=internal_link) as deps,
        ):
            await runtime._build_graph()
            call_kwargs = deps.create_deep_agent.call_args.kwargs
            assert "/docs/rules.md" in call_kwargs["memory"]
            assert "/project/" not in call_kwargs["backend"].routes

    async def test_agent_mount_excludes_skills_tasks_and_system_skills_is_read_only(self) -> None:
        agent_root = self.base_path / "agent_root"
        skills_dir = agent_root / "skills"
        tasks_dir = agent_root / "tasks"
        sys_skills_dir = self.base_path / "system_skills"
        cwd_dir = self.base_path / "workspace"
        for d in (skills_dir / "demo", tasks_dir, sys_skills_dir, cwd_dir):
            d.mkdir(parents=True)

        memory_file = agent_root / "MEMORY.md"
        memory_file.write_text("shared_token in memory\n", encoding="utf-8")
        (skills_dir / "demo" / "SKILL.md").write_text("shared_token in skill\n", encoding="utf-8")
        (tasks_dir / "t1.md").write_text("shared_token in task\n", encoding="utf-8")
        (sys_skills_dir / "built.md").write_text("builtin skill\n", encoding="utf-8")

        with (
            patch("pathlib.Path.cwd", return_value=cwd_dir),
            patch("ollama_agent.agent.backends.MEMORY_PATH", memory_file),
            patch("ollama_agent.agent.backends.SKILLS_DIR", skills_dir),
            patch("ollama_agent.agent.backends.TASKS_DIR", tasks_dir),
            patch("ollama_agent.agent.backends.BUILTIN_SKILLS_DIR", sys_skills_dir),
        ):
            bundle = build_backends_and_memory(
                allow_traversal=False,
                inherit_env=True,
                has_global_agents=False,
                project_agents=None,
                hitl_settings=HITLSettings(),
            )

        assert len(bundle.permissions) == 1
        backend = bundle.backend

        # /agent/ excludes skills and tasks on ls/glob/grep and blocks direct access
        agent_ls_paths = [e["path"] for e in (backend.ls("/agent/").entries or [])]
        assert agent_ls_paths == ["/agent/MEMORY.md"]

        agent_glob_paths = [m["path"] for m in (backend.glob("*", "/agent/").matches or [])]
        assert agent_glob_paths == ["/agent/MEMORY.md"]

        agent_grep_paths = [m["path"] for m in (backend.grep("shared_token", "/agent/").matches or [])]
        assert agent_grep_paths == ["/agent/MEMORY.md"]

        root_grep_paths = sorted(m["path"] for m in (backend.grep("shared_token", "/").matches or []))
        assert root_grep_paths == ["/agent/MEMORY.md", "/skills/demo/SKILL.md", "/tasks/t1.md"]

        read_skill_via_agent = backend.read("/agent/skills/demo/SKILL.md")
        read_task_via_agent = backend.read("/agent/tasks/t1.md")
        write_skill_via_agent = backend.write("/agent/skills/pwn.md", "bad")
        write_task_via_agent = backend.write("/agent/tasks/pwn.md", "bad")
        ls_skill_via_agent = backend.ls("/agent/skills/")
        assert read_skill_via_agent.error is not None
        assert read_task_via_agent.error is not None
        assert write_skill_via_agent.error is not None
        assert write_task_via_agent.error is not None
        assert ls_skill_via_agent.error is not None
        assert not (skills_dir / "pwn.md").exists()
        assert not (tasks_dir / "pwn.md").exists()

        # /system_skills/ rejects writes, edits, deletes, and uploads at any dot-depth (sync + async)
        sys_write = backend.write("/system_skills/.a/.b", "pwn")
        sys_awrite = await backend.awrite("/system_skills/.a/.b", "pwn")
        sys_edit = backend.edit("/system_skills/built.md", "builtin", "pwned")
        sys_delete = backend.delete("/system_skills/built.md")
        sys_upload = backend.upload_files([("/system_skills/.a/.b", b"pwn")])
        assert sys_write.error is not None
        assert sys_awrite.error is not None
        assert sys_edit.error is not None
        assert sys_delete.error is not None
        assert sys_upload[0].error == "permission_denied"
        assert not (sys_skills_dir / ".a").exists()
        assert (sys_skills_dir / "built.md").read_text(encoding="utf-8") == "builtin skill\n"


if __name__ == "__main__":
    unittest.main()
