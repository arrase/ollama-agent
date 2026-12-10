from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

from conftest import FakeToolChatModel, patch_build_graph_deps
from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from ollama_agent.agent import AgentRuntime
from ollama_agent.agent.backends import SingleFileReadOnlyBackend
from ollama_agent.agent.hitl import expand_read_only_patterns
from ollama_agent.agent.middleware import LiveMemoryMiddleware
from ollama_agent.settings import Settings, find_agents_file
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


if __name__ == "__main__":
    unittest.main()
