from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from deepagents.middleware.filesystem import FilesystemMiddleware

from ollama_agent.agent import AgentRuntime
from ollama_agent.agent.hitl import expand_read_only_patterns
from ollama_agent.core import OllamaChatModel
from ollama_agent.settings import (
    Settings,
    find_agents_file,
)
from ollama_agent.settings.paths import AGENTS_MD_NAME


class TestAgentsMdSupport(unittest.IsolatedAsyncioTestCase):
    """Unit tests for AGENTS.md specification support and integration."""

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

        # Create git root marker at base_path
        (self.base_path / ".git").mkdir()

        # Create nested subdirectory
        nested_dir = self.base_path / "src" / "deep" / "pkg"
        nested_dir.mkdir(parents=True)

        found = find_agents_file(nested_dir)
        assert found == agents_file

    def test_find_agents_file_stops_at_git_root(self) -> None:
        # AGENTS.md outside repo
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

    async def test_agent_runtime_routes_ancestor_agents_md(self) -> None:
        repo_root = self.base_path / "my_workspace"
        repo_root.mkdir()
        (repo_root / ".git").mkdir()
        agents_file = repo_root / "AGENTS.md"
        agents_file.write_text("# Repo Wide Rules\n", encoding="utf-8")

        sub_dir = repo_root / "nested" / "subpackage"
        sub_dir.mkdir(parents=True)

        settings = Settings()
        runtime = AgentRuntime(settings=settings)

        mock_deep_agent = MagicMock()
        mock_model = MagicMock(spec=OllamaChatModel)
        mock_model.profile = None
        mock_model.num_ctx = 8192
        mock_model.effective_params = {}
        mock_model.show_info = None

        with (
            patch("pathlib.Path.cwd", return_value=sub_dir),
            patch("ollama_agent.agent.agent.load_instructions", return_value="base"),
            patch("ollama_agent.agent.agent.ensure_model_supports_tools", AsyncMock()),
            patch("ollama_agent.agent.agent.create_ollama_chat_model", AsyncMock(return_value=mock_model)),
            patch("ollama_agent.agent.agent.create_deep_agent", return_value=mock_deep_agent) as mock_create_agent,
            # Keep the test hermetic: no real MCP servers, no real ~/.ollama-agent writes.
            patch("ollama_agent.agent.agent.load_main_mcp_tools", AsyncMock(return_value=[])),
            patch("ollama_agent.agent.agent._ensure_agent_dirs", MagicMock()),
            patch("ollama_agent.agent.agent._locate_agents_files", MagicMock(return_value=(False, agents_file))),
            patch.object(AgentRuntime, "_sqlite_checkpointer", AsyncMock(return_value=MagicMock())),
        ):
            await runtime._build_graph()

            mock_create_agent.assert_called_once()
            call_kwargs = mock_create_agent.call_args.kwargs

            # Verify memory includes /project/AGENTS.md
            assert "/agent/MEMORY.md" in call_kwargs["memory"]
            assert "/project/AGENTS.md" in call_kwargs["memory"]

            # Verify backend routes has /project/ and artifacts_root
            backend = call_kwargs["backend"]
            assert "/project/" in backend.routes
            assert backend.artifacts_root == "/agent/artifacts"

            permissions = call_kwargs["permissions"]
            assert len(permissions) == 1
            perm = permissions[0]
            assert perm.operations == ["write"]
            assert perm.mode == "deny"
            assert perm.paths == expand_read_only_patterns(["/system_skills/**", "/agent/AGENTS.md", "/project/**"])
            FilesystemMiddleware(backend=backend, permissions=permissions)

    async def test_agent_runtime_loads_cwd_agents_md_without_project_route(self) -> None:
        agents_file = self.base_path / "AGENTS.md"
        agents_file.write_text("# CWD Rules\n", encoding="utf-8")
        (self.base_path / "app.py").write_text("x = 1\n", encoding="utf-8")

        settings = Settings()
        runtime = AgentRuntime(settings=settings)

        mock_deep_agent = MagicMock()
        mock_model = MagicMock(spec=OllamaChatModel)
        mock_model.profile = None
        mock_model.num_ctx = 8192
        mock_model.effective_params = {}
        mock_model.show_info = None

        with (
            patch("pathlib.Path.cwd", return_value=self.base_path),
            patch("ollama_agent.agent.agent.load_instructions", return_value="base"),
            patch("ollama_agent.agent.agent.ensure_model_supports_tools", AsyncMock()),
            patch("ollama_agent.agent.agent.create_ollama_chat_model", AsyncMock(return_value=mock_model)),
            patch("ollama_agent.agent.agent.create_deep_agent", return_value=mock_deep_agent) as mock_create_agent,
            patch("ollama_agent.agent.agent.load_main_mcp_tools", AsyncMock(return_value=[])),
            patch("ollama_agent.agent.agent._ensure_agent_dirs", MagicMock()),
            patch("ollama_agent.agent.agent._locate_agents_files", MagicMock(return_value=(False, agents_file))),
            patch.object(AgentRuntime, "_sqlite_checkpointer", AsyncMock(return_value=MagicMock())),
        ):
            await runtime._build_graph()

            mock_create_agent.assert_called_once()
            call_kwargs = mock_create_agent.call_args.kwargs

            assert "/AGENTS.md" in call_kwargs["memory"]
            assert "/project/AGENTS.md" not in call_kwargs["memory"]
            backend = call_kwargs["backend"]
            assert "/project/" not in backend.routes
            assert [m["path"] for m in (backend.glob("*.py").matches or [])] == ["/app.py"]
            assert backend.download_files(["/AGENTS.md"])[0].content == b"# CWD Rules\n"

            permissions = call_kwargs["permissions"]
            assert permissions[0].paths == expand_read_only_patterns(["/system_skills/**", "/agent/AGENTS.md"])
            FilesystemMiddleware(backend=backend, permissions=permissions)

    async def test_agent_runtime_loads_cwd_agents_md_when_traversal_enabled(self) -> None:
        agents_file = self.base_path / "AGENTS.md"
        agents_file.write_text("# Traversal Rules\n", encoding="utf-8")

        settings = Settings()
        settings.runtime.allow_traversal = True
        runtime = AgentRuntime(settings=settings)

        mock_deep_agent = MagicMock()
        mock_model = MagicMock(spec=OllamaChatModel)
        mock_model.profile = None
        mock_model.num_ctx = 8192
        mock_model.effective_params = {}
        mock_model.show_info = None

        with (
            patch("pathlib.Path.cwd", return_value=self.base_path),
            patch("ollama_agent.agent.agent.load_instructions", return_value="base"),
            patch("ollama_agent.agent.agent.ensure_model_supports_tools", AsyncMock()),
            patch("ollama_agent.agent.agent.create_ollama_chat_model", AsyncMock(return_value=mock_model)),
            patch("ollama_agent.agent.agent.create_deep_agent", return_value=mock_deep_agent) as mock_create_agent,
            patch("ollama_agent.agent.agent.load_main_mcp_tools", AsyncMock(return_value=[])),
            patch("ollama_agent.agent.agent._ensure_agent_dirs", MagicMock()),
            patch("ollama_agent.agent.agent._locate_agents_files", MagicMock(return_value=(False, agents_file))),
            patch.object(AgentRuntime, "_sqlite_checkpointer", AsyncMock(return_value=MagicMock())),
        ):
            await runtime._build_graph()

            call_kwargs = mock_create_agent.call_args.kwargs
            backend = call_kwargs["backend"]
            assert agents_file.as_posix() in call_kwargs["memory"]
            assert "/project/" not in backend.routes
            assert backend.download_files([agents_file.as_posix()])[0].content == b"# Traversal Rules\n"
            permissions = call_kwargs["permissions"]
            assert permissions[0].paths == expand_read_only_patterns(["/system_skills/**", "/agent/AGENTS.md"])
            FilesystemMiddleware(backend=backend, permissions=permissions)

    async def test_agent_runtime_no_agents_md_when_missing(self) -> None:
        empty_dir = self.base_path / "no_agents"
        empty_dir.mkdir()

        settings = Settings()
        runtime = AgentRuntime(settings=settings)

        mock_deep_agent = MagicMock()
        mock_model = MagicMock(spec=OllamaChatModel)
        mock_model.profile = None
        mock_model.num_ctx = 8192
        mock_model.effective_params = {}
        mock_model.show_info = None

        with (
            patch("pathlib.Path.cwd", return_value=empty_dir),
            patch("ollama_agent.agent.agent.load_instructions", return_value="base"),
            patch("ollama_agent.agent.agent.ensure_model_supports_tools", AsyncMock()),
            patch("ollama_agent.agent.agent.create_ollama_chat_model", AsyncMock(return_value=mock_model)),
            patch("ollama_agent.agent.agent.create_deep_agent", return_value=mock_deep_agent) as mock_create_agent,
            patch("ollama_agent.agent.agent.load_main_mcp_tools", AsyncMock(return_value=[])),
            patch("ollama_agent.agent.agent._ensure_agent_dirs", MagicMock()),
            patch("ollama_agent.agent.agent._locate_agents_files", MagicMock(return_value=(False, None))),
            patch.object(AgentRuntime, "_sqlite_checkpointer", AsyncMock(return_value=MagicMock())),
        ):
            await runtime._build_graph()

            mock_create_agent.assert_called_once()
            call_kwargs = mock_create_agent.call_args.kwargs

            # Verify /AGENTS.md is NOT in memory sources when not found
            assert "/AGENTS.md" not in call_kwargs["memory"]
            assert "/project/AGENTS.md" not in call_kwargs["memory"]
            assert call_kwargs["backend"].artifacts_root == "/agent/artifacts"

            permissions = call_kwargs["permissions"]
            assert len(permissions) == 1
            perm = permissions[0]
            assert perm.operations == ["write"]
            assert perm.mode == "deny"
            assert perm.paths == expand_read_only_patterns(["/system_skills/**", "/agent/AGENTS.md"])
            FilesystemMiddleware(backend=call_kwargs["backend"], permissions=permissions)


if __name__ == "__main__":
    unittest.main()
