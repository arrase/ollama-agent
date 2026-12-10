from __future__ import annotations

import asyncio
import inspect
import io
import json
import sys
import tempfile
import unittest
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, get_args, get_type_hints
from unittest.mock import AsyncMock, MagicMock, patch

import langchain_mcp_adapters.sessions
import mcp.client.stdio
import pytest
from langchain_core.tools import InjectedToolArg
from rich.console import Console

import ollama_agent.mcp as mcp_pkg
from ollama_agent.mcp.commands import check_mcp_server, list_mcp_servers, reload_mcp_servers
from ollama_agent.mcp.loader import (
    MCPConfigError,
    _load_tools_from_connections,
    _mcp_stdio_client,
    _orig_stdio_client,
    _resolve_env,
    build_mcp_connection,
    connect_and_load,
    load_main_mcp_tools,
    load_subagent_mcp_tools,
    read_main_config,
)
from ollama_agent.settings.config import Settings, SubAgentMCPServer, SubAgentSettings


class TestMCPLoader(unittest.IsolatedAsyncioTestCase):
    """Unit tests for MCP tool loading and connection builders."""

    def test_mcp_public_exports(self) -> None:
        expected = {
            "MCPConfigError",
            "list_mcp_servers",
            "load_main_mcp_tools",
            "load_subagent_mcp_tools",
            "reload_mcp_servers",
        }
        assert expected.issubset(set(mcp_pkg.__all__))
        for name in expected:
            assert hasattr(mcp_pkg, name)

    def test_resolve_env_empty(self) -> None:
        assert _resolve_env({}, "srv") == {}

    def test_resolve_env_success(self) -> None:
        with patch.dict("os.environ", {"API_KEY": "secret123", "PORT": "8080", "USERPROFILE": "C:\\Users\\Test"}):
            env = {
                "AUTH": "${API_KEY}",
                "URL": "http://localhost:${PORT}",
                "HOME_DIR": "%USERPROFILE%",
            }
            resolved = _resolve_env(env, "srv")
            assert resolved == {"AUTH": "secret123", "URL": "http://localhost:8080", "HOME_DIR": "C:\\Users\\Test"}

    def test_resolve_env_ignores_non_identifier_percent_sequences(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            env = {
                "ENCODED": "hello%20world%21",
                "SPACED": "%not a var%",
            }
            assert _resolve_env(env, "srv") == env

    def test_resolve_env_missing_raises(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(MCPConfigError, match="NONEXISTENT_KEY_XYZ"):
                _resolve_env({"AUTH": "${NONEXISTENT_KEY_XYZ}"}, "srv")
            with pytest.raises(MCPConfigError, match="NONEXISTENT_KEY_XYZ"):
                _resolve_env({"AUTH": "%NONEXISTENT_KEY_XYZ%"}, "srv")

    def test_build_mcp_connection_stdio_with_env(self) -> None:
        with patch.dict("os.environ", {"TOKEN": "mytoken"}):
            cfg = {
                "command": "npx",
                "args": ["-y", "my-server"],
                "env": {"API_TOKEN": "${TOKEN}"},
            }
            conn = build_mcp_connection("srv", cfg)
            assert conn["transport"] == "stdio"
            assert conn["command"] == "npx"
            assert conn["args"] == ["-y", "my-server"]
            assert conn["env"] == {"API_TOKEN": "mytoken"}

    def test_build_mcp_connection_stdio_without_env(self) -> None:
        cfg = {
            "command": "uvx",
            "args": ["mcp-server-fetch"],
        }
        conn = build_mcp_connection("srv", cfg)
        assert conn["transport"] == "stdio"
        assert conn["command"] == "uvx"
        assert conn["args"] == ["mcp-server-fetch"]
        assert "env" not in conn

    def test_build_mcp_connection_stdio_missing_env_raises(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            cfg = {"command": "npx", "env": {"VAR": "${UNDEFINED_VAR}"}}
            with pytest.raises(MCPConfigError, match="UNDEFINED_VAR"):
                build_mcp_connection("srv", cfg)

    def test_build_mcp_connection_null_args_raises(self) -> None:
        with pytest.raises(MCPConfigError, match="'args' must be a list"):
            build_mcp_connection("srv", {"command": "x", "args": None})

    def test_mcp_args_must_be_strings(self) -> None:
        with pytest.raises(MCPConfigError, match="'args' must be a list of strings"):
            build_mcp_connection("srv", {"command": "echo", "args": [1, 2]})
        assert build_mcp_connection("srv", {"command": "echo"})["args"] == []

    def test_build_mcp_connection_http_and_types(self) -> None:
        cfg_http = {
            "type": "http",
            "url": "https://mcp.example.com/mcp",
            "headers": {"Authorization": "Bearer 123"},
            "timeout": 10,
        }
        conn = build_mcp_connection("srv", cfg_http)
        assert conn["transport"] == "http"
        assert conn["url"] == "https://mcp.example.com/mcp"
        assert conn["headers"] == {"Authorization": "Bearer 123"}
        assert conn["timeout"] == 10

        cfg_sse = {
            "type": "sse",
            "url": "http://localhost:8000/sse",
        }
        conn_sse = build_mcp_connection("srv", cfg_sse)
        assert conn_sse["transport"] == "sse"
        assert conn_sse["url"] == "http://localhost:8000/sse"

    def test_build_mcp_connection_default_transport_is_http_when_key_absent(self) -> None:
        conn = build_mcp_connection("srv", {"url": "https://mcp.example.com/mcp"})
        assert conn["transport"] == "http"

    def test_build_mcp_connection_unknown_transport_raises(self) -> None:
        with pytest.raises(MCPConfigError, match="unsupported transport 'ws'"):
            build_mcp_connection("srv", {"url": "wss://mcp.example.com", "transport": "ws"})

    def test_build_mcp_connection_invalid_raises(self) -> None:
        with pytest.raises(MCPConfigError, match="requires either 'command' or 'url'"):
            build_mcp_connection("srv", {"unknown": "value"})

    def test_build_mcp_connection_empty_command_raises(self) -> None:
        with pytest.raises(MCPConfigError, match="'command' must be a non-empty string"):
            build_mcp_connection("srv", {"command": ""})
        with pytest.raises(MCPConfigError, match="'command' must be a non-empty string"):
            build_mcp_connection("srv", {"command": "   "})
        with pytest.raises(MCPConfigError, match="'command' must be a non-empty string"):
            build_mcp_connection("srv", {"command": 123})

    def test_build_mcp_connection_empty_url_raises(self) -> None:
        with pytest.raises(MCPConfigError, match="'url' must be a non-empty string"):
            build_mcp_connection("srv", {"url": ""})
        with pytest.raises(MCPConfigError, match="'url' must be a non-empty string"):
            build_mcp_connection("srv", {"url": "   "})
        with pytest.raises(MCPConfigError, match="'url' must be a non-empty string"):
            build_mcp_connection("srv", {"url": None})

    def test_subagent_mcp_server_to_connection_config(self) -> None:
        srv = SubAgentMCPServer(name="git", command="npx", args=["-y", "git-mcp"], env={"GIT_AUTHOR": "test"})
        assert srv.to_connection_config() == {
            "command": "npx",
            "args": ["-y", "git-mcp"],
            "env": {"GIT_AUTHOR": "test"},
        }

    def test_build_mcp_connection_url_and_headers_with_env(self) -> None:
        with patch.dict("os.environ", {"MCP_HOST": "mcp.example.com", "API_TOKEN": "tok_xyz"}):
            cfg = {
                "type": "http",
                "url": "https://${MCP_HOST}/mcp",
                "headers": {"Authorization": "Bearer %API_TOKEN%"},
            }
            conn = build_mcp_connection("srv", cfg)
            assert conn["url"] == "https://mcp.example.com/mcp"
            assert conn["headers"] == {"Authorization": "Bearer tok_xyz"}

    def test_build_mcp_connection_url_preserves_percent_encoding(self) -> None:
        with patch.dict("os.environ", {"MCP_HOST": "mcp.example.com", "API_TOKEN": "secret"}, clear=True):
            cfg = {
                "type": "http",
                "url": "https://${MCP_HOST}/search?q=hello%20world%21&raw=%API_TOKEN%",
            }
            conn = build_mcp_connection("srv", cfg)
            assert conn["url"] == "https://mcp.example.com/search?q=hello%20world%21&raw=%API_TOKEN%"

    async def test_load_main_mcp_tools_missing_file_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing = Path(tmp_dir) / "mcp.json"
            with patch("ollama_agent.mcp.loader.MCP_PATH", missing):
                tools = await load_main_mcp_tools()
                assert tools == []

    async def test_load_main_mcp_tools_invalid_json_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "mcp.json"
            tmp_path.write_text("{invalid-json", encoding="utf-8")
            with patch("ollama_agent.mcp.loader.MCP_PATH", tmp_path), pytest.raises(MCPConfigError):
                await load_main_mcp_tools()

    async def test_load_main_mcp_tools_non_object_root_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "mcp.json"
            tmp_path.write_text(json.dumps(["not", "an", "object"]), encoding="utf-8")
            with (
                patch("ollama_agent.mcp.loader.MCP_PATH", tmp_path),
                pytest.raises(MCPConfigError, match="expected a JSON object"),
            ):
                await read_main_config()

    async def test_load_main_mcp_tools_malformed_entry_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "mcp.json"
            tmp_path.write_text(json.dumps({"mcpServers": {"broken": "not-an-object"}}), encoding="utf-8")
            with (
                patch("ollama_agent.mcp.loader.MCP_PATH", tmp_path),
                pytest.raises(MCPConfigError, match="'broken'"),
            ):
                await load_main_mcp_tools()

    async def test_load_main_mcp_tools_success(self) -> None:
        config_data = {
            "mcpServers": {
                "fetch": {
                    "command": "uvx",
                    "args": ["mcp-server-fetch"],
                }
            }
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "mcp.json"
            tmp_path.write_text(json.dumps(config_data), encoding="utf-8")

            mock_tool = MagicMock(name="fetch_tool")
            mock_client = MagicMock()
            mock_client.get_tools = AsyncMock(return_value=[mock_tool])

            with (
                patch("ollama_agent.mcp.loader.MCP_PATH", tmp_path),
                patch("ollama_agent.mcp.loader.MultiServerMCPClient", return_value=mock_client) as mock_cls,
            ):
                tools = await load_main_mcp_tools()
                assert tools == [mock_tool]
                mock_cls.assert_called_once_with(
                    {
                        "fetch": {
                            "transport": "stdio",
                            "command": "uvx",
                            "args": ["mcp-server-fetch"],
                        }
                    }
                )

    async def test_load_main_mcp_tools_connection_failure_raises(self) -> None:
        config_data = {
            "mcpServers": {
                "fetch": {
                    "command": "uvx",
                    "args": ["mcp-server-fetch"],
                }
            }
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "mcp.json"
            tmp_path.write_text(json.dumps(config_data), encoding="utf-8")

            mock_client = MagicMock()
            mock_client.get_tools = AsyncMock(side_effect=RuntimeError("boom"))

            with (
                patch("ollama_agent.mcp.loader.MCP_PATH", tmp_path),
                patch("ollama_agent.mcp.loader.MultiServerMCPClient", return_value=mock_client),
                pytest.raises(MCPConfigError, match=r"fetch.*boom"),
            ):
                await load_main_mcp_tools()

    async def test_load_subagent_mcp_tools_empty_servers(self) -> None:
        tools = await load_subagent_mcp_tools("test-agent", [])
        assert tools == []

    async def test_load_subagent_mcp_tools_success(self) -> None:
        servers = [
            SubAgentMCPServer(
                name="git",
                command="git-mcp",
                args=["--verbose"],
                env={"GIT_USER": "test"},
            )
        ]
        mock_tool = MagicMock(name="git_tool")
        mock_client = MagicMock()
        mock_client.get_tools = AsyncMock(return_value=[mock_tool])

        with patch("ollama_agent.mcp.loader.MultiServerMCPClient", return_value=mock_client) as mock_cls:
            tools = await load_subagent_mcp_tools("coder", servers)
            assert tools == [mock_tool]
            mock_cls.assert_called_once_with(
                {
                    "git": {
                        "transport": "stdio",
                        "command": "git-mcp",
                        "args": ["--verbose"],
                        "env": {"GIT_USER": "test"},
                    }
                }
            )

    async def test_load_subagent_mcp_tools_failure_raises(self) -> None:
        servers = [
            SubAgentMCPServer(
                name="git",
                command="git-mcp",
                args=["--verbose"],
                env={"GIT_USER": "${MISSING_VAR_XYZ}"},
            )
        ]
        with (
            patch.dict("os.environ", {}, clear=True),
            pytest.raises(MCPConfigError, match="MISSING_VAR_XYZ"),
        ):
            await load_subagent_mcp_tools("coder", servers)

    async def test_load_subagent_mcp_tools_empty_name_raises(self) -> None:
        servers = [SubAgentMCPServer(name="  ", command="git-mcp")]
        with pytest.raises(MCPConfigError, match="cannot be empty"):
            await load_subagent_mcp_tools("coder", servers)

    async def test_load_subagent_mcp_tools_duplicate_name_raises(self) -> None:
        servers = [
            SubAgentMCPServer(name="git", command="git-mcp"),
            SubAgentMCPServer(name="git", command="git-mcp-2"),
        ]
        with pytest.raises(MCPConfigError, match="duplicate MCP server name 'git'"):
            await load_subagent_mcp_tools("coder", servers)

    async def test_check_mcp_server_active(self) -> None:
        cfg = {"type": "http", "url": "https://mcp.example.com"}
        mock_tool = MagicMock()
        mock_tool.name = "search_tool"
        mock_client = MagicMock()
        mock_client.get_tools = AsyncMock(return_value=[mock_tool])

        with patch("ollama_agent.mcp.loader.MultiServerMCPClient", return_value=mock_client):
            status = await check_mcp_server("test-server", cfg)
            assert status.name == "test-server"
            assert status.status == "active"
            assert status.transport == "http"
            assert status.target == "https://mcp.example.com"
            assert status.tools == ["search_tool"]
            assert status.error == ""

    async def test_check_mcp_server_redacts_secrets_in_url_target(self) -> None:
        mock_tool = MagicMock()
        mock_tool.name = "ping"
        mock_client = MagicMock()
        mock_client.get_tools = AsyncMock(return_value=[mock_tool])

        with (
            patch.dict("os.environ", {"SECRET_TOKEN": "super_secret_value_123"}),
            patch("ollama_agent.mcp.loader.MultiServerMCPClient", return_value=mock_client) as mock_cls,
        ):
            cfg = {
                "type": "http",
                "url": "https://admin:hardcoded_pass@mcp.example.com/v1/${SECRET_TOKEN}/mcp?api_key=${SECRET_TOKEN}&mode=fast",
            }
            status = await check_mcp_server("secret-server", cfg)
            assert status.status == "active"
            assert "super_secret_value_123" not in status.target
            assert "hardcoded_pass" not in status.target
            assert status.target == "https://***@mcp.example.com/v1/${SECRET_TOKEN}/mcp?api_key=***&mode=***"
            # Actual connection still receives the interpolated URL.
            passed_conn = mock_cls.call_args.args[0]["secret-server"]
            assert "super_secret_value_123" in passed_conn["url"]

    async def test_check_mcp_server_failed(self) -> None:
        cfg = {"command": "invalid-cmd"}
        mock_client = MagicMock()
        mock_client.get_tools = AsyncMock(side_effect=RuntimeError("Command not found"))

        with patch("ollama_agent.mcp.loader.MultiServerMCPClient", return_value=mock_client):
            status = await check_mcp_server("bad-server", cfg)
            assert status.name == "bad-server"
            assert status.status == "failed"
            assert status.transport == "stdio"
            assert status.target == "invalid-cmd"
            assert "Command not found" in status.error

    async def test_load_tools_from_connections_empty(self) -> None:
        tools = await _load_tools_from_connections({}, display_meta={})
        assert tools == []

    async def test_load_tools_from_connections_reports_all_failures(self) -> None:
        connections = {
            "fast-fail": {"transport": "http", "url": "http://fast"},
            "slow-fail": {"transport": "http", "url": "http://slow"},
        }
        display_meta = {
            "fast-fail": ("fast-fail", "http://fast"),
            "slow-fail": ("slow-fail", "http://slow"),
        }

        async def fake_connect(
            name: str,
            _conn: dict[str, object],
            *,
            display_target: str | None = None,
        ) -> list[object]:
            _ = display_target
            if name == "slow-fail":
                await asyncio.sleep(0.02)
            raise MCPConfigError(f"boom-{name}")

        with (
            patch("ollama_agent.mcp.loader.connect_and_load", side_effect=fake_connect),
            pytest.raises(MCPConfigError) as cm,
        ):
            await _load_tools_from_connections(connections, display_meta=display_meta)
        assert "boom-fast-fail" in str(cm.value)
        assert "boom-slow-fail" in str(cm.value)

    async def test_connect_and_load_respects_custom_timeout(self) -> None:
        mock_client = MagicMock()
        mock_client.get_tools = AsyncMock(side_effect=TimeoutError())
        seen_timeouts: list[float | None] = []
        orig_timeout = asyncio.timeout

        def spy_timeout(delay: float | None) -> asyncio.Timeout:
            seen_timeouts.append(delay)
            return orig_timeout(delay)

        conn = {"transport": "http", "url": "https://mcp.example.com", "timeout": 25}
        with (
            patch("ollama_agent.mcp.loader.MultiServerMCPClient", return_value=mock_client),
            patch("ollama_agent.mcp.loader.asyncio.timeout", side_effect=spy_timeout),
            pytest.raises(MCPConfigError, match=r"25\.0s"),
        ):
            await connect_and_load("slow-server", conn)

        assert seen_timeouts == [25.0]

    async def test_check_mcp_server_timeout(self) -> None:
        cfg = {"type": "http", "url": "https://mcp.example.com"}
        mock_client = MagicMock()
        mock_client.get_tools = AsyncMock(side_effect=TimeoutError())

        with patch("ollama_agent.mcp.loader.MultiServerMCPClient", return_value=mock_client):
            status = await check_mcp_server("slow-server", cfg)
            assert status.name == "slow-server"
            assert status.status == "failed"
            assert status.transport == "http"
            assert status.target == "https://mcp.example.com"
            assert "timed out" in status.error

    async def test_check_mcp_server_invalid_config(self) -> None:
        status = await check_mcp_server("invalid-server", {"unknown": "bad"})
        assert status.status == "failed"
        assert "requires either 'command' or 'url'" in status.error

    async def test_list_mcp_servers_no_config(self) -> None:
        console = Console(file=io.StringIO(), record=True)
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing = Path(tmp_dir) / "mcp.json"
            with patch("ollama_agent.mcp.loader.MCP_PATH", missing):
                await list_mcp_servers(console, settings=Settings())
                out = console.export_text()
                assert "No MCP servers configured" in out

    async def test_list_mcp_servers_invalid_json_reports_error(self) -> None:
        console = Console(file=io.StringIO(), record=True)
        settings = Settings()
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "mcp.json"
            tmp_path.write_text("{invalid-json", encoding="utf-8")
            with patch("ollama_agent.mcp.loader.MCP_PATH", tmp_path), pytest.raises(MCPConfigError):
                await list_mcp_servers(console, settings=settings)

    async def test_list_mcp_servers_with_servers_and_subagents(self) -> None:
        console = Console(file=io.StringIO(), record=True, width=160)
        config_data = {
            "mcpServers": {
                "tavily": {
                    "type": "http",
                    "url": "https://mcp.tavily.com?api_key=secret_token_999",
                }
            }
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "mcp.json"
            tmp_path.write_text(json.dumps(config_data), encoding="utf-8")

            settings = Settings()
            settings.subagents = [
                SubAgentSettings(
                    name="researcher",
                    description="Researcher",
                    mcp_servers=[SubAgentMCPServer(name="sub-mcp", command="uvx", args=["sub-tool"])],
                )
            ]

            def make_client(conns: dict[str, Any]) -> MagicMock:
                client = MagicMock()
                tool = MagicMock()
                tool.name = "tavily_search" if "tavily" in conns else "sub_tool_fn"
                client.get_tools = AsyncMock(return_value=[tool])
                return client

            with (
                patch("ollama_agent.mcp.loader.MCP_PATH", tmp_path),
                patch("ollama_agent.mcp.loader.MultiServerMCPClient", side_effect=make_client),
            ):
                await list_mcp_servers(console, settings=settings)
                out = console.export_text()
                assert "Model Context Protocol (MCP) Servers" in out
                assert "tavily" in out
                assert "tavily_search" in out
                assert "secret_token_999" not in out
                assert "api_key=***" in out
                assert "sub-mcp (researcher)" in out
                assert "uvx sub-tool" in out
                assert "sub_tool_fn" in out
                assert "Active" in out

    async def test_reload_mcp_servers_does_not_double_probe(self) -> None:
        console = Console(file=io.StringIO(), record=True, width=160)
        config_data = {
            "mcpServers": {
                "fetch": {
                    "type": "http",
                    "url": "https://mcp.example.com?token=hidden_tok",
                }
            }
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "mcp.json"
            tmp_path.write_text(json.dumps(config_data), encoding="utf-8")

            sub_servers = [SubAgentMCPServer(name="git", command="uvx", args=["git-mcp"])]
            call_count = 0

            def make_client(conns: dict[str, Any]) -> MagicMock:
                nonlocal call_count
                call_count += 1
                client = MagicMock()
                tool = MagicMock()
                tool.name = "fetch_url" if "fetch" in conns else "git_status"
                client.get_tools = AsyncMock(return_value=[tool])
                return client

            async def fake_reload() -> None:
                await load_main_mcp_tools()
                await load_subagent_mcp_tools("coder", sub_servers)

            runtime = MagicMock()
            runtime.reload = AsyncMock(side_effect=fake_reload)
            runtime.settings = Settings()

            with (
                patch("ollama_agent.mcp.loader.MCP_PATH", tmp_path),
                patch("ollama_agent.mcp.loader.MultiServerMCPClient", side_effect=make_client),
            ):
                await reload_mcp_servers(console, runtime.reload)

            runtime.reload.assert_awaited_once()
            # Exactly one probe per server (2 total), NOT 4 from a second pass!
            assert call_count == 2
            out = console.export_text()
            assert "fetch" in out
            assert "fetch_url" in out
            assert "hidden_tok" not in out
            assert "git (coder)" in out
            assert "git_status" in out

    async def test_mcp_stdio_client_redirects_stderr_and_accepts_errlog(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_path = Path(tmp_dir) / "mcp.log"
            captured_errlog = None

            @asynccontextmanager
            async def fake_orig_stdio(_server: object, errlog: object = None) -> AsyncIterator[tuple[str, str]]:
                nonlocal captured_errlog
                captured_errlog = errlog
                yield ("read_stream", "write_stream")

            with (
                patch("ollama_agent.mcp.loader.MCP_LOG_PATH", log_path),
                patch("ollama_agent.mcp.loader._orig_stdio_client", fake_orig_stdio),
            ):
                server_dummy = MagicMock()
                async with _mcp_stdio_client(server_dummy, errlog=sys.stderr) as streams:
                    assert streams == ("read_stream", "write_stream")
                assert captured_errlog is not None
                assert captured_errlog != sys.stderr
                assert captured_errlog.closed
                assert log_path.exists()

    async def test_mcp_stdio_client_closes_log_on_cancellation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_path = Path(tmp_dir) / "mcp.log"
            captured_errlog: Any = None
            entered = asyncio.Event()

            @asynccontextmanager
            async def blocking_stdio(_server: object, errlog: object = None) -> AsyncIterator[tuple[str, str]]:
                nonlocal captured_errlog
                captured_errlog = errlog
                entered.set()
                await asyncio.Future()
                yield ("r", "w")  # pragma: no cover

            with (
                patch("ollama_agent.mcp.loader.MCP_LOG_PATH", log_path),
                patch("ollama_agent.mcp.loader._orig_stdio_client", blocking_stdio),
            ):

                async def runner() -> None:
                    async with _mcp_stdio_client(MagicMock()):
                        pass

                task = asyncio.create_task(runner())
                await entered.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

                assert captured_errlog is not None
                assert captured_errlog.closed

    def test_http_url_alias_and_invalid_headers(self) -> None:
        conn = build_mcp_connection("remote", {"httpUrl": "https://example.com/mcp", "headers": {"X-Key": "val"}})
        assert conn["url"] == "https://example.com/mcp"
        assert conn["transport"] == "http"
        assert conn["headers"] == {"X-Key": "val"}

        with pytest.raises(MCPConfigError, match="'headers' must be an object"):
            build_mcp_connection("remote", {"url": "https://example.com/mcp", "headers": ["bad"]})

    async def test_stdio_client_patch_scoped_to_load_and_execution(self) -> None:
        assert mcp.client.stdio.stdio_client is _orig_stdio_client
        assert langchain_mcp_adapters.sessions.stdio_client is _orig_stdio_client

        seen_during_load: list[object] = []
        seen_during_exec: list[object] = []

        async def raw_tool_coro() -> str:
            seen_during_exec.append(mcp.client.stdio.stdio_client)
            return "ok"

        mock_tool = MagicMock()
        mock_tool.coroutine = raw_tool_coro

        async def fake_get_tools() -> list[object]:
            seen_during_load.append(mcp.client.stdio.stdio_client)
            return [mock_tool]

        mock_client = MagicMock()
        mock_client.get_tools = fake_get_tools

        with patch("ollama_agent.mcp.loader.MultiServerMCPClient", return_value=mock_client):
            tools = await connect_and_load("srv", {"transport": "stdio", "command": "npx", "args": []})

        assert seen_during_load == [_mcp_stdio_client]
        assert mcp.client.stdio.stdio_client is _orig_stdio_client
        assert langchain_mcp_adapters.sessions.stdio_client is _orig_stdio_client

        res = await tools[0].coroutine()
        assert res == "ok"
        assert seen_during_exec == [_mcp_stdio_client]
        assert mcp.client.stdio.stdio_client is _orig_stdio_client
        assert langchain_mcp_adapters.sessions.stdio_client is _orig_stdio_client

    async def test_stdio_wrapper_preserves_injected_tool_arg_metadata(self) -> None:
        async def raw_tool_coro(
            query: str,
            runtime: Annotated[object | None, InjectedToolArg()] = None,
        ) -> tuple[str, object | None]:
            return (query, runtime)

        mock_tool = MagicMock()
        mock_tool.coroutine = raw_tool_coro
        mock_client = MagicMock()
        mock_client.get_tools = AsyncMock(return_value=[mock_tool])

        with patch("ollama_agent.mcp.loader.MultiServerMCPClient", return_value=mock_client):
            tools = await connect_and_load("srv", {"transport": "stdio", "command": "npx", "args": []})

        wrapped = tools[0].coroutine
        assert wrapped is not raw_tool_coro
        assert wrapped.__wrapped__ is raw_tool_coro
        assert inspect.signature(wrapped) == inspect.signature(raw_tool_coro)
        hints = get_type_hints(wrapped, include_extras=True)
        assert any(isinstance(meta, InjectedToolArg) for meta in get_args(hints["runtime"])[1:])
        assert await wrapped("hello", runtime="rt") == ("hello", "rt")

    async def test_non_stdio_skips_stdio_patch_and_tool_wrapping(self) -> None:
        seen_during_load: list[object] = []

        async def raw_tool_coro() -> str:
            return "ok"

        mock_tool = MagicMock()
        mock_tool.coroutine = raw_tool_coro

        async def fake_get_tools() -> list[object]:
            seen_during_load.append(mcp.client.stdio.stdio_client)
            return [mock_tool]

        mock_client = MagicMock()
        mock_client.get_tools = fake_get_tools

        with patch("ollama_agent.mcp.loader.MultiServerMCPClient", return_value=mock_client):
            tools = await connect_and_load("remote", {"transport": "http", "url": "https://mcp.example.com/mcp"})

        assert seen_during_load == [_orig_stdio_client]
        assert tools[0].coroutine is raw_tool_coro

    async def test_connect_and_load_flattens_exception_group(self) -> None:
        nested = ExceptionGroup(
            "unhandled errors in a TaskGroup",
            [
                ExceptionGroup("inner", [RuntimeError("401 Unauthorized")]),
                ValueError("bad handshake"),
            ],
        )
        mock_client = MagicMock()
        mock_client.get_tools = AsyncMock(side_effect=nested)

        with (
            patch("ollama_agent.mcp.loader.MultiServerMCPClient", return_value=mock_client),
            pytest.raises(MCPConfigError) as cm,
        ):
            await connect_and_load("remote", {"transport": "http", "url": "https://mcp.example.com/mcp"})

        msg = str(cm.value)
        assert "401 Unauthorized" in msg
        assert "bad handshake" in msg
        assert "unhandled errors in a TaskGroup" not in msg

    async def test_connect_and_load_redacts_url_secrets_in_error(self) -> None:
        resolved_url = "https://admin:hardcoded_pass@mcp.example.com/v1/super_secret_123/mcp?api_key=super_secret_123"
        err = ExceptionGroup(
            "unhandled errors in a TaskGroup",
            [
                RuntimeError(
                    f"401 for url '{resolved_url}' redirected to 'wss://u:pw@other.example.com/ws?token=ws_secret'."
                )
            ],
        )
        mock_client = MagicMock()
        mock_client.get_tools = AsyncMock(side_effect=err)

        # Direct call without display_target sanitizes userinfo & query on resolved and embedded URLs.
        with (
            patch("ollama_agent.mcp.loader.MultiServerMCPClient", return_value=mock_client),
            pytest.raises(MCPConfigError) as direct_cm,
        ):
            await connect_and_load("remote", {"transport": "http", "url": resolved_url})

        direct_msg = str(direct_cm.value)
        assert "hardcoded_pass" not in direct_msg
        assert "api_key=super_secret_123" not in direct_msg
        assert "api_key=***" in direct_msg
        assert "pw" not in direct_msg
        assert "ws_secret" not in direct_msg
        assert "wss://***@other.example.com/ws?token=***" in direct_msg

        # Via load_main_mcp_tools (which passes unresolved display_target), path secrets are also redacted.
        config_data = {
            "mcpServers": {
                "remote": {
                    "type": "http",
                    "url": "https://admin:hardcoded_pass@mcp.example.com/v1/${SECRET_TOKEN}/mcp?api_key=${SECRET_TOKEN}",
                }
            }
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "mcp.json"
            tmp_path.write_text(json.dumps(config_data), encoding="utf-8")
            with (
                patch.dict("os.environ", {"SECRET_TOKEN": "super_secret_123"}),
                patch("ollama_agent.mcp.loader.MCP_PATH", tmp_path),
                patch("ollama_agent.mcp.loader.MultiServerMCPClient", return_value=mock_client),
                pytest.raises(MCPConfigError) as main_cm,
            ):
                await load_main_mcp_tools()

        main_msg = str(main_cm.value)
        assert "super_secret_123" not in main_msg
        assert "hardcoded_pass" not in main_msg
        assert "https://***@mcp.example.com/v1/${SECRET_TOKEN}/mcp?api_key=***" in main_msg
        assert "ws_secret" not in main_msg

        with (
            patch.dict("os.environ", {"SECRET_TOKEN": "super_secret_123"}),
            patch("ollama_agent.mcp.loader.MultiServerMCPClient", return_value=mock_client),
        ):
            status = await check_mcp_server("remote", config_data["mcpServers"]["remote"])
        assert status.status == "failed"
        assert "super_secret_123" not in status.error
        assert "hardcoded_pass" not in status.error
        assert "https://***@mcp.example.com/v1/${SECRET_TOKEN}/mcp?api_key=***" in status.error
        assert "ws_secret" not in status.error

    def test_build_mcp_connection_unhashable_and_invalid_transport_raises(self) -> None:
        for bad_transport in (["http"], {"kind": "http"}, 123, None):
            with pytest.raises(MCPConfigError, match="unsupported transport"):
                build_mcp_connection("srv", {"url": "https://mcp.example.com/mcp", "transport": bad_transport})

    def test_build_mcp_connection_invalid_timeout_and_session_kwargs_raise(self) -> None:
        invalid_numbers: list[Any] = [True, False, 0, -5, float("nan"), float("inf"), float("-inf"), "10", None]
        for bad in invalid_numbers:
            with pytest.raises(MCPConfigError, match="'timeout' must be a positive number"):
                build_mcp_connection("srv", {"url": "https://mcp.example.com/mcp", "timeout": bad})
            with pytest.raises(MCPConfigError, match="'sse_read_timeout' must be a positive number"):
                build_mcp_connection("srv", {"url": "https://mcp.example.com/mcp", "sse_read_timeout": bad})

        for bad_kwargs in ("not-a-dict", ["a"], 42, None):
            with pytest.raises(MCPConfigError, match="'session_kwargs' must be an object"):
                build_mcp_connection("srv", {"url": "https://mcp.example.com/mcp", "session_kwargs": bad_kwargs})

    async def test_connect_and_load_invalid_timeout_raises_mcp_config_error(self) -> None:
        for bad in ("bad", True, 0, -1, float("inf"), None):
            with pytest.raises(MCPConfigError, match="'timeout' must be a positive number"):
                await connect_and_load("srv", {"transport": "http", "url": "https://mcp.example.com", "timeout": bad})

    async def test_websocket_transport_validation_and_timeout_handling(self) -> None:
        with pytest.raises(MCPConfigError, match="'headers' is not supported for websocket transport"):
            build_mcp_connection(
                "ws",
                {"transport": "websocket", "url": "wss://mcp.example.com/ws", "headers": {"X-Key": "val"}},
            )
        with pytest.raises(MCPConfigError, match="'sse_read_timeout' is not supported for websocket transport"):
            build_mcp_connection(
                "ws",
                {"transport": "websocket", "url": "wss://mcp.example.com/ws", "sse_read_timeout": 30},
            )

        conn = build_mcp_connection(
            "ws",
            {
                "transport": "websocket",
                "url": "wss://mcp.example.com/ws",
                "timeout": 15,
                "session_kwargs": {"client_info": "test"},
            },
        )
        assert conn["transport"] == "websocket"
        assert conn["timeout"] == 15.0
        assert conn["session_kwargs"] == {"client_info": "test"}

        mock_client = MagicMock()
        mock_client.get_tools = AsyncMock(return_value=[])
        seen_timeouts: list[float | None] = []
        orig_timeout = asyncio.timeout

        def spy_timeout(delay: float | None) -> asyncio.Timeout:
            seen_timeouts.append(delay)
            return orig_timeout(delay)

        with (
            patch("ollama_agent.mcp.loader.MultiServerMCPClient", return_value=mock_client) as mock_cls,
            patch("ollama_agent.mcp.loader.asyncio.timeout", side_effect=spy_timeout),
        ):
            await connect_and_load("ws", conn)

        assert seen_timeouts == [15.0]
        passed_conn = mock_cls.call_args.args[0]["ws"]
        assert "timeout" not in passed_conn
        assert passed_conn == {
            "transport": "websocket",
            "url": "wss://mcp.example.com/ws",
            "session_kwargs": {"client_info": "test"},
        }
        assert conn["timeout"] == 15.0

    async def test_read_main_config_invalid_utf8_raises_mcp_config_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "mcp.json"
            tmp_path.write_bytes(b"\xff\xfeinvalid-utf8")
            with (
                patch("ollama_agent.mcp.loader.MCP_PATH", tmp_path),
                pytest.raises(MCPConfigError, match="Failed to load MCP config"),
            ):
                await read_main_config()
