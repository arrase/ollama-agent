from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from rich.console import Console

from ollama_agent.agent.builtin_tools import get_rag_manager
from ollama_agent.rag.manager import RAGManager
from ollama_agent.settings import RAGSettings, Settings
from ollama_agent.tasks import build_task_creator_prompt
from ollama_agent.tasks.commands import (
    TaskError,
    TasksContext,
    create_task,
    delete_task,
    list_tasks,
    parse_var_assignments,
    prepare_task_run,
    run_task,
)
from ollama_agent.tasks.manager import Task, TaskInput, TaskManager


class TestTasksCommands(unittest.IsolatedAsyncioTestCase):
    """Unit tests for tasks command operations and resolution."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.mgr = TaskManager(tasks_dir=Path(self.temp_dir.name))
        self.console = Console(file=io.StringIO(), record=True)
        self.ctx = TasksContext(console=self.console, task_manager=self.mgr)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_task_error_inherits_runtime_error(self) -> None:
        assert issubclass(TaskError, RuntimeError)

    def test_build_task_creator_prompt(self) -> None:
        without_args = build_task_creator_prompt([])
        assert "'/task create'" in without_args
        assert "task-creator" in without_args

        with_args = build_task_creator_prompt(["daily", "review"])
        assert "'/task create daily review'" in with_args
        assert "task-creator" in with_args

    def test_require_validation(self) -> None:
        with pytest.raises(TaskError):
            create_task(self.ctx, "t1", title="   ", prompt="p", model="m")
        with pytest.raises(TaskError):
            create_task(self.ctx, "t1", title="t", prompt="   ", model="m")
        with pytest.raises(TaskError):
            create_task(self.ctx, "t1", title="t", prompt="p", model="   ")

    def test_create_and_list_task(self) -> None:
        create_task(
            self.ctx,
            "run-tests",
            title="Run Unit Tests",
            prompt="pytest -v",
            model="gemma4:26b",
            reasoning_effort="high",
        )
        task = self.mgr.get("run-tests")
        assert task is not None
        assert task.title == "Run Unit Tests"

        list_tasks(self.ctx)
        out = self.console.export_text()
        assert "Run Unit Tests" in out

    def test_delete_task(self) -> None:
        create_task(
            self.ctx,
            "cleanup-task",
            title="Cleanup",
            prompt="rm -rf /tmp/test",
            model="gemma4:26b",
        )
        delete_task(self.ctx, "cleanup-task")
        with pytest.raises(FileNotFoundError):
            self.mgr.get("cleanup-task")

    async def test_run_task(self) -> None:
        create_task(
            self.ctx,
            "quick-task",
            title="Quick Task",
            prompt="summarize file",
            model="gemma4:26b",
        )
        with (
            patch("ollama_agent.tasks.commands.check_ollama_version", return_value="0.34.3") as mock_check_version,
            patch("ollama_agent.tasks.commands.run_non_interactive", AsyncMock(return_value=True)) as mock_run,
            patch("ollama_agent.tasks.commands.AgentRuntime") as mock_runtime_cls,
        ):
            mock_instance = AsyncMock()
            mock_runtime_cls.return_value = mock_instance
            mock_instance.__aenter__.return_value = mock_instance
            mock_instance.__aexit__.return_value = None

            await run_task(self.ctx, "quick-task", yolo=True)
            mock_check_version.assert_called_once_with(self.ctx.settings.model.base_url)
            mock_runtime_cls.assert_called_once()
            assert mock_runtime_cls.call_args.kwargs.get("yolo_mode")
            mock_run.assert_awaited_once_with(mock_instance, "summarize file", console=self.ctx.console)

    async def test_run_task_restores_settings_on_runtime_init_failure(self) -> None:
        self.ctx.settings.model.name = "original-model"
        self.ctx.settings.model.reasoning_effort = "low"
        create_task(
            self.ctx,
            "init-fail-task",
            title="Init Fail",
            prompt="hello",
            model="override-model",
            reasoning_effort="high",
        )
        with (
            patch("ollama_agent.tasks.commands.check_ollama_version", return_value="0.34.3"),
            patch("ollama_agent.tasks.commands.AgentRuntime", side_effect=RuntimeError("boom")),
            pytest.raises(RuntimeError, match="boom"),
        ):
            await run_task(self.ctx, "init-fail-task")

        assert self.ctx.settings.model.name == "original-model"
        assert self.ctx.settings.model.reasoning_effort == "low"

    async def test_run_task_with_rag_opens_and_closes_session(self) -> None:
        rag_dir = Path(self.temp_dir.name) / "rag_dbs"
        rag_settings = RAGSettings(rag_dir=str(rag_dir), embedding_dims=4)
        RAGManager(rag_settings).create_database("docs")
        self.ctx = TasksContext(
            console=self.console,
            task_manager=self.mgr,
            settings=Settings(rag=rag_settings),
        )
        create_task(
            self.ctx,
            "rag-task",
            title="RAG Task",
            prompt="search docs",
            model="gemma4:26b",
        )

        seen_db: list[str | None] = []

        async def fake_run(_runtime: object, _prompt: str, *, console: object = None) -> bool:
            assert console is self.ctx.console
            mgr = get_rag_manager()
            seen_db.append(mgr.current_database if mgr is not None else None)
            return True

        with (
            patch("ollama_agent.tasks.commands.check_ollama_version", return_value="0.34.3"),
            patch("ollama_agent.tasks.commands.run_non_interactive", side_effect=fake_run),
            patch("ollama_agent.tasks.commands.AgentRuntime") as mock_runtime_cls,
        ):
            mock_instance = AsyncMock()
            mock_runtime_cls.return_value = mock_instance
            mock_instance.__aenter__.return_value = mock_instance
            mock_instance.__aexit__.return_value = None

            await run_task(self.ctx, "rag-task", rag="docs")

        assert seen_db == ["docs"]
        assert get_rag_manager() is None

    async def test_run_task_raises_when_execution_fails(self) -> None:
        create_task(
            self.ctx,
            "failing-task",
            title="Failing Task",
            prompt="boom",
            model="gemma4:26b",
        )
        with (
            patch("ollama_agent.tasks.commands.check_ollama_version", return_value="0.34.3"),
            patch("ollama_agent.tasks.commands.run_non_interactive", AsyncMock(return_value=False)),
            patch("ollama_agent.tasks.commands.AgentRuntime") as mock_runtime_cls,
        ):
            mock_instance = AsyncMock()
            mock_runtime_cls.return_value = mock_instance
            mock_instance.__aenter__.return_value = mock_instance
            mock_instance.__aexit__.return_value = None

            with pytest.raises(TaskError):
                await run_task(self.ctx, "failing-task")

    def test_create_task_rejects_empty_reasoning_effort(self) -> None:
        with pytest.raises(TaskError):
            create_task(
                self.ctx,
                "bad-effort",
                title="Bad Effort",
                prompt="p",
                model="gemma4:26b",
                reasoning_effort="",
            )

    def test_create_existing_task_raises(self) -> None:
        create_task(
            self.ctx,
            "dupe-task",
            title="Dupe",
            prompt="p",
            model="gemma4:26b",
        )
        with pytest.raises(TaskError):
            create_task(
                self.ctx,
                "dupe-task",
                title="Dupe",
                prompt="p",
                model="gemma4:26b",
            )

    def test_create_task_default_reasoning_effort(self) -> None:
        create_task(
            self.ctx,
            "default-effort-task",
            title="Default Effort Task",
            prompt="summarize",
            model="gemma4:26b",
        )
        task = self.mgr.get("default-effort-task")
        assert task.reasoning_effort == "default"

    def test_resolve_task_errors(self) -> None:
        with pytest.raises(TaskError):
            self.ctx.resolve_task("missing_task")

        create_task(self.ctx, "deploy-prod", title="Prod Deploy", prompt="deploy", model="gemma4:26b")
        create_task(self.ctx, "deploy-staging", title="Staging Deploy", prompt="deploy", model="gemma4:26b")

        with pytest.raises(TaskError):
            self.ctx.resolve_task("deploy")

        resolved_id, resolved_task = self.ctx.resolve_task("deploy-prod")
        assert resolved_id == "deploy-prod"
        assert resolved_task.title == "Prod Deploy"

    def test_parse_var_assignments_valid(self) -> None:
        raw = ["file=src/main.py", "strict=true", "count=42", "expr=a=b=c"]
        parsed = parse_var_assignments(raw)
        assert parsed == {"file": "src/main.py", "strict": "true", "count": "42", "expr": "a=b=c"}

    def test_parse_var_assignments_empty(self) -> None:
        assert parse_var_assignments([]) == {}

    def test_parse_var_assignments_edge_cases(self) -> None:
        raw = [
            "query=SELECT a=b WHERE c=d",
            "msg=hello world with spaces",
            "empty_val=",
            "  key_with_spaces  =value_with_spaces ",
        ]
        parsed = parse_var_assignments(raw)
        assert parsed == {
            "query": "SELECT a=b WHERE c=d",
            "msg": "hello world with spaces",
            "empty_val": "",
            "key_with_spaces": "value_with_spaces ",
        }

    def test_parse_var_assignments_invalid_no_equals(self) -> None:
        with pytest.raises(TaskError, match="invalid_assignment"):
            parse_var_assignments(["invalid_assignment"])

    def test_parse_var_assignments_empty_key_raises(self) -> None:
        with pytest.raises(TaskError, match="=value"):
            parse_var_assignments(["=value"])

        with pytest.raises(TaskError, match="=value"):
            parse_var_assignments(["   =value"])

    async def test_run_task_with_variables(self) -> None:
        task = Task(
            title="Render Task",
            prompt="Analyze {{ file }} with mode={{ mode }}",
            model="gemma4:26b",
            inputs={
                "file": TaskInput(description="target file", required=True),
                "mode": TaskInput(description="run mode", default="fast"),
            },
        )
        self.mgr.save("render-task", task)

        with (
            patch("ollama_agent.tasks.commands.check_ollama_version", return_value="0.34.3"),
            patch("ollama_agent.tasks.commands.run_non_interactive", AsyncMock(return_value=True)) as mock_run,
            patch("ollama_agent.tasks.commands.AgentRuntime") as mock_runtime_cls,
        ):
            mock_instance = AsyncMock()
            mock_runtime_cls.return_value = mock_instance
            mock_instance.__aenter__.return_value = mock_instance
            mock_instance.__aexit__.return_value = None

            await run_task(self.ctx, "render-task", variables={"file": "app.py"})
            mock_run.assert_awaited_once_with(mock_instance, "Analyze app.py with mode=fast", console=self.ctx.console)

    async def test_run_task_missing_required_variable_raises_validation_error(self) -> None:
        task = Task(
            title="Required Var Task",
            prompt="Process {{ file }}",
            model="gemma4:26b",
            inputs={"file": TaskInput(description="target file", required=True)},
        )
        self.mgr.save("req-task", task)

        with pytest.raises(TaskError, match="Missing required input: file"):
            await run_task(self.ctx, "req-task", variables={})

    async def test_run_task_template_syntax_error_raises_validation_error(self) -> None:
        task = Task(
            title="Syntax Error Task",
            prompt="Bad syntax {{ unclosed",
            model="gemma4:26b",
        )
        self.mgr.save("syntax-task", task)

        with pytest.raises(TaskError):
            await run_task(self.ctx, "syntax-task")

    def test_prepare_task_run_template_type_error_raises_task_error(self) -> None:
        task = Task(
            title="Type Error Task",
            prompt="Next: {{ count + 1 }}",
            model="gemma4:26b",
            inputs={"count": TaskInput(type="number")},
        )
        self.mgr.save("type-error-task", task)

        with pytest.raises(TaskError):
            prepare_task_run(self.ctx, "type-error-task")
