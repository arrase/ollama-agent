from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import pytest
from jinja2.exceptions import UndefinedError

from ollama_agent.settings.config import Settings
from ollama_agent.tasks.commands import apply_task_settings
from ollama_agent.tasks.manager import Task, TaskInput, TaskManager


class TestTaskManager(unittest.TestCase):
    """Unit tests for Task and TaskManager persistence."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tasks_dir = Path(self.temp_dir.name)
        self.mgr = TaskManager(self.tasks_dir)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_task_model_initialization(self) -> None:
        t = Task(title="Review PR", prompt="Check diff", model="llama3:8b", reasoning_effort="high")
        assert t.title == "Review PR"
        assert t.model == "llama3:8b"
        assert t.reasoning_effort == "high"

    def test_save_and_get_task(self) -> None:
        t = Task(title="Run tests", prompt="pytest -v", model="gemma4:26b")
        saved_id = self.mgr.save("run-tests", t)
        assert saved_id == "run-tests"

        loaded = self.mgr.get("run-tests")
        assert loaded is not None
        assert loaded.title == "Run tests"
        assert loaded.prompt == "pytest -v"

    def test_get_missing_task_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            self.mgr.get("missing-task")

    def test_get_corrupted_task_raises(self) -> None:
        (self.tasks_dir / "broken.yaml").write_text("title: Broken\nmodel: m\n", encoding="utf-8")
        with pytest.raises(ValueError):
            self.mgr.get("broken")

    def test_list_all_skips_corrupt_task(self) -> None:
        """One bad file must not break /task list for the healthy ones."""
        (self.tasks_dir / "good.yaml").write_text("title: Good\nprompt: hi\nmodel: m\n", encoding="utf-8")
        (self.tasks_dir / "broken.yaml").write_text("title: Broken\nmodel: m\n", encoding="utf-8")
        listed = dict(self.mgr.list_all())
        assert "good" in listed
        assert "broken" not in listed

    def test_find_matches_rejects_invalid_prefix(self) -> None:
        with pytest.raises(ValueError):
            self.mgr.find_matches("../escape")
        with pytest.raises(ValueError):
            self.mgr.get("../escape")
        with pytest.raises(ValueError):
            self.mgr.delete("../escape")

    def test_save_existing_task_without_overwrite_raises(self) -> None:
        t = Task(title="T1", prompt="P1", model="M1")
        self.mgr.save("task-1", t)
        with pytest.raises(FileExistsError):
            self.mgr.save("task-1", t, overwrite=False)

    def test_find_matches_exact_and_prefix(self) -> None:
        t1 = Task(title="Build docker", prompt="docker build", model="M1")
        t2 = Task(title="Build docs", prompt="mkdocs build", model="M1")
        self.mgr.save("build-docker", t1)
        self.mgr.save("build-docs", t2)

        matches = self.mgr.find_matches("build-")
        assert len(matches) == 2

        exact = self.mgr.find_matches("build-docker")
        assert len(exact) == 1
        assert exact[0][0] == "build-docker"

    def test_delete_task(self) -> None:
        t = Task(title="Temporary", prompt="Temp", model="M1")
        self.mgr.save("temp-task", t)
        self.mgr.delete("temp-task")
        assert not (self.tasks_dir / "temp-task.yaml").exists()
        with pytest.raises(FileNotFoundError):
            self.mgr.get("temp-task")
        with pytest.raises(FileNotFoundError):
            self.mgr.delete("temp-task")

    def test_list_all_sorted_by_title(self) -> None:
        self.mgr.save("t-b", Task(title="Beta Task", prompt="p", model="m"))
        self.mgr.save("t-a", Task(title="Alpha Task", prompt="p", model="m"))

        all_tasks = self.mgr.list_all()
        assert len(all_tasks) == 2
        assert all_tasks[0][1].title == "Alpha Task"
        assert all_tasks[1][1].title == "Beta Task"

    def test_task_from_dict_non_dict_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            Task.from_dict("not-a-dict")
        with pytest.raises(ValueError):
            Task.from_dict([1, 2, 3])

    def test_find_matches_no_shadowing_and_sorted_deterministically(self) -> None:
        self.mgr.save("build-docs", Task(title="Docs", prompt="p", model="m"))
        self.mgr.save("build", Task(title="Build Base", prompt="p", model="m"))
        self.mgr.save("build-docker", Task(title="Docker", prompt="p", model="m"))

        matches = self.mgr.find_matches("build")
        assert len(matches) == 3
        assert [m[0] for m in matches] == ["build", "build-docker", "build-docs"]

    def test_get_directory_raises_file_not_found(self) -> None:
        dir_as_task = self.tasks_dir / "folder.yaml"
        dir_as_task.mkdir()
        with pytest.raises(FileNotFoundError):
            self.mgr.get("folder")

    def test_task_input_defaults(self) -> None:
        inp = TaskInput()
        assert inp.description == ""
        assert inp.default is None
        assert not inp.required
        assert inp.type == "string"

    def test_task_from_dict_with_inputs(self) -> None:
        data = {
            "title": "Refactor Code",
            "prompt": "Refactor {{ file }} using {{ pattern }}",
            "model": "qwen2.5-coder:7b",
            "reasoning_effort": "medium",
            "inputs": {
                "file": {
                    "description": "Path to file",
                    "required": True,
                    "type": "string",
                },
                "pattern": {
                    "description": "Design pattern",
                    "default": "factory",
                    "required": False,
                    "type": "string",
                },
                "dry_run": {
                    "description": "Dry run mode",
                    "default": False,
                    "type": "boolean",
                },
            },
        }
        task = Task.from_dict(data)
        assert len(task.inputs) == 3
        assert task.inputs["file"].description == "Path to file"
        assert task.inputs["file"].required
        assert task.inputs["file"].type == "string"
        assert task.inputs["pattern"].default == "factory"
        assert not task.inputs["pattern"].required
        assert not task.inputs["dry_run"].default
        assert task.inputs["dry_run"].type == "boolean"

    def test_task_save_and_get_with_inputs(self) -> None:
        task = Task(
            title="Deploy App",
            prompt="Deploy {{ app_name }} to {{ env }}",
            model="llama3:8b",
            inputs={
                "app_name": TaskInput(description="App name", required=True),
                "env": TaskInput(description="Environment", default="staging"),
            },
        )
        self.mgr.save("deploy-app", task)
        loaded = self.mgr.get("deploy-app")
        assert len(loaded.inputs) == 2
        assert loaded.inputs["app_name"].required
        assert loaded.inputs["env"].default == "staging"

    def test_render_backward_compatibility_no_inputs(self) -> None:
        task_static = Task(title="Static", prompt="Run standard linter", model="m")
        assert task_static.render() == "Run standard linter"
        assert task_static.render({"unused": "ignored"}) == "Run standard linter"

        task_dynamic = Task(title="Dynamic", prompt="Hello {{ name }}!", model="m")
        assert task_dynamic.render({"name": "Alice"}) == "Hello Alice!"
        with pytest.raises(UndefinedError):
            task_dynamic.render()

    def test_render_with_variables_and_defaults(self) -> None:
        task = Task(
            title="Greet",
            prompt="{{ greeting }}, {{ name }}!",
            model="m",
            inputs={
                "greeting": TaskInput(default="Hello"),
                "name": TaskInput(default="World"),
            },
        )
        assert task.render() == "Hello, World!"
        assert task.render({"name": "Alice"}) == "Hello, Alice!"
        assert task.render({"greeting": "Hi", "name": "Bob"}) == "Hi, Bob!"

    def test_render_missing_required_variable_raises(self) -> None:
        task = Task(
            title="Search",
            prompt="Search for {{ query }}",
            model="m",
            inputs={
                "query": TaskInput(required=True),
            },
        )
        with pytest.raises(ValueError) as ctx:
            task.render()
        assert "query" in str(ctx.value)

        with pytest.raises(ValueError) as ctx:
            task.render({})
        assert "query" in str(ctx.value)

        assert task.render({"query": "python 3.14"}) == "Search for python 3.14"

    def test_render_jinja_conditionals(self) -> None:
        task = Task(
            title="Build",
            prompt="{% if optimize %}Optimize mode{% else %}Debug mode{% endif %}",
            model="m",
            inputs={
                "optimize": TaskInput(type="boolean", default=False),
            },
        )
        assert task.render() == "Debug mode"
        assert task.render({"optimize": True}) == "Optimize mode"
        assert task.render({"optimize": "yes"}) == "Optimize mode"
        assert task.render({"optimize": "no"}) == "Debug mode"

    def test_render_jinja_loops(self) -> None:
        task = Task(
            title="Batch",
            prompt="Files:\n{% for f in files %}- {{ f }}\n{% endfor %}",
            model="m",
        )
        rendered = task.render({"files": ["a.py", "b.py", "c.py"]})
        assert rendered == "Files:\n- a.py\n- b.py\n- c.py\n"

    def test_render_jinja_default_filter(self) -> None:
        task = Task(
            title="Filter",
            prompt="Welcome {{ user | default('Guest') }}",
            model="m",
        )
        assert task.render() == "Welcome Guest"
        assert task.render({"user": "Bob"}) == "Welcome Bob"

    def test_render_type_coercion_boolean(self) -> None:
        task = Task(
            title="BoolTest",
            prompt="{% if flag %}TRUE{% else %}FALSE{% endif %}",
            model="m",
            inputs={"flag": TaskInput(type="boolean")},
        )
        for truthy in [True, "true", "True", "TRUE", "yes", "YES", "1", 1, 1.0]:
            assert task.render({"flag": truthy}) == "TRUE"

        for falsy in [False, "false", "False", "FALSE", "no", "NO", "0", 0, 0.0]:
            assert task.render({"flag": falsy}) == "FALSE"

        for invalid in ["maybe", "invalid", 2, -1, [1], {"a": 1}]:
            with pytest.raises(ValueError):
                task.render({"flag": invalid})

    def test_render_type_coercion_number(self) -> None:
        task = Task(
            title="NumTest",
            prompt="Result: {{ value * 2 }}",
            model="m",
            inputs={"value": TaskInput(type="number")},
        )
        assert task.render({"value": 5}) == "Result: 10"
        assert task.render({"value": "5"}) == "Result: 10"
        assert task.render({"value": 2.5}) == "Result: 5.0"
        assert task.render({"value": "2.5"}) == "Result: 5.0"

        for invalid in [
            "abc",
            True,
            False,
            [10],
            {"num": 1},
            math.nan,
            math.inf,
            -math.inf,
            "nan",
            "NaN",
            "inf",
            "-inf",
            "Infinity",
            "-Infinity",
        ]:
            with pytest.raises(ValueError):
                task.render({"value": invalid})

    def test_coerce_number_invalid_string_raises_localized_domain_error(self) -> None:
        inp = TaskInput(type="number")
        with pytest.raises(ValueError) as ctx:
            inp.coerce("val_input", "abc")
        assert "Invalid number value for input 'val_input': abc" in str(ctx.value)
        assert inp.coerce("val_input", "42") == 42
        assert inp.coerce("val_input", "3.14") == 3.14

    def test_render_type_coercion_string(self) -> None:
        task = Task(
            title="StrTest",
            prompt="Value: {{ text }}",
            model="m",
            inputs={"text": TaskInput(type="string")},
        )
        assert task.render({"text": "hello"}) == "Value: hello"
        assert task.render({"text": 123}) == "Value: 123"
        assert task.render({"text": True}) == "Value: True"

    def test_render_falsy_defaults(self) -> None:
        task = Task(
            title="FalsyDefaults",
            prompt="count={{ count }}, active={{ active }}, prefix='{{ prefix }}'",
            model="m",
            inputs={
                "count": TaskInput(type="number", default=0),
                "active": TaskInput(type="boolean", default=False),
                "prefix": TaskInput(type="string", default=""),
            },
        )
        assert task.render() == "count=0, active=False, prefix=''"
        assert task.render({"count": 5}) == "count=5, active=False, prefix=''"
        assert task.render({"active": True}) == "count=0, active=True, prefix=''"

    def test_render_undefined_variable_in_block_raises(self) -> None:
        task = Task(
            title="BlockTest",
            prompt="{% if missing_cond %}YES{% endif %}",
            model="m",
        )
        with pytest.raises(UndefinedError):
            task.render()

    def test_task_from_dict_rejects_null_or_empty_fields(self) -> None:
        for field_name in ("title", "prompt", "model"):
            with pytest.raises(ValueError):
                Task.from_dict({"title": "T", "prompt": "P", "model": "M", field_name: None})
            with pytest.raises(ValueError):
                Task.from_dict({"title": "T", "prompt": "P", "model": "M", field_name: "   "})
        with pytest.raises(ValueError):
            Task.from_dict({"title": "T", "prompt": "P", "model": "M", "reasoning_effort": None})

    def test_get_and_find_matches_handle_invalid_yaml(self) -> None:
        (self.tasks_dir / "bad-yaml.yaml").write_text("title: [unclosed\n", encoding="utf-8")
        (self.tasks_dir / "bad-good.yaml").write_text("title: Good\nprompt: hi\nmodel: m\n", encoding="utf-8")
        with pytest.raises(ValueError):
            self.mgr.get("bad-yaml")
        matches = self.mgr.find_matches("bad-")
        assert [m[0] for m in matches] == ["bad-good"]

    def test_render_complex_template_with_mixed_inputs(self) -> None:
        prompt = (
            "Model: {{ model_name }}\n"
            "Iterations: {{ count }}\n"
            "{% if verbose %}\n"
            "Verbose mode enabled.\n"
            "{% endif %}\n"
            "Tags:\n"
            "{% for tag in tags %}\n"
            "- {{ tag }}\n"
            "{% endfor %}"
        )
        task = Task(
            title="ComplexTask",
            prompt=prompt,
            model="m",
            inputs={
                "model_name": TaskInput(required=True, type="string"),
                "count": TaskInput(type="number", default=1),
                "verbose": TaskInput(type="boolean", default=False),
            },
        )
        rendered = task.render(
            {
                "model_name": "qwen2.5:32b",
                "count": "3",
                "verbose": "yes",
                "tags": ["prod", "gpu"],
            }
        )
        expected = "Model: qwen2.5:32b\nIterations: 3\nVerbose mode enabled.\nTags:\n- prod\n- gpu\n"
        assert rendered == expected

    def test_task_from_dict_non_dict_inputs_raises(self) -> None:
        raw = {
            "title": "InvalidInputs",
            "prompt": "prompt",
            "model": "m",
            "reasoning_effort": "low",
            "inputs": "not-a-dict",
        }
        with pytest.raises(ValueError):
            Task.from_dict(raw)

    def test_task_from_dict_invalid_input_value_raises(self) -> None:
        raw = {
            "title": "InvalidInputVal",
            "prompt": "prompt",
            "model": "m",
            "reasoning_effort": "low",
            "inputs": {
                "bad_param": "not-a-taskinput-or-dict",
            },
        }
        with pytest.raises(ValueError) as ctx:
            Task.from_dict(raw)
        assert "bad_param" in str(ctx.value)

    def test_task_from_dict_invalid_input_type_or_required_raises(self) -> None:
        raw_bad_type = {
            "title": "BadType",
            "prompt": "prompt",
            "model": "m",
            "inputs": {"count": {"type": "integer"}},
        }
        with pytest.raises(ValueError, match="Unsupported input type 'integer'"):
            Task.from_dict(raw_bad_type)

        raw_bad_req = {
            "title": "BadReq",
            "prompt": "prompt",
            "model": "m",
            "inputs": {"flag": {"type": "boolean", "required": "yes"}},
        }
        with pytest.raises(ValueError, match="Invalid input definition for 'flag'"):
            Task.from_dict(raw_bad_req)

    def test_missing_keys_raise_value_error(self) -> None:
        with pytest.raises(ValueError):
            Task.from_dict({"title": "t", "model": "m"})

    def test_unknown_input_keys_raise_value_error(self) -> None:
        with pytest.raises(ValueError):
            Task.from_dict(
                {
                    "title": "t",
                    "prompt": "p",
                    "model": "m",
                    "inputs": {"x": {"type": "string", "bogus": 1}},
                }
            )

    def test_optional_absent_input_renders_empty(self) -> None:
        task = Task(
            title="t",
            prompt="val={{ val }}",
            model="m",
            inputs={"val": TaskInput(type="string")},
        )
        assert task.render() == "val="

    def test_numeric_default_is_coerced(self) -> None:
        task = Task(
            title="t",
            prompt="n={{ n }}",
            model="m",
            inputs={"n": TaskInput(type="number", default="5")},
        )
        assert task.render() == "n=5"

    def test_apply_task_settings_applies_and_restores(self) -> None:
        settings = Settings()
        settings.model.name = "original-model:latest"
        settings.model.reasoning_effort = "low"
        task = Task(title="T", prompt="P", model="task-override:70b", reasoning_effort="high")

        restore = apply_task_settings(settings, task)
        assert settings.model.name == "task-override:70b"
        assert settings.model.reasoning_effort == "high"

        restore()
        assert settings.model.name == "original-model:latest"
        assert settings.model.reasoning_effort == "low"

        restore_preserve = apply_task_settings(settings, task, preserve_model=True, preserve_effort=True)
        assert settings.model.name == "original-model:latest"
        assert settings.model.reasoning_effort == "low"
        restore_preserve()

    def test_symlink_task_path_is_skipped_and_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as external_tmp:
            external_file = Path(external_tmp) / "outside.yaml"
            external_file.write_text("title: Outside\nprompt: hi\nmodel: m\n", encoding="utf-8")
            link = self.tasks_dir / "linked.yaml"
            link.symlink_to(external_file)

            dangling = self.tasks_dir / "dangling.yaml"
            dangling.symlink_to(Path(external_tmp) / "missing.yaml")

            assert self.mgr.list_all() == []
            assert self.mgr.find_matches("linked") == []

            task = Task(title="T", prompt="P", model="M")
            for target_id in ("linked", "dangling"):
                with pytest.raises(ValueError, match="symlink"):
                    self.mgr.get(target_id)
                for overwrite in (False, True):
                    with pytest.raises(ValueError, match="symlink"):
                        self.mgr.save(target_id, task, overwrite=overwrite)
                with pytest.raises(ValueError, match="symlink"):
                    self.mgr.delete(target_id)

            assert external_file.read_text(encoding="utf-8") == "title: Outside\nprompt: hi\nmodel: m\n"
            assert link.is_symlink()
            assert dangling.is_symlink()

    def test_directory_at_task_path_rejected_on_save_and_missing_on_delete(self) -> None:
        dir_as_task = self.tasks_dir / "dir-task.yaml"
        dir_as_task.mkdir()
        task = Task(title="T", prompt="P", model="M")

        for overwrite in (False, True):
            with pytest.raises(ValueError, match="directory"):
                self.mgr.save("dir-task", task, overwrite=overwrite)

        with pytest.raises(FileNotFoundError):
            self.mgr.delete("dir-task")

        assert dir_as_task.is_dir()

    def test_task_from_dict_rejects_non_string_yaml_keys_and_bad_description(self) -> None:
        bad_input_names: list[dict[object, object]] = [
            {123: {"type": "string"}},
            {True: {"type": "string"}},
            {"   ": {"type": "string"}},
        ]
        for inputs_val in bad_input_names:
            with pytest.raises(ValueError):
                Task.from_dict({"title": "T", "prompt": "P", "model": "M", "inputs": inputs_val})

        with pytest.raises(ValueError, match="Unknown input keys"):
            Task.from_dict(
                {
                    "title": "T",
                    "prompt": "P",
                    "model": "M",
                    "inputs": {"x": {123: "num", "bogus": "str"}},
                }
            )

        for bad_desc in (123, None, ["a"]):
            with pytest.raises(ValueError, match="Invalid input definition for 'x'"):
                Task.from_dict(
                    {
                        "title": "T",
                        "prompt": "P",
                        "model": "M",
                        "inputs": {"x": {"description": bad_desc}},
                    }
                )

        # File with non-string YAML keys under inputs must be skipped cleanly by list_all().
        (self.tasks_dir / "bad-keys.yaml").write_text(
            "title: Bad\nprompt: p\nmodel: m\ninputs:\n  x:\n    123: a\n    bogus: b\n",
            encoding="utf-8",
        )
        (self.tasks_dir / "ok-task.yaml").write_text("title: OK\nprompt: p\nmodel: m\n", encoding="utf-8")
        assert [tid for tid, _ in self.mgr.list_all()] == ["ok-task"]

    def test_find_matches_allows_windows_reserved_prefix(self) -> None:
        self.mgr.save("config-audit", Task(title="Config Audit", prompt="check", model="m"))
        matches = self.mgr.find_matches("con")
        assert [tid for tid, _ in matches] == ["config-audit"]

        reserved = Task(title="Reserved", prompt="check", model="m")
        with pytest.raises(ValueError):
            self.mgr.save("con", reserved)

    def test_collect_tasks_skips_non_round_tripping_stems(self) -> None:
        self.mgr.save("foo", Task(title="Foo", prompt="p", model="m"))
        (self.tasks_dir / " foo.yaml").write_text("title: Spaced\nprompt: p\nmodel: m\n", encoding="utf-8")
        (self.tasks_dir / "foo .yaml").write_text("title: Trailing\nprompt: p\nmodel: m\n", encoding="utf-8")

        assert [tid for tid, _ in self.mgr.list_all()] == ["foo"]
        assert [tid for tid, _ in self.mgr.find_matches("foo")] == ["foo"]


if __name__ == "__main__":
    unittest.main()
