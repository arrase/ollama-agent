from __future__ import annotations

import asyncio
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jinja2
import pytest

from ollama_agent.core import ExtendedShowResponse, render_prompt_template
from ollama_agent.interfaces.cli import create_argument_parser
from ollama_agent.main import _apply_cli_overrides, main
from ollama_agent.settings import build_model_from_settings, validate_sampling_param
from ollama_agent.settings.config import (
    HITLSettings,
    LangSmithSettings,
    MentionSettings,
    ModelSettings,
    RAGSettings,
    RuntimeSettings,
    Settings,
    SubAgentMCPServer,
    SubAgentSettings,
    ensure_memory_file,
    load_instructions,
    load_settings,
    reset_config,
    save_settings,
)


class TestConfigManagement(unittest.TestCase):
    """Unit tests for configuration classes and serialization routines."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.settings_file = Path(self.temp_dir.name) / "settings.yaml"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_default_settings_instantiation(self) -> None:
        s = Settings()
        assert s.model.name == ""
        assert s.model.context_window == 10000
        assert s.model.temperature is None
        assert s.model.top_p is None
        assert s.model.top_k is None
        assert s.model.min_p is None
        assert s.model.presence_penalty is None
        assert s.model.repeat_penalty is None
        assert s.runtime.builtin_tool_timeout == 30
        assert s.mentions.max_files == 100
        assert s.rag.default_top_k == 5
        assert s.rag.embedder_model == "embeddinggemma-2:740m"
        assert s.rag.embedding_dims == "auto"
        assert s.rag.chunk_size == 1000
        assert s.rag.chunk_overlap == 200
        assert s.rag.score_threshold is None
        assert s.rag.retrieval_mode == "hybrid"
        assert s.rag.max_chunks_per_source == 3
        assert s.rag.mmr_diversity is None
        assert s.rag.neighbor_window == 0
        assert s.rag.query_prefix == ""
        assert s.rag.document_prefix == ""
        assert SubAgentSettings().use_rag is False
        assert s.hitl == HITLSettings()
        assert s.hitl.tools == {}
        assert s.hitl.safe_commands == []
        assert s.hitl.interrupt_read_paths == []
        assert s.hitl.interrupt_write_paths == []

    def test_settings_serialization_cycle(self) -> None:
        original = Settings(
            model=ModelSettings(
                name="llama3.3:70b",
                reasoning_effort="high",
                temperature=0.7,
                top_p=0.95,
                top_k=50,
                min_p=0.05,
                presence_penalty=0.5,
                repeat_penalty=1.2,
            ),
            runtime=RuntimeSettings(allow_traversal=True, builtin_tool_timeout=60),
            rag=RAGSettings(
                embedding_dims=1024,
                chunk_size=1200,
                chunk_overlap=150,
                retrieval_mode="dense",
                max_chunks_per_source=5,
                mmr_diversity=0.4,
                neighbor_window=2,
                query_prefix="search_query: ",
                document_prefix="search_document: ",
            ),
            subagents=[
                SubAgentSettings(
                    name="coder",
                    description="Expert coder",
                    mcp_servers=[SubAgentMCPServer(name="git", command="npx", args=["-y", "mcp-server-git"])],
                    use_rag=True,
                )
            ],
        )

        save_settings(original, self.settings_file)
        assert self.settings_file.exists()

        loaded = load_settings(self.settings_file)
        assert loaded.model.name == "llama3.3:70b"
        assert loaded.model.reasoning_effort == "high"
        assert loaded.model.temperature == 0.7
        assert loaded.model.top_p == 0.95
        assert loaded.model.top_k == 50
        assert loaded.model.min_p == 0.05
        assert loaded.model.presence_penalty == 0.5
        assert loaded.model.repeat_penalty == 1.2
        assert loaded.runtime.allow_traversal
        assert loaded.runtime.builtin_tool_timeout == 60
        assert loaded.rag.embedding_dims == 1024
        assert loaded.rag.chunk_size == 1200
        assert loaded.rag.chunk_overlap == 150
        assert loaded.rag.retrieval_mode == "dense"
        assert loaded.rag.max_chunks_per_source == 5
        assert loaded.rag.mmr_diversity == 0.4
        assert loaded.rag.neighbor_window == 2
        assert loaded.rag.query_prefix == "search_query: "
        assert loaded.rag.document_prefix == "search_document: "
        assert len(loaded.subagents) == 1
        assert loaded.subagents[0].name == "coder"
        assert loaded.subagents[0].use_rag is True
        assert len(loaded.subagents[0].mcp_servers) == 1
        assert loaded.subagents[0].mcp_servers[0].name == "git"

        # Default RAGSettings (including embedding_dims="auto") also round-trips cleanly
        save_settings(Settings(), self.settings_file)
        loaded_default = load_settings(self.settings_file)
        assert loaded_default.rag.embedding_dims == "auto"
        assert loaded_default.rag.retrieval_mode == "hybrid"
        assert loaded_default.rag.mmr_diversity is None
        assert loaded_default.rag.neighbor_window == 0

    def test_unknown_setting_keys_raise_value_error(self) -> None:
        raw = {
            "model": {
                "name": "llama3.2:3b",
                "repetition_penalty": 1.3,
            }
        }
        with pytest.raises(ValueError) as ctx:
            Settings.from_dict(raw)
        assert "repetition_penalty" in str(ctx.value)

    def test_empty_rag_dir_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            Settings.from_dict({"rag": {"rag_dir": ""}})

    def test_load_settings_non_mapping_raises_value_error(self) -> None:
        self.settings_file.write_text("just-a-scalar\n", encoding="utf-8")
        with pytest.raises(ValueError) as ctx:
            load_settings(self.settings_file)
        assert "YAML mapping" in str(ctx.value)
        assert str(self.settings_file) in str(ctx.value)

    def test_model_and_subagent_context_window_max(self) -> None:
        raw = {
            "model": {
                "name": "qwen2.5-coder:32b",
                "context_window": "max",
            },
            "subagents": [
                {
                    "name": "researcher",
                    "description": "Deep researcher",
                    "context_window": "max",
                }
            ],
        }
        s = Settings.from_dict(raw)
        assert s.model.context_window == "max"
        assert s.subagents[0].context_window == "max"

        save_settings(s, self.settings_file)
        loaded = load_settings(self.settings_file)
        assert loaded.model.context_window == "max"
        assert loaded.subagents[0].context_window == "max"

    def test_setup_environment_injects_langsmith_variables(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            s = Settings(
                langsmith=LangSmithSettings(
                    api_key="test_key_123",
                    tracing=True,
                    project="test_proj",
                    endpoint="https://api.smith.langchain.com",
                )
            )
            s.setup_environment()

            assert os.environ["LANGSMITH_API_KEY"] == "test_key_123"
            assert os.environ["LANGSMITH_TRACING"] == "true"
            assert os.environ["LANGSMITH_PROJECT"] == "test_proj"
            assert os.environ["LANGSMITH_ENDPOINT"] == "https://api.smith.langchain.com"

    def test_ensure_memory_file_creates_file_with_scaffold(self) -> None:
        memory_file = Path(self.temp_dir.name) / "MEMORY.md"
        assert not memory_file.exists()

        ensure_memory_file(memory_file)
        assert memory_file.exists()
        assert "Long-Term Memory" in memory_file.read_text(encoding="utf-8")

    def test_load_instructions_creates_default_if_missing(self) -> None:
        instructions_file = Path(self.temp_dir.name) / "instructions.md"
        content = load_instructions(instructions_file)
        assert instructions_file.exists()
        assert len(content) > 0
        assert "CORE OBJECTIVE" in content
        assert "MEMORY GUIDELINES" in content
        assert "runtime.allow_traversal" in content
        assert "# RAG POLICY" not in content

    def test_load_settings_does_not_overwrite_existing_file(self) -> None:
        custom_yaml = "model:\n  name: my-custom-model:latest\n  temperature: 0.8\n"
        self.settings_file.write_text(custom_yaml, encoding="utf-8")

        loaded = load_settings(self.settings_file)
        assert loaded.model.name == "my-custom-model:latest"
        assert loaded.model.temperature == 0.8
        assert self.settings_file.read_text(encoding="utf-8") == custom_yaml

    def test_load_instructions_preserves_custom_content(self) -> None:
        instructions_file = Path(self.temp_dir.name) / "instructions.md"
        custom_prompt = "# Custom Agent Instructions\nAlways be concise."
        instructions_file.write_text(custom_prompt, encoding="utf-8")

        loaded = load_instructions(instructions_file)
        assert loaded == custom_prompt
        assert instructions_file.read_text(encoding="utf-8") == custom_prompt

    def test_load_instructions_returns_empty_file_content_as_is(self) -> None:
        instructions_file = Path(self.temp_dir.name) / "instructions.md"
        instructions_file.write_text("", encoding="utf-8")

        assert load_instructions(instructions_file) == ""

    def test_render_prompt_template(self) -> None:
        # Basic substitution
        simple_tpl = "Hello, {{ name }}!"
        assert render_prompt_template(simple_tpl, {"name": "Assistant"}) == "Hello, Assistant!"

        # Conditionals: traversal enabled vs disabled
        template_str = "{% if runtime.allow_traversal %}\nTRAVERSAL MODE\n{% else %}\nSANDBOXED MODE\n{% endif %}"
        rendered_traversal = render_prompt_template(template_str, {"runtime": {"allow_traversal": True}})
        assert rendered_traversal.strip() == "TRAVERSAL MODE"

        rendered_sandboxed = render_prompt_template(template_str, {"runtime": {"allow_traversal": False}})
        assert rendered_sandboxed.strip() == "SANDBOXED MODE"

        # Strict undefined check raises error when variable is missing
        with pytest.raises(jinja2.UndefinedError):
            render_prompt_template("{{ missing_var }}", {})

        with pytest.raises(jinja2.UndefinedError):
            render_prompt_template("{% if runtime.allow_traversal %}ok{% endif %}", {})

        # Render full default instructions template
        default_inst = load_instructions(Path(self.temp_dir.name) / "default_inst.md")
        rendered_full_traversal = render_prompt_template(
            default_inst,
            {"runtime": {"allow_traversal": True}, "rag_active": False, "interactive": True},
        )
        assert "You have full access to the host filesystem" in rendered_full_traversal
        assert "operate on a virtual root" not in rendered_full_traversal
        assert "/project/AGENTS.md" in rendered_full_traversal
        assert "# CLARIFYING QUESTIONS" in rendered_full_traversal
        assert "ask_user" in rendered_full_traversal
        assert "# RAG POLICY" not in rendered_full_traversal

        rendered_full_sandboxed = render_prompt_template(
            default_inst,
            {
                "runtime": {"allow_traversal": False},
                "rag": {"default_top_k": 7},
                "rag_active": True,
                "rag_database": "test_kb",
                "interactive": False,
            },
        )
        assert "operate on a virtual root" in rendered_full_sandboxed
        assert "/project/AGENTS.md" in rendered_full_sandboxed
        assert "You have full access to the host filesystem" not in rendered_full_sandboxed
        assert "# CLARIFYING QUESTIONS" not in rendered_full_sandboxed
        assert "# RAG POLICY" not in rendered_full_sandboxed

    def test_reset_config_options(self) -> None:
        with pytest.raises(ValueError):
            reset_config("invalid_option")

        inst_path = Path(self.temp_dir.name) / "instructions.md"

        # Mutate settings before resetting config-file and verify defaults are actually restored
        save_settings(Settings(model=ModelSettings(name="custom:latest", context_window=32768)), self.settings_file)
        msgs = reset_config(
            "config-file",
            settings_path=self.settings_file,
            instructions_path=inst_path,
        )
        assert len(msgs) == 1
        restored = load_settings(self.settings_file)
        assert restored.model.name == ""
        assert restored.model.context_window == 10000

        # Mutate instructions to test reset of system-prompt
        inst_path.write_text("Custom prompt", encoding="utf-8")
        msgs_prompt = reset_config(
            "system-prompt",
            settings_path=self.settings_file,
            instructions_path=inst_path,
        )
        assert "Reset: Restored default system prompt" in msgs_prompt[0]
        assert "CORE OBJECTIVE" in inst_path.read_text(encoding="utf-8")

        # Mutate both files before resetting "all" and verify both return to defaults
        save_settings(Settings(model=ModelSettings(name="other:latest")), self.settings_file)
        inst_path.write_text("Modified prompt", encoding="utf-8")
        msgs_all = reset_config(
            "all",
            settings_path=self.settings_file,
            instructions_path=inst_path,
        )
        assert len(msgs_all) == 2
        loaded = load_settings(self.settings_file)
        assert loaded.model.name == ""
        assert "CORE OBJECTIVE" in inst_path.read_text(encoding="utf-8")

    def test_settings_from_dict_rejects_unknown_root_keys(self) -> None:
        with pytest.raises(ValueError) as ctx:
            Settings.from_dict({"modeel": {"name": "llama3"}})
        assert "modeel" in str(ctx.value)

    def test_settings_reject_wrong_types(self) -> None:
        with pytest.raises(ValueError):
            Settings.from_dict({"model": {"context_window": True}})
        with pytest.raises(ValueError):
            Settings.from_dict({"model": {"context_window": 3.5}})
        with pytest.raises(ValueError):
            Settings.from_dict({"model": {"temperature": "hot"}})
        with pytest.raises(ValueError):
            Settings.from_dict({"runtime": {"allow_traversal": "yes"}})

    def test_settings_accept_valid_values(self) -> None:
        s = Settings.from_dict(
            {
                "model": {"name": "m", "temperature": 0.7, "context_window": "max"},
                "runtime": {"allow_traversal": False},
            }
        )
        assert s.model.context_window == "max"
        assert s.model.temperature == 0.7

    def test_subagents_from_list_parsing(self) -> None:
        raw = [
            {
                "name": "explorer",
                "description": "Explores",
            },
            {
                "name": "tester",
                "mcp_servers": [{"name": "fetch", "command": "uvx", "args": ["mcp-server-fetch"]}],
            },
        ]
        subagents = Settings.from_dict({"subagents": raw}).subagents
        assert len(subagents) == 2
        assert subagents[0].name == "explorer"
        assert subagents[0].mcp_servers == []
        assert subagents[1].name == "tester"
        assert len(subagents[1].mcp_servers) == 1
        assert subagents[1].mcp_servers[0].name == "fetch"

    def test_subagents_from_list_validation(self) -> None:
        with pytest.raises(ValueError):
            Settings.from_dict({"subagents": None})
        with pytest.raises(ValueError):
            Settings.from_dict({"subagents": "not-a-list"})
        with pytest.raises(ValueError):
            Settings.from_dict({"subagents": ["not-a-dict"]})
        with pytest.raises(ValueError):
            Settings.from_dict({"subagents": [{"name": "coder", "mcp_servers": "invalid"}]})

    def test_hitl_settings_valid_and_serialization(self) -> None:
        raw = {
            "hitl": {
                "tools": {
                    "write_file": False,
                    "execute": ["approve", "edit", "reject"],
                    "delete": ["approve", "reject"],
                    "custom_tool": True,
                },
                "safe_commands": ["git status", "pytest"],
                "interrupt_read_paths": ["/agent/**", "/project/**"],
                "interrupt_write_paths": ["/skills/**", "/tasks/**", "/system_skills/**"],
            }
        }
        s = Settings.from_dict(raw)
        assert s.hitl.tools == {
            "write_file": False,
            "execute": ["approve", "edit", "reject"],
            "delete": ["approve", "reject"],
            "custom_tool": True,
        }
        assert s.hitl.safe_commands == ["git status", "pytest"]
        assert s.hitl.interrupt_read_paths == ["/agent/**", "/project/**"]
        assert s.hitl.interrupt_write_paths == ["/skills/**", "/tasks/**", "/system_skills/**"]

        save_settings(s, self.settings_file)
        loaded = load_settings(self.settings_file)
        assert loaded.hitl == s.hitl

    def test_hitl_settings_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="empty tool name"):
            Settings.from_dict({"hitl": {"tools": {"": True}}})
        with pytest.raises(ValueError, match="empty tool name"):
            Settings.from_dict({"hitl": {"tools": {"   ": False}}})
        with pytest.raises(ValueError, match="non-empty list of decisions"):
            Settings.from_dict({"hitl": {"tools": {"execute": []}}})
        with pytest.raises(ValueError, match="Invalid decision"):
            Settings.from_dict({"hitl": {"tools": {"execute": ["approve", "skip"]}}})
        with pytest.raises(ValueError, match="mounted route"):
            Settings.from_dict({"hitl": {"interrupt_read_paths": ["/etc/passwd"]}})
        with pytest.raises(ValueError, match="mounted route"):
            Settings.from_dict({"hitl": {"interrupt_write_paths": ["src/**"]}})
        for bad_pattern in ("/agent/../etc/passwd", "/agent/~", "/agent/~/secret", "/agent\\..\\etc"):
            with pytest.raises(ValueError, match=r"\.\.|~"):
                Settings.from_dict({"hitl": {"interrupt_read_paths": [bad_pattern]}})
            with pytest.raises(ValueError, match=r"\.\.|~"):
                Settings.from_dict({"hitl": {"interrupt_write_paths": [bad_pattern]}})
        with pytest.raises(ValueError):
            Settings.from_dict({"hitl": {"unknown_key": True}})

    def test_subagent_interrupt_on_validation(self) -> None:
        s = Settings.from_dict(
            {
                "subagents": [
                    {
                        "name": "worker",
                        "description": "Runs tools",
                        "interrupt_on": {
                            "execute": False,
                            "write_file": ["approve", "reject"],
                            "delete": True,
                        },
                    }
                ]
            }
        )
        assert s.subagents[0].interrupt_on == {
            "execute": False,
            "write_file": ["approve", "reject"],
            "delete": True,
        }

        with pytest.raises(ValueError, match="empty tool name"):
            SubAgentSettings(name="worker", interrupt_on={"": True})
        with pytest.raises(ValueError, match="non-empty list of decisions"):
            SubAgentSettings(name="worker", interrupt_on={"execute": []})
        with pytest.raises(ValueError, match="Invalid decision"):
            SubAgentSettings(name="worker", interrupt_on={"execute": ["approve", "bogus"]})
        with pytest.raises(ValueError, match=r"subagents\[\]\.interrupt_on"):
            SubAgentSettings(name="", interrupt_on={"execute": ["invalid"]})

    def test_domain_validators_model_runtime_rag_mentions_subagents(self) -> None:
        # ModelSettings context_window, reasoning_effort, and sampling bounds
        assert ModelSettings(context_window="MAX").context_window == "max"
        assert ModelSettings(context_window="8192").context_window == 8192
        for bad_ctx in (0, -100, "bogus", "²"):
            with self.subTest(context_window=bad_ctx), pytest.raises(ValueError):
                ModelSettings(context_window=bad_ctx)

        with pytest.raises(ValueError):
            ModelSettings(reasoning_effort="invalid effort")

        for bad_sampling in (
            {"temperature": -0.1},
            {"temperature": 2.5},
            {"temperature": float("nan")},
            {"top_p": 1.1},
            {"top_k": -1},
            {"min_p": -0.01},
            {"presence_penalty": 2.5},
            {"presence_penalty": -2.5},
            {"repeat_penalty": 2.1},
        ):
            with self.subTest(sampling=bad_sampling), pytest.raises(ValueError):
                Settings.from_dict({"model": bad_sampling})

        # RuntimeSettings builtin_tool_timeout
        for bad_timeout in (0, -5):
            with self.subTest(timeout=bad_timeout), pytest.raises(ValueError):
                RuntimeSettings(builtin_tool_timeout=bad_timeout)

        # MentionSettings positive limits
        for field_name in ("max_file_size", "max_files", "max_total_size", "max_completions"):
            with self.subTest(mentions=field_name), pytest.raises(ValueError):
                MentionSettings(**{field_name: 0})

        # SubAgentSettings context_window, use_rag, and Settings subagent name checks
        assert SubAgentSettings(name="w", context_window=0).context_window == 0
        assert SubAgentSettings(name="w", context_window="MAX").context_window == "max"
        assert SubAgentSettings(name="w", use_rag=True).use_rag is True
        with pytest.raises(ValueError):
            SubAgentSettings(name="w", context_window=-1)
        for bad_use_rag in ("true", 1, None):
            with self.subTest(use_rag=bad_use_rag), pytest.raises(ValueError):
                Settings.from_dict({"subagents": [{"name": "coder", "use_rag": bad_use_rag}]})
        with pytest.raises(ValueError, match="name cannot be empty"):
            Settings.from_dict({"subagents": [{"name": "   "}]})
        with pytest.raises(ValueError, match="Duplicate subagent name"):
            Settings.from_dict({"subagents": [{"name": "coder"}, {"name": "coder"}]})

    def test_rag_settings_validation(self) -> None:
        for bad_rag in (
            {"embedding_dims": 0},
            {"embedding_dims": -8},
            {"embedding_dims": True},
            {"embedding_dims": False},
            {"embedding_dims": "768"},
            {"embedding_dims": "AUTO"},
            {"embedding_dims": "invalid"},
            {"embedding_dims": 3.5},
            {"default_top_k": 0},
            {"chunk_size": 0},
            {"chunk_overlap": -1},
            {"chunk_size": 100, "chunk_overlap": 100},
            {"chunk_size": 100, "chunk_overlap": 150},
            {"score_threshold": -0.1},
            {"score_threshold": 1.1},
            {"score_threshold": float("nan")},
            {"score_threshold": "0.5"},
            {"score_threshold": True},
            {"retrieval_mode": "semantic"},
            {"retrieval_mode": "HYBRID"},
            {"retrieval_mode": ""},
            {"retrieval_mode": 123},
            {"max_chunks_per_source": 0},
            {"max_chunks_per_source": -1},
            {"max_chunks_per_source": True},
            {"max_chunks_per_source": "3"},
            {"mmr_diversity": -0.1},
            {"mmr_diversity": 1.1},
            {"mmr_diversity": float("nan")},
            {"mmr_diversity": float("inf")},
            {"mmr_diversity": "0.5"},
            {"mmr_diversity": True},
            {"neighbor_window": -1},
            {"neighbor_window": True},
            {"neighbor_window": "0"},
            {"query_prefix": 123},
            {"query_prefix": None},
            {"document_prefix": True},
        ):
            with self.subTest(rag=bad_rag), pytest.raises(ValueError):
                Settings.from_dict({"rag": bad_rag})

        # Direct Python instantiation validation for embedding_dims, retrieval_mode, and bounds
        for bad_dims in (0, -4, True, False, "AUTO", "invalid"):
            with self.subTest(direct_embedding_dims=bad_dims), pytest.raises(ValueError):
                RAGSettings(embedding_dims=bad_dims)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            RAGSettings(retrieval_mode="semantic")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            RAGSettings(max_chunks_per_source=0)
        with pytest.raises(ValueError):
            RAGSettings(mmr_diversity=1.5)
        with pytest.raises(ValueError, match="greater than or equal to 0"):
            RAGSettings(neighbor_window=-1)

        rag_valid = Settings.from_dict(
            {
                "rag": {
                    "embedding_dims": "auto",
                    "score_threshold": 0.65,
                    "retrieval_mode": "lexical",
                    "max_chunks_per_source": 2,
                    "mmr_diversity": 0.5,
                    "neighbor_window": 1,
                    "query_prefix": "q: ",
                    "document_prefix": "d: ",
                }
            }
        )
        assert rag_valid.rag.embedding_dims == "auto"
        assert rag_valid.rag.score_threshold == 0.65
        assert rag_valid.rag.retrieval_mode == "lexical"
        assert rag_valid.rag.max_chunks_per_source == 2
        assert rag_valid.rag.mmr_diversity == 0.5
        assert rag_valid.rag.neighbor_window == 1
        assert rag_valid.rag.query_prefix == "q: "
        assert rag_valid.rag.document_prefix == "d: "
        save_settings(rag_valid, self.settings_file)
        loaded_rag = load_settings(self.settings_file)
        assert loaded_rag.rag == rag_valid.rag
        assert RAGSettings(embedding_dims=768).embedding_dims == 768
        assert RAGSettings(score_threshold=0).score_threshold == 0
        assert RAGSettings(score_threshold=1.0).score_threshold == 1.0
        assert RAGSettings(mmr_diversity=0).mmr_diversity == 0
        assert RAGSettings(mmr_diversity=1.0).mmr_diversity == 1.0
        assert RAGSettings(neighbor_window=0).neighbor_window == 0

    def test_load_instructions_and_ensure_memory_write_atomically(self) -> None:
        inst_file = Path(self.temp_dir.name) / "atomic_inst.md"
        mem_file = Path(self.temp_dir.name) / "atomic_mem.md"

        with patch("os.replace", side_effect=OSError("disk full")):
            with pytest.raises(OSError):
                load_instructions(inst_file)
            with pytest.raises(OSError):
                ensure_memory_file(mem_file)

        assert not inst_file.exists()
        assert not mem_file.exists()
        assert list(Path(self.temp_dir.name).glob("*.tmp")) == []

    def test_reasoning_effort_accepts_unquoted_yaml_booleans_and_rejects_invalid(self) -> None:
        for yaml_val, expected in (("false", "false"), ("off", "false"), ("true", "true"), ("on", "true")):
            with self.subTest(yaml_val=yaml_val):
                self.settings_file.write_text(f"model:\n  reasoning_effort: {yaml_val}\n", encoding="utf-8")
                loaded = load_settings(self.settings_file)
                assert loaded.model.reasoning_effort == expected

        for bad_val in (123, None, "", "   ", "invalid effort"):
            with self.subTest(bad_val=bad_val), pytest.raises(ValueError):
                Settings.from_dict({"model": {"reasoning_effort": bad_val}})

    def test_reset_config_system_prompt_is_atomic_and_default_instructions_updated(self) -> None:
        inst_file = Path(self.temp_dir.name) / "instructions.md"
        inst_file.write_text("My custom prompt", encoding="utf-8")

        with patch("os.replace", side_effect=OSError("disk full")), pytest.raises(OSError):
            reset_config("system-prompt", settings_path=self.settings_file, instructions_path=inst_file)

        assert inst_file.read_text(encoding="utf-8") == "My custom prompt"
        assert list(Path(self.temp_dir.name).glob("*.tmp")) == []

        reset_config("system-prompt", settings_path=self.settings_file, instructions_path=inst_file)
        restored = inst_file.read_text(encoding="utf-8")
        assert "`context` field" not in restored
        assert "# RAG POLICY" not in restored
        assert "MEMORY GUIDELINES" in restored

    def test_validate_sampling_param(self) -> None:
        assert validate_sampling_param("temperature", 0.7) == ("temperature", 0.7)
        assert validate_sampling_param("  TEMPERATURE ", "1.5") == ("temperature", 1.5)
        assert validate_sampling_param("repetition_penalty", "1.2") == ("repeat_penalty", 1.2)
        assert validate_sampling_param("top_k", 40) == ("top_k", 40)
        assert validate_sampling_param("top_k", "40") == ("top_k", 40)

        with pytest.raises(ValueError, match="Unknown parameter"):
            validate_sampling_param("bogus", 0.5)
        for param, bad_val in (
            ("temperature", True),
            ("top_k", False),
            ("top_k", 1.5),
            ("top_k", "1.5"),
            ("temperature", "not_a_number"),
        ):
            with self.subTest(param=param, value=bad_val), pytest.raises(ValueError, match="Invalid value"):
                validate_sampling_param(param, bad_val)
        for param, out_val in (
            ("temperature", -0.1),
            ("temperature", 2.5),
            ("temperature", float("nan")),
            ("temperature", float("inf")),
            ("top_k", -1),
            ("presence_penalty", -2.5),
        ):
            with self.subTest(param=param, value=out_val), pytest.raises(ValueError, match="must be between"):
                validate_sampling_param(param, out_val)

    def test_build_model_from_settings_exported_from_settings(self) -> None:
        show_info = ExtendedShowResponse(
            model_info={"llama.context_length": 16384},
            parameters="",
            modelfile="",
            capabilities=["tools"],
        )
        ms = ModelSettings(name="llama3:8b", context_window=8192, temperature=0.5)
        model = asyncio.run(
            build_model_from_settings(ms, name="override:8b", context_window="max", show_info=show_info)
        )
        assert model.model == "override:8b"
        assert model.num_ctx == 16384
        assert model.temperature == 0.5
        asyncio.run(model.aclose())

    def test_cli_overrides_and_main_reject_empty_flags(self) -> None:
        parser = create_argument_parser()

        # Model flag is stripped when valid
        settings = Settings()
        _apply_cli_overrides(settings, parser.parse_args(["-m", "  llama3:8b  "]))
        assert settings.model.name == "llama3:8b"

        # Empty/whitespace --model and --effort are rejected
        for argv in (["-m", ""], ["-m", "   "], ["-e", ""], ["-e", "   "]):
            empty_settings = Settings()
            parsed_args = parser.parse_args(argv)
            with self.subTest(argv=argv), pytest.raises(ValueError, match="cannot be empty"):
                _apply_cli_overrides(empty_settings, parsed_args)

        # Empty/whitespace --prompt and subcommand + empty --prompt fail with argparse exit 2
        for argv in (
            ["ollama-agent", "--prompt", ""],
            ["ollama-agent", "--prompt", "   "],
            ["ollama-agent", "task", "list", "--prompt", ""],
        ):
            with (
                self.subTest(argv=argv),
                patch("sys.argv", argv),
                patch("ollama_agent.main.set_locale"),
                patch("sys.stderr", new_callable=io.StringIO),
                pytest.raises(SystemExit) as exc_info,
            ):
                main()
            assert exc_info.value.code == 2


if __name__ == "__main__":
    unittest.main()
