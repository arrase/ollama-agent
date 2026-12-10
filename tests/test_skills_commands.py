from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import pytest
from rich.console import Console

from ollama_agent.skills import build_skill_creator_prompt
from ollama_agent.skills.commands import (
    SkillError,
    SkillsContext,
    create_skill,
    delete_skill,
    list_skills,
    show_skill,
)
from ollama_agent.skills.manager import SkillManager


class TestSkillsCommands(unittest.TestCase):
    """Unit tests for skills command operations and resolution."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        base = Path(self.temp_dir.name)
        self.mgr = SkillManager(skills_dir=base, builtin_skills_dir=base / "_no_builtin")
        self.console = Console(file=io.StringIO(), record=True)
        self.ctx = SkillsContext(console=self.console, skill_manager=self.mgr)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_skill_error_inherits_runtime_error(self) -> None:
        assert issubclass(SkillError, RuntimeError)

    def test_build_skill_creator_prompt(self) -> None:
        without_args = build_skill_creator_prompt([])
        assert "'/skill create'" in without_args
        assert "skill-creator" in without_args

        with_args = build_skill_creator_prompt(["python", "linter"])
        assert "'/skill create python linter'" in with_args
        assert "skill-creator" in with_args

    def test_require_validation(self) -> None:
        with pytest.raises(SkillError):
            create_skill(self.ctx, "   ", description="d", instructions="i")
        with pytest.raises(SkillError):
            create_skill(self.ctx, "s1", description="   ", instructions="i")
        with pytest.raises(SkillError):
            create_skill(self.ctx, "s1", description="d", instructions="   ")

    def test_create_skill_invalid_name_and_long_description(self) -> None:
        with pytest.raises(SkillError):
            create_skill(self.ctx, "Invalid_Name", description="Valid", instructions="Run it")
        with pytest.raises(SkillError):
            create_skill(self.ctx, "s1", description="x" * 1025, instructions="Run it")

    def test_create_skill_force_overwrite_and_regular_file_collision(self) -> None:
        create_skill(self.ctx, "git-helper", description="Original desc", instructions="Original inst")
        with pytest.raises(SkillError, match="--force"):
            create_skill(self.ctx, "git-helper", description="Updated desc", instructions="Updated inst")

        create_skill(self.ctx, "git-helper", description="Updated desc", instructions="Updated inst", force=True)
        _, updated = self.ctx.resolve_skill("git-helper")
        assert updated.description == "Updated desc"
        assert "Updated inst" in updated.content

        # A regular file collision must NOT suggest --force.
        (Path(self.temp_dir.name) / "file-collision").write_text("file", encoding="utf-8")
        with pytest.raises(SkillError, match="not a directory") as exc_info:
            create_skill(self.ctx, "file-collision", description="D", instructions="I", force=True)
        assert "--force" not in str(exc_info.value)

    def test_create_and_show_skill(self) -> None:
        create_skill(
            self.ctx,
            "git-helper",
            description="Assists with git",
            instructions="Run git status",
        )
        _, skill = self.ctx.resolve_skill("git-helper")
        assert skill.name == "git-helper"
        assert skill.description == "Assists with git"

        show_skill(self.ctx, "git-helper")
        out = self.console.export_text()
        assert "git-helper" in out
        assert "Run git status" in out

    def test_show_skill_strips_frontmatter_without_mutating_content(self) -> None:
        create_skill(
            self.ctx,
            "git-helper",
            description="Assists with git",
            instructions="Run git status\n\n---\n\nSecond section",
        )
        _, skill = self.ctx.resolve_skill("git-helper")
        assert skill.content.startswith("---\n")
        assert "description: Assists with git" in skill.content

        self.console.export_text(clear=True)
        show_skill(self.ctx, "git-helper")
        out = self.console.export_text()
        assert "Run git status" in out
        assert "Second section" in out
        assert "name: git-helper" not in out
        assert "description: Assists with git" not in out

    def test_list_and_delete_skill(self) -> None:
        create_skill(
            self.ctx,
            "skill-a",
            description="Desc A",
            instructions="Inst A",
        )
        self.console.export_text(clear=True)
        list_skills(self.ctx)
        out = self.console.export_text()
        assert "Name" in out
        assert "Description" in out
        assert "ID" not in out
        assert "skill-a" in out
        assert "Desc A" in out

        delete_skill(self.ctx, "skill-a")
        assert self.mgr.find_matches("skill-a") == []

    def test_list_skills_long_description_not_truncated(self) -> None:
        long_desc = "Comprehensive guide and schema for configuring Model Context Protocol (MCP) servers and tools."
        create_skill(
            self.ctx,
            "skill-long",
            description=long_desc,
            instructions="Inst Long",
        )
        list_skills(self.ctx)
        out = self.console.export_text()
        assert "servers and tools" in out

    def test_resolve_skill_errors(self) -> None:
        with pytest.raises(SkillError):
            self.ctx.resolve_skill("nonexistent")

        with pytest.raises(SkillError):
            self.ctx.resolve_skill("invalid/name")

        create_skill(self.ctx, "test-1", description="D1", instructions="I1")
        create_skill(self.ctx, "test-2", description="D2", instructions="I2")

        with pytest.raises(SkillError):
            self.ctx.resolve_skill("test")

    def test_delete_builtin_skill_fails(self) -> None:
        mgr = SkillManager(skills_dir=Path(self.temp_dir.name))
        ctx = SkillsContext(console=self.console, skill_manager=mgr)
        with pytest.raises(SkillError):
            delete_skill(ctx, "skill-creator")
