from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest
from deepagents.backends import CompositeBackend, FilesystemBackend
from deepagents.middleware.skills import SkillMetadata, _list_skills

import ollama_agent.skills as skills_pkg
from ollama_agent.settings.paths import BUILTIN_SKILLS_DIR
from ollama_agent.skills.manager import (
    SkillManager,
    _parse_frontmatter,
    _read_skill,
    validate_skill_name,
)


class TestSkillsManager(unittest.TestCase):
    """Unit tests for SkillInfo and SkillManager persistence."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.skills_dir = Path(self.temp_dir.name)
        self.mgr = SkillManager(self.skills_dir, builtin_skills_dir=self.skills_dir / "_no_builtin")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_skills_public_exports(self) -> None:
        assert "validate_skill_name" not in skills_pkg.__all__
        assert "build_skill_creator_prompt" in skills_pkg.__all__
        assert not hasattr(SkillManager, "get")

    def test_parse_frontmatter_valid(self) -> None:
        text = "---\nname: PDF Reader\ndescription: Reads PDF documents\n---\n\n# Instructions\nFollow these steps."
        meta = _parse_frontmatter(text)
        assert meta.get("name") == "PDF Reader"
        assert meta.get("description") == "Reads PDF documents"

    def test_parse_frontmatter_without_frontmatter(self) -> None:
        text = "# Plain Markdown\nNo frontmatter here."
        assert _parse_frontmatter(text) == {}

    def test_parse_frontmatter_invalid_yaml_raises(self) -> None:
        text = "---\nname: [unclosed\n---\nbody"
        with pytest.raises(ValueError):
            _parse_frontmatter(text)

    def test_parse_frontmatter_unclosed_raises(self) -> None:
        text = "---\nname: X\nno closing delimiter"
        with pytest.raises(ValueError):
            _parse_frontmatter(text)

    def test_parse_frontmatter_closing_delimiter_requires_line_start(self) -> None:
        text = "---\nname: X\ndescription: uses --- as separator\n---\nbody"
        meta = _parse_frontmatter(text)
        assert meta["description"] == "uses --- as separator"

    def test_parse_frontmatter_closing_delimiter_at_eof_without_newline(self) -> None:
        text = "---\nname: foo\ndescription: bar\n---"
        meta = _parse_frontmatter(text)
        assert meta == {"name": "foo", "description": "bar"}

        skill_dir = self.skills_dir / "foo"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(text, encoding="utf-8")
        info = _read_skill(skill_dir)
        assert info.name == "foo"
        assert info.description == "bar"

    def test_create_and_find_skill(self) -> None:
        created_id = self.mgr.create(
            "git-helper",
            description="Assists with git commands",
            instructions="Use git status before committing.",
        )
        assert created_id == "git-helper"

        matches = self.mgr.find_matches("git-helper")
        assert len(matches) == 1
        loaded = matches[0][1]
        assert loaded.name == "git-helper"
        assert loaded.description == "Assists with git commands"
        assert "Use git status" in loaded.content

    def test_create_existing_skill_without_overwrite_raises(self) -> None:
        self.mgr.create("s1", description="D1", instructions="I1")
        with pytest.raises(FileExistsError):
            self.mgr.create("s1", description="D1", instructions="I1", overwrite=False)

    def test_create_regular_file_collision_raises_value_error_even_with_overwrite(self) -> None:
        regular_file = self.skills_dir / "blocking-file"
        regular_file.write_text("not a skill dir", encoding="utf-8")

        with pytest.raises(ValueError, match="not a directory"):
            self.mgr.create("blocking-file", description="D", instructions="I", overwrite=False)

        with pytest.raises(ValueError, match="not a directory"):
            self.mgr.create("blocking-file", description="D", instructions="I", overwrite=True)

        # Must not clobber the existing regular file.
        assert regular_file.read_text(encoding="utf-8") == "not a skill dir"

    def test_size_limit_guard_on_read_and_create(self) -> None:
        skill_dir = self.skills_dir / "huge-skill"
        skill_dir.mkdir()
        oversized = "---\nname: huge-skill\ndescription: d\n---\n" + "x" * 200
        (skill_dir / "SKILL.md").write_text(oversized, encoding="utf-8")
        with (
            patch("ollama_agent.skills.manager._MAX_SKILL_SIZE", 100),
            pytest.raises(ValueError, match="exceeds 10 MB"),
        ):
            _read_skill(skill_dir)

        with (
            patch("ollama_agent.skills.manager._MAX_SKILL_SIZE", 100),
            pytest.raises(ValueError, match="exceeds 10 MB"),
        ):
            self.mgr.create("big-create", description="d", instructions="x" * 200)

    def test_validate_skill_name_rejects_invalid_names(self) -> None:
        invalid_names = [
            "Git-Helper",
            "git helper",
            "git_helper",
            "-git",
            "git-",
            "git--helper",
            "a" * 65,
            "",
            "   ",
        ]
        for bad in invalid_names:
            with self.subTest(name=bad), pytest.raises(ValueError):
                validate_skill_name(bad)

        assert validate_skill_name("git-helper-2") == "git-helper-2"
        assert validate_skill_name("a" * 64) == "a" * 64

    def test_windows_reserved_names_rejected_but_allowed_as_prefix(self) -> None:
        for reserved in ("nul", "con", "aux", "prn", "com1", "lpt1"):
            with self.subTest(name=reserved):
                with pytest.raises(ValueError):
                    validate_skill_name(reserved)
                with pytest.raises(ValueError):
                    self.mgr.create(reserved, description="Desc", instructions="Inst")

        self.mgr.create("config-helper", description="Helps with config", instructions="Check config files.")
        matches = self.mgr.find_matches("con")
        assert [sid for sid, _ in matches] == ["config-helper"]

    def test_read_skill_requires_name_and_description(self) -> None:
        skill_dir = self.skills_dir / "incomplete"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("---\nname: incomplete\n---\nbody", encoding="utf-8")
        with pytest.raises(ValueError):
            _read_skill(skill_dir)

        (skill_dir / "SKILL.md").write_text("---\nname: ''\ndescription: valid\n---\nbody", encoding="utf-8")
        with pytest.raises(ValueError):
            _read_skill(skill_dir)

        (skill_dir / "SKILL.md").write_text("---\nname: incomplete\ndescription: '   '\n---\nbody", encoding="utf-8")
        with pytest.raises(ValueError):
            _read_skill(skill_dir)

    def test_read_skill_rejects_spec_violations(self) -> None:
        cases = [
            (
                "mismatch",
                "---\nname: other-name\ndescription: Valid\n---\nbody\n",
                "must match directory name",
            ),
            (
                "long-desc",
                f"---\nname: long-desc\ndescription: {'x' * 1025}\n---\nbody\n",
                "exceeds 1024",
            ),
            (
                "long-compat",
                f"---\nname: long-compat\ndescription: Valid\ncompatibility: {'c' * 501}\n---\nbody\n",
                "exceeds 500",
            ),
            (
                "leading-blank",
                "\n---\nname: leading-blank\ndescription: Valid\n---\nbody\n",
                "must define non-empty",
            ),
            (
                "leading-space",
                "   ---\nname: leading-space\ndescription: Valid\n---\nbody\n",
                "must define non-empty",
            ),
        ]
        for dir_name, content, pattern in cases:
            with self.subTest(case=dir_name):
                skill_dir = self.skills_dir / dir_name
                skill_dir.mkdir(parents=True, exist_ok=True)
                (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")
                with pytest.raises(ValueError, match=pattern):
                    _read_skill(skill_dir)

    def test_read_skill_rejects_non_string_yaml_values_and_allows_numeric_name(self) -> None:
        invalid_cases = [
            ("true", "---\nname: true\ndescription: Valid\n---\nbody\n"),
            ("desc-list", "---\nname: desc-list\ndescription: [a, b]\n---\nbody\n"),
            ("desc-bool", "---\nname: desc-bool\ndescription: true\n---\nbody\n"),
            ("desc-int", "---\nname: desc-int\ndescription: 123\n---\nbody\n"),
            ("compat-list", "---\nname: compat-list\ndescription: Valid\ncompatibility: [python]\n---\nbody\n"),
            ("compat-bool", "---\nname: compat-bool\ndescription: Valid\ncompatibility: true\n---\nbody\n"),
        ]
        for dir_name, content in invalid_cases:
            with self.subTest(case=dir_name):
                skill_dir = self.skills_dir / dir_name
                skill_dir.mkdir(parents=True, exist_ok=True)
                (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")
                with pytest.raises(ValueError):
                    _read_skill(skill_dir)

        numeric_dir = self.skills_dir / "123"
        numeric_dir.mkdir()
        (numeric_dir / "SKILL.md").write_text(
            "---\nname: 123\ndescription: Numeric skill name\n---\nbody\n",
            encoding="utf-8",
        )
        info = _read_skill(numeric_dir)
        assert info.name == "123"

    def test_find_matches_prefix(self) -> None:
        self.mgr.create("py", description="Base tool", instructions="Run py")
        self.mgr.create("py-lint", description="Lints code", instructions="Run ruff")
        self.mgr.create("py-test", description="Runs tests", instructions="Run pytest")

        matches = self.mgr.find_matches("py")
        assert len(matches) == 3
        match_ids = [m[0] for m in matches]
        assert sorted(match_ids) == ["py", "py-lint", "py-test"]

    def test_find_matches_trailing_hyphen_prefix(self) -> None:
        self.mgr.create("py", description="Base tool", instructions="Run py")
        self.mgr.create("py-lint", description="Lints code", instructions="Run ruff")
        self.mgr.create("py-test", description="Runs tests", instructions="Run pytest")

        matches = self.mgr.find_matches("py-")
        assert [sid for sid, _ in matches] == ["py-lint", "py-test"]

    def test_delete_skill(self) -> None:
        self.mgr.create("temp-skill", description="D", instructions="I")
        self.mgr.delete("temp-skill")
        assert not (self.skills_dir / "temp-skill").exists()
        with pytest.raises(FileNotFoundError):
            self.mgr.delete("temp-skill")

    def test_list_all_sorted(self) -> None:
        self.mgr.create("b-skill", description="d", instructions="i")
        self.mgr.create("a-skill", description="d", instructions="i")

        all_skills = self.mgr.list_all()
        assert len(all_skills) == 2
        assert all_skills[0][1].name == "a-skill"
        assert all_skills[1][1].name == "b-skill"

    def test_lowercase_skill_filename_rejected_and_skipped(self) -> None:
        skill_dir = self.skills_dir / "custom-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "skill.md").write_text(
            "---\nname: custom-skill\ndescription: Discovered via lowercase\n---\n# Help",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=r"Missing SKILL\.md"):
            _read_skill(skill_dir)
        assert self.mgr.find_matches("custom-skill") == []
        assert self.mgr.list_all() == []

    def test_builtin_skills_present_and_valid(self) -> None:
        assert (BUILTIN_SKILLS_DIR / "skill-creator" / "SKILL.md").is_file()
        assert (BUILTIN_SKILLS_DIR / "task-creator" / "SKILL.md").is_file()
        assert (BUILTIN_SKILLS_DIR / "mcp-configurator" / "SKILL.md").is_file()
        assert (BUILTIN_SKILLS_DIR / "memory-consolidator" / "SKILL.md").is_file()
        assert (BUILTIN_SKILLS_DIR / "rag-research" / "SKILL.md").is_file()

        sc = _read_skill(BUILTIN_SKILLS_DIR / "skill-creator")
        assert sc.name == "skill-creator"
        assert len(sc.description) > 0
        assert "SKILL.md" in sc.content

        tc = _read_skill(BUILTIN_SKILLS_DIR / "task-creator")
        assert tc.name == "task-creator"
        assert len(tc.description) > 0
        assert "task_id" in tc.content

        mc = _read_skill(BUILTIN_SKILLS_DIR / "mcp-configurator")
        assert mc.name == "mcp-configurator"
        assert len(mc.description) > 0
        assert "mcp.json" in mc.content

        memc = _read_skill(BUILTIN_SKILLS_DIR / "memory-consolidator")
        assert memc.name == "memory-consolidator"
        assert len(memc.description) > 0
        assert "MEMORY.md" in memc.content

        ragr = _read_skill(BUILTIN_SKILLS_DIR / "rag-research")
        assert ragr.name == "rag-research"
        assert len(ragr.description) > 0
        assert "# ACTIVE RAG KNOWLEDGE BASE" in ragr.description
        assert "rag_search" in ragr.description
        assert "# ACTIVE RAG KNOWLEDGE BASE" in ragr.content
        assert "rag_search" in ragr.content
        assert "/agent/artifacts/rag/" in ragr.content

    def test_broken_skill_does_not_break_listing(self) -> None:
        (self.skills_dir / "broken").mkdir(parents=True)
        (self.skills_dir / "broken" / "SKILL.md").write_text("no frontmatter here", encoding="utf-8")
        (self.skills_dir / "good").mkdir()
        (self.skills_dir / "good" / "SKILL.md").write_text(
            "---\nname: good\ndescription: d\n---\nbody\n", encoding="utf-8"
        )
        names = [sid for sid, _ in self.mgr.list_all()]
        assert "good" in names
        assert "broken" not in names

    def test_builtin_skills_loading_and_override(self) -> None:
        mgr_with_builtin = SkillManager(self.skills_dir, builtin_skills_dir=BUILTIN_SKILLS_DIR)
        all_skills = dict(mgr_with_builtin.list_all())
        assert len(all_skills) == 5
        assert "rag-research" in all_skills
        builtin_skill = all_skills["skill-creator"]
        assert builtin_skill.name == "skill-creator"
        builtin_description = builtin_skill.description

        # User skill overrides built-in skill with the same spec-compliant name
        mgr_with_builtin.create(
            "skill-creator",
            description="Custom user skill creator",
            instructions="Custom instructions",
        )
        overridden = dict(mgr_with_builtin.find_matches("skill-creator"))["skill-creator"]
        assert overridden.name == "skill-creator"
        assert overridden.description == "Custom user skill creator"
        assert "Custom instructions" in overridden.content

        listed = mgr_with_builtin.list_all()
        assert len(listed) == 5
        assert [sid for sid, _ in listed].count("skill-creator") == 1
        assert dict(listed)["skill-creator"].description == "Custom user skill creator"

        # Real deepagents._list_skills on CompositeBackend mirrors SkillsMiddleware last-one-wins
        backend = CompositeBackend(
            default=FilesystemBackend(root_dir=self.skills_dir, virtual_mode=True),
            routes={
                "/system_skills/": FilesystemBackend(root_dir=BUILTIN_SKILLS_DIR, virtual_mode=True),
                "/skills/": FilesystemBackend(root_dir=self.skills_dir, virtual_mode=True),
            },
        )
        merged: dict[str, SkillMetadata] = {}
        for source_path in ("/system_skills/", "/skills/"):
            for skill_meta in _list_skills(backend, source_path):
                merged[skill_meta["name"]] = skill_meta
        assert len(merged) == 5
        assert merged["skill-creator"]["description"] == "Custom user skill creator"
        assert merged["skill-creator"]["path"] == "/skills/skill-creator/SKILL.md"

        # Deleting the user override restores the built-in skill
        mgr_with_builtin.delete("skill-creator")
        restored = dict(mgr_with_builtin.find_matches("skill-creator"))["skill-creator"]
        assert restored.name == "skill-creator"
        assert restored.description == builtin_description

    def test_delete_builtin_skill_raises(self) -> None:
        mgr_with_builtin = SkillManager(self.skills_dir, builtin_skills_dir=BUILTIN_SKILLS_DIR)
        with pytest.raises(ValueError):
            mgr_with_builtin.delete("skill-creator")

    def test_builtin_skills_dir_nonexistent_does_not_raise(self) -> None:
        nonexistent = self.skills_dir / "does_not_exist_builtin"
        mgr = SkillManager(self.skills_dir, builtin_skills_dir=nonexistent)
        skills = mgr.list_all()
        assert skills == []

    def test_symlink_skill_dir_is_skipped_and_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as external_tmp:
            external_dir = Path(external_tmp) / "outside-target"
            external_dir.mkdir()
            sentinel = external_dir / "keep.txt"
            sentinel.write_text("do not delete", encoding="utf-8")
            (external_dir / "SKILL.md").write_text(
                "---\nname: linked-skill\ndescription: External\n---\nBody\n",
                encoding="utf-8",
            )

            link = self.skills_dir / "linked-skill"
            link.symlink_to(external_dir, target_is_directory=True)

            assert self.mgr.list_all() == []
            assert self.mgr.find_matches("linked") == []

            for overwrite in (False, True):
                with pytest.raises(ValueError, match="symlink"):
                    self.mgr.create("linked-skill", description="D", instructions="I", overwrite=overwrite)

            with pytest.raises(ValueError, match="symlink"):
                self.mgr.delete("linked-skill")

            assert external_dir.is_dir()
            assert sentinel.read_text(encoding="utf-8") == "do not delete"
            assert link.is_symlink()

    def test_dangling_symlink_skill_dir_is_rejected(self) -> None:
        link = self.skills_dir / "dangling-skill"
        link.symlink_to(self.skills_dir / "does-not-exist", target_is_directory=True)

        for overwrite in (False, True):
            with pytest.raises(ValueError, match="symlink"):
                self.mgr.create("dangling-skill", description="D", instructions="I", overwrite=overwrite)

        with pytest.raises(ValueError, match="symlink"):
            self.mgr.delete("dangling-skill")
        assert link.is_symlink()

    def test_symlink_skill_md_is_skipped_and_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as external_tmp:
            external_file = Path(external_tmp) / "outside.md"
            external_file.write_text(
                "---\nname: linked-md\ndescription: External\n---\nBody\n",
                encoding="utf-8",
            )
            skill_dir = self.skills_dir / "linked-md"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").symlink_to(external_file)

            assert self.mgr.list_all() == []
            assert self.mgr.find_matches("linked") == []
            with pytest.raises(ValueError, match="symlink"):
                _read_skill(skill_dir)

        dangling_dir = self.skills_dir / "dangling-md"
        dangling_dir.mkdir()
        (dangling_dir / "SKILL.md").symlink_to(self.skills_dir / "does-not-exist.md")
        assert self.mgr.list_all() == []
        with pytest.raises(ValueError, match="symlink"):
            _read_skill(dangling_dir)


if __name__ == "__main__":
    unittest.main()
