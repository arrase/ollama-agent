from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pytest

from ollama_agent.settings.paths import BUILTIN_SKILLS_DIR
from ollama_agent.skills.manager import (
    SkillManager,
    _parse_frontmatter,
    _read_skill,
)


class TestSkillsManager(unittest.TestCase):
    """Unit tests for SkillInfo and SkillManager persistence."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.skills_dir = Path(self.temp_dir.name)
        self.mgr = SkillManager(self.skills_dir, builtin_skills_dir=self.skills_dir / "_no_builtin")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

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

    def test_create_and_get_skill(self) -> None:
        created_id = self.mgr.create(
            "git-helper",
            name="Git Helper",
            description="Assists with git commands",
            instructions="Use git status before committing.",
        )
        assert created_id == "git-helper"

        loaded = self.mgr.get("git-helper")
        assert loaded is not None
        assert loaded.name == "Git Helper"
        assert loaded.description == "Assists with git commands"
        assert "Use git status" in loaded.content

    def test_create_existing_skill_without_overwrite_raises(self) -> None:
        self.mgr.create("s1", name="N1", description="D1", instructions="I1")
        with pytest.raises(FileExistsError):
            self.mgr.create("s1", name="N1", description="D1", instructions="I1", overwrite=False)

    def test_get_missing_skill_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            self.mgr.get("nonexistent-skill")

    def test_read_skill_requires_name_and_description(self) -> None:
        skill_dir = self.skills_dir / "incomplete"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("---\nname: Only Name\n---\nbody", encoding="utf-8")
        with pytest.raises(ValueError):
            _read_skill(skill_dir)

        (skill_dir / "SKILL.md").write_text("---\nname: ''\ndescription: valid\n---\nbody", encoding="utf-8")
        with pytest.raises(ValueError):
            _read_skill(skill_dir)

        (skill_dir / "SKILL.md").write_text("---\nname: valid\ndescription: '   '\n---\nbody", encoding="utf-8")
        with pytest.raises(ValueError):
            _read_skill(skill_dir)

    def test_find_matches_prefix(self) -> None:
        self.mgr.create("py", name="Python Base", description="Base tool", instructions="Run py")
        self.mgr.create("py-lint", name="Python Linter", description="Lints code", instructions="Run ruff")
        self.mgr.create("py-test", name="Python Tester", description="Runs tests", instructions="Run pytest")

        matches = self.mgr.find_matches("py")
        assert len(matches) == 3
        match_ids = [m[0] for m in matches]
        assert sorted(match_ids) == ["py", "py-lint", "py-test"]

    def test_delete_skill(self) -> None:
        self.mgr.create("temp-skill", name="T", description="D", instructions="I")
        self.mgr.delete("temp-skill")
        assert not (self.skills_dir / "temp-skill").exists()
        with pytest.raises(FileNotFoundError):
            self.mgr.delete("temp-skill")

    def test_list_all_sorted(self) -> None:
        self.mgr.create("b-skill", name="Beta Skill", description="d", instructions="i")
        self.mgr.create("a-skill", name="Alpha Skill", description="d", instructions="i")

        all_skills = self.mgr.list_all()
        assert len(all_skills) == 2
        assert all_skills[0][1].name == "Alpha Skill"
        assert all_skills[1][1].name == "Beta Skill"

    def test_get_skill_with_lowercase_filename(self) -> None:
        skill_dir = self.skills_dir / "custom-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "skill.md").write_text(
            "---\nname: Lowercase Skill\ndescription: Discovered via lowercase\n---\n# Help",
            encoding="utf-8",
        )
        loaded = self.mgr.get("custom-skill")
        assert loaded is not None
        assert loaded.name == "Lowercase Skill"

    def test_builtin_skills_present_and_valid(self) -> None:
        assert (BUILTIN_SKILLS_DIR / "skill-creator" / "SKILL.md").is_file()
        assert (BUILTIN_SKILLS_DIR / "task-creator" / "SKILL.md").is_file()
        assert (BUILTIN_SKILLS_DIR / "mcp-configurator" / "SKILL.md").is_file()
        assert (BUILTIN_SKILLS_DIR / "memory-consolidator" / "SKILL.md").is_file()

        sc = _read_skill(BUILTIN_SKILLS_DIR / "skill-creator")
        assert sc is not None
        assert sc.name == "skill-creator"
        assert len(sc.description) > 0
        assert "SKILL.md" in sc.content

        tc = _read_skill(BUILTIN_SKILLS_DIR / "task-creator")
        assert tc is not None
        assert tc.name == "task-creator"
        assert len(tc.description) > 0
        assert "task_id" in tc.content

        mc = _read_skill(BUILTIN_SKILLS_DIR / "mcp-configurator")
        assert mc is not None
        assert mc.name == "mcp-configurator"
        assert len(mc.description) > 0
        assert "mcp.json" in mc.content

        memc = _read_skill(BUILTIN_SKILLS_DIR / "memory-consolidator")
        assert memc is not None
        assert memc.name == "memory-consolidator"
        assert len(memc.description) > 0
        assert "MEMORY.md" in memc.content

    def test_broken_skill_does_not_break_listing(self) -> None:
        (self.skills_dir / "broken").mkdir(parents=True)
        (self.skills_dir / "broken" / "SKILL.md").write_text("no frontmatter here", encoding="utf-8")
        (self.skills_dir / "good").mkdir()
        (self.skills_dir / "good" / "SKILL.md").write_text(
            "---\nname: Good\ndescription: d\n---\nbody\n", encoding="utf-8"
        )
        names = [sid for sid, _ in self.mgr.list_all()]
        assert "good" in names
        assert "broken" not in names

    def test_builtin_skills_loading_and_override(self) -> None:
        mgr_with_builtin = SkillManager(self.skills_dir, builtin_skills_dir=BUILTIN_SKILLS_DIR)
        all_skills = mgr_with_builtin.list_all()
        assert len(all_skills) == 4
        assert mgr_with_builtin.get("skill-creator").name == "skill-creator"

        # User skill overrides builtin skill with same ID
        mgr_with_builtin.create(
            "skill-creator",
            name="Overridden Skill Creator",
            description="Custom",
            instructions="Custom instructions",
        )
        assert mgr_with_builtin.get("skill-creator").name == "Overridden Skill Creator"
        assert len(mgr_with_builtin.list_all()) == 4

        # Deleting the user override restores the built-in skill
        mgr_with_builtin.delete("skill-creator")
        assert mgr_with_builtin.get("skill-creator").name == "skill-creator"

    def test_delete_builtin_skill_raises(self) -> None:
        mgr_with_builtin = SkillManager(self.skills_dir, builtin_skills_dir=BUILTIN_SKILLS_DIR)
        with pytest.raises(ValueError):
            mgr_with_builtin.delete("skill-creator")

    def test_builtin_skills_dir_nonexistent_does_not_raise(self) -> None:
        nonexistent = self.skills_dir / "does_not_exist_builtin"
        mgr = SkillManager(self.skills_dir, builtin_skills_dir=nonexistent)
        skills = mgr.list_all()
        assert skills == []


if __name__ == "__main__":
    unittest.main()
