"""Tests for internationalization (i18n) system."""

import ast
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

from ollama_agent.i18n import (
    SUPPORTED_LOCALES,
    _,
    detect_system_language,
    get_locale,
    set_locale,
)
from ollama_agent.interfaces.cli import create_argument_parser
from ollama_agent.settings import Settings, reset_config


class TestI18nDetection(unittest.TestCase):
    """Test system language detection and fallbacks."""

    def test_detect_language_from_language_env(self) -> None:
        with patch.dict(os.environ, {"LANGUAGE": "es_ES:es"}, clear=True):
            assert detect_system_language() == "es"

    def test_detect_language_from_lc_all_env(self) -> None:
        with patch.dict(os.environ, {"LC_ALL": "fr_FR.UTF-8"}, clear=True):
            assert detect_system_language() == "fr"

    def test_detect_language_from_lc_messages_env(self) -> None:
        with patch.dict(os.environ, {"LC_MESSAGES": "de_DE@euro"}, clear=True):
            assert detect_system_language() == "de"

    def test_detect_language_from_lang_env(self) -> None:
        with patch.dict(os.environ, {"LANG": "it_IT.UTF-8"}, clear=True):
            assert detect_system_language() == "it"

    def test_detect_common_languages_with_country_codes(self) -> None:
        test_cases = [
            ("pt_BR.UTF-8", "pt"),
            ("zh_CN.UTF-8", "zh"),
            ("zh_TW.UTF-8", "zh"),
            ("zh_HK", "zh"),
            ("hi_IN.UTF-8", "hi"),
            ("ja_JP.eucJP", "ja"),
            ("ru_RU.CP1251", "ru"),
            ("es_MX.UTF-8", "es"),
            ("en_US.UTF-8", "en"),
            ("en_GB", "en"),
        ]
        for env_val, expected in test_cases:
            with patch.dict(os.environ, {"LANG": env_val}, clear=True):
                assert detect_system_language() == expected, f"Failed for {env_val}"

    def test_detect_unsupported_language_fallback_to_english(self) -> None:
        test_cases = ["sv_SE", "ca_ES", "da_DK", "fi_FI", "el_GR", "he_IL", "th_TH", "vi_VN", "unknown", "C", "POSIX"]
        for env_val in test_cases:
            with (
                patch.dict(os.environ, {"LANG": env_val}, clear=True),
                patch("locale.getlocale", return_value=(None, None)),
            ):
                assert detect_system_language() == "en", f"Failed for {env_val}"

    def test_detect_empty_environment_fallback_to_english(self) -> None:
        with patch.dict(os.environ, {}, clear=True), patch("locale.getlocale", return_value=(None, None)):
            assert detect_system_language() == "en"

    def test_detect_posix_precedence_order(self) -> None:
        # LANGUAGE > LC_ALL > LC_MESSAGES > LANG
        with (
            patch.dict(
                os.environ,
                {"LANGUAGE": "fr", "LC_ALL": "es_ES.UTF-8", "LC_MESSAGES": "de_DE", "LANG": "it_IT"},
                clear=True,
            ),
            patch("locale.getlocale", return_value=("ja_JP", "UTF-8")),
        ):
            assert detect_system_language() == "fr"

        with (
            patch.dict(os.environ, {"LC_ALL": "es_ES.UTF-8", "LC_MESSAGES": "de_DE", "LANG": "it_IT"}, clear=True),
            patch("locale.getlocale", return_value=("ja_JP", "UTF-8")),
        ):
            assert detect_system_language() == "es"

        with (
            patch.dict(os.environ, {"LC_MESSAGES": "de_DE", "LANG": "it_IT"}, clear=True),
            patch("locale.getlocale", return_value=("ja_JP", "UTF-8")),
        ):
            assert detect_system_language() == "de"

        with (
            patch.dict(os.environ, {"LANG": "it_IT.UTF-8"}, clear=True),
            patch("locale.getlocale", return_value=("ja_JP", "UTF-8")),
        ):
            assert detect_system_language() == "it"

    def test_detect_posix_c_locale_stops_fallback(self) -> None:
        for c_val in ("C", "POSIX", "C.UTF-8"):
            with (
                self.subTest(lc_all=c_val),
                patch.dict(
                    os.environ,
                    {"LANGUAGE": "es", "LC_ALL": c_val, "LC_MESSAGES": "de_DE", "LANG": "fr_FR.UTF-8"},
                    clear=True,
                ),
                patch("locale.getlocale", return_value=("ja_JP", "UTF-8")),
            ):
                assert detect_system_language() == "en"

        with (
            patch.dict(os.environ, {"LANG": "C"}, clear=True),
            patch("locale.getlocale", return_value=("fr_FR", "UTF-8")),
        ):
            assert detect_system_language() == "en"

        with (
            patch.dict(os.environ, {"LC_MESSAGES": "POSIX", "LANG": "es_ES.UTF-8"}, clear=True),
            patch("locale.getlocale", return_value=("fr_FR", "UTF-8")),
        ):
            assert detect_system_language() == "en"

        # Higher-priority LC_ALL overrides LANG=C
        with (
            patch.dict(os.environ, {"LC_ALL": "es_ES.UTF-8", "LANG": "C"}, clear=True),
            patch("locale.getlocale", return_value=(None, None)),
        ):
            assert detect_system_language() == "es"

        # LANGUAGE stops at C and skips unsupported entries before supported ones
        with (
            patch.dict(os.environ, {"LANGUAGE": "C:es"}, clear=True),
            patch("locale.getlocale", return_value=("fr_FR", "UTF-8")),
        ):
            assert detect_system_language() == "en"

        with (
            patch.dict(os.environ, {"LANGUAGE": "sv:es"}, clear=True),
            patch("locale.getlocale", return_value=(None, None)),
        ):
            assert detect_system_language() == "es"

    def test_detect_unsupported_higher_priority_does_not_fall_through(self) -> None:
        cases = [
            {"LC_ALL": "sv_SE.UTF-8", "LC_MESSAGES": "de_DE.UTF-8", "LANG": "es_ES.UTF-8"},
            {"LC_MESSAGES": "sv_SE.UTF-8", "LANG": "es_ES.UTF-8"},
            {"LANG": "sv_SE.UTF-8"},
            {"LANGUAGE": "sv:fi", "LC_ALL": "es_ES.UTF-8", "LC_MESSAGES": "de_DE.UTF-8", "LANG": "fr_FR.UTF-8"},
        ]
        for env in cases:
            with (
                self.subTest(env=env),
                patch.dict(os.environ, env, clear=True),
                patch("locale.getlocale", return_value=("ja_JP", "UTF-8")),
            ):
                assert detect_system_language() == "en"


class TestI18nLocaleManagement(unittest.TestCase):
    """Test setting the active locale and translation lookups."""

    def tearDown(self) -> None:
        set_locale("en")

    def test_set_valid_locale(self) -> None:
        for loc in SUPPORTED_LOCALES:
            with self.subTest(locale=loc):
                set_locale(loc)
                assert get_locale() == loc
                if loc == "en":
                    assert _("Exit the REPL") == "Exit the REPL"
                else:
                    assert _("Exit the REPL") != "Exit the REPL"

    def test_set_locale_with_region_suffix(self) -> None:
        set_locale("es_ES.UTF-8")
        assert _("Exit the REPL") == "Salir del REPL"
        set_locale("fr-FR")
        assert _("Exit the REPL") == "Quitter le REPL"

    def test_set_unsupported_locale_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Unsupported language: unsupported_lang"):
            set_locale("unsupported_lang")

    def test_empty_locale_string_rejected(self) -> None:
        with pytest.raises(ValueError):
            set_locale("   ")

    def test_set_locale_none_and_default(self) -> None:
        with patch("ollama_agent.i18n.detect_system_language", return_value="es"):
            set_locale(None)
            assert _("Exit the REPL") == "Salir del REPL"
            set_locale()
            assert _("Exit the REPL") == "Salir del REPL"

    def test_failed_locale_load_does_not_corrupt_state(self) -> None:
        set_locale("fr")
        assert get_locale() == "fr"
        assert _("Exit the REPL") == "Quitter le REPL"
        with patch("ollama_agent.i18n.resources") as res:
            res.files.return_value.joinpath.return_value.read_text.side_effect = OSError("boom")
            with pytest.raises(OSError):
                set_locale("es")
        assert get_locale() == "fr"
        assert _("Exit the REPL") == "Quitter le REPL"

    def test_translation_lookup_fallback_and_formatting(self) -> None:
        set_locale("es")
        assert _("Manage saved tasks") == "Gestionar tareas guardadas"
        assert (
            _("Settings file must contain a YAML mapping: {path}", path="demo")
            == "El archivo de ajustes debe contener un mapeo YAML: demo"
        )
        unknown = "This is a non-registered string"
        assert _(unknown) == unknown

        set_locale("en")
        assert _("Manage saved tasks") == "Manage saved tasks"
        assert (
            _("Settings file must contain a YAML mapping: {path}", path="demo")
            == "Settings file must contain a YAML mapping: demo"
        )
        assert _(unknown) == unknown


def _extract_file_strings(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    module_constants = {
        target.id: stmt.value.value
        for stmt in tree.body
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)
        for target in stmt.targets
        if isinstance(target, ast.Name)
    }
    strings: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and node.args):
            continue
        func = node.func
        is_translate = (isinstance(func, ast.Name) and func.id == "_") or (
            isinstance(func, ast.Attribute) and func.attr == "_"
        )
        if not is_translate:
            continue
        first_arg = node.args[0]
        if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
            strings.add(first_arg.value)
        elif isinstance(first_arg, ast.Name) and first_arg.id in module_constants:
            strings.add(module_constants[first_arg.id])
    return strings


class TestCatalogCompleteness(unittest.TestCase):
    """Verify all non-English locale JSON catalogs are complete and consistent."""

    def test_all_locale_catalogs_parity(self) -> None:
        locales_dir = Path(__file__).parent.parent / "ollama_agent" / "i18n" / "locales"
        non_en_locales = [loc for loc in SUPPORTED_LOCALES if loc != "en"]
        assert not (locales_dir / "en.json").exists(), (
            "en.json should not exist as English is the default in-code language"
        )

        ref_file = locales_dir / f"{non_en_locales[0]}.json"
        assert ref_file.exists(), f"Reference file {ref_file} must exist"

        ref_data: dict[str, str] = json.loads(ref_file.read_text(encoding="utf-8"))

        placeholder_pattern = re.compile(r"\{([a-zA-Z0-9_]+)\}")

        for loc in non_en_locales:
            loc_file = locales_dir / f"{loc}.json"
            assert loc_file.exists(), f"{loc}.json must exist"

            loc_data = json.loads(loc_file.read_text(encoding="utf-8"))
            assert isinstance(loc_data, dict), f"{loc}.json must contain a JSON object"
            assert all(isinstance(v, str) for v in loc_data.values()), f"{loc}.json values must all be strings"

            # Check key parity with reference catalog (keys are original English strings)
            missing_keys = set(ref_data.keys()) - set(loc_data.keys())
            extra_keys = set(loc_data.keys()) - set(ref_data.keys())
            assert missing_keys == set(), f"{loc}.json is missing keys: {missing_keys}"
            assert extra_keys == set(), f"{loc}.json has unexpected extra keys: {extra_keys}"

            # Check placeholder consistency against original English key
            for key, loc_val in loc_data.items():
                key_placeholders = set(placeholder_pattern.findall(key))
                loc_placeholders = set(placeholder_pattern.findall(loc_val))
                assert key_placeholders == loc_placeholders, (
                    f"Placeholder mismatch in {loc}.json for key '{key}': {key_placeholders} vs {loc_placeholders}"
                )

    def test_all_codebase_strings_present_in_catalogs(self) -> None:
        pkg_dir = Path(__file__).parent.parent / "ollama_agent"
        locales_dir = pkg_dir / "i18n" / "locales"

        extracted_strings: set[str] = set()
        for py_file in pkg_dir.rglob("*.py"):
            extracted_strings.update(_extract_file_strings(py_file))

        for loc in [loc_code for loc_code in SUPPORTED_LOCALES if loc_code != "en"]:
            loc_file = locales_dir / f"{loc}.json"
            catalog = json.loads(loc_file.read_text(encoding="utf-8"))
            missing = [s for s in extracted_strings if s not in catalog]
            assert missing == [], f"{loc}.json is missing translation for in-code strings: {missing}"
            dead = [s for s in catalog if s not in extracted_strings]
            assert dead == [], f"{loc}.json contains dead/unused translation keys: {dead}"


class TestCLIAndSettingsI18n(unittest.TestCase):
    """Test CLI language argument and runtime settings integration."""

    def test_cli_parser_language_arg(self) -> None:
        parser = create_argument_parser()
        args = parser.parse_args(["--lang", "es"])
        assert args.language == "es"

        args2 = parser.parse_args(["-l", "hi"])
        assert args2.language == "hi"

        args3 = parser.parse_args(["-l", "zh"])
        assert args3.language == "zh"

    def test_settings_language_field(self) -> None:
        s = Settings()
        assert s.runtime.language == ""
        s.runtime.language = "hi"
        d = s.to_dict()
        assert d["runtime"]["language"] == "hi"

        s2 = Settings.from_dict({"runtime": {"language": "zh"}})
        assert s2.runtime.language == "zh"

    def test_reset_config_localization(self) -> None:
        set_locale("es")
        # tmp_path keeps the test from clobbering a real /tmp file.
        target = Path(str(self.enterContext(tempfile.TemporaryDirectory()))) / "dummy_settings.yaml"
        msgs = reset_config("config-file", settings_path=target)
        assert any("Reinicio:" in m or "restauró" in m for m in msgs), f"Unexpected messages: {msgs}"


if __name__ == "__main__":
    unittest.main()
