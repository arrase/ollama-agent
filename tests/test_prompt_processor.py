from __future__ import annotations

import base64
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from ollama_agent.core.prompt_processor import (
    ContextLimitExceededError,
    PromptProcessingError,
    classify_multimodal_file,
    process_prompt_mentions,
    read_binary_file_b64,
    read_file_content,
)


class TestPromptProcessor(unittest.TestCase):
    """Unit tests for @-mention parsing and file resolution logic."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_get_file_type_and_multimodal_classification(self) -> None:
        assert classify_multimodal_file(Path("photo.png")) == "image"
        assert classify_multimodal_file(Path("photo.webp")) == "image"
        assert classify_multimodal_file(Path("video.mp4")) is None
        assert classify_multimodal_file(Path("audio.wav")) is None
        assert classify_multimodal_file(Path("doc.pdf")) is None
        assert classify_multimodal_file(Path("script.py")) is None

    def test_read_file_content_binary_and_utf_boms(self) -> None:
        text_file = self.base_path / "test.txt"
        text_file.write_text("plain text content", encoding="utf-8")
        assert read_file_content(text_file) == "plain text content"

        bin_file = self.base_path / "test.bin"
        bin_file.write_bytes(b"\x00\x01\x02\x03\x00")
        with pytest.raises(PromptProcessingError, match="Cannot read binary file as text"):
            read_file_content(bin_file)

        for name, enc in (("utf16le.txt", "utf-16"), ("utf16be.txt", "utf-16-be"), ("utf32.txt", "utf-32")):
            path = self.base_path / name
            raw = "hello UTF text".encode(enc)
            if enc == "utf-16-be":
                raw = b"\xfe\xff" + raw
            path.write_bytes(raw)
            with self.subTest(encoding=enc):
                assert read_file_content(path) == "hello UTF text"

    def test_read_file_content_success(self) -> None:
        file = self.base_path / "sample.py"
        file.write_text("print('hello')", encoding="utf-8")
        assert read_file_content(file) == "print('hello')"

    def test_read_binary_file_b64(self) -> None:
        raw = b"\x89PNG\r\n\x1a\n\x00\x01\x02"
        file = self.base_path / "image.png"
        file.write_bytes(raw)
        b64 = read_binary_file_b64(file)
        assert base64.b64decode(b64) == raw

    def test_process_prompt_mentions_rejects_unsupported_media_and_empty_images(self) -> None:
        unsupported = [
            ("doc.pdf", b"%PDF-1.5 test"),
            ("slides.pptx", b"PK\x03\x04test"),
            ("track.mp3", b"ID3test"),
            ("clip.mp4", b"ftypisom"),
        ]
        for filename, payload in unsupported:
            path = self.base_path / filename
            path.write_bytes(payload)
            with self.subTest(file=filename), pytest.raises(PromptProcessingError, match="Unsupported file type"):
                process_prompt_mentions(f"Inspect @{path}", base_dir=self.base_path)

        empty_img = self.base_path / "empty.png"
        empty_img.write_bytes(b"")
        with pytest.raises(PromptProcessingError, match="File is empty"):
            process_prompt_mentions(f"Inspect @{empty_img}", base_dir=self.base_path)

        # In a directory mention, unsupported media and 0-byte images are skipped with warnings
        folder = self.base_path / "mixed_unsupported"
        folder.mkdir()
        (folder / "notes.txt").write_text("valid text", encoding="utf-8")
        (folder / "report.pdf").write_bytes(b"%PDF-1.5 test")
        (folder / "zero.png").write_bytes(b"")

        processed, attachments, warnings = process_prompt_mentions(f"Review @{folder}", base_dir=self.base_path)
        assert "valid text" in processed
        assert "%PDF-1.5" not in processed
        assert attachments == []
        assert any("Unsupported file type" in w and "report.pdf" in w for w in warnings)
        assert any("File is empty" in w and "zero.png" in w for w in warnings)

    def test_process_prompt_mentions_with_existing_file(self) -> None:
        file = self.base_path / "app.py"
        file.write_text("def run(): pass", encoding="utf-8")

        prompt = f"Check @{file} for bugs"
        processed, attachments, warnings = process_prompt_mentions(prompt)

        assert "--- Attached Context ---" in processed
        assert "def run(): pass" in processed
        assert len(attachments) == 0
        assert warnings == []

    def test_process_prompt_mentions_with_image_placeholder(self) -> None:
        image = self.base_path / "photo.png"
        image.write_bytes(b"\x89PNG\r\n\x1a\n")

        prompt = f"Describe @{image} please"
        processed, attachments, warnings = process_prompt_mentions(prompt)

        assert "--- Attached Context ---" not in processed
        assert f"[image: {image}]" in processed
        assert len(attachments) == 1
        assert attachments[0]["type"] == "image"
        assert warnings == []

    def test_process_prompt_mentions_surfaces_directory_warnings(self) -> None:
        project = self.base_path / "proj"
        project.mkdir()
        (project / "main.py").write_text("print('hi')", encoding="utf-8")
        (project / "data.bin").write_bytes(b"\x00\x01")

        prompt = f"Review @{project}"
        processed, attachments, warnings = process_prompt_mentions(prompt)

        assert "print('hi')" in processed
        assert attachments == []
        assert len(warnings) == 1
        assert "data.bin" in warnings[0]

    def test_process_prompt_mentions_with_quoted_nonexistent_file_raises(self) -> None:
        prompt = 'Inspect @"/nonexistent/path/file.py" please'
        with pytest.raises(PromptProcessingError):
            process_prompt_mentions(prompt)

    def test_process_prompt_mentions_plain_prompt_without_mentions(self) -> None:
        prompt = "Hello agent, what is 2 + 2?"
        processed, attachments, _warnings = process_prompt_mentions(prompt)
        assert processed == prompt
        assert attachments == []

    def test_process_prompt_mentions_ignores_decorators_as_literal_text(self) -> None:
        prompt = (
            "def func():\n    @staticmethod\n    @classmethod\n    @property\n"
            "    @app.route('/api')\n    @pytest.mark.asyncio\n    def helper(): pass"
        )
        processed, attachments, _warnings = process_prompt_mentions(prompt)
        assert processed == prompt
        assert attachments == []

    def test_process_prompt_mentions_with_unquoted_missing_explicit_paths_raises(self) -> None:
        for bad_mention in (
            "@./nonexistent_file.py",
            "@../missing_file.py",
            "@/nonexistent/abs/file.py",
            "@~/definitely_missing_file_xyz_12345.txt",
            "@file:///nonexistent/uri/file.py",
            '@"src/missing"',
        ):
            with self.subTest(mention=bad_mention), pytest.raises(PromptProcessingError):
                process_prompt_mentions(f"Please look at {bad_mention}", base_dir=self.base_path)

    def test_process_prompt_mentions_keeps_scoped_package_tokens_literal(self) -> None:
        prompt = "Install @types/node and inspect @org/repo for details"
        processed, attachments, warnings = process_prompt_mentions(prompt, base_dir=self.base_path)
        assert processed == prompt
        assert attachments == []
        assert warnings == []

    def test_process_prompt_mentions_wrapped_in_brackets_or_parens(self) -> None:
        src = self.base_path / "src"
        src.mkdir()
        (src / "main.py").write_text("print('ok')", encoding="utf-8")
        (src / "util.py").write_text("x = 1", encoding="utf-8")

        processed, attachments, warnings = process_prompt_mentions(
            "Review (@src/main.py) and [@src/util.py]",
            base_dir=self.base_path,
        )
        assert "print('ok')" in processed
        assert "x = 1" in processed
        assert attachments == []
        assert warnings == []

    def test_process_prompt_mentions_trailing_ellipsis_stripped(self) -> None:
        file = self.base_path / "hello.py"
        file.write_text("print('world')", encoding="utf-8")
        prompt = f"Please look at @{file}..."
        processed, _, _ = process_prompt_mentions(prompt)
        assert "print('world')" in processed

    def test_typescript_and_svg_classified_as_text(self) -> None:
        ts_file = self.base_path / "index.ts"
        ts_file.write_text("export const n: number = 1;", encoding="utf-8")
        svg_file = self.base_path / "icon.svg"
        svg_file.write_text("<svg><circle r='5'/></svg>", encoding="utf-8")

        assert classify_multimodal_file(ts_file) is None
        assert classify_multimodal_file(svg_file) is None

        ts_prompt, ts_attachments, ts_warnings = process_prompt_mentions(f"Check @{ts_file}", base_dir=self.base_path)
        assert "export const n: number = 1;" in ts_prompt
        assert ts_attachments == []
        assert ts_warnings == []

        svg_prompt, svg_attachments, svg_warnings = process_prompt_mentions(
            f"Check @{svg_file}", base_dir=self.base_path
        )
        assert "<svg><circle r='5'/></svg>" in svg_prompt
        assert svg_attachments == []
        assert svg_warnings == []

    def test_mention_expanduser_error_is_a_domain_error(self) -> None:
        with pytest.raises(PromptProcessingError, match="Cannot expand home directory"):
            process_prompt_mentions("@~nosuchuser/notes.md", allow_traversal=True)

    def test_process_prompt_mentions_with_file_uri(self) -> None:
        spaced = self.base_path / "my service.py"
        spaced.write_text("class Service: pass", encoding="utf-8")
        pct = self.base_path / "literal%20name.txt"
        pct.write_text("percent literal", encoding="utf-8")

        prompt = f"Analyze @{spaced.as_uri()} and @{pct.as_uri()}"
        processed, attachments, _warnings = process_prompt_mentions(prompt)

        assert "--- Attached Context ---" in processed
        assert "class Service: pass" in processed
        assert "percent literal" in processed
        assert len(attachments) == 0

    def test_process_prompt_mentions_rejects_malformed_file_uri(self) -> None:
        (self.base_path / "sentinel.txt").write_text("should not be read", encoding="utf-8")
        with pytest.raises(PromptProcessingError, match="File or directory not found"):
            process_prompt_mentions("Check @file://foo.txt", base_dir=self.base_path)

    def test_process_prompt_mentions_tracks_mixed_folder_total_size(self) -> None:
        folder = self.base_path / "mixed_folder"
        folder.mkdir()
        txt = folder / "doc.txt"
        txt.write_text("12345", encoding="utf-8")
        img = folder / "pic.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n")

        total = txt.stat().st_size + img.stat().st_size
        processed, attachments, warnings = process_prompt_mentions(
            f"Check @{folder}", max_total_size=total, base_dir=self.base_path
        )
        assert "12345" in processed
        assert len(attachments) == 1
        assert warnings == []

        _, _, over_warnings = process_prompt_mentions(
            f"Check @{folder}", max_total_size=total - 1, base_dir=self.base_path
        )
        assert any("Total context size limit" in w for w in over_warnings)

    def test_process_prompt_mentions_tracks_multimodal_directory_cumulative_size(self) -> None:
        folder = self.base_path / "media_folder"
        folder.mkdir()
        img = folder / "pic.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n")

        other_file = self.base_path / "extra.txt"
        other_file.write_text("extra", encoding="utf-8")

        prompt = f"Check @{folder} and @{other_file}"
        img_size = img.stat().st_size
        extra_size = other_file.stat().st_size

        with pytest.raises(ContextLimitExceededError):
            process_prompt_mentions(prompt, max_total_size=img_size + extra_size - 1)

    def test_process_prompt_mentions_allow_traversal_false_blocks_external_file(self) -> None:
        with tempfile.TemporaryDirectory() as outside_dir:
            outside_file = Path(outside_dir) / "secret.txt"
            outside_file.write_text("confidential", encoding="utf-8")

            with pytest.raises(PromptProcessingError) as ctx:
                process_prompt_mentions(
                    f"Check @{outside_file}",
                    allow_traversal=False,
                    base_dir=self.base_path,
                )
            assert "Access to path outside working directory is not allowed" in str(ctx.value)

    def test_process_prompt_mentions_allow_traversal_false_allows_internal_file(self) -> None:
        inside_file = self.base_path / "allowed.txt"
        inside_file.write_text("allowed content", encoding="utf-8")

        processed, attachments, warnings = process_prompt_mentions(
            f"Check @{inside_file}",
            allow_traversal=False,
            base_dir=self.base_path,
        )
        assert "allowed content" in processed
        assert attachments == []
        assert warnings == []

    def test_process_prompt_mentions_allow_traversal_true_allows_external_file(self) -> None:
        with tempfile.TemporaryDirectory() as outside_dir:
            outside_file = Path(outside_dir) / "external.txt"
            outside_file.write_text("external content", encoding="utf-8")

            processed, attachments, warnings = process_prompt_mentions(
                f"Check @{outside_file}",
                allow_traversal=True,
                base_dir=self.base_path,
            )
            assert "external content" in processed
            assert attachments == []
            assert warnings == []

    def test_process_prompt_mentions_allow_traversal_false_blocks_relative_traversal(self) -> None:
        with pytest.raises(PromptProcessingError) as ctx:
            process_prompt_mentions(
                'Check @"../outside_escape.txt"',
                allow_traversal=False,
                base_dir=self.base_path,
            )
        assert "Access to path outside working directory is not allowed" in str(ctx.value)

    def test_process_prompt_mentions_allow_traversal_false_default_base_dir_blocks_outside_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as outside_dir:
            outside_file = Path(outside_dir) / "host_secret.txt"
            outside_file.write_text("sensitive", encoding="utf-8")

            with pytest.raises(PromptProcessingError) as ctx:
                process_prompt_mentions(
                    f"Check @{outside_file}",
                    allow_traversal=False,
                )
            assert "Access to path outside working directory is not allowed" in str(ctx.value)

    def test_process_prompt_mentions_allow_traversal_false_blocks_tilde_expansion(self) -> None:
        with pytest.raises(PromptProcessingError) as ctx:
            process_prompt_mentions(
                'Check @"~/secret_user_file.txt"',
                allow_traversal=False,
                base_dir=self.base_path,
            )
        assert "Access to path outside working directory is not allowed" in str(ctx.value)

        with pytest.raises(PromptProcessingError) as ctx:
            process_prompt_mentions(
                "Check @~/secret_user_file.txt",
                allow_traversal=False,
                base_dir=self.base_path,
            )
        assert "Access to path outside working directory is not allowed" in str(ctx.value)

    def test_process_prompt_mentions_allow_traversal_false_blocks_symlink_pointing_outside(self) -> None:
        with tempfile.TemporaryDirectory() as outside_dir:
            outside_file = Path(outside_dir) / "outside_target.txt"
            outside_file.write_text("external secret", encoding="utf-8")
            symlink = self.base_path / "symlink_escape.txt"
            symlink.symlink_to(outside_file)

            with pytest.raises(PromptProcessingError) as ctx:
                process_prompt_mentions(
                    f"Check @{symlink}",
                    allow_traversal=False,
                    base_dir=self.base_path,
                )
            assert "Access to path outside working directory is not allowed" in str(ctx.value)

    def test_process_prompt_mentions_preserves_parent_and_current_dir_mentions(self) -> None:
        sub = self.base_path / "sub"
        sub.mkdir()
        (self.base_path / "root.txt").write_text("root file", encoding="utf-8")

        prompt = f"Check @{sub}/.. please"
        processed, _, warnings = process_prompt_mentions(prompt, base_dir=self.base_path)
        assert "root file" in processed
        assert warnings == []

        prompt_colon = f"Check @{sub}/..: please"
        processed_colon, _, _ = process_prompt_mentions(prompt_colon, base_dir=self.base_path)
        assert "root file" in processed_colon

        (sub / "subfile.txt").write_text("sub file", encoding="utf-8")
        prompt_dot = f"Check @{sub}/. please"
        processed_dot, _, _ = process_prompt_mentions(prompt_dot, base_dir=self.base_path)
        assert "sub file" in processed_dot

    def test_process_prompt_mentions_ellipsis_does_not_traverse_parent(self) -> None:
        sub = self.base_path / "sub"
        sub.mkdir()
        (self.base_path / "root.txt").write_text("root secret", encoding="utf-8")
        (sub / "child.txt").write_text("child text", encoding="utf-8")
        (sub / "file.py").write_text("print('file')", encoding="utf-8")

        # @... must not mutate into '..' and attach parent directory
        processed_dots, attachments_dots, warnings_dots = process_prompt_mentions(
            "Wait @... what?", base_dir=sub, allow_traversal=True
        )
        assert processed_dots == "Wait @... what?"
        assert attachments_dots == []
        assert warnings_dots == []

        # @sub/... must not mutate into 'sub/..' and leak root.txt
        processed_sub_dots, _, _ = process_prompt_mentions("Look at @sub/...", base_dir=self.base_path)
        assert "root secret" not in processed_sub_dots
        assert "child text" in processed_sub_dots

        # @sub/..: explicitly targets parent dir with trailing colon
        processed_colon, _, _ = process_prompt_mentions("Look at @sub/..:", base_dir=self.base_path)
        assert "root secret" in processed_colon

        # @file.py... strips trailing ellipsis cleanly
        processed_file, _, _ = process_prompt_mentions("Check @file.py...", base_dir=sub)
        assert "print('file')" in processed_file

    def test_process_prompt_mentions_wraps_single_file_and_resolve_errors(self) -> None:
        bad_file = self.base_path / "unreadable.txt"
        bad_file.write_text("content", encoding="utf-8")
        with (
            patch.object(Path, "read_text", side_effect=PermissionError("denied")),
            pytest.raises(PromptProcessingError, match="Failed to read file"),
        ):
            process_prompt_mentions(f"Read @{bad_file}", base_dir=self.base_path)

        # NUL bytes in quoted or explicit path raise PromptProcessingError; unquoted non-explicit stays literal
        with pytest.raises(PromptProcessingError, match="File or directory not found"):
            process_prompt_mentions('Check @"bad\x00name.txt"', base_dir=self.base_path)
        with pytest.raises(PromptProcessingError, match="File or directory not found"):
            process_prompt_mentions("Check @./bad\x00name.txt", base_dir=self.base_path)

        literal = "Ignore @token\x00value here"
        processed, attachments, warnings = process_prompt_mentions(literal, base_dir=self.base_path)
        assert processed == literal
        assert attachments == []
        assert warnings == []

        # OSError during Path.resolve() is wrapped into PromptProcessingError
        original_resolve = Path.resolve

        def failing_resolve(self_path: Path, *args: Any, **kwargs: Any) -> Path:
            if self_path.name == "boom.txt":
                raise OSError("broken symlink loop")
            return original_resolve(self_path, *args, **kwargs)

        with (
            patch.object(Path, "resolve", side_effect=failing_resolve, autospec=True),
            pytest.raises(PromptProcessingError, match="Failed to read file"),
        ):
            process_prompt_mentions("Check @./boom.txt", base_dir=self.base_path)

    def test_process_prompt_mentions_raises_file_too_large_before_total_size(self) -> None:
        file = self.base_path / "big.txt"
        file.write_text("x" * 500, encoding="utf-8")

        with pytest.raises(PromptProcessingError, match="File too large"):
            process_prompt_mentions(f"Read @{file}", max_file_size=100, max_total_size=200, base_dir=self.base_path)

    def test_process_prompt_mentions_attachment_concrete_mime_types(self) -> None:
        png = self.base_path / "image.png"
        png.write_bytes(b"\x89PNG test")

        _, attachments, _ = process_prompt_mentions(f"Inspect @{png}", base_dir=self.base_path)
        assert attachments[0]["mime_type"] == "image/png"

    def test_process_prompt_mentions_attachment_mime_fallback(self) -> None:
        png = self.base_path / "image.png"
        png.write_bytes(b"\x89PNG test")
        with patch("ollama_agent.core.prompt_processor.get_file_type", return_value=None):
            _, attachments, _ = process_prompt_mentions(f"Inspect @{png}", base_dir=self.base_path)
            assert attachments[0]["mime_type"] == "image/png"

    def test_process_prompt_mentions_directory_handles_unreadable_file(self) -> None:
        folder = self.base_path / "unreadable_folder"
        folder.mkdir()
        ok_file = folder / "ok.txt"
        ok_file.write_text("ok content", encoding="utf-8")
        bad_file = folder / "bad.txt"
        bad_file.write_text("bad content", encoding="utf-8")

        original_read_text = Path.read_text

        def mock_read_text(self_path: Path, *args: Any, **kwargs: Any) -> str:
            if self_path == bad_file:
                raise OSError("Simulated I/O error")
            return original_read_text(self_path, *args, **kwargs)

        with patch.object(Path, "read_text", side_effect=mock_read_text, autospec=True):
            processed, _, warnings = process_prompt_mentions(f"Inspect @{folder}", base_dir=self.base_path)
            assert "ok content" in processed
            assert "bad content" not in processed
            assert any("Simulated I/O error" in w for w in warnings)

    def test_process_prompt_mentions_skips_symlink_outside_base_dir_inside_directory(self) -> None:
        with tempfile.TemporaryDirectory() as outside_dir:
            outside_file = Path(outside_dir) / "outside_secret.txt"
            outside_file.write_text("secret data", encoding="utf-8")

            sub = self.base_path / "subdir"
            sub.mkdir()
            (sub / "local.txt").write_text("local data", encoding="utf-8")
            (sub / "escape_link.txt").symlink_to(outside_file)

            processed, attachments, warnings = process_prompt_mentions(
                f"Check @{sub}",
                allow_traversal=False,
                base_dir=self.base_path,
            )
            assert "local data" in processed
            assert "secret data" not in processed
            assert attachments == []
            assert len(warnings) == 1
            assert "Access to path outside working directory is not allowed" in warnings[0]

    def test_process_prompt_mentions_deduplicates_file_and_directory_mentions(self) -> None:
        folder = self.base_path / "dup_folder"
        folder.mkdir()
        img = folder / "pic.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n")

        processed, attachments, warnings = process_prompt_mentions(
            f"Check @{img} and @{folder}",
            max_total_size=img.stat().st_size,
            base_dir=self.base_path,
        )
        assert f"[image: {img}]" in processed
        assert len(attachments) == 1
        assert warnings == []

        processed2, attachments2, warnings2 = process_prompt_mentions(
            f"Check @{folder} and @{img}",
            max_total_size=img.stat().st_size,
            base_dir=self.base_path,
        )
        assert f"[image: {img}]" in processed2
        assert len(attachments2) == 1
        assert warnings2 == []

    def test_process_prompt_mentions_enforces_max_files_and_max_total_size(self) -> None:
        f1 = self.base_path / "a.txt"
        f2 = self.base_path / "b.txt"
        f1.write_text("12345", encoding="utf-8")
        f2.write_text("67890", encoding="utf-8")

        with pytest.raises(ContextLimitExceededError, match="max 1 files"):
            process_prompt_mentions(f"Read @{f1} and @{f2}", max_files=1, base_dir=self.base_path)

        with pytest.raises(ContextLimitExceededError, match="Total context size limit"):
            process_prompt_mentions(f"Read @{f1} and @{f2}", max_total_size=8, base_dir=self.base_path)

        folder = self.base_path / "many"
        folder.mkdir()
        for idx in range(3):
            (folder / f"f{idx}.txt").write_text("hello", encoding="utf-8")

        processed_files, _, warnings_files = process_prompt_mentions(
            f"Read @{folder}", max_files=2, base_dir=self.base_path
        )
        assert processed_files.count("<context_file ") == 2
        assert any("max 2 files" in w for w in warnings_files)

        processed_size, _, warnings_size = process_prompt_mentions(
            f"Read @{folder}", max_total_size=8, base_dir=self.base_path
        )
        assert processed_size.count("<context_file ") == 1
        assert any("Total context size limit" in w for w in warnings_size)

    def test_process_prompt_mentions_prunes_ignored_directories(self) -> None:
        project = self.base_path / "repo"
        project.mkdir()
        (project / "app.py").write_text("print('app')", encoding="utf-8")
        for ignored in (".git", ".venv", "venv", "node_modules", "__pycache__", "build", "dist"):
            d = project / ignored
            d.mkdir()
            (d / "noise.txt").write_text(f"noise in {ignored}", encoding="utf-8")

        processed, attachments, warnings = process_prompt_mentions(f"Review @{project}", base_dir=self.base_path)
        assert "print('app')" in processed
        assert "noise in" not in processed
        assert attachments == []
        assert warnings == []


if __name__ == "__main__":
    unittest.main()
