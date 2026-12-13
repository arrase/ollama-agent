from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from ollama_agent.core import extract_embedding_length, fetch_model_show_info
from ollama_agent.core.common import DEFAULT_REASONING_EFFORT
from ollama_agent.core.models import (
    OLLAMA_CHAT_TIMEOUT,
    OLLAMA_HTTP_TIMEOUT,
    REASONING_HIDE_VALUES,
    REASONING_OFF_VALUES,
    ExtendedShowResponse,
    ModelCapabilityError,
    ModelContextWindowError,
    _match_thinking_effort,
    _model_context_length,
    _parse_modelfile_param,
    _parse_num_ctx,
    _show_model,
    check_ollama_version,
    create_ollama_async_client,
    create_ollama_chat_model,
    ensure_model_supports_tools,
    get_model_capabilities,
    get_model_thinking_config,
    get_ollama_version,
    model_supports_tools,
    parse_context_window_input,
    resolve_context_window,
    resolve_model_parameters,
    resolve_ollama_reasoning,
    validate_and_normalize_effort,
    validate_reasoning_effort,
)
from ollama_agent.settings import ModelSettings, build_model_from_settings


class TestModelsLogic(unittest.IsolatedAsyncioTestCase):
    """Unit tests for model capabilities and configuration helpers."""

    def test_parse_num_ctx_valid_formats(self) -> None:
        assert _parse_num_ctx("PARAMETER num_ctx 8192") == 8192
        assert _parse_num_ctx("num_ctx 4096") == 4096
        assert _parse_num_ctx("  num_ctx   16384  ") == 16384

    def test_parse_num_ctx_invalid(self) -> None:
        assert _parse_num_ctx("") is None
        assert _parse_num_ctx("temperature 0.7") is None
        assert _parse_num_ctx("num_ctx 0") is None
        assert _parse_num_ctx("num_ctx ²") is None
        assert _parse_num_ctx("num_ctx 8192", require_prefix=True) is None
        assert _parse_num_ctx("PARAMETER num_ctx 8192", require_prefix=True) == 8192

    def test_model_context_length_extractor(self) -> None:
        info = {
            "llama.context_length": "8192",
            "general.architecture": "llama",
            "qwen.context_length": "32768",
            "unicode.context_length": "²",
            "zero.context_length": "0",
        }
        assert _model_context_length(info) == 32768

    def test_model_context_length_empty(self) -> None:
        assert _model_context_length({}) is None

    def test_extract_embedding_length(self) -> None:
        # Prefers <general.architecture>.embedding_length over larger auxiliary/vision encoder keys.
        multimodal_info = {
            "general.architecture": "gemma3",
            "gemma3.embedding_length": 768,
            "gemma3.vision.embedding_length": 1152,
            "nomic-bert.embedding_length": "1024",
            "llama.context_length": 8192,
        }
        assert extract_embedding_length(multimodal_info) == 768

        # Stringified positive int for the architecture key is also accepted.
        assert (
            extract_embedding_length(
                {
                    "general.architecture": "qwen3",
                    "qwen3.embedding_length": "1024",
                    "qwen3.vision.embedding_length": 2048,
                }
            )
            == 1024
        )

        # Falls back to max positive *.embedding_length when architecture is absent or its key is missing/invalid.
        fallback_info = {
            "general.architecture": "gemma3",
            "gemma3.embedding_length": True,
            "nomic-bert.embedding_length": "1024",
            "bert.embedding_length": 384,
            "llama.context_length": 8192,
            "bool.embedding_length": True,
            "zero.embedding_length": 0,
            "neg.embedding_length": -512,
            "float.embedding_length": 768.5,
            "unicode.embedding_length": "²",
            "bad.embedding_length": "unknown",
            "none.embedding_length": None,
        }
        assert extract_embedding_length(fallback_info) == 1024
        assert extract_embedding_length({"general.architecture": "", "bert.embedding_length": 384}) == 384
        assert extract_embedding_length({"general.architecture": 123, "bert.embedding_length": 384}) == 384
        assert extract_embedding_length({"bert.embedding_length": 384}) == 384
        assert extract_embedding_length({}) is None
        assert extract_embedding_length({"llama.context_length": 8192, "bad.embedding_length": True}) is None

    @patch("ollama_agent.core.models._show_model")
    async def test_fetch_model_show_info_delegates_to_show_model(self, mock_show: AsyncMock) -> None:
        expected = ExtendedShowResponse(model_info={"gemma3.embedding_length": 768}, capabilities=["embedding"])
        mock_show.return_value = expected

        result = await fetch_model_show_info("embeddinggemma-2:740m", "http://localhost:11434")
        assert result is expected
        mock_show.assert_awaited_once_with("embeddinggemma-2:740m", "http://localhost:11434")

        mock_show.side_effect = ModelCapabilityError("Failed to fetch metadata")
        with pytest.raises(ModelCapabilityError, match="Failed to fetch metadata"):
            await fetch_model_show_info("missing:latest", "http://localhost:11434")

    def test_validate_reasoning_effort(self) -> None:
        assert validate_reasoning_effort("high") == "high"
        assert validate_reasoning_effort("  HIGH  ") == "HIGH"
        assert validate_reasoning_effort("Medium") == "Medium"
        assert validate_reasoning_effort("max") == "max"
        assert validate_reasoning_effort("low") == "low"
        assert validate_reasoning_effort("default") == "default"
        effort_true = True
        effort_false = False
        assert validate_reasoning_effort(effort_true) == "true"
        assert validate_reasoning_effort(effort_false) == "false"
        with pytest.raises(ValueError):
            validate_reasoning_effort(None)
        with pytest.raises(ValueError):
            validate_reasoning_effort(123)
        with pytest.raises(ValueError):
            validate_reasoning_effort("")
        with pytest.raises(ValueError):
            validate_reasoning_effort("   ")

    def test_reasoning_effort_rejects_arbitrary_text(self) -> None:
        for invalid in ("high effort", "low; rm -rf", "a" * 33, "high/low", "eff$ort"):
            with self.subTest(effort=invalid), pytest.raises(ValueError):
                validate_reasoning_effort(invalid)

    def test_async_client_has_bounded_timeout(self) -> None:
        client = create_ollama_async_client("http://localhost:11434/")
        assert client._client.timeout == OLLAMA_HTTP_TIMEOUT

    @patch("ollama_agent.core.models._show_model")
    async def test_get_model_capabilities(self, mock_show: AsyncMock) -> None:
        mock_show.return_value = MagicMock(capabilities=["tools", "thinking"])
        caps = await get_model_capabilities("test-model", "http://localhost:11434")
        assert caps == {"tools", "thinking"}

    @patch("ollama_agent.core.models._show_model")
    async def test_get_model_capabilities_unknown_shape_raises(self, mock_show: AsyncMock) -> None:
        for bad_caps in ("tools", None, 42, {"capabilities": ["tools"]}):
            with self.subTest(caps=bad_caps):
                mock_show.return_value = MagicMock(capabilities=bad_caps)
                with pytest.raises(ModelCapabilityError):
                    await get_model_capabilities("test-model", "http://localhost:11434")

    @patch("ollama_agent.core.models.create_ollama_async_client")
    async def test_show_model_success_and_error(self, mock_client_factory: MagicMock) -> None:
        expected = ExtendedShowResponse(model_info={"llama.context_length": 4096}, capabilities=["tools"])
        mock_client = AsyncMock()
        mock_client.__aenter__.return_value = mock_client
        mock_client.__aexit__.return_value = None
        mock_client._request.return_value = expected
        mock_client_factory.return_value = mock_client

        result = await _show_model("llama3:8b", "http://localhost:11434")
        assert result is expected
        mock_client._request.assert_awaited_once_with(
            ExtendedShowResponse,
            "POST",
            "/api/show",
            json={"model": "llama3:8b"},
        )

        mock_client._request.side_effect = httpx.ConnectError("refused")
        with pytest.raises(ModelCapabilityError, match="Failed to fetch metadata"):
            await _show_model("llama3:8b", "http://localhost:11434")

    @patch("ollama_agent.core.models.get_model_capabilities")
    async def test_model_supports_tools(self, mock_caps: AsyncMock) -> None:
        mock_caps.return_value = {"tools"}
        assert await model_supports_tools("test-model", "http://localhost:11434") is True

        mock_caps.return_value = set()
        assert await model_supports_tools("test-model", "http://localhost:11434") is False

    def test_get_model_thinking_config(self) -> None:
        cfg = {"values": ["low", "high"], "default": "high"}
        assert get_model_thinking_config(ExtendedShowResponse(model_info={}, thinking=cfg)) == cfg
        assert get_model_thinking_config(MagicMock(thinking=cfg)) == cfg
        assert get_model_thinking_config(ExtendedShowResponse(model_info={}, thinking=None)) is None
        assert get_model_thinking_config(ExtendedShowResponse(model_info={})) is None
        assert get_model_thinking_config(MagicMock(thinking=None)) is None
        assert get_model_thinking_config(ExtendedShowResponse(model_info={}, thinking="not-a-dict")) is None
        assert get_model_thinking_config(None) is None

    def test_resolve_ollama_reasoning(self) -> None:
        # 1. Non-thinking model
        res_non = resolve_ollama_reasoning("llama3:8b", "high", show_info=MagicMock(thinking=None, capabilities=[]))
        assert res_non is None

        # 2. Model with API-advertised thinking levels: glm-5.3-flash:cloud
        glm_show = MagicMock(
            thinking={"values": ["low", "high", "max"], "default": "max"},
            capabilities=["tools", "thinking"],
        )
        # Exact level match
        assert resolve_ollama_reasoning("glm-5.3-flash:cloud", "max", show_info=glm_show) == "max"
        assert resolve_ollama_reasoning("glm-5.3-flash:cloud", "low", show_info=glm_show) == "low"
        # "default" uses advertised default without warnings
        with patch("ollama_agent.core.models._log.warning") as mock_warn:
            assert resolve_ollama_reasoning("glm-5.3-flash:cloud", "default", show_info=glm_show) == "max"
            assert (
                resolve_ollama_reasoning("glm-5.3-flash:cloud", DEFAULT_REASONING_EFFORT, show_info=glm_show) == "max"
            )
            mock_warn.assert_not_called()

        # Activation coercion on string levels (no booleans in values):
        # true/1/enabled/on returns default without warnings
        for activate_val in ("true", "1", "enabled", "on"):
            with patch("ollama_agent.core.models._log.warning") as mock_warn:
                assert resolve_ollama_reasoning("glm-5.3-flash:cloud", activate_val, show_info=glm_show) == "max"
                mock_warn.assert_not_called()

        # Model with values=None or empty values: default uses advertised default, non-default falls back cleanly
        for empty_vals in (None, []):
            null_values_show = MagicMock(
                thinking={"values": empty_vals, "default": "low"},
                capabilities=["tools", "thinking"],
            )
            assert resolve_ollama_reasoning("null-val-model", "default", show_info=null_values_show) == "low"
            with patch("ollama_agent.core.models._log.warning") as mock_warn:
                assert resolve_ollama_reasoning("null-val-model", "high", show_info=null_values_show) == "high"
                assert resolve_ollama_reasoning("null-val-model", "false", show_info=null_values_show) is False
                mock_warn.assert_not_called()

        # Thinking-only model: attempting "false" or "disabled" warns and falls back to default
        with patch("ollama_agent.core.models._log.warning") as mock_warn:
            res_glm_dis = resolve_ollama_reasoning("glm-5.3-flash:cloud", "false", show_info=glm_show)
            assert res_glm_dis == "max"
            mock_warn.assert_called_once()
            assert "thinking-only" in mock_warn.call_args[0][0]

        with patch("ollama_agent.core.models._log.warning") as mock_warn:
            res_glm_disabled = resolve_ollama_reasoning("glm-5.3-flash:cloud", "disabled", show_info=glm_show)
            assert res_glm_disabled == "max"
            mock_warn.assert_called_once()
            assert "thinking-only" in mock_warn.call_args[0][0]

        # Unsupported level warns and falls back to default
        with patch("ollama_agent.core.models._log.warning") as mock_warn:
            res_glm_unsupp = resolve_ollama_reasoning("glm-5.3-flash:cloud", "medium", show_info=glm_show)
            assert res_glm_unsupp == "max"
            mock_warn.assert_called_once()
            assert "Allowed values" in mock_warn.call_args[0][0]

    def test_resolve_ollama_reasoning_variants(self) -> None:
        # 3. Model with [False, 'low', 'medium', 'xhigh']: qwen3.8:27b
        qwen_show = MagicMock(
            thinking={"values": [False, "low", "medium", "xhigh"], "default": "medium"},
            capabilities=["tools", "thinking"],
        )
        assert resolve_ollama_reasoning("qwen3.8:27b", "xhigh", show_info=qwen_show) == "xhigh"
        assert resolve_ollama_reasoning("qwen3.8:27b", "medium", show_info=qwen_show) == "medium"
        assert resolve_ollama_reasoning("qwen3.8:27b", "false", show_info=qwen_show) is False
        assert resolve_ollama_reasoning("qwen3.8:27b", "disabled", show_info=qwen_show) is False
        assert resolve_ollama_reasoning("qwen3.8:27b", "default", show_info=qwen_show) == "medium"

        # 4. Boolean model: gemma4 with [False, True]
        gemma_show = MagicMock(
            thinking={"values": [False, True], "default": True},
            capabilities=["tools", "thinking"],
        )
        assert resolve_ollama_reasoning("gemma4", "false", show_info=gemma_show) is False
        assert resolve_ollama_reasoning("gemma4", "disabled", show_info=gemma_show) is False
        assert resolve_ollama_reasoning("gemma4", "true", show_info=gemma_show) is True
        assert resolve_ollama_reasoning("gemma4", "default", show_info=gemma_show) is True

        # 5. Model with default=False and string levels: "on"/"true" picks first enabling level, not False
        opt_in_cfg = {"values": [False, "low", "medium", "high"], "default": False}
        matched, resolved_val, warn_msg = _match_thinking_effort("on", opt_in_cfg, "opt-in-model")
        assert matched is True
        assert resolved_val == "low"
        assert warn_msg is None

        opt_in_show = MagicMock(thinking=opt_in_cfg, capabilities=["tools", "thinking"])
        assert resolve_ollama_reasoning("opt-in-model", "true", show_info=opt_in_show) == "low"

        # Model with default=None and string levels picks first enabled value
        none_default_cfg = {"values": [False, "low"], "default": None}
        matched_nd, resolved_nd, warn_nd = _match_thinking_effort("on", none_default_cfg, "none-default-model")
        assert (matched_nd, resolved_nd, warn_nd) == (True, "low", None)

        # Model with no enabled thinking values rejects "on"/"true"
        disabled_only_cfg = {"values": [False], "default": False}
        matched_off, resolved_off, warn_off = _match_thinking_effort("on", disabled_only_cfg, "disabled-only")
        assert matched_off is False
        assert resolved_off is False
        assert warn_off is not None
        assert "Allowed values" in warn_off

        # 6. Legacy/custom model without thinking dict, but "thinking" capability
        legacy_show = MagicMock(thinking=None, capabilities=["thinking"])
        assert resolve_ollama_reasoning("custom-model", "high", show_info=legacy_show) == "high"
        assert resolve_ollama_reasoning("custom-model", "false", show_info=legacy_show) is False
        assert resolve_ollama_reasoning("custom-model", "disabled", show_info=legacy_show) is False
        assert resolve_ollama_reasoning("custom-model", "default", show_info=legacy_show) is True

    def test_validate_and_normalize_effort_rejects_invalid_tokens_and_unenableable_on(self) -> None:
        val, msg = validate_and_normalize_effort("high effort; rm -rf", None, "model")
        assert val is None
        assert msg is not None
        assert "Invalid reasoning effort" in msg

        val_empty, msg_empty = validate_and_normalize_effort("   ", None, "model")
        assert val_empty is None
        assert msg_empty is not None
        assert "cannot be empty" in msg_empty

        val_on, msg_on = validate_and_normalize_effort("on", {"values": [False], "default": False}, "disabled-only")
        assert val_on is None
        assert msg_on is not None
        assert "Allowed values" in msg_on

    @patch("ollama_agent.core.models.model_supports_tools")
    async def test_ensure_model_supports_tools_raises(self, mock_supports: AsyncMock) -> None:
        mock_supports.return_value = False
        with pytest.raises(ModelCapabilityError):
            await ensure_model_supports_tools("test-model", "http://localhost:11434")

    def test_resolve_context_window_explicit_value(self) -> None:
        resolved = resolve_context_window("test-model", 4096, show_info=MagicMock())
        assert resolved == 4096

    def test_resolve_context_window_string_int(self) -> None:
        resolved = resolve_context_window("test-model", "16384", show_info=MagicMock())
        assert resolved == 16384

    def test_resolve_context_window_invalid_explicit_value_raises(self) -> None:
        show_info = MagicMock()
        for invalid in (0, -10, True, False, "invalid", "²", "0"):
            with self.subTest(value=invalid), pytest.raises(ModelContextWindowError):
                resolve_context_window("test-model", invalid, show_info=show_info)

    def test_parse_context_window_input_rejects_booleans_and_unicode_digits(self) -> None:
        assert parse_context_window_input("MAX") == "max"
        assert parse_context_window_input("4096") == 4096
        for bad in (True, False, 0, -1, "²", "³", "0", "invalid"):
            with self.subTest(value=bad), pytest.raises(ModelContextWindowError):
                parse_context_window_input(bad)

    def test_resolve_context_window_max(self) -> None:
        show_info = ExtendedShowResponse.model_validate(
            {
                "model_info": {"llama.context_length": 131072},
                "parameters": "",
                "modelfile": "",
            }
        )
        resolved = resolve_context_window("llama3.3:70b", "max", show_info=show_info)
        assert resolved == 131072

        # Case-insensitive
        resolved_upper = resolve_context_window("llama3.3:70b", "MAX", show_info=show_info)
        assert resolved_upper == 131072

        # Ollama SDK modelinfo attribute format (without underscore)
        sdk_show = ExtendedShowResponse(
            model_info={"gemma4.context_length": 262144},
            parameters="",
            modelfile="",
        )
        resolved_sdk = resolve_context_window("gemma4:26b-a4b-it-qat", "max", show_info=sdk_show)
        assert resolved_sdk == 262144

    def test_resolve_context_window_max_modelfile_fallback(self) -> None:
        show_info = ExtendedShowResponse(
            model_info={},
            parameters="PARAMETER num_ctx 32768",
            modelfile="",
        )
        resolved = resolve_context_window("custom-model", "max", show_info=show_info)
        assert resolved == 32768

    def test_resolve_context_window_max_unresolved_raises(self) -> None:
        show_info = ExtendedShowResponse(
            model_info={},
            parameters="",
            modelfile="",
        )
        with pytest.raises(ModelContextWindowError):
            resolve_context_window("unknown-model", "max", show_info=show_info)

    @patch("ollama_agent.core.models._show_model")
    @patch("ollama_agent.core.models.resolve_context_window", MagicMock(return_value=8192))
    @patch("ollama_agent.core.models.resolve_ollama_reasoning", MagicMock(return_value=True))
    async def test_create_ollama_chat_model(self, mock_show: AsyncMock) -> None:
        mock_show.return_value = MagicMock(parameters="", modelfile="")
        model = await create_ollama_chat_model(
            model="gemma4:26b",
            base_url="http://localhost:11434",
            context_window=8192,
            reasoning_effort="high",
            temperature=0.7,
            top_p=0.95,
            top_k=50,
            min_p=0.05,
            presence_penalty=0.5,
            repeat_penalty=1.2,
        )
        assert model is not None
        assert model.model == "gemma4:26b"
        assert model.temperature == 0.7
        assert model.top_p == 0.95
        assert model.top_k == 50
        assert model.repeat_penalty == 1.2
        assert model.min_p == 0.05
        assert model.presence_penalty == 0.5
        assert model._async_client._client.timeout == OLLAMA_CHAT_TIMEOUT
        assert model._client._client.timeout == OLLAMA_CHAT_TIMEOUT

        params = model._chat_params([])
        options = params["options"]
        assert options["temperature"] == 0.7
        assert options["top_p"] == 0.95
        assert options["top_k"] == 50
        assert options["repeat_penalty"] == 1.2
        assert options["min_p"] == 0.05
        assert options["presence_penalty"] == 0.5

        await model.aclose()
        assert model._async_client._client.is_closed
        assert model._client._client.is_closed

    async def test_ollama_chat_model_aclose_closes_sync_client_on_async_error(self) -> None:
        show_info = ExtendedShowResponse(model_info={"llama.context_length": 4096}, capabilities=["tools"])
        model = await create_ollama_chat_model(
            model="llama3:8b",
            base_url="http://localhost:11434",
            context_window=4096,
            reasoning_effort="default",
            show_info=show_info,
        )
        with (
            patch.object(model._async_client, "close", AsyncMock(side_effect=RuntimeError("async close failed"))),
            pytest.raises(RuntimeError, match="async close failed"),
        ):
            await model.aclose()
        assert model._client._client.is_closed
        await model._async_client.close()

    def test_parse_modelfile_param(self) -> None:
        text = "PARAMETER temperature \"0.65\"\nPARAMETER top_p '0.85'\nPARAMETER top_k 30\nrepeat_penalty 1.15"
        assert _parse_modelfile_param(text, "temperature") == "0.65"
        assert _parse_modelfile_param(text, "top_p") == "0.85"
        assert _parse_modelfile_param(text, "top_k") == "30"
        assert _parse_modelfile_param(text, "repeat_penalty") == "1.15"
        assert _parse_modelfile_param(text, "repeat_penalty", require_prefix=True) is None
        assert _parse_modelfile_param(text, "min_p") is None
        assert _parse_modelfile_param("", "temperature") is None

    def test_modelfile_uses_last_parameter_directive_and_ignores_bare_system_text(self) -> None:
        modelfile = (
            'FROM llama3\nSYSTEM """\ntemperature 9.9\nnum_ctx 1024\n"""\n'
            "PARAMETER temperature 0.8\nPARAMETER temperature 0.25\n"
            "PARAMETER num_ctx 4096\nPARAMETER num_ctx 16384\n"
        )
        show_info = ExtendedShowResponse(model_info={}, parameters="", modelfile=modelfile)
        resolved = resolve_model_parameters(show_info=show_info)
        assert resolved["temperature"] == (0.25, "modelfile")
        assert resolve_context_window("custom", "max", show_info=show_info) == 16384

        # A bare line in Modelfile without PARAMETER must be ignored completely
        bare_only = ExtendedShowResponse(model_info={}, parameters="", modelfile='SYSTEM """\ntemperature 0.9\n"""')
        assert resolve_model_parameters(show_info=bare_only) == {}

    def test_resolve_model_parameters_precedence(self) -> None:
        show_info = MagicMock(
            parameters="temperature 0.65\ntop_p 0.85\nrepetition_penalty 1.25",
            modelfile=None,
        )

        # 1. User overrides temperature; top_p and repeat_penalty resolve from metadata; unconfigured omitted
        with patch("ollama_agent.core.models._log.warning") as mock_warn:
            resolved = resolve_model_parameters(
                temperature=0.3,
                top_p=None,
                top_k=None,
                min_p=None,
                presence_penalty=None,
                repeat_penalty=None,
                show_info=show_info,
            )

        # User value
        assert resolved["temperature"] == (0.3, "user")
        # Modelfile values
        assert resolved["top_p"] == (0.85, "modelfile")
        assert resolved["repeat_penalty"] == (1.25, "modelfile")
        # Unset values should not be present in resolved
        assert "top_k" not in resolved
        assert "min_p" not in resolved
        assert "presence_penalty" not in resolved
        mock_warn.assert_not_called()

    def test_resolve_model_parameters_invalid_value_warns(self) -> None:
        show_info = MagicMock(
            parameters="temperature not-a-number",
            modelfile="",
        )

        with patch("ollama_agent.core.models._log.warning") as mock_warn:
            resolved = resolve_model_parameters(show_info=show_info)

        assert "temperature" not in resolved
        mock_warn.assert_called_once()
        assert "not-a-number" in mock_warn.call_args[0][0]
        assert "temperature" in mock_warn.call_args[0][0]

    @patch("ollama_agent.core.models._show_model")
    @patch("ollama_agent.core.models.resolve_context_window", MagicMock(return_value=4096))
    @patch("ollama_agent.core.models.resolve_ollama_reasoning", MagicMock(return_value=None))
    async def test_create_ollama_chat_model_resolves_defaults(self, mock_show: AsyncMock) -> None:
        mock_show.return_value = MagicMock(
            parameters="",
            modelfile="",
            capabilities=["tools"],
        )
        model = await create_ollama_chat_model(
            model="default-model",
            base_url="http://localhost:11434",
            context_window=4096,
            reasoning_effort="disabled",
        )
        assert model.temperature is None
        assert model.top_p is None
        assert model.top_k is None
        assert model.min_p is None
        assert model.presence_penalty is None
        assert model.repeat_penalty is None
        assert model.effective_params == {}

    @patch("ollama_agent.core.models._show_model")
    async def test_build_model_from_settings_and_show_info_reuse(self, mock_show: AsyncMock) -> None:
        show_info = ExtendedShowResponse(
            model_info={"llama.context_length": 32768},
            parameters="",
            modelfile="",
            capabilities=["tools"],
        )
        ms = ModelSettings(
            name="llama3:8b",
            base_url="http://localhost:11434",
            context_window=8192,
            reasoning_effort="default",
            temperature=0.4,
            top_p=0.9,
            top_k=40,
            min_p=0.1,
            presence_penalty=0.2,
            repeat_penalty=1.1,
        )
        model = await build_model_from_settings(
            ms,
            name="override:latest",
            context_window="max",
            show_info=show_info,
        )
        mock_show.assert_not_awaited()
        assert model.model == "override:latest"
        assert model.num_ctx == 32768
        assert model.temperature == 0.4
        assert model.top_p == 0.9
        assert model.top_k == 40
        assert model.min_p == 0.1
        assert model.presence_penalty == 0.2
        assert model.repeat_penalty == 1.1

    @patch("httpx.get")
    def test_get_ollama_version_success(self, mock_get: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {"version": "0.34.3"}
        mock_get.return_value = mock_response

        version = get_ollama_version("http://localhost:11434")
        assert version == "0.34.3"
        mock_get.assert_called_once_with("http://localhost:11434/api/version", timeout=5.0)

    @patch("httpx.get")
    def test_get_ollama_version_rejects_body_without_version(self, mock_get: MagicMock) -> None:
        for bad_body in ({}, {"version": ""}, {"version": None}, ["not-a-dict"]):
            with self.subTest(body=bad_body):
                mock_response = MagicMock()
                mock_response.json.return_value = bad_body
                mock_get.return_value = mock_response
                with pytest.raises(ModelCapabilityError, match="missing 'version' field"):
                    get_ollama_version("http://localhost:11434")

    @patch("httpx.get")
    def test_get_ollama_version_connect_error(self, mock_get: MagicMock) -> None:
        mock_get.side_effect = httpx.ConnectError("Connection refused")
        with pytest.raises(ModelCapabilityError) as cm:
            get_ollama_version("http://localhost:11434")
        assert "Could not connect to Ollama" in str(cm.value)

    @patch("httpx.get")
    def test_get_ollama_version_http_error(self, mock_get: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "500 Internal Server Error", request=MagicMock(), response=mock_response
        )
        mock_get.return_value = mock_response

        with pytest.raises(ModelCapabilityError) as cm:
            get_ollama_version("http://localhost:11434")
        assert "Could not connect to Ollama" in str(cm.value)

    def test_get_ollama_version_invalid_url_raises_capability_error(self) -> None:
        with pytest.raises(ModelCapabilityError, match="Could not connect to Ollama"):
            get_ollama_version("http://[invalid-host")

    @patch("ollama_agent.core.models.get_ollama_version", return_value="0.34.3")
    def test_check_ollama_version_equal(self, mock_get_ver: MagicMock) -> None:
        version = check_ollama_version("http://localhost:11434")
        assert version == "0.34.3"
        mock_get_ver.assert_called_once_with("http://localhost:11434")

    @patch("ollama_agent.core.models.get_ollama_version", return_value="0.35.0")
    def test_check_ollama_version_higher(self, mock_get_ver: MagicMock) -> None:
        del mock_get_ver
        version = check_ollama_version("http://localhost:11434")
        assert version == "0.35.0"

    def test_check_ollama_version_lower_raises(self) -> None:
        for old_version in ("0.34.2", "0.10.0"):
            with (
                self.subTest(version=old_version),
                patch("ollama_agent.core.models.get_ollama_version", return_value=old_version),
                pytest.raises(ModelCapabilityError) as cm,
            ):
                check_ollama_version("http://localhost:11434")
            assert old_version in str(cm.value)
            assert "0.34.3" in str(cm.value)

    def test_check_ollama_version_invalid_string_raises_capability_error(self) -> None:
        for bad_version in ("dev-build", "not-a-version"):
            with (
                self.subTest(version=bad_version),
                patch("ollama_agent.core.models.get_ollama_version", return_value=bad_version),
                pytest.raises(ModelCapabilityError, match="Invalid Ollama version"),
            ):
                check_ollama_version("http://localhost:11434")

    def test_resolve_ollama_reasoning_hide_keeps_thinking_enabled(self) -> None:
        assert "hide" not in REASONING_OFF_VALUES
        assert "hide" in REASONING_HIDE_VALUES

        qwen_show = MagicMock(
            thinking={"values": [False, "low", "medium", "xhigh"], "default": "medium"},
            capabilities=["tools", "thinking"],
        )
        with patch("ollama_agent.core.models._log.warning") as mock_warn:
            res = resolve_ollama_reasoning("qwen3.8:27b", "hide", show_info=qwen_show)
            assert res == "medium"
            mock_warn.assert_not_called()

        legacy_show = MagicMock(thinking=None, capabilities=["thinking"])
        with patch("ollama_agent.core.models._log.warning") as mock_warn:
            res_legacy = resolve_ollama_reasoning("custom-model", "hide", show_info=legacy_show)
            assert res_legacy is True
            mock_warn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
