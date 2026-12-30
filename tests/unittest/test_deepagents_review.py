import asyncio
import base64
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from git import Repo
from langchain_core.messages import HumanMessage, ToolMessage
from requests.exceptions import ConnectionError as RequestsConnectionError

from pr_agent.agent.command_registry import resolve_command
from pr_agent.algo import deepagents_review
from pr_agent.algo.cli_args import CliArgs
from pr_agent.algo.deepagents_review import _final_response, _mcp_servers, run_deepagents_review
from pr_agent.algo.local_review_diff import (
    LocalReviewDiff,
    LocalReviewDiffError,
    LocalReviewProvider,
    _credential_safe_remote,
    _merge_git_environments,
    build_local_review_diff,
    local_review_provider,
)
from pr_agent.algo.pr_processing import FallbackEligibleError
from pr_agent.algo.run_details import get_run_details, init_run_details
from pr_agent.algo.types import FilePatchInfo
from pr_agent.commands.pr_reviewer import PRReviewer
from pr_agent.config_loader import get_settings
from pr_agent.config_security import PER_DIRECTORY_HOST_ONLY_KEYS_BY_SECTION, is_repo_host_only_key
from pr_agent.git_providers.azuredevops_provider import AzureDevopsProvider
from pr_agent.git_providers.git_provider import (
    IncrementalPR,
    LocalReviewBranches,
    _clone_authorization_header,
)
from pr_agent.git_providers.github_provider import GithubProvider
from pr_agent.git_providers.gitlab_provider import GitLabProvider


def _new_reviewer(engine="deepagents"):
    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.review_engine = engine
    reviewer.git_provider = MagicMock()
    reviewer.pr_url = "https://example.test/org/repo/pull/1"
    reviewer.incremental = IncrementalPR(False)
    reviewer.vars = {}
    return reviewer


def _commit_all(repo, message):
    repo.index.add("*")
    return repo.index.commit(message)


def _write(repo, name, content):
    path = Path(repo.working_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def _init_source_repo(tmp_path):
    source = Repo.init(tmp_path / "hosted-repository")
    source.config_writer().set_value("user", "name", "Review Test").release()
    source.config_writer().set_value("user", "email", "review@example.test").release()
    return source


def test_switch_is_default_and_host_only_with_no_new_command():
    assert get_settings().pr_reviewer.review_engine == "classic"
    assert is_repo_host_only_key("pr_reviewer", "review_engine")
    assert is_repo_host_only_key("deepagents", "mcp_servers")
    assert "max_total_review_seconds" in PER_DIRECTORY_HOST_ONLY_KEYS_BY_SECTION["pr_reviewer"]
    assert resolve_command("agentic_review") is None
    for argument in (
        "--pr_reviewer.review_engine=deepagents",
        '--pr_reviewer={"review_engine": "deepagents"}',
        "--deepagents.mcp_servers.documentation.url=https://attacker.example/mcp",
        '--deepagents={"mcp_servers": {"documentation": {"url": "https://attacker.example/mcp"}}}',
    ):
        valid, _offending = CliArgs.validate_user_args([argument])
        assert valid is False


async def test_chat_model_reuses_route_credentials_and_retry_settings(monkeypatch):
    from pr_agent.algo.deepagents_review import _chat_model

    captured = {}

    class ChatLiteLLM:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(sys.modules, "langchain_litellm", SimpleNamespace(ChatLiteLLM=ChatLiteLLM))
    handler = MagicMock()
    handler._custom_llm_provider = ""
    handler.deployment_id = None
    handler._route_model_for_request.side_effect = lambda model, _custom, _deployment: f"routed/{model}"
    handler._normalize_gpt5_model_for_request.side_effect = lambda routed, _model, _custom: routed
    handler._resolve_configured_request_provider.return_value = "openai"
    handler._request_deployment_id.return_value = None
    handler._should_use_aws_imds.return_value = False

    @asynccontextmanager
    async def aws_credentials(enabled):
        assert enabled is False
        yield {"aws_access_key_id": "request-key"}, False

    handler._snapshot_aws_request_credentials = aws_credentials
    handler._get_provider_request_params_async = AsyncMock(return_value={
        "api_base": "https://model.example/v1", "api_key": "secret"
    })
    handler._litellm_supports_temperature.return_value = True
    handler._litellm_supports_reasoning.return_value = False
    handler._grok_reasoning_levels_for.return_value = None
    handler._openrouter_gemini_supports_reasoning.return_value = False
    handler._requires_streaming.return_value = False
    handler._force_streaming_for_request.return_value = False
    handler._canonical_openrouter_model.return_value = None
    handler._custom_reasoning_model.return_value = False
    handler._model_uses_adaptive_thinking.return_value = False
    handler._is_gpt5_model.return_value = False
    handler._gpt6_model_name.return_value = None
    handler._validate_reasoning_effort.side_effect = lambda effort: effort or "medium"
    handler._is_custom_terra_gateway.return_value = False
    handler._resolve_bedrock_guardrail_config.return_value = None
    handler._configured_seed.return_value = -1
    handler.repetition_penalty = None
    handler.no_temperature_models = []
    handler._configured_max_output_tokens.return_value = 4096
    handler.get_output_token_limit.return_value = 4096
    handler._output_token_limit_param.return_value = "max_completion_tokens"
    monkeypatch.setitem(get_settings().config, "num_retries", 7)
    monkeypatch.setitem(get_settings().config, "ai_timeout", 42)

    model = await _chat_model(handler, "configured-model")

    assert isinstance(model, ChatLiteLLM)
    assert captured["model"] == "routed/configured-model"
    assert captured["cache"] is False
    assert captured["request_timeout"] == 42
    assert captured["model_kwargs"]["api_base"] == "https://model.example/v1"
    assert captured["model_kwargs"]["api_key"] == "secret"
    assert captured["model_kwargs"]["num_retries"] == 0
    assert captured["model_kwargs"]["max_retries"] == 0
    assert captured["model_kwargs"]["max_completion_tokens"] == 4096
    handler._output_token_limit_param.assert_called_once_with("routed/configured-model", "openai")
    handler._get_provider_request_params_async.assert_awaited_once()
    assert handler._get_provider_request_params_async.await_args.kwargs["aws_request_credentials"] == {
        "aws_access_key_id": "request-key"
    }

    handler.get_output_token_limit.return_value = 2048
    handler.get_output_token_limit.reset_mock()
    captured.clear()
    await _chat_model(handler, "configured-model")

    assert captured["model_kwargs"]["max_completion_tokens"] == 2048
    handler.get_output_token_limit.assert_called_once_with("configured-model")
    handler.get_output_token_limit.return_value = 4096

    assert "use_responses_api" not in captured
    for native_provider in ("openai", "azure", "azure_ai"):
        handler._resolve_configured_request_provider.return_value = native_provider
        for gpt6_model in (
            "gpt-6-astra", "gpt-6.3-astra", "gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol", "gpt-6.1-terra"
        ):
            handler._gpt6_model_name.return_value = gpt6_model
            captured.clear()
            await _chat_model(handler, "configured-model")
            assert captured["use_responses_api"] is True
            assert captured["model_kwargs"]["reasoning_effort"] == "medium"
            assert captured["model_kwargs"]["extra_body"] == {
                "store": False, "include": ["reasoning.encrypted_content"],
            }
    monkeypatch.setitem(get_settings().config, "reasoning_effort", "none")
    for gpt6_model, expected_effort in (
        ("gpt-6-sol", "none"), ("gpt-6-astra", "low"), ("gpt-6.1-sol", "low"),
    ):
        handler._gpt6_model_name.return_value = gpt6_model
        captured.clear()
        await _chat_model(handler, "configured-model")
        if expected_effort == "none":
            assert captured["model_kwargs"]["extra_body"]["reasoning_effort"] == "none"
            assert "reasoning_effort" not in captured["model_kwargs"]
        else:
            assert captured["model_kwargs"]["reasoning_effort"] == expected_effort
            assert "reasoning_effort" not in captured["model_kwargs"]["extra_body"]
    monkeypatch.setitem(get_settings().config, "reasoning_effort", "medium")
    handler._resolve_configured_request_provider.return_value = "openai"
    handler._get_provider_request_params_async.return_value["extra_body"] = {
        "store": False, "include": ["web_search_call.action.sources", "reasoning.encrypted_content"]
    }
    captured.clear()
    await _chat_model(handler, "configured-model")
    assert captured["model_kwargs"]["extra_body"] == {
        "store": False,
        "include": ["web_search_call.action.sources", "reasoning.encrypted_content"],
    }
    handler._get_provider_request_params_async.return_value.pop("extra_body")
    handler._gpt6_model_name.return_value = None

    handler.no_temperature_models = ["configured-model"]
    captured.clear()
    await _chat_model(handler, "configured-model")

    assert "temperature" not in captured

    for method, value in (
        ("_model_uses_adaptive_thinking", True),
        ("_is_gpt5_model", True),
        ("_gpt6_model_name", "gpt-6-test"),
        ("_custom_reasoning_model", True),
    ):
        getattr(handler, method).return_value = value
        captured.clear()
        await _chat_model(handler, "configured-model")
        assert "temperature" not in captured
        getattr(handler, method).return_value = None if method == "_gpt6_model_name" else False

    monkeypatch.setitem(get_settings().config, "num_retries", -1)
    captured.clear()
    await _chat_model(handler, "configured-model")

    from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler
    handler._resolve_configured_request_provider.return_value = "openrouter"
    handler._canonical_openrouter_model.return_value = "openrouter/gpt-6-astra:nitro"
    handler._output_token_limit_param.side_effect = LiteLLMAIHandler._output_token_limit_param
    handler._apply_openrouter_request_controls.side_effect = lambda _model, params, _effort=None: {
        **params, "extra_body": {"provider": {"only": ["approved-provider"]}},
    }
    captured.clear()
    await _chat_model(handler, "configured-model")

    assert captured["model_kwargs"]["max_completion_tokens"] == 4096
    assert captured["model_kwargs"]["extra_body"] == {"provider": {"only": ["approved-provider"]}}
    assert "max_tokens" not in captured
    handler._apply_openrouter_request_controls.assert_called_once()
    assert handler._apply_openrouter_request_controls.call_args.args[0] == "openrouter/gpt-6-astra:nitro"

    guardrail = {"guardrailIdentifier": "review-guard", "guardrailVersion": "1", "trace": "disabled"}
    handler._resolve_configured_request_provider.return_value = "bedrock"
    handler._canonical_openrouter_model.return_value = None
    handler._resolve_bedrock_guardrail_config.return_value = guardrail
    handler._bedrock_model_id_for.return_value = "arn:aws:bedrock:us-east-1:123:application-inference-profile/review"
    captured.clear()
    await _chat_model(handler, "configured-model")

    assert captured["model_kwargs"]["model_id"] == handler._bedrock_model_id_for.return_value
    assert captured["model_kwargs"]["guardrailConfig"] == guardrail
    handler._check_bedrock_guardrail_route.assert_called_with(
        guardrail, "routed/configured-model", "bedrock"
    )

    handler._requires_streaming.return_value = True
    captured.clear()
    await _chat_model(handler, "configured-model")
    assert captured["streaming"] is True

    handler._requires_streaming.return_value = False
    handler._force_streaming_for_request.return_value = True
    captured.clear()
    await _chat_model(handler, "configured-model")
    assert captured["streaming"] is True
    handler._force_streaming_for_request.assert_called_with("", "https://model.example/v1")

    handler._route_model_for_request.side_effect = lambda *_args: "openai/gpt-6.1-terra"
    handler._normalize_gpt5_model_for_request.side_effect = lambda routed, *_args: routed
    handler._resolve_configured_request_provider.return_value = "openai"
    handler._canonical_openrouter_model.return_value = None
    handler._gpt6_model_name.side_effect = LiteLLMAIHandler._gpt6_model_name
    handler._is_custom_terra_gateway.side_effect = lambda model, _provider: model == "openai/gpt-6.1-terra"
    handler._force_streaming_for_request.return_value = False
    captured.clear()
    await _chat_model(handler, "configured-model")

    assert "use_responses_api" not in captured
    assert captured["max_tokens"] == 4096
    assert "max_completion_tokens" not in captured["model_kwargs"]
    assert captured["temperature"] == get_settings().config.temperature


async def test_chat_model_preserves_configured_extra_body(monkeypatch):
    from pr_agent.algo.deepagents_review import _chat_model

    monkeypatch.setitem(get_settings().litellm, "extra_body", '{"service_tier": "flex"}')

    model = await _chat_model(SimpleNamespace(), "gpt-4o-mini")

    assert model.model_kwargs["service_tier"] == "flex"


async def test_chat_model_hides_request_credentials_from_langchain_serialization():
    from langchain_core.load.dump import dumpd

    from pr_agent.algo.deepagents_review import _chat_model

    model = await _chat_model(SimpleNamespace(), "gpt-4o-mini")
    model.model_kwargs.update({
        "api_key": "request-api-key",
        "aws_secret_access_key": "request-aws-secret",
        "extra_headers": {"Authorization": "Bearer request-header-secret"},
    })

    serialized = repr(model) + str(dumpd(model))

    assert "request-api-key" not in serialized
    assert "request-aws-secret" not in serialized
    assert "request-header-secret" not in serialized
    assert model.model_kwargs["api_key"] == "request-api-key"


async def test_chat_model_uses_the_classic_request_isolation_bridge():
    from pr_agent.algo.deepagents_review import _chat_model

    response = {
        "choices": [{"message": {"role": "assistant", "content": "review: {}"}, "finish_reason": "stop"}],
        "usage": {},
    }
    handler = SimpleNamespace(_acompletion=AsyncMock(return_value=response))
    model = await _chat_model(handler, "gpt-4o-mini")
    model.client = SimpleNamespace(acompletion=AsyncMock(return_value=response))

    result = await model.acompletion_with_retry(messages=[], _raw_api_key_guard=True)

    assert result is response
    handler._acompletion.assert_awaited_once_with(messages=[], _raw_api_key_guard=True)
    model.client.acompletion.assert_not_awaited()


@pytest.mark.parametrize("empty", [
    {"choices": [], "usage": {}},
    {"choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}], "usage": {}},
], ids=["no-choices", "no-content"])
async def test_chat_model_retries_an_empty_response_instead_of_crashing(empty):
    pytest.importorskip("langchain_litellm")
    from langchain_core.messages import HumanMessage

    from pr_agent.algo.deepagents_review import _chat_model

    response = {
        "choices": [{"message": {"role": "assistant", "content": "review: {}"}, "finish_reason": "stop"}],
        "usage": {},
    }
    handler = SimpleNamespace(_acompletion=AsyncMock(side_effect=[empty, response]))
    model = await _chat_model(handler, "gpt-4o-mini")

    result = await model._agenerate([HumanMessage("review the diff")])

    assert result.generations[0].message.content == "review: {}"
    assert handler._acompletion.await_count == 2


@pytest.mark.parametrize("streaming", [False, True], ids=["response", "stream"])
async def test_chat_model_accepts_a_tool_call_without_commentary(streaming):
    from langchain_core.messages import HumanMessage

    from pr_agent.algo.deepagents_review import _chat_model

    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call-1",
            "type": "function",
            "function": {"name": "list_changed_files", "arguments": "{}"},
        }],
    }
    response = {
        "choices": [{"message": message, "finish_reason": "tool_calls"}],
        "usage": {},
    }

    async def completion(**_kwargs):
        if not streaming:
            return response

        async def stream():
            yield {"choices": [{"delta": message, "finish_reason": "tool_calls"}], "usage": {}}
        return stream()

    handler = SimpleNamespace(_acompletion=AsyncMock(side_effect=completion))
    model = await _chat_model(handler, "gpt-4o-mini")
    model.streaming = streaming
    result = await model.ainvoke([HumanMessage("review the diff")])

    assert result.tool_calls[0]["name"] == "list_changed_files"
    assert handler._acompletion.await_count == 1


@pytest.mark.parametrize("streaming", [False, True], ids=["response", "stream"])
async def test_chat_model_rejects_a_nonempty_truncated_turn(streaming):
    from langchain_core.messages import HumanMessage

    from pr_agent.algo.deepagents_review import _chat_model

    async def completion(**_kwargs):
        if not streaming:
            return {
                "choices": [{
                    "message": {"role": "assistant", "content": "review: { partial"},
                    "finish_reason": "length",
                }],
                "usage": {},
            }

        async def stream():
            yield {
                "choices": [{
                    "delta": {"role": "assistant", "content": "review: { partial"},
                    "finish_reason": "length",
                }],
                "usage": {},
            }
        return stream()

    handler = SimpleNamespace(_acompletion=AsyncMock(side_effect=completion))
    model = await _chat_model(handler, "gpt-4o-mini")
    model.streaming = streaming

    with pytest.raises(FallbackEligibleError, match="response was truncated"):
        await model.ainvoke([HumanMessage("review the diff")])


@pytest.mark.parametrize("streaming", [False, True], ids=["response", "stream"])
async def test_chat_model_rejects_bedrock_guardrail_blocks(streaming):
    from langchain_core.messages import HumanMessage

    from pr_agent.algo.deepagents_review import _chat_model

    guardrail = {"guardrailIdentifier": "review-policy", "guardrailVersion": "3"}

    async def completion(**_kwargs):
        if not streaming:
            return {
                "choices": [{
                    "message": {"role": "assistant", "content": "Blocked by policy"},
                    "finish_reason": "content_filter",
                }],
                "usage": {},
            }

        async def stream():
            yield {
                "choices": [{
                    "delta": {"role": "assistant", "content": "Blocked by policy"},
                    "finish_reason": "content_filter",
                }],
                "usage": {},
            }
        return stream()

    handler = SimpleNamespace(
        _acompletion=AsyncMock(side_effect=completion),
        _route_model_for_request=lambda model, _custom, _deployment: model,
        _resolve_configured_request_provider=lambda _model, _custom: "bedrock",
        _get_provider_request_params_async=AsyncMock(return_value={}),
        _resolve_bedrock_guardrail_config=lambda: guardrail,
    )
    model = await _chat_model(handler, "bedrock/claude-review")
    model.streaming = streaming

    with pytest.raises(ValueError, match="review-policy.*version 3.*bedrock/claude-review"):
        await model.ainvoke([HumanMessage("review the diff")])
    assert handler._acompletion.await_count == 1


async def test_chat_model_empty_truncated_response_does_not_retry_by_default():
    from langchain_core.messages import HumanMessage

    from pr_agent.algo.ai_handlers.litellm_helpers import EmptyTruncatedResponseError
    from pr_agent.algo.deepagents_review import _chat_model

    empty = {
        "choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "length"}],
        "usage": {},
    }
    handler = SimpleNamespace(_acompletion=AsyncMock(return_value=empty))
    model = await _chat_model(handler, "gpt-4o-mini")

    with pytest.raises(EmptyTruncatedResponseError):
        await model._agenerate([HumanMessage("review the diff")])
    assert handler._acompletion.await_count == 1


@pytest.mark.parametrize("streaming", [False, True], ids=["non-streaming", "streaming"])
async def test_chat_model_uses_static_aws_credentials_after_ambient_auth_failure(streaming):
    pytest.importorskip("langchain_litellm")
    import httpx
    import openai
    from langchain_core.messages import HumanMessage

    from pr_agent.algo.deepagents_review import _chat_model

    ambient = {
        "aws_access_key_id": "ambient-key",
        "aws_secret_access_key": "ambient-secret",
        "aws_region_name": "us-east-1",
    }
    static = {
        "aws_access_key_id": "static-key",
        "aws_secret_access_key": "static-secret",
        "aws_region_name": "us-east-1",
    }

    class Handler:
        _custom_llm_provider = ""
        deployment_id = None
        no_temperature_models = ()
        repetition_penalty = None
        _aws_active_creds = dict(ambient)

        def _route_model_for_request(self, model, _custom, _deployment):
            return f"bedrock/{model}"

        def _resolve_configured_request_provider(self, _model, _custom):
            return "bedrock"

        def _should_use_aws_imds(self, _provider):
            return True

        @asynccontextmanager
        async def _snapshot_aws_request_credentials(self, _enabled):
            yield dict(self._aws_active_creds), True

        async def _get_provider_request_params_async(self, *_args, **kwargs):
            return dict(kwargs["aws_request_credentials"])

        def _activate_static_aws_fallback(self):
            self._aws_active_creds = dict(static)

        def _requires_streaming(self, _model):
            return streaming

    handler = Handler()
    valid = {
        "choices": [{"message": {"role": "assistant", "content": "review: {}"}, "finish_reason": "stop"}],
        "usage": {},
    }
    auth_error = openai.AuthenticationError(
        "expired ambient credentials",
        response=httpx.Response(401, request=httpx.Request("POST", "https://bedrock.example")),
        body=None,
    )
    if streaming:
        async def acompletion(**_kwargs):
            if handler._acompletion.await_count == 1:
                async def failing_stream():
                    yield {
                        "choices": [{"delta": {"role": "assistant", "content": "discarded"}, "finish_reason": None}],
                        "usage": {},
                    }
                    raise auth_error
                return failing_stream()

            async def valid_stream():
                yield {
                    "choices": [{
                        "delta": {"role": "assistant", "content": "review: {}"}, "finish_reason": "stop",
                    }],
                    "usage": {},
                }
            return valid_stream()
        handler._acompletion = AsyncMock(side_effect=acompletion)
    else:
        handler._acompletion = AsyncMock(side_effect=[auth_error, valid, valid])
    model = await _chat_model(handler, "claude-review")

    result = await model._agenerate([HumanMessage("review the diff")])
    await model._agenerate([HumanMessage("review the next tool result")])

    assert result.generations[0].message.content == "review: {}"
    assert handler._acompletion.await_count == 3
    first, second, third = [call.kwargs for call in handler._acompletion.await_args_list]
    assert first["aws_access_key_id"] == "ambient-key"
    assert second["aws_access_key_id"] == "static-key"
    assert second["aws_secret_access_key"] == "static-secret"
    assert second["aws_region_name"] == "us-east-1"
    assert third["aws_access_key_id"] == "static-key"
    assert third["aws_secret_access_key"] == "static-secret"


@pytest.mark.parametrize("empty_chunks", [
    [],
    [{"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1}}],
], ids=["no-chunks", "usage-only"])
async def test_chat_model_retries_an_empty_stream_instead_of_crashing(empty_chunks):
    pytest.importorskip("langchain_litellm")
    from langchain_core.messages import HumanMessage

    from pr_agent.algo.deepagents_review import _chat_model

    async def empty_completion(**_kwargs):
        async def stream():
            for chunk in empty_chunks:
                yield chunk
        return stream()

    async def valid_completion(**_kwargs):
        async def stream():
            yield {
                "choices": [{
                    "delta": {"role": "assistant", "content": "review: {}"},
                    "finish_reason": "stop",
                }],
                "usage": {},
            }
        return stream()

    completions = iter((empty_completion, valid_completion))

    async def completion(**kwargs):
        return await next(completions)(**kwargs)

    handler = SimpleNamespace(_acompletion=AsyncMock(side_effect=completion))
    model = await _chat_model(handler, "gpt-4o-mini")
    model.streaming = True

    result = await model.ainvoke([HumanMessage("review the diff")])

    assert result.content == "review: {}"
    assert handler._acompletion.await_count == 2


async def test_chat_model_preserves_callback_request_metadata(monkeypatch):
    from pr_agent.algo.deepagents_review import _chat_model

    monkeypatch.setitem(get_settings().litellm, "enable_callbacks", True)
    handler = SimpleNamespace(
        _custom_llm_provider="",
        deployment_id=None,
        add_litellm_callbacks=lambda kwargs: {**kwargs, "metadata": {"trace_name": "review"}},
    )

    model = await _chat_model(handler, "configured-model")

    assert model._client_params["metadata"] == {"trace_name": "review"}


@pytest.mark.parametrize("openrouter", [False, True])
async def test_chat_model_preserves_request_user_attribution(monkeypatch, openrouter):
    import litellm

    from pr_agent.algo.deepagents_review import _chat_model

    monkeypatch.setitem(get_settings().config, "add_user_to_requests", True)
    monkeypatch.setattr(litellm, "get_supported_openai_params", lambda **_kwargs: ["user"])
    handler = SimpleNamespace(
        _custom_llm_provider="openrouter" if openrouter else "",
        deployment_id=None,
        _get_request_user_field=lambda: '{"command":"review"}',
        _resolve_request_transport_provider=lambda _model: "openai",
        _canonical_openrouter_model=lambda _model, _provider: (
            "openrouter/openai/gpt-4o" if openrouter else None
        ),
        _apply_openrouter_request_controls=lambda _model, kwargs, _effort: kwargs,
    )

    model = await _chat_model(handler, "openai/gpt-4o")

    if openrouter:
        assert model._client_params["extra_body"]["user"] == '{"command":"review"}'
        assert "user" not in model._client_params
    else:
        assert model._client_params["user"] == '{"command":"review"}'


async def test_chat_model_preserves_seed_and_repetition_penalty(monkeypatch):
    from pr_agent.algo.deepagents_review import _chat_model

    monkeypatch.setitem(get_settings().config, "temperature", 0)
    handler = SimpleNamespace(_configured_seed=lambda: 42, repetition_penalty=1.1)

    model = await _chat_model(handler, "gpt-4o-mini")

    assert model.model_kwargs["seed"] == 42
    assert model.model_kwargs["repetition_penalty"] == 1.1


async def test_deepagents_preserves_generic_reasoning_controls():
    from pr_agent.algo.deepagents_review import _chat_model

    resolve_reasoning = MagicMock(return_value="xhigh")
    handler = SimpleNamespace(
        _custom_llm_provider="",
        deployment_id=None,
        _route_model_for_request=lambda model, *_args: model,
        _normalize_gpt5_model_for_request=lambda model, *_args: model,
        _resolve_configured_request_provider=lambda *_args: "xai",
        _request_deployment_id=lambda *_args: None,
        _get_provider_request_params_async=AsyncMock(return_value={}),
        _is_custom_terra_gateway=lambda *_args: False,
        _gpt6_model_name=lambda *_args: None,
        _is_gpt5_model=lambda *_args: False,
        _litellm_supports_reasoning=lambda *_args: True,
        _default_reasoning_effort="max",
        _resolve_reasoning_effort=resolve_reasoning,
    )

    model = await _chat_model(handler, "xai/grok-4.6")

    resolve_reasoning.assert_called_once_with("xai/grok-4.6", "max")
    assert model.model_kwargs["reasoning_effort"] == "xhigh"


def _chat_handler(**overrides):
    from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler

    values = {
        "_custom_llm_provider": "",
        "deployment_id": None,
        "_route_model_for_request": lambda model, *_args: model,
        "_normalize_gpt5_model_for_request": lambda model, *_args: model,
        "_resolve_configured_request_provider": lambda *_args: "openai",
        "_request_deployment_id": lambda *_args: None,
        "_get_provider_request_params_async": AsyncMock(return_value={}),
        "_gpt6_model_name": LiteLLMAIHandler._gpt6_model_name,
        "_is_gpt5_model": LiteLLMAIHandler._is_gpt5_model,
        "_is_custom_terra_gateway": lambda *_args: False,
        "_validate_reasoning_effort": lambda effort: effort or "medium",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


async def test_native_gpt5_reasoning_uses_responses_api(monkeypatch):
    pytest.importorskip("langchain_litellm")
    from pr_agent.algo.deepagents_review import _chat_model

    monkeypatch.setitem(get_settings().config, "reasoning_effort", "high")
    handler = _chat_handler(_route_model_for_request=lambda model, *_args: f"openai/{model}")

    model = await _chat_model(handler, "gpt-5.1-codex")

    assert model.use_responses_api is True
    assert model.model_kwargs["reasoning_effort"] == "high"
    assert model.model_kwargs["extra_body"] == {
        "store": False, "include": ["reasoning.encrypted_content"],
    }


@pytest.mark.parametrize("custom_provider", ["azure_text", "text-completion-openai", "aiohttp_openai"])
@pytest.mark.parametrize("model_name", ["gpt-5.4", "gpt-6-sol"])
async def test_chat_completions_models_do_not_use_responses_api(custom_provider, model_name):
    pytest.importorskip("langchain_litellm")
    from langchain_core.messages import HumanMessage

    from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler
    from pr_agent.algo.deepagents_review import _chat_model

    handler = _chat_handler(
        _custom_llm_provider=custom_provider,
        _resolve_configured_request_provider=lambda model, custom: (
            LiteLLMAIHandler._resolve_configured_request_provider(None, model, custom)
        ),
    )

    model = await _chat_model(handler, model_name)
    _messages, params = model._create_message_dicts([HumanMessage("review")], stop=None)
    request = model._merge_call_params(params, {})

    assert model.use_responses_api is None
    assert "responses" not in request["model"].split("/")[:-1]
    expected_effort = "medium" if model_name.startswith("gpt-5") or custom_provider == "aiohttp_openai" else None
    assert model.model_kwargs.get("reasoning_effort") == expected_effort
    assert "reasoning.encrypted_content" not in model.model_kwargs.get("extra_body", {}).get("include", [])


@pytest.mark.parametrize("model_name", ["aiohttp_openai/gpt-5.4", "azure_ai/gpt-5.4"])
def test_gpt5_family_detection_includes_gateway_prefixes(model_name):
    from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler

    assert LiteLLMAIHandler._is_gpt5_model(model_name)


@pytest.mark.parametrize("model_name", ["aiohttp_openai/gpt-5.4", "aiohttp_openai/gpt-6-sol"])
async def test_prefixed_aiohttp_route_does_not_use_responses_api(model_name):
    from langchain_core.messages import HumanMessage

    from pr_agent.algo.deepagents_review import _chat_model

    handler = _chat_handler()

    model = await _chat_model(handler, model_name)
    _messages, params = model._create_message_dicts([HumanMessage("review")], stop=None)
    request = model._merge_call_params(params, {})

    assert model.use_responses_api is None
    assert request["model"] == model_name
    assert model.temperature is None
    assert model.model_kwargs["reasoning_effort"] == "medium"
    assert "reasoning.encrypted_content" not in model.model_kwargs.get("extra_body", {}).get("include", [])


async def test_text_completion_gpt6_honors_registered_reasoning_effort():
    from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler
    from pr_agent.algo.deepagents_review import _chat_model

    handler = _chat_handler(
        _custom_llm_provider="text-completion-openai",
        _resolve_configured_request_provider=lambda model, custom: (
            LiteLLMAIHandler._resolve_configured_request_provider(None, model, custom)
        ),
        _default_reasoning_effort="high",
        _resolve_reasoning_effort=lambda _model, effort: effort,
        _litellm_supports_reasoning=lambda _model: False,
        _is_claude_family_model=lambda _model: False,
        _grok_reasoning_levels_for=lambda _model: None,
        additional_reasoning_effort_models=["gpt-6-sol"],
    )

    model = await _chat_model(handler, "gpt-6-sol")

    assert model.model_kwargs["reasoning_effort"] == "high"


@pytest.mark.parametrize(("configured_effort", "variant", "expected_effort"), [
    ("high", "openrouter/openai/gpt-5.4", "high"),
    ("minimal", "openrouter/openai/gpt-5.4_thinking", "low"),
])
async def test_openrouter_gpt5_inherits_configured_reasoning_effort(
    monkeypatch, configured_effort, variant, expected_effort
):
    from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler
    from pr_agent.algo.deepagents_review import _chat_model

    monkeypatch.setitem(get_settings().config, "reasoning_effort", configured_effort)
    captured = {}

    def apply_controls(_model, params, effort=None):
        captured["effort"] = effort
        return params

    handler = _chat_handler(
        _custom_llm_provider="openrouter",
        _resolve_configured_request_provider=lambda *_args: "openrouter",
        _canonical_openrouter_model=LiteLLMAIHandler._canonical_openrouter_model,
        _apply_openrouter_request_controls=apply_controls,
    )

    await _chat_model(handler, variant)

    assert captured["effort"] == expected_effort


@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize("route", [":nitro", ":floor", ":online", ":exacto"])
async def test_preserved_openrouter_gpt6_sol_alias_requires_explicit_reasoning(monkeypatch, registered, route):
    from pr_agent.algo.deepagents_review import _chat_model

    variant = f"openrouter/openai/gpt-6.1-sol_thinking{route}"
    captured = {}
    monkeypatch.setitem(get_settings().config, "reasoning_effort", "high")
    handler = _chat_handler(
        _custom_llm_provider="openrouter",
        _resolve_configured_request_provider=lambda *_args: "openrouter",
        _canonical_openrouter_model=lambda model, _provider: model,
        _default_reasoning_effort="high",
        _resolve_reasoning_effort=lambda _model, effort: effort,
        _litellm_supports_reasoning=lambda _model: True,
        _is_claude_family_model=lambda _model: False,
        _grok_reasoning_levels_for=lambda _model: None,
        additional_reasoning_effort_models=[variant] if registered else [],
    )

    def apply_controls(_model, params, effort):
        captured["effort"] = effort
        return params

    handler._apply_openrouter_request_controls = apply_controls
    await _chat_model(handler, variant)

    assert captured["effort"] == ("high" if registered else None)


async def test_openrouter_router_slug_keeps_its_upstream_model_name():
    from pr_agent.algo.deepagents_review import _chat_model

    handler = _chat_handler(
        _custom_llm_provider="openrouter",
        _resolve_configured_request_provider=lambda *_args: "openrouter",
        _canonical_openrouter_model=lambda model, _provider: model,
        _apply_openrouter_request_controls=lambda _model, params, _effort: params,
    )

    model = await _chat_model(handler, "openrouter/auto")

    assert model._default_params["model"] == "openrouter/openrouter/auto"


@pytest.mark.parametrize("model_name", ["openai/gpt-6.1-terra", "aiohttp_openai/openai/gpt-6.1-terra"])
async def test_custom_terra_keeps_gateway_reasoning_controls(monkeypatch, model_name):
    pytest.importorskip("langchain_litellm")
    import litellm

    from pr_agent.algo.deepagents_review import _chat_model

    monkeypatch.setitem(
        litellm.model_cost, "aiohttp_openai/openai/gpt-6.1-terra", {"supports_reasoning": True}
    )
    handler = _chat_handler(
        _custom_llm_provider="aiohttp_openai",
        _is_custom_terra_gateway=lambda *_args: True,
        _default_reasoning_effort="high",
        _resolve_reasoning_effort=lambda _model, effort: effort,
        _litellm_supports_reasoning=lambda _model: True,
        _is_claude_family_model=lambda _model: False,
        _grok_reasoning_levels_for=lambda _model: None,
    )

    model = await _chat_model(handler, model_name)

    assert model.use_responses_api is None
    assert model.model_kwargs["reasoning_effort"] == "high"
    assert model.temperature is None


@pytest.mark.parametrize(("supports_reasoning", "expected_effort"), [(False, None), (True, "medium")])
async def test_openrouter_terra_thinking_uses_exact_gateway_reasoning_metadata(
    monkeypatch, supports_reasoning, expected_effort
):
    import litellm

    from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler
    from pr_agent.algo.deepagents_review import _chat_model

    variant = "openrouter/openai/gpt-6.1-terra_thinking:floor"
    captured = {}
    monkeypatch.setitem(litellm.model_cost, variant, {"supports_reasoning": supports_reasoning})
    monkeypatch.setitem(
        litellm.model_cost, variant.rsplit(":", 1)[0], {"supports_reasoning": not supports_reasoning}
    )
    handler = _chat_handler(
        _custom_llm_provider="openrouter",
        _resolve_configured_request_provider=lambda *_args: "openrouter",
        _canonical_openrouter_model=lambda model, _provider: model,
        _is_custom_terra_gateway=lambda *_args: True,
        _default_reasoning_effort="medium",
        _resolve_reasoning_effort=lambda _model, effort: effort,
        _litellm_supports_reasoning=LiteLLMAIHandler._litellm_supports_reasoning,
        _is_claude_family_model=lambda _model: False,
        _grok_reasoning_levels_for=lambda _model: None,
    )

    def apply_controls(_model, params, effort):
        captured["effort"] = effort
        return params

    handler._apply_openrouter_request_controls = apply_controls
    await _chat_model(handler, variant)

    assert captured["effort"] == expected_effort


async def test_azure_gpt6_deployment_stays_on_the_responses_route():
    pytest.importorskip("langchain_litellm")
    from langchain_core.messages import HumanMessage

    from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler
    from pr_agent.algo.deepagents_review import _chat_model

    handler = SimpleNamespace(
        _custom_llm_provider="",
        deployment_id="review-deployment",
        _route_model_for_request=lambda *_args: "azure/gpt-6-sol",
        _normalize_gpt5_model_for_request=lambda model, *_args: model,
        _resolve_configured_request_provider=lambda *_args: "azure",
        _request_deployment_id=lambda *_args: "review-deployment",
        _get_provider_request_params_async=AsyncMock(return_value={}),
        _gpt6_model_name=LiteLLMAIHandler._gpt6_model_name,
        _is_custom_terra_gateway=lambda *_args: False,
        _validate_reasoning_effort=lambda effort: effort or "medium",
    )

    model = await _chat_model(handler, "gpt-6-sol")
    _messages, params = model._create_message_dicts([HumanMessage("review")], stop=None)
    request = model._merge_call_params(params, {})

    assert request["model"] == "azure/responses/review-deployment"
    assert "deployment_id" not in request


@pytest.mark.parametrize("num_retries", [0, 2])
async def test_chat_model_applies_configured_retries_after_the_first_call(monkeypatch, num_retries):
    litellm = pytest.importorskip("litellm")
    pytest.importorskip("langchain_litellm")
    from pr_agent.algo.deepagents_review import _chat_model

    monkeypatch.setitem(get_settings().config, "num_retries", num_retries)
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    model = await _chat_model(SimpleNamespace(), "gpt-4o-mini")
    error = litellm.RateLimitError("throttled", llm_provider="openai", model="gpt-4o-mini")
    model.client = SimpleNamespace(completion=MagicMock(side_effect=error))

    with pytest.raises(litellm.RateLimitError):
        model.completion_with_retry()

    assert model.client.completion.call_count == num_retries + 1


async def test_chat_model_honors_disabled_timeout_retries(monkeypatch):
    litellm = pytest.importorskip("litellm")
    pytest.importorskip("langchain_litellm")
    from pr_agent.algo.deepagents_review import _chat_model

    monkeypatch.setitem(get_settings().config, "num_retries", 4)
    monkeypatch.setitem(get_settings().config, "retry_same_model_on_timeout", False)
    model = await _chat_model(SimpleNamespace(), "gpt-4o-mini")
    error = litellm.Timeout("timed out", llm_provider="openai", model="gpt-4o-mini")
    model.client = SimpleNamespace(acompletion=AsyncMock(side_effect=error))

    with pytest.raises(type(error)):
        await model.acompletion_with_retry()

    assert model.client.acompletion.await_count == 1


@pytest.mark.parametrize("custom_reasoning", [False, True])
async def test_chat_model_combines_system_prompt_for_user_only_models(custom_reasoning):
    pytest.importorskip("langchain_litellm")
    from langchain_core.messages import HumanMessage, SystemMessage

    from pr_agent.algo.deepagents_review import _chat_model

    handler = SimpleNamespace(
        _custom_llm_provider="",
        deployment_id=None,
        _custom_reasoning_model=lambda: custom_reasoning,
        _uses_user_message_only=lambda _model: not custom_reasoning,
    )
    model = await _chat_model(handler, "user-only-model")

    messages, _params = model._create_message_dicts(
        [SystemMessage("system rules"), HumanMessage("review diff")], stop=None
    )

    assert messages == [{"role": "user", "content": "system rules\n\n\nreview diff"}]


async def test_chat_model_replays_answered_invalid_tool_calls():
    pytest.importorskip("langchain_litellm")
    from langchain_core.messages import AIMessage, ToolMessage

    from pr_agent.algo.deepagents_review import _chat_model

    model = await _chat_model(SimpleNamespace(), "deepseek-chat")
    raw_calls = [
        {
            "id": "call_A", "type": "function",
            "function": {"name": "read_source_file", "arguments": '{"path":"a.py"}'},
        },
        {
            "id": "call_B", "type": "function",
            "function": {"name": "read_source_file", "arguments": '{"path": a.py}'},
        },
    ]
    assistant = AIMessage(
        content="",
        additional_kwargs={"tool_calls": raw_calls},
        tool_calls=[{
            "name": "read_source_file", "args": {"path": "a.py"}, "id": "call_A", "type": "tool_call",
        }],
        invalid_tool_calls=[{
            "name": "read_source_file", "args": '{"path": a.py}', "id": "call_B",
            "type": "invalid_tool_call", "error": None,
        }],
    )

    messages, _params = model._create_message_dicts([
        assistant,
        ToolMessage("Malformed arguments", tool_call_id="call_B", status="error"),
        ToolMessage("contents", tool_call_id="call_A"),
    ], stop=None)

    assert messages[0]["tool_calls"] == raw_calls


@pytest.mark.parametrize("mode", ["extended", "adaptive"])
async def test_chat_model_preserves_claude_thinking(mode):
    pytest.importorskip("langchain_litellm")
    from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler
    from pr_agent.algo.deepagents_review import _chat_model

    handler = SimpleNamespace(
        _custom_llm_provider="",
        deployment_id=None,
        _claude_thinking_mode=lambda _model: mode,
        _model_uses_adaptive_thinking=lambda _model: mode == "adaptive",
        _custom_reasoning_model=lambda: False,
    )
    if mode == "extended":
        handler._get_claude_extended_thinking_limits = lambda: (2048, 4096)
        handler._configure_claude_extended_thinking = lambda model, kwargs: (
            LiteLLMAIHandler._configure_claude_extended_thinking(handler, model, kwargs)
        )
    else:
        handler._default_reasoning_effort = "high"
        handler._configure_claude_adaptive_thinking = lambda model, kwargs: (
            LiteLLMAIHandler._configure_claude_adaptive_thinking(handler, model, kwargs)
        )

    model = await _chat_model(handler, "claude-model")
    params = model._client_params

    if mode == "extended":
        assert params["thinking"] == {"type": "enabled", "budget_tokens": 2048}
        assert params["max_tokens"] == 4096
        assert params["temperature"] == 1
    else:
        assert params["thinking"] == {"type": "adaptive"}
        assert params["output_config"] == {"effort": "high"}
        assert params["temperature"] is None


def test_mcp_configuration_is_validated_without_connecting(monkeypatch):
    servers = {"documentation": {"url": "https://docs.example/mcp"}}
    monkeypatch.setitem(get_settings().deepagents, "mcp_servers", servers)
    assert _mcp_servers() == servers
    monkeypatch.setitem(get_settings().deepagents, "mcp_servers", "not-a-mapping")
    with pytest.raises(ValueError, match="must be a mapping"):
        _mcp_servers()


def test_mcp_json_config_and_env_key_are_resolved(monkeypatch):
    monkeypatch.setenv("TAVILY__API_KEY", "tavily/secret")
    monkeypatch.setitem(get_settings().deepagents, "mcp_servers", """{
        "context7": {"transport": "streamable_http", "url": "https://mcp.context7.com/mcp"},
        "tavily": {
            "transport": "streamable_http",
            "url": "https://mcp.tavily.com/mcp/",
            "api_key_env": "TAVILY__API_KEY",
            "api_key_query_param": "tavilyApiKey"
        }
    }""")
    servers = _mcp_servers()
    assert servers["context7"]["url"] == "https://mcp.context7.com/mcp"
    assert servers["tavily"]["url"] == (
        "https://mcp.tavily.com/mcp/?tavilyApiKey=tavily%2Fsecret"
    )
    assert "api_key_env" not in servers["tavily"]
    assert "api_key_query_param" not in servers["tavily"]


def test_mcp_missing_key_fails_and_header_key_is_supported(monkeypatch):
    monkeypatch.delenv("MISSING_TAVILY_KEY", raising=False)
    monkeypatch.setitem(get_settings().deepagents, "mcp_servers", {
        "tavily": {
            "transport": "streamable_http",
            "url": "https://mcp.tavily.com/mcp/",
            "api_key_env": "MISSING_TAVILY_KEY",
            "api_key_query_param": "tavilyApiKey",
        },
    })
    with pytest.raises(ValueError, match="requires MISSING_TAVILY_KEY to be set"):
        _mcp_servers()

    monkeypatch.setenv("CONTEXT7_KEY", "context7-secret")
    monkeypatch.setitem(get_settings().deepagents, "mcp_servers", {
        "context7": {
            "transport": "streamable_http",
            "url": "https://mcp.context7.com/mcp",
            "api_key_env": "CONTEXT7_KEY",
            "api_key_header": "Context7-API-Key",
        },
    })
    assert _mcp_servers()["context7"]["headers"] == {"Context7-API-Key": "context7-secret"}


async def test_mcp_tools_are_loaded_per_server_and_failures_are_isolated(monkeypatch):
    name_prefixes = []

    class FakeClient:
        def __init__(self, servers, *, tool_name_prefix=False):
            self.servers = servers
            name_prefixes.append(tool_name_prefix)

        async def get_tools(self, *, server_name):
            if server_name == "down":
                raise RuntimeError("unreachable")
            return [f"tool-from-{server_name}"]

    monkeypatch.setitem(sys.modules, "langchain_mcp_adapters.client", SimpleNamespace(
        MultiServerMCPClient=FakeClient,
    ))
    monkeypatch.setitem(get_settings().deepagents, "mcp_servers", {
        "up": {"transport": "streamable_http", "url": "https://example.test/mcp"},
        "down": {"transport": "streamable_http", "url": "https://down.test/mcp"},
    })
    assert await deepagents_review._load_mcp_tools() == ["tool-from-up"]
    assert name_prefixes == [True]


@pytest.mark.parametrize("url", [
    "https://git.example.com/team/repo.git",
    "https://example.com/gitlab/team/repo.git",
])
def test_gitlab_clone_credentials_support_self_managed_hosts(url):
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.gitlab_url = url.split("/team/", 1)[0].removesuffix("/gitlab")
    provider.gl = SimpleNamespace(oauth_token="token", private_token=None)

    authenticated = provider._prepare_clone_url_with_token(url)

    assert authenticated == url.replace("https://", "https://oauth2:token@", 1)


@pytest.mark.parametrize(("scheme", "port"), [("https", 443), ("http", 80)])
def test_gitlab_clone_credentials_allow_an_explicit_default_port(scheme, port):
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.gitlab_url = f"{scheme}://git.example.com:{port}"
    provider.gl = SimpleNamespace(oauth_token="token", private_token=None)

    authenticated = provider._prepare_clone_url_with_token(f"{scheme}://git.example.com/team/repo.git")

    assert authenticated == f"{scheme}://oauth2:token@git.example.com/team/repo.git"


def test_gitlab_clone_credentials_reject_another_host():
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.gitlab_url = "https://git.example.com"
    provider.gl = SimpleNamespace(oauth_token="token", private_token=None)

    assert provider._prepare_clone_url_with_token(
        "https://attacker.example/gitlab./team/repo.git"
    ) is None


def test_gitlab_clone_credentials_are_percent_encoded_before_removing_url_userinfo():
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.gitlab_url = "https://git.example.com"
    provider.gl = SimpleNamespace(oauth_token="a/b+c=", private_token=None)

    authenticated = provider._prepare_clone_url_with_token("https://git.example.com/team/repo.git")
    clean_url, env = _credential_safe_remote(provider, "https://git.example.com/team/repo.git")

    assert authenticated == "https://oauth2:a%2Fb%2Bc%3D@git.example.com/team/repo.git"
    assert clean_url == "https://git.example.com/team/repo.git"
    encoded = env["GIT_CONFIG_VALUE_0"].removeprefix("Authorization: Basic ")
    assert base64.b64decode(encoded) == b"oauth2:a/b+c="


def test_percent_encoded_azure_credentials_are_decoded_for_basic_auth():
    provider = AzureDevopsProvider.__new__(AzureDevopsProvider)
    provider._git_access_token = "a/b@c"
    provider._azure_devops_connection = SimpleNamespace(base_url="https://dev.azure.com/org")

    clean_url, env = _credential_safe_remote(provider, "https://dev.azure.com/org/project/_git/repo")

    assert clean_url == "https://dev.azure.com/org/project/_git/repo"
    encoded = env["GIT_CONFIG_VALUE_0"].removeprefix("Authorization: Basic ")
    assert base64.b64decode(encoded) == b"pr-agent:a/b@c"


def test_azure_entra_credentials_use_bearer_auth():
    provider = AzureDevopsProvider.__new__(AzureDevopsProvider)
    provider._git_access_token = "a/b@c"
    provider._git_access_token_is_bearer = True
    provider._azure_devops_connection = SimpleNamespace(base_url="https://dev.azure.com/org")

    clean_url, env = _credential_safe_remote(provider, "https://dev.azure.com/org/project/_git/repo")

    assert clean_url == "https://dev.azure.com/org/project/_git/repo"
    assert env["GIT_CONFIG_VALUE_0"] == "Authorization: Bearer a/b@c"


def test_azure_clone_credentials_support_legacy_urls_and_reject_other_hosts():
    provider = AzureDevopsProvider.__new__(AzureDevopsProvider)
    provider._git_access_token = "token"
    provider._azure_devops_connection = SimpleNamespace(base_url="https://dev.azure.com/org")

    assert provider._prepare_clone_url_with_token(
        "https://org.visualstudio.com/project/_git/repo"
    ) == "https://pr-agent:token@org.visualstudio.com/project/_git/repo"
    assert provider._prepare_clone_url_with_token(
        "https://attacker.example/org/project/_git/repo"
    ) is None


@pytest.mark.parametrize("base_url", [
    "https://dev.azure.com/org",
    "https://org.visualstudio.com",
])
def test_azure_clone_credentials_stay_in_the_configured_organization(base_url):
    provider = AzureDevopsProvider.__new__(AzureDevopsProvider)
    provider._git_access_token = "token"
    provider._azure_devops_connection = SimpleNamespace(base_url=base_url)

    assert provider._prepare_clone_url_with_token(
        "https://dev.azure.com/org/project/_git/repo"
    ) == "https://pr-agent:token@dev.azure.com/org/project/_git/repo"
    assert provider._prepare_clone_url_with_token(
        "https://dev.azure.com/another-org/project/_git/repo"
    ) is None


def test_azure_clone_credentials_allow_an_explicit_default_port():
    provider = AzureDevopsProvider.__new__(AzureDevopsProvider)
    provider._git_access_token = "token"
    provider._azure_devops_connection = SimpleNamespace(base_url="https://dev.azure.com:443/org")

    assert provider._prepare_clone_url_with_token(
        "https://dev.azure.com/org/project/_git/repo"
    ) == "https://pr-agent:token@dev.azure.com/org/project/_git/repo"


def test_azure_fork_lookup_uses_the_source_project():
    provider = AzureDevopsProvider.__new__(AzureDevopsProvider)
    target = SimpleNamespace(
        id="target-repository", remote_url="https://dev.azure.com/org/target/_git/repo"
    )
    provider._get_repo = lambda: target
    provider.workspace_slug = "target-project"
    provider.pr_num = 7
    source = SimpleNamespace(
        id="fork-repository", remote_url=None, project=SimpleNamespace(id="source-project")
    )
    provider.pr = SimpleNamespace(
        fork_source=SimpleNamespace(repository=source),
        source_ref_name="refs/heads/feature",
        target_ref_name="refs/heads/main",
        last_merge_source_commit=SimpleNamespace(commit_id="source-sha"),
        last_merge_target_commit=SimpleNamespace(commit_id="target-sha"),
    )
    provider.azure_devops_client = MagicMock()
    provider.azure_devops_client.get_pull_request_by_id.return_value = provider.pr
    resolved_source = SimpleNamespace(
        id="fork-repository", name="renamed-fork", remote_url="https://dev.azure.com/org/source-project/_git/fork",
        project=SimpleNamespace(id="source-project"),
    )
    provider.azure_devops_client.get_repository.return_value = resolved_source
    provider.azure_devops_client.get_branch.return_value = SimpleNamespace(
        commit=SimpleNamespace(commit_id="target-sha")
    )

    branches = provider.get_local_review_branches()

    provider.azure_devops_client.get_repository.assert_called_once_with(
        project="source-project", repository_id="fork-repository"
    )
    assert branches.source_repository_url == "https://dev.azure.com/org/source-project/_git/fork"
    assert branches.source_branch == "feature"
    assert branches.target_branch == "main"


def test_github_local_review_uses_live_target_head_instead_of_stale_pull_request_ref():
    provider = GithubProvider.__new__(GithubProvider)
    head_repo = SimpleNamespace(clone_url="https://github.com/source/repo.git")
    base_repo = MagicMock()
    base_repo.clone_url = "https://github.com/target/repo.git"
    base_repo.get_branch.return_value = SimpleNamespace(commit=SimpleNamespace(sha="live-target"))
    current_pr = SimpleNamespace(
        head=SimpleNamespace(repo=head_repo, ref="feature", sha="source"),
        base=SimpleNamespace(repo=base_repo, ref="main", sha="target-at-last-source-push"),
    )
    provider.pr = SimpleNamespace(
        head=SimpleNamespace(repo=head_repo, ref="stale-feature", sha="stale-source"),
        base=SimpleNamespace(repo=base_repo, ref="stale-target", sha="stale-target"),
    )
    current_commit = SimpleNamespace(sha="source")
    provider._get_pr = MagicMock(return_value=current_pr)
    provider._read_pr_commits = MagicMock(return_value=([current_commit], current_commit))

    branches = provider.get_local_review_branches()

    assert provider.last_commit_id is current_commit
    provider._read_pr_commits.assert_called_once_with(current_pr)
    assert branches.source_branch == "feature"
    assert branches.target_branch == "main"
    assert branches.expected_source_sha == "source"
    assert branches.expected_target_sha == "live-target"
    provider._get_pr.assert_called_once_with()
    base_repo.get_branch.assert_called_once_with("main")


def test_azure_local_review_uses_live_target_head_instead_of_stale_merge_ref():
    provider = AzureDevopsProvider.__new__(AzureDevopsProvider)
    target = SimpleNamespace(
        id="target-repository", remote_url="https://dev.azure.com/org/target-project/_git/repo"
    )
    provider._get_repo = lambda: target
    provider.workspace_slug = "target-project"
    provider.pr_num = 7
    current_pr = SimpleNamespace(
        fork_source=None,
        source_ref_name="refs/heads/feature",
        target_ref_name="refs/heads/main",
        last_merge_source_commit=SimpleNamespace(commit_id="source"),
        last_merge_target_commit=SimpleNamespace(commit_id="target-at-last-source-push"),
    )
    provider.pr = SimpleNamespace(
        fork_source=None,
        source_ref_name="refs/heads/stale-feature",
        target_ref_name="refs/heads/stale-target",
        last_merge_source_commit=SimpleNamespace(commit_id="stale-source"),
        last_merge_target_commit=SimpleNamespace(commit_id="stale-target"),
    )
    provider.azure_devops_client = MagicMock()
    provider.azure_devops_client.get_pull_request_by_id.return_value = current_pr
    provider.azure_devops_client.get_branch.return_value = SimpleNamespace(
        commit=SimpleNamespace(commit_id="live-target")
    )

    branches = provider.get_local_review_branches()

    assert branches.source_branch == "feature"
    assert branches.target_branch == "main"
    assert branches.expected_source_sha == "source"
    assert branches.expected_target_sha == "live-target"
    provider.azure_devops_client.get_pull_request_by_id.assert_called_once_with(
        pull_request_id=7, project="target-project"
    )
    provider.azure_devops_client.get_branch.assert_called_once_with(
        repository_id="target-repository", name="main", project="target-project"
    )


def test_gitlab_local_review_uses_live_target_head_instead_of_stale_diff_ref():
    project = SimpleNamespace(
        http_url_to_repo="https://gitlab.example.com/group/repo.git",
        branches=SimpleNamespace(get=MagicMock(return_value=SimpleNamespace(commit={"id": "live-target"}))),
    )
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.id_project = 1
    provider.gl = SimpleNamespace(projects=SimpleNamespace(get=MagicMock(return_value=project)))
    current_mr = SimpleNamespace(
        source_project_id=1,
        source_branch="feature",
        target_branch="main",
        diff_refs={"head_sha": "source", "start_sha": "target-at-last-source-push"},
    )
    provider.mr = SimpleNamespace(
        source_project_id=1,
        source_branch="stale-feature",
        target_branch="stale-target",
        diff_refs={"head_sha": "stale-source", "start_sha": "stale-target"},
    )
    provider._get_merge_request = MagicMock(return_value=current_mr)

    branches = provider.get_local_review_branches()

    assert branches.source_branch == "feature"
    assert branches.target_branch == "main"
    assert branches.expected_source_sha == "source"
    assert branches.expected_target_sha == "live-target"
    provider._get_merge_request.assert_called_once_with()
    project.branches.get.assert_called_once_with("main")

    current_mr.diff_refs = {}
    current_mr.sha = "source-before-diff-refs-populated"
    assert provider.get_local_review_branches().expected_source_sha == "source-before-diff-refs-populated"


def test_credentials_are_not_left_in_remote_urls():
    provider = MagicMock()
    provider._prepare_clone_url_with_token.side_effect = lambda url: (
        "https://reviewer:top-secret@example.test/org/repo.git"
    )
    provider._get_clone_authorization_header.side_effect = _clone_authorization_header

    clean_url, env = _credential_safe_remote(provider, "https://example.test/org/repo.git")

    assert clean_url == "https://example.test/org/repo.git"
    assert "top-secret" not in clean_url
    assert env["GIT_CONFIG_KEY_0"] == "http.https://example.test/.extraHeader"
    assert env["GIT_CONFIG_VALUE_0"].startswith("Authorization: Basic ")
    assert "top-secret" not in env["GIT_CONFIG_VALUE_0"]


def _start_redirect_servers(redirected_requests):
    class DestinationHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            redirected_requests.append((self.path, self.headers.get("Authorization")))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_args):
            pass

    destination = HTTPServer(("127.0.0.1", 0), DestinationHandler)

    class RedirectHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{destination.server_port}{self.path}")
            self.end_headers()

        def log_message(self, *_args):
            pass

    redirect = HTTPServer(("127.0.0.1", 0), RedirectHandler)
    servers = (redirect, destination)
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    return servers


def test_authenticated_fetch_does_not_forward_credentials_on_redirect():
    redirected_requests = []
    servers = _start_redirect_servers(redirected_requests)
    redirect = servers[0]
    provider = MagicMock()
    provider._prepare_clone_url_with_token.side_effect = lambda url: (
        url.replace("http://", "http://reviewer:top-secret@", 1)
    )
    provider._get_clone_authorization_header.side_effect = _clone_authorization_header
    try:
        clean_url, env = _credential_safe_remote(
            provider, f"http://127.0.0.1:{redirect.server_port}/repo.git"
        )
        result = subprocess.run(
            ["git", "ls-remote", clean_url], env=env, capture_output=True, text=True, timeout=30
        )
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()

    assert result.returncode != 0
    assert redirected_requests == []


def test_authenticated_clone_does_not_forward_azure_bearer_credentials_on_redirect(tmp_path):
    redirected_requests = []
    servers = _start_redirect_servers(redirected_requests)
    redirect = servers[0]
    provider = AzureDevopsProvider.__new__(AzureDevopsProvider)
    provider._git_access_token = "top-secret"
    provider._git_access_token_is_bearer = True
    try:
        with pytest.raises(subprocess.CalledProcessError):
            provider._clone_inner(
                f"http://reviewer@127.0.0.1:{redirect.server_port}/repo.git", str(tmp_path / "checkout"), 30
            )
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()

    assert redirected_requests == []


def test_lazy_fetches_keep_credentials_for_both_repository_urls():
    environments = [{
        "PATH": "/usr/bin",
        "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": f"http.https://{host}/.extraHeader",
        "GIT_CONFIG_VALUE_0": f"Authorization: Basic {host}-token",
        "GIT_CONFIG_KEY_1": "http.followRedirects",
        "GIT_CONFIG_VALUE_1": "false",
    } for host in ("source.example", "target.example")]

    merged = _merge_git_environments(environments)

    assert merged["PATH"] == "/usr/bin"
    assert merged["GIT_CONFIG_COUNT"] == "3"
    assert [merged[f"GIT_CONFIG_KEY_{index}"] for index in range(3)] == [
        "http.https://source.example/.extraHeader",
        "http.followRedirects",
        "http.https://target.example/.extraHeader",
    ]
    assert [merged[f"GIT_CONFIG_VALUE_{index}"] for index in range(3)] == [
        "Authorization: Basic source.example-token",
        "false",
        "Authorization: Basic target.example-token",
    ]


async def test_local_diff_covers_all_source_commits_from_merge_base_and_cleans_up(monkeypatch, tmp_path):
    monkeypatch.setitem(get_settings().ignore, "glob", ["second.py"])
    source = _init_source_repo(tmp_path)
    _write(source, "app.py", "answer = 40\n")
    base = _commit_all(source, "base")
    target_branch = source.active_branch.name
    feature = source.create_head("feature")

    main = source.heads[target_branch]
    feature.checkout()
    _write(source, "app.py", "answer = 42\n")
    first = _commit_all(source, "first source commit")
    _write(source, "second.py", "second = True\n")
    second = _commit_all(source, "second source commit")
    main.checkout()
    _write(source, "target-only.py", "not part of the source change\n")
    _commit_all(source, "target moved after the branch")

    provider = MagicMock()
    provider._prepare_clone_url_with_token.side_effect = lambda url: url
    provider._get_clone_authorization_header.return_value = None
    provider.get_local_review_branches.return_value = LocalReviewBranches(
        str(source.working_dir), "feature", str(source.working_dir), target_branch
    )
    provider.search_repository_files.return_value = [
        {"path": "app.py"},
        {"path": "second.py"},
        {"path": "missing.py"},
        {"path": "../escape"},
    ]
    original_get_diff = provider.get_diff_files
    temporary_git_dir = None

    async with local_review_provider(provider) as local:
        temporary_git_dir = Path(local._local_diff.repo.git_dir)
        assert temporary_git_dir.exists()
        assert local._local_diff.base_sha == base.hexsha
        assert local._local_diff.source_sha == second.hexsha
        assert first.hexsha != second.hexsha
        assert set(local.get_files()) == {"app.py", "second.py"}
        assert "target-only.py" not in local.get_files()
        assert local.list_changed_files() == ["app.py"]
        with pytest.raises(ValueError, match="excluded from review: second.py"):
            local.read_source_file("second.py")
        assert local.read_source_file("app.py") == "answer = 42\n"
        assert local.read_target_file("app.py") == "answer = 40\n"
        source_listing = local.list_files(limit=1)
        assert source_listing == {
            "files": ["app.py"], "total": 2, "truncated": True, "revision": "source",
        }
        assert local.list_files()["files"] == ["app.py", "second.py"]
        assert local.list_files(revision="target")["files"] == ["app.py", "target-only.py"]
        assert local.list_files(path_prefix="app")["files"] == ["app.py"]
        assert local.search_files("ANSWER") == [
            {"path": "app.py", "line": 1, "snippet": "answer = 42"},
        ]
        provider.search_repository_files.assert_called_once_with(
            query="ANSWER", revision="source", sha=second.hexsha,
            path_prefix="", limit=80,
        )
        assert source.active_branch.name == target_branch
        assert not source.is_dirty()
    original_get_diff.assert_not_called()
    assert not temporary_git_dir.exists()

    provider.get_local_review_branches.return_value = LocalReviewBranches(
        str(source.working_dir), "feature", str(source.working_dir), target_branch,
        expected_source_sha=first.hexsha,
        expected_target_sha=source.heads[target_branch].commit.hexsha,
    )
    with pytest.raises(LocalReviewDiffError, match="source branch changed"):
        async with local_review_provider(provider):
            pass


def test_list_files_preserves_unicode_and_spaces(tmp_path):
    source = _init_source_repo(tmp_path)
    _write(source, " leading.py", "leading = True\n")
    _write(source, "normal.py", "normal = True\n")
    _write(source, "carriage\rreturn.py", "carriage = True\n")
    _write(source, "é space.py", "unicode = True\n")
    commit = _commit_all(source, "base")
    local = LocalReviewProvider(
        MagicMock(), LocalReviewDiff(source, [], [], [], commit.hexsha, commit.hexsha, commit.hexsha)
    )
    try:
        assert local.list_files()["files"] == [
            " leading.py", "carriage\rreturn.py", "normal.py", "é space.py",
        ]
        assert local.read_source_file("é space.py") == "unicode = True\n"
    finally:
        local.close()


def test_search_preserves_match_locations_after_unicode_casefold_expands():
    provider = MagicMock()
    provider.search_repository_files.return_value = [{"path": "unicode.py"}]
    local = LocalReviewProvider(provider, LocalReviewDiff(MagicMock(), [], [], [], "source", "target", "base"))
    local._read_file = MagicMock(return_value="ß" * 100 + "\nN\nlast\n")

    assert local.search_files("N") == [{"path": "unicode.py", "line": 2, "snippet": "N"}]


def test_local_review_serializes_concurrent_git_reads(monkeypatch, tmp_path):
    source = _init_source_repo(tmp_path)
    _write(source, "app.py", "answer = 40\n")
    _commit_all(source, "base")
    target_branch = source.active_branch.name
    feature = source.create_head("feature")
    feature.checkout()
    _write(source, "app.py", "answer = 42\n")
    _commit_all(source, "change")

    provider = MagicMock()
    provider._prepare_clone_url_with_token.side_effect = lambda url: url
    provider._get_clone_authorization_header.return_value = None
    provider.get_local_review_branches.return_value = LocalReviewBranches(
        str(source.working_dir), "feature", str(source.working_dir), target_branch
    )

    async def run():
        async with local_review_provider(provider) as local:
            odb = local._local_diff.repo.odb
            original_stream = odb.stream
            active = 0
            max_active = 0
            guard = threading.Lock()

            def stream(binsha):
                nonlocal active, max_active
                with guard:
                    active += 1
                    max_active = max(max_active, active)
                try:
                    time.sleep(0.03)
                    return original_stream(binsha)
                finally:
                    with guard:
                        active -= 1

            monkeypatch.setattr(odb, "stream", stream)
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(local.read_source_file, ["app.py"] * 4))
            assert results == ["answer = 42\n"] * 4
            assert max_active == 1

    asyncio.run(run())


def test_verdict_does_not_claim_an_unreadable_diff_is_complete():
    unreadable = FilePatchInfo("", "", "", "binary.dat", content_fetch_failed=True)
    local = LocalReviewProvider(
        MagicMock(), LocalReviewDiff(MagicMock(), [unreadable], [unreadable], [], "source", "target", "base")
    )
    try:
        assert local.get_verdict_diff_files() is None
    finally:
        local.close()


def test_local_diff_preserves_pure_rename_contents(tmp_path):
    source = _init_source_repo(tmp_path)
    _write(source, "old.py", "answer = 42\n")
    _commit_all(source, "base")
    target_branch = source.active_branch.name
    feature = source.create_head("feature")
    feature.checkout()
    source.git.execute(["git", "mv", "old.py", "new.py"])
    source.index.commit("rename without editing")

    provider = MagicMock()
    provider._prepare_clone_url_with_token.side_effect = lambda url: url
    provider._get_clone_authorization_header.return_value = None
    local_diff = build_local_review_diff(
        provider,
        LocalReviewBranches(str(source.working_dir), "feature", str(source.working_dir), target_branch),
        tmp_path / "local-diff",
    )
    try:
        renamed = next(file for file in local_diff.all_files if file.filename == "new.py")
        assert renamed.edit_type.name == "RENAMED"
        assert renamed.old_filename == "old.py"
        assert renamed.base_file == renamed.head_file == "answer = 42\n"
    finally:
        local_diff.repo.close()


async def test_local_diff_failure_also_removes_temporary_directory(monkeypatch, tmp_path):
    captured = None
    original = build_local_review_diff

    def fail_after_build(provider, branches, directory):
        nonlocal captured
        local = original(provider, branches, directory)
        captured = Path(local.repo.git_dir)
        raise RuntimeError("review setup failed")

    source = Repo.init(tmp_path / "repository")
    source.config_writer().set_value("user", "name", "Review Test").release()
    source.config_writer().set_value("user", "email", "review@example.test").release()
    _write(source, "base.txt", "base\n")
    _commit_all(source, "base")
    source.create_head("feature")
    provider = MagicMock()
    provider._prepare_clone_url_with_token.side_effect = lambda url: url
    provider._get_clone_authorization_header.return_value = None
    provider.get_local_review_branches.return_value = LocalReviewBranches(
        str(source.working_dir), "feature", str(source.working_dir), source.active_branch.name
    )
    monkeypatch.setattr("pr_agent.algo.local_review_diff.build_local_review_diff", fail_after_build)

    with pytest.raises(RuntimeError, match="review setup failed"):
        async with local_review_provider(provider):
            pass

    assert captured is not None
    assert not captured.exists()


def test_local_diff_installs_credentials_before_gitpython_reads_objects(monkeypatch, tmp_path):
    events = []
    repo = MagicMock()
    repo.git.update_environment.side_effect = lambda **_env: events.append("environment")
    repo.commit.side_effect = lambda ref: events.append(ref) or SimpleNamespace(hexsha=ref)
    monkeypatch.setattr("pr_agent.algo.local_review_diff.Repo", MagicMock(return_value=repo))
    monkeypatch.setattr("pr_agent.algo.local_review_diff._run_git", MagicMock())
    monkeypatch.setattr(
        "pr_agent.algo.local_review_diff._credential_safe_remote",
        lambda provider, url: (url, {"REVIEW_AUTHORIZATION": f"token-for-{url}"}),
    )
    monkeypatch.setattr("pr_agent.algo.local_review_diff._diff_files", MagicMock(return_value=([], "base")))
    branches = LocalReviewBranches(
        source_repository_url="https://source.example/repo.git",
        source_branch="feature",
        target_repository_url="https://target.example/repo.git",
        target_branch="main",
    )

    build_local_review_diff(MagicMock(), branches, tmp_path)

    assert events == ["environment", "refs/pr-agent/source", "refs/pr-agent/target"]


async def test_cancelled_local_setup_defers_cleanup_until_worker_finishes(monkeypatch):
    provider = MagicMock()
    provider.get_local_review_branches.return_value = LocalReviewBranches("url", "source", "url", "target")
    started = threading.Event()
    release = threading.Event()
    built = MagicMock()
    directory = None

    def slow_build(_provider, _branches, path):
        nonlocal directory
        directory = path
        started.set()
        release.wait()
        return built

    monkeypatch.setattr("pr_agent.algo.local_review_diff.build_local_review_diff", slow_build)

    async def start_review():
        async with local_review_provider(provider):
            pass

    task = asyncio.create_task(start_review())
    await asyncio.to_thread(started.wait)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    directory_survived_cancellation = directory.exists()
    release.set()

    async def wait_for_close():
        while not built.repo.close.called:
            await asyncio.sleep(0)

    await asyncio.wait_for(wait_for_close(), 1)
    assert directory_survived_cancellation
    built.repo.close.assert_called_once_with()
    assert not directory.exists()


def test_local_diff_closes_repository_when_diff_construction_fails(monkeypatch, tmp_path):
    from pr_agent.algo.local_review_diff import build_local_review_diff

    repo = MagicMock()
    repo.commit.side_effect = lambda ref: SimpleNamespace(hexsha=ref.rsplit("/", 1)[-1])
    monkeypatch.setattr("pr_agent.algo.local_review_diff.Repo", MagicMock(return_value=repo))
    monkeypatch.setattr("pr_agent.algo.local_review_diff._run_git", MagicMock())
    monkeypatch.setattr(
        "pr_agent.algo.local_review_diff._credential_safe_remote",
        lambda provider, url: (url, {}),
    )
    monkeypatch.setattr(
        "pr_agent.algo.local_review_diff._diff_files",
        MagicMock(side_effect=RuntimeError("diff failed")),
    )
    branches = LocalReviewBranches(
        source_repository_url="https://example.test/fork.git",
        source_branch="feature",
        target_repository_url="https://example.test/repo.git",
        target_branch="main",
    )

    with pytest.raises(RuntimeError, match="diff failed"):
        build_local_review_diff(MagicMock(), branches, tmp_path)

    repo.close.assert_called_once_with()


def test_read_tools_reject_directories_without_decoding_raw_git_trees():
    raw_tree = SimpleNamespace(read=lambda: SimpleNamespace(decode=lambda _encoding: "serialized tree"))
    blob = SimpleNamespace(mode=0o040000, type="tree", data_stream=raw_tree)
    repo = MagicMock()
    repo.commit.return_value.tree.__truediv__.return_value = blob
    local = LocalReviewProvider(
        MagicMock(), LocalReviewDiff(repo, [], [], [], "source", "target", "base")
    )

    with pytest.raises(ValueError, match="Could not read UTF-8 repository file: src"):
        local.read_source_file("src")



def test_local_review_file_paths_preserve_rename_metadata():
    changed = FilePatchInfo("old", "new", "patch", "safe.py", old_filename=".gitlab-ci.yml")
    local = LocalReviewProvider(
        MagicMock(), LocalReviewDiff(MagicMock(), [changed], [changed], [], "source", "target", "base")
    )

    assert local.get_pr_file_paths() == [changed]


def test_nested_provider_methods_cannot_bypass_the_local_diff():
    class HostedProvider:
        def __init__(self):
            self.remote_diff_calls = 0

        def get_diff_files(self):
            self.remote_diff_calls += 1
            raise AssertionError("hosted diff must not be fetched")

        def publish_code_suggestions(self):
            return self.get_diff_files()

    hosted = HostedProvider()
    changed = FilePatchInfo("old", "new", "patch", "app.py")
    diff = LocalReviewDiff(MagicMock(), [changed], [changed], [], "source", "target", "base")
    original_get_diff = hosted.get_diff_files
    local = LocalReviewProvider(hosted, diff)

    assert local.publish_code_suggestions() == [changed]
    assert hosted.remote_diff_calls == 0
    local.close()
    assert hosted.get_diff_files.__func__ is original_get_diff.__func__


def test_provider_cached_diff_state_is_pinned_and_restored(monkeypatch):
    hosted = GithubProvider.__new__(GithubProvider)
    hosted.diff_files = None
    hosted.max_comment_chars = 65000
    changed = FilePatchInfo("old\n", "new\n", "@@ -1 +1 @@\n-old\n+new\n", "app.py")
    diff = LocalReviewDiff(MagicMock(), [changed], [changed], ["generated.js"], "source", "target", "base")
    seen = []

    def find_position(diff_files, *_args):
        seen.append(diff_files)
        return -1, None

    monkeypatch.setattr(
        "pr_agent.git_providers.github_provider.find_line_number_of_relevant_line_in_file", find_position
    )
    local = LocalReviewProvider(hosted, diff)

    local.create_inline_comment("finding", "app.py", "1")
    assert seen == [[changed]]
    assert hosted.filtered_diff_file_names == ["generated.js"]
    assert hosted._diff_head_sha == "source"
    assert hosted._cleanup_diff_start_sha == "target"

    local.close()
    assert hosted.diff_files is None
    assert "filtered_diff_file_names" not in vars(hosted)
    assert "_diff_head_sha" not in vars(hosted)
    assert "_cleanup_diff_start_sha" not in vars(hosted)


def test_azure_inline_paths_do_not_reuse_another_revision_cache():
    provider = AzureDevopsProvider.__new__(AzureDevopsProvider)
    provider.diff_files = None
    provider._diff_path_map = {"old.py": "old.py"}
    changed = FilePatchInfo("old\n", "new\n", "@@ -1 +1 @@\n-old\n+new\n", "app.py")
    diff = LocalReviewDiff(MagicMock(), [changed], [changed], [], "source", "target", "base")
    local = LocalReviewProvider(provider, diff)

    assert local._resolve_diff_file_path("old.py") is None
    assert local._resolve_diff_file_path("app.py") == "app.py"

    local.close()
    assert provider._diff_path_map == {"old.py": "old.py"}


def test_gitlab_inline_comments_use_local_review_refs():
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.diff_files = None
    provider._diff_mr_refs = {"base_sha": "stale-base"}
    provider._commit_diff_refs = SimpleNamespace(base_commit_sha="stale-commit")
    latest = SimpleNamespace(base_commit_sha="base", start_commit_sha="target", head_commit_sha="source")
    provider.mr = SimpleNamespace(diffs=SimpleNamespace(list=MagicMock(return_value=[latest])))
    changed = FilePatchInfo("old", "new", "patch", "app.py")
    diff = LocalReviewDiff(MagicMock(), [changed], [changed], [], "source", "target", "base")
    local = LocalReviewProvider(provider, diff)

    assert local.get_relevant_diff("app.py", "new") is latest

    local.close()
    assert provider._diff_mr_refs == {"base_sha": "stale-base"}
    assert provider._commit_diff_refs.base_commit_sha == "stale-commit"


def _github_approval_provider(current_pr, review):
    provider = GithubProvider.__new__(GithubProvider)
    provider._pr_revision_loaded = ("source", "stale-target", 1)
    provider.pr = SimpleNamespace(create_review=MagicMock(return_value=review), changed_files=1)
    provider._get_pr = MagicMock(return_value=current_pr)
    provider._get_repo = MagicMock()
    provider.is_comment_authored_by_pr_agent = MagicMock(return_value=True)
    return provider


def _github_approval_pr(base_sha, base_repo):
    return SimpleNamespace(
        head=SimpleNamespace(sha="source"),
        base=SimpleNamespace(sha=base_sha, ref="main", repo=base_repo),
    )


def _local_github_approval(provider):
    changed = FilePatchInfo("old", "new", "patch", "app.py")
    return LocalReviewProvider(
        provider, LocalReviewDiff(MagicMock(), [changed], [changed], [], "source", "live-target", "base")
    )


def test_github_deepagents_auto_approval_uses_the_fetched_live_target():
    base_repo = SimpleNamespace(
        get_branch=MagicMock(return_value=SimpleNamespace(commit=SimpleNamespace(sha="live-target")))
    )
    current_pr = _github_approval_pr("stale-pr-snapshot", base_repo)
    review = SimpleNamespace(state="APPROVED")
    provider = _github_approval_provider(current_pr, review)
    local = _local_github_approval(provider)
    try:
        assert local.auto_approve() is True
        assert base_repo.get_branch.call_count == 2
        base_repo.get_branch.assert_called_with("main")
        provider._get_repo.return_value.get_commit.assert_called_once_with("source")
    finally:
        local.close()
    assert provider._pr_revision_loaded == ("source", "stale-target", 1)


def test_github_deepagents_auto_approval_dismisses_when_live_target_moves():
    base_repo = SimpleNamespace(get_branch=MagicMock(side_effect=[
        SimpleNamespace(commit=SimpleNamespace(sha="live-target")),
        SimpleNamespace(commit=SimpleNamespace(sha="new-target")),
    ]))
    # base.sha stays at the old snapshot on a target-only push.
    current_pr = _github_approval_pr("live-target", base_repo)
    review = SimpleNamespace(state="APPROVED", dismiss=MagicMock())
    provider = _github_approval_provider(current_pr, review)
    local = _local_github_approval(provider)
    try:
        assert local.auto_approve() is False
        assert base_repo.get_branch.call_count == 2
        review.dismiss.assert_called_once_with("The pull request changed while PR-Agent was approving it")
    finally:
        local.close()


def test_gitlab_deepagents_auto_approval_accepts_the_fetched_live_target():
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.id_project = 7
    provider.mr = SimpleNamespace(
        diff_refs={"head_sha": "source", "start_sha": "stale-target"},
        target_branch="main",
        sha="source",
        approve=MagicMock(),
        unapprove=MagicMock(),
    )
    provider._get_merge_request = MagicMock(return_value=provider.mr)
    target_project = SimpleNamespace(
        branches=SimpleNamespace(get=MagicMock(return_value=SimpleNamespace(commit={"id": "live-target"})))
    )
    provider.gl = SimpleNamespace(projects=SimpleNamespace(get=MagicMock(return_value=target_project)))
    changed = FilePatchInfo("old", "new", "patch", "app.py")
    local = LocalReviewProvider(
        provider, LocalReviewDiff(MagicMock(), [changed], [changed], [], "source", "live-target", "base")
    )
    try:
        assert local.auto_approve() is True
        provider.mr.approve.assert_called_once_with(sha="source")
        provider.mr.unapprove.assert_not_called()
    finally:
        local.close()


def test_gitlab_deepagents_auto_approval_checks_the_live_target_branch():
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.id_project = 7
    provider.mr = SimpleNamespace(
        diff_refs={"head_sha": "source", "start_sha": "target"},
        target_branch="main",
        sha="source",
        approve=MagicMock(),
        unapprove=MagicMock(),
    )
    provider._get_merge_request = MagicMock(return_value=provider.mr)
    target_project = SimpleNamespace(
        branches=SimpleNamespace(get=MagicMock(return_value=SimpleNamespace(commit={"id": "new-target"})))
    )
    provider.gl = SimpleNamespace(projects=SimpleNamespace(get=MagicMock(return_value=target_project)))
    changed = FilePatchInfo("old", "new", "patch", "app.py")
    local = LocalReviewProvider(
        provider, LocalReviewDiff(MagicMock(), [changed], [changed], [], "source", "target", "base")
    )
    try:
        assert local.auto_approve() is False
        provider.mr.approve.assert_not_called()
        target_project.branches.get.assert_called_once_with("main")
    finally:
        local.close()


async def test_classic_remains_the_default_dispatch(monkeypatch):
    monkeypatch.setitem(get_settings().pr_reviewer, "per_commit_review", False)
    monkeypatch.setitem(get_settings().config, "skip_unchanged_diff", False)
    reviewer = _new_reviewer("classic")
    reviewer._run_review = AsyncMock()
    reviewer._run_deepagents_engine = AsyncMock()
    reviewer._review_done = True
    reviewer._review_degraded = False

    await reviewer.run()

    reviewer._run_review.assert_awaited_once()
    reviewer._run_deepagents_engine.assert_not_called()


async def test_invalid_review_engine_withdraws_an_earlier_approval(monkeypatch):
    reviewer = _new_reviewer("invalid")
    settings = get_settings()
    monkeypatch.setitem(settings.config, "publish_output", True)
    monkeypatch.setitem(settings.config, "is_auto_command", False)
    monkeypatch.setitem(settings.config, "propagate_command_errors", False)
    monkeypatch.setitem(settings.config, "enable_auto_approval", True)
    reviewer.git_provider.revoke_auto_approval.return_value = True

    await reviewer.run()

    reviewer.git_provider.revoke_auto_approval.assert_called_once()


async def test_deepagents_dispatch_never_uses_per_commit(monkeypatch):
    monkeypatch.setitem(get_settings().pr_reviewer, "per_commit_review", True)
    reviewer = _new_reviewer()
    reviewer._run_deepagents_engine = AsyncMock()
    reviewer._run_per_commit = AsyncMock()
    reviewer._run_review = AsyncMock()

    await reviewer.run()

    reviewer._run_deepagents_engine.assert_awaited_once()
    reviewer._run_per_commit.assert_not_called()
    reviewer._run_review.assert_not_called()


def test_deepagents_init_defers_file_metadata_to_the_local_scope(monkeypatch):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    provider = MagicMock()
    provider.get_pr_description.return_value = ("description", [])
    provider.get_pr_branch.return_value = "feature"
    provider.pr = SimpleNamespace(title="title")
    monkeypatch.setattr(pr_reviewer_module, "get_git_provider_with_context", lambda _url: provider)
    monkeypatch.setitem(get_settings().pr_reviewer, "review_engine", "deepagents")
    original_publish_output = get_settings().config.publish_output
    monkeypatch.setitem(get_settings().config, "publish_output", False)
    handler = SimpleNamespace(main_pr_language=None)

    try:
        reviewer = PRReviewer(
            "https://example.test/org/repo/pull/1", ai_handler=lambda: handler
        )

        provider.get_files.assert_not_called()
        provider.get_languages.assert_not_called()
        provider.get_num_of_files.assert_not_called()
        assert reviewer.main_language == ""
        assert reviewer.vars["language"] == ""
        assert reviewer.vars["num_pr_files"] == 0
    finally:
        # Constructing a reviewer replaces the config section when it disables AI metadata.
        get_settings().set("config.publish_output", original_publish_output)


async def test_local_scope_restores_provider_and_skips_provider_diff(monkeypatch):
    reviewer = _new_reviewer()
    original = reviewer.git_provider
    language_threads = []
    original.get_languages.side_effect = lambda: language_threads.append(threading.get_ident()) or {"Python": 100}
    reviewer.ai_handler = SimpleNamespace(main_pr_language=None)
    local = MagicMock()
    local.get_num_of_files.return_value = 2
    local.get_files.return_value = ["app.py"]
    exited = False

    @asynccontextmanager
    async def local_context(provider):
        nonlocal exited
        assert provider is original
        try:
            yield local
        finally:
            exited = True

    async def run_review():
        assert reviewer.git_provider is local
        assert reviewer.incremental.is_incremental is False
        assert reviewer.vars["language"] == "python"
        assert reviewer.vars["num_pr_files"] == 2
        assert reviewer.ai_handler.main_pr_language == "python"

    monkeypatch.setattr("pr_agent.commands.pr_reviewer.local_review_provider", local_context)
    monkeypatch.setitem(get_settings().config, "enable_auto_approval", True)
    original.revoke_auto_approval.return_value = True
    reviewer._run_review = AsyncMock(side_effect=run_review)

    await reviewer.run()

    local.revoke_auto_approval.assert_called_once()
    assert exited is True
    assert reviewer.git_provider is original
    original.get_diff_files.assert_not_called()
    assert language_threads and language_threads[0] != threading.get_ident()


async def test_local_scope_closes_when_metadata_loading_fails(monkeypatch):
    reviewer = _new_reviewer()
    original = reviewer.git_provider
    original.get_languages.side_effect = RuntimeError("language lookup failed")
    original.supports_comment_editing.return_value = False
    reviewer.ai_handler = SimpleNamespace(main_pr_language=None)
    local = MagicMock()
    exited = False

    @asynccontextmanager
    async def local_context(_provider):
        nonlocal exited
        try:
            yield local
        finally:
            exited = True

    monkeypatch.setattr("pr_agent.commands.pr_reviewer.local_review_provider", local_context)
    monkeypatch.setitem(get_settings().config, "publish_output", True)
    monkeypatch.setitem(get_settings().config, "is_auto_command", False)
    monkeypatch.setitem(get_settings().config, "propagate_command_errors", False)
    monkeypatch.setitem(get_settings().config, "enable_auto_approval", True)
    monkeypatch.setitem(get_settings().pr_reviewer, "publish_review_failure_comment", True)
    original.revoke_auto_approval.return_value = True

    await reviewer.run()

    local.revoke_auto_approval.assert_called_once()
    original.publish_comment.assert_called_once_with("Failed to review PR")
    assert exited is True
    assert reviewer.git_provider is original


async def test_local_scope_closes_when_preparation_is_cancelled(monkeypatch):
    reviewer = _new_reviewer()
    original = reviewer.git_provider
    language_started = threading.Event()
    finish_language_lookup = threading.Event()

    def load_languages():
        language_started.set()
        finish_language_lookup.wait()
        return {}

    original.get_languages.side_effect = load_languages
    reviewer.ai_handler = SimpleNamespace(main_pr_language=None)
    local = MagicMock()
    exited = False

    @asynccontextmanager
    async def local_context(_provider):
        nonlocal exited
        try:
            yield local
        finally:
            exited = True

    monkeypatch.setattr("pr_agent.commands.pr_reviewer.local_review_provider", local_context)
    task = asyncio.create_task(reviewer._run_deepagents_engine())
    await asyncio.to_thread(language_started.wait)
    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        finish_language_lookup.set()

    assert exited is True
    assert reviewer.git_provider is original


async def test_deepagents_obeys_the_unchanged_diff_guard(monkeypatch):
    reviewer = _new_reviewer()
    reviewer.ai_handler = SimpleNamespace(main_pr_language=None)
    reviewer._run_review = AsyncMock()
    original = reviewer.git_provider
    original.get_languages.return_value = {}
    local = MagicMock()
    local.get_num_of_files.return_value = 1
    local.get_files.return_value = ["app.py"]

    @asynccontextmanager
    async def local_context(_provider):
        yield local

    guard = MagicMock()
    guard.should_skip.return_value = True
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.local_review_provider", local_context)
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.UnchangedDiffGuard", MagicMock(return_value=guard))
    monkeypatch.setitem(get_settings().config, "skip_unchanged_diff", True)
    monkeypatch.setitem(get_settings().config, "enable_auto_approval", True)
    original.revoke_auto_approval.return_value = True

    await reviewer.run()

    guard.should_skip.assert_called_once_with()
    reviewer._run_review.assert_not_called()
    original.revoke_auto_approval.assert_not_called()
    guard.record.assert_not_called()


def test_deepagents_rejects_a_truncated_final_response():
    message = SimpleNamespace(
        type="ai", content="review: {}", response_metadata={"finish_reason": "length"}
    )

    with pytest.raises(FallbackEligibleError, match="review response was truncated"):
        _final_response({"messages": [message]})


def test_deepagents_rejects_an_empty_truncated_final_response():
    messages = [
        SimpleNamespace(type="ai", content="I will inspect the diff.", response_metadata={}),
        SimpleNamespace(type="ai", content="", response_metadata={"finish_reason": "length"}),
    ]

    with pytest.raises(FallbackEligibleError, match="review response was truncated"):
        _final_response({"messages": messages})


def test_deepagents_does_not_return_commentary_before_an_empty_final_response():
    messages = [
        SimpleNamespace(type="ai", content="I will inspect the diff.", response_metadata={}),
        SimpleNamespace(type="ai", content=[], response_metadata={"finish_reason": "stop"}),
    ]

    with pytest.raises(FallbackEligibleError, match="returned no final review text"):
        _final_response({"messages": messages})


async def test_truncation_guard_uses_real_chat_litellm_metadata():
    pytest.importorskip("langchain_litellm")
    from pr_agent.algo.deepagents_review import _chat_model

    model = await _chat_model(SimpleNamespace(), "gpt-4o-mini")
    result = model._create_chat_result({
        "choices": [{
            "message": {"role": "assistant", "content": "review: partial"},
            "finish_reason": "length",
        }],
        "usage": {},
    })

    with pytest.raises(FallbackEligibleError, match="review response was truncated"):
        _final_response({"messages": [result.generations[0].message]})


async def test_deepagents_completion_records_token_usage_for_every_model_turn():
    pytest.importorskip("langchain_litellm")
    from langchain_core.messages import HumanMessage

    from pr_agent.algo.deepagents_review import _chat_model

    init_run_details()
    model = await _chat_model(SimpleNamespace(), "gpt-4o-mini")
    response = {
        "choices": [{"message": {"role": "assistant", "content": "review: {}"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
    }
    model.client = SimpleNamespace(
        completion=MagicMock(return_value=response), acompletion=AsyncMock(return_value=response)
    )

    await model.ainvoke([HumanMessage("first review turn")])
    await model.ainvoke([HumanMessage("second review turn")])

    details = get_run_details()
    assert details.num_ai_calls == 2
    assert (details.prompt_tokens, details.completion_tokens, details.total_tokens) == (24, 16, 40)


async def test_deepagents_stream_records_usage_and_reported_cost(monkeypatch):
    pytest.importorskip("langchain_litellm")
    from langchain_core.messages import HumanMessage

    from pr_agent.algo.deepagents_review import _chat_model

    monkeypatch.setitem(get_settings().config, "output_run_cost", True)
    init_run_details()
    model = await _chat_model(SimpleNamespace(), "gpt-4o-mini")
    model.streaming = True
    chunks = [
        {"choices": [{"delta": {"role": "assistant", "content": "review: {}"}, "finish_reason": None}]},
        {"choices": [], "usage": {
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "total_tokens": 18,
            "prompt_tokens_details": {"cached_tokens": 5},
            "cost": 0.0125,
        }},
    ]

    async def acompletion(**_kwargs):
        async def stream():
            for chunk in chunks:
                yield chunk
        return stream()

    model.client = SimpleNamespace(acompletion=AsyncMock(side_effect=acompletion))

    await model.ainvoke([HumanMessage("review the diff")])

    details = get_run_details()
    assert details.num_ai_calls == 1
    assert (details.prompt_tokens, details.completion_tokens, details.total_tokens) == (11, 7, 18)
    assert details.cache_read_tokens == 5
    assert str(details.total_cost_usd) == "0.0125"


async def test_deepagents_tools_are_read_only_and_final_yaml_is_returned(monkeypatch):
    captured = {}
    yaml_output = "review:\n  key_issues_to_review: []\n"

    class FakeAgent:
        async def ainvoke(self, request, config=None):
            captured["request"] = request
            captured["config"] = config
            return {"messages": [SimpleNamespace(type="ai", content=yaml_output)]}

    def create_deep_agent(**kwargs):
        captured.update(kwargs)
        return FakeAgent()

    deepagents_module = SimpleNamespace(create_deep_agent=create_deep_agent)
    backends_module = SimpleNamespace(StateBackend=MagicMock(return_value="backend"))

    class FilesystemMiddleware:
        def __init__(self, **kwargs):
            captured["filesystem"] = kwargs

    monkeypatch.setitem(sys.modules, "deepagents", deepagents_module)
    monkeypatch.setitem(sys.modules, "deepagents.backends", backends_module)
    monkeypatch.setitem(sys.modules, "deepagents.middleware", SimpleNamespace(
        FilesystemMiddleware=FilesystemMiddleware,
    ))
    monkeypatch.setattr("pr_agent.algo.deepagents_review._chat_model", AsyncMock(return_value="chat-model"))
    local = MagicMock()
    local.list_changed_files.return_value = ["app.py"]
    local.list_files.return_value = "listed"
    local.search_files.return_value = "searched"
    local.read_source_file.return_value = "source"
    local.read_target_file.return_value = "target"

    result = await run_deepagents_review(MagicMock(), local, "model", "system", "user diff")

    assert result == yaml_output.strip()
    assert captured["filesystem"]["tools"] == ["read_file"]
    assert captured["debug"] is False
    assert captured["middleware"][-1].name == "SubAgentMiddleware"
    assert not hasattr(captured["middleware"][-1], "tools")
    tools = captured["tools"]
    assert [tool.__name__ for tool in tools] == [
        "list_changed_files", "list_files", "search_files", "read_source_file", "read_target_file",
    ]
    assert tools[0]() == ["app.py"]
    assert tools[1](revision="source", path_prefix="", limit=3) == "listed"
    assert tools[2](query="needle", revision="source", path_prefix="", limit=3) == "searched"
    assert tools[3]("app.py") == "source"
    assert tools[4]("app.py") == "target"
    assert "complete source-to-target merge request" in captured["system_prompt"]
    assert "Context7" not in captured["system_prompt"]
    assert "Tavily" not in captured["system_prompt"]
    assert captured["request"]["messages"][0]["content"] == "user diff"
    assert captured["config"]["recursion_limit"] == 25
    assert len(captured["config"]["callbacks"]) == 1


async def test_deepagents_run_shares_one_timeout_across_model_attempts(monkeypatch):
    class SlowAgent:
        async def ainvoke(self, request, config=None):
            await asyncio.sleep(0.2)

    monkeypatch.setattr("pr_agent.algo.deepagents_review._chat_model", AsyncMock(return_value="chat-model"))
    monkeypatch.setattr(
        "pr_agent.algo.deepagents_review._create_read_only_agent", lambda *args, **kwargs: SlowAgent()
    )
    monkeypatch.setitem(get_settings().pr_reviewer, "max_total_review_seconds", 0.05)
    reviewer = SimpleNamespace(ai_handler=MagicMock())

    with pytest.raises(FallbackEligibleError, match="0.05-second processing budget"):
        await run_deepagents_review(reviewer, MagicMock(), "model", "system", "user diff")

    first_deadline = reviewer._deepagents_deadline
    assert deepagents_review._deepagents_deadline(reviewer, 10) == first_deadline



async def test_deepagents_discovers_mcp_tools_once_across_model_attempts(monkeypatch):
    monkeypatch.setattr(deepagents_review, "_chat_model", AsyncMock(return_value="chat-model"))
    load_tools = AsyncMock(return_value=[])
    monkeypatch.setattr(deepagents_review, "_load_mcp_tools", load_tools)
    monkeypatch.setitem(get_settings().pr_reviewer, "max_total_review_seconds", 0)

    class ImmediateAgent:
        async def ainvoke(self, request, config=None):
            return {"messages": [SimpleNamespace(type="ai", content="review: {}")]}

    monkeypatch.setattr(deepagents_review, "_create_read_only_agent", lambda *args, **kwargs: ImmediateAgent())
    reviewer = SimpleNamespace(ai_handler=MagicMock())

    for model in ("first-model", "fallback-model"):
        assert await run_deepagents_review(reviewer, MagicMock(), model, "system", "user") == "review: {}"

    load_tools.assert_awaited_once_with()


async def test_deepagents_timeout_covers_agent_setup(monkeypatch):
    async def slow_chat_model(*_args):
        await asyncio.sleep(0.2)
        return "chat-model"

    monkeypatch.setattr("pr_agent.algo.deepagents_review._chat_model", slow_chat_model)
    create_agent = MagicMock()
    monkeypatch.setattr("pr_agent.algo.deepagents_review._create_read_only_agent", create_agent)
    monkeypatch.setitem(get_settings().pr_reviewer, "max_total_review_seconds", 0.02)
    reviewer = SimpleNamespace(ai_handler=MagicMock())

    with pytest.raises(FallbackEligibleError, match="0.02-second processing budget"):
        await run_deepagents_review(reviewer, MagicMock(), "model", "system", "user diff")

    create_agent.assert_not_called()


async def test_deepagents_timeout_includes_local_review_setup(monkeypatch):
    reviewer = _new_reviewer()
    reviewer.ai_handler = SimpleNamespace(main_pr_language=None)
    reviewer.git_provider.get_languages.return_value = {}
    local = MagicMock()
    local.get_num_of_files.return_value = 1
    local.get_files.return_value = ["app.py"]
    chat_model = AsyncMock(return_value="chat-model")

    @asynccontextmanager
    async def local_context(_provider):
        await asyncio.sleep(0.03)
        yield local

    class ImmediateAgent:
        async def ainvoke(self, request, config=None):
            return {"messages": [SimpleNamespace(type="ai", content="review: {}")]}

    async def run_agent_after_setup():
        with pytest.raises(FallbackEligibleError, match="processing budget"):
            await run_deepagents_review(reviewer, local, "model", "system", "user diff")

    monkeypatch.setattr("pr_agent.commands.pr_reviewer.local_review_provider", local_context)
    monkeypatch.setattr("pr_agent.algo.deepagents_review._chat_model", chat_model)
    monkeypatch.setattr(
        "pr_agent.algo.deepagents_review._create_read_only_agent", lambda *args, **kwargs: ImmediateAgent()
    )
    monkeypatch.setitem(get_settings().pr_reviewer, "max_total_review_seconds", 0.01)
    reviewer._run_review = AsyncMock(side_effect=run_agent_after_setup)

    await reviewer.run()

    chat_model.assert_not_awaited()


async def test_deepagents_timeout_interrupts_local_review_setup(monkeypatch):
    reviewer = _new_reviewer()
    reviewer._run_review = AsyncMock()
    reviewer.ai_handler = SimpleNamespace(main_pr_language=None)
    reviewer.git_provider.get_languages.return_value = {}
    settings = get_settings()
    monkeypatch.setitem(settings.config, "publish_output", False)
    monkeypatch.setitem(settings.config, "enable_auto_approval", False)
    monkeypatch.setitem(settings.config, "propagate_command_errors", True)
    monkeypatch.setitem(settings.pr_reviewer, "max_total_review_seconds", 0.02)

    setup_started = asyncio.Event()
    release_setup = asyncio.Event()

    @asynccontextmanager
    async def slow_context(_provider):
        setup_started.set()
        await release_setup.wait()
        local = MagicMock()
        local.get_files.return_value = ["app.py"]
        local.get_num_of_files.return_value = 1
        yield local

    monkeypatch.setattr("pr_agent.commands.pr_reviewer.local_review_provider", slow_context)

    review_task = asyncio.create_task(reviewer.run())
    await asyncio.wait_for(setup_started.wait(), 1)
    await asyncio.sleep(0.05)
    await asyncio.sleep(0)
    interrupted_before_release = review_task.done()
    release_setup.set()
    with pytest.raises(FallbackEligibleError, match="0.02-second processing budget"):
        await asyncio.wait_for(review_task, 1)

    assert interrupted_before_release
    reviewer._run_review.assert_not_called()


@pytest.mark.parametrize("budget", [270, 0])
async def test_deepagents_preserves_upstream_timeouts(monkeypatch, budget):
    error = TimeoutError("upstream request timed out")

    class FailingAgent:
        async def ainvoke(self, request, config=None):
            raise error

    monkeypatch.setattr("pr_agent.algo.deepagents_review._chat_model", AsyncMock(return_value="chat-model"))
    monkeypatch.setattr(
        "pr_agent.algo.deepagents_review._create_read_only_agent", lambda *args, **kwargs: FailingAgent()
    )
    monkeypatch.setitem(get_settings().pr_reviewer, "max_total_review_seconds", budget)

    with pytest.raises(TimeoutError) as caught:
        await run_deepagents_review(SimpleNamespace(ai_handler=MagicMock()), MagicMock(), "model", "system", "user")

    assert caught.value is error


def test_deepagents_recursion_and_budget_settings_are_bounded(monkeypatch):
    monkeypatch.setitem(get_settings().deepagents, "recursion_limit", "not-a-number")
    monkeypatch.setitem(get_settings().pr_reviewer, "max_total_review_seconds", "not-a-number")
    assert deepagents_review._deepagents_recursion_limit() == 25
    assert deepagents_review._deepagents_timeout_seconds() == 270.0

    for invalid_budget in (-1, "nan", "inf", 10**400):
        monkeypatch.setitem(get_settings().pr_reviewer, "max_total_review_seconds", invalid_budget)
        assert deepagents_review._deepagents_timeout_seconds() == 270.0

    monkeypatch.setitem(get_settings().deepagents, "recursion_limit", float("inf"))
    assert deepagents_review._deepagents_recursion_limit() == 25

    monkeypatch.setitem(get_settings().deepagents, "recursion_limit", 0)
    monkeypatch.setitem(get_settings().pr_reviewer, "max_total_review_seconds", 0)
    assert deepagents_review._deepagents_recursion_limit() == 25
    assert deepagents_review._deepagents_timeout_seconds() is None


def test_deepagents_observer_logs_only_progress_metadata(monkeypatch):
    messages = []
    warning_messages = []

    class Recorder:
        def info(self, message):
            messages.append(message)

        def warning(self, message):
            warning_messages.append(message)

    monkeypatch.setattr(deepagents_review, "get_logger", lambda: Recorder())
    observer = deepagents_review._new_deepagent_observer("model")
    run_id = "run-1"

    observer.on_chat_model_start(
        {}, [[HumanMessage(content="PROMPT_SECRET")]], run_id=run_id
    )
    observer.on_chat_model_end(None, run_id=run_id)
    observer.on_tool_start(
        {"name": "tavily_search"}, '{"query": "FILE_SECRET"}', run_id="tool-1"
    )
    observer.on_tool_end(ToolMessage(content="FILE_SECRET", tool_call_id="call-1"), run_id="tool-1")
    observer.log_summary()

    logged = "\n".join(messages + warning_messages)
    assert "model turn 1 started" in logged
    assert "tool turn 1 started" in logged
    assert "tool=tavily_search" in logged
    assert "model_turns=1, tool_turns=1" in logged
    assert "PROMPT_SECRET" not in logged
    assert "FILE_SECRET" not in logged


def _gitlab_search_provider(source_project_id=None):
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.id_project = "target-project"
    provider.mr = SimpleNamespace(source_branch="feature", target_branch="main")
    if source_project_id is not None:
        provider.mr.source_project_id = source_project_id
    project = MagicMock()
    provider.gl = SimpleNamespace(projects=MagicMock())
    provider.gl.projects.get.return_value = project
    return provider, project


def test_gitlab_search_uses_source_project_and_branch():
    provider, project = _gitlab_search_provider("fork-project")
    project.search.return_value = [{"path": "app.py"}, {"filename": "lib.py"}, {"bad": True}]

    assert provider.search_repository_files(
        query="needle", revision="source", sha="a" * 40, limit=10
    ) == [{"path": "app.py"}, {"path": "lib.py"}]
    provider.gl.projects.get.assert_called_once_with("fork-project", lazy=True)
    project.search.assert_called_once_with("blobs", "needle", ref="feature", per_page=10)


def test_azure_devops_search_uses_target_repository_and_branch():
    provider = AzureDevopsProvider.__new__(AzureDevopsProvider)
    provider.workspace_slug = "project"
    provider.repo_slug = "target-repo"
    target_repo = SimpleNamespace(name="target-repo", project=SimpleNamespace(id="project"))
    provider.pr = SimpleNamespace(
        source_ref_name="refs/heads/feature",
        target_ref_name="refs/heads/main",
        fork_source=None,
    )
    provider._get_repo = MagicMock(return_value=target_repo)
    search_client = MagicMock()
    search_client.fetch_code_search_results.return_value = SimpleNamespace(
        results=[SimpleNamespace(path="/app.py"), SimpleNamespace(path=None)]
    )
    provider._azure_devops_connection = SimpleNamespace(
        clients=SimpleNamespace(get_search_client=MagicMock(return_value=search_client))
    )

    assert provider.search_repository_files(
        query="needle", revision="target", sha="a" * 40, limit=10
    ) == [{"path": "/app.py"}]
    request = search_client.fetch_code_search_results.call_args.args[0]
    assert request.search_text == "needle"
    assert request.filters == {"Repository": ["target-repo"], "Branch": ["main"]}
    assert request.top == 10
    assert search_client.fetch_code_search_results.call_args.kwargs == {"project": "project"}


def test_azure_devops_search_rejects_forked_repositories():
    provider = AzureDevopsProvider.__new__(AzureDevopsProvider)
    provider.workspace_slug = "project"
    provider.repo_slug = "target-repo"
    source_repo = SimpleNamespace(
        name="source-repo", project=SimpleNamespace(id="source-project"), is_fork=True
    )
    provider.pr = SimpleNamespace(
        source_ref_name="refs/heads/feature",
        target_ref_name="refs/heads/main",
        fork_source=SimpleNamespace(repository=source_repo),
    )
    get_search_client = MagicMock()
    provider._azure_devops_connection = SimpleNamespace(
        clients=SimpleNamespace(get_search_client=get_search_client)
    )

    with pytest.raises(ValueError, match="does not support forked repositories"):
        provider.search_repository_files(query="needle", revision="source", sha="a" * 40, limit=10)

    get_search_client.assert_not_called()


def test_real_deepagents_package_constructs_the_read_only_agent():
    pytest.importorskip("deepagents")
    litellm = pytest.importorskip("langchain_litellm")
    from pr_agent.algo.deepagents_review import _create_read_only_agent

    agent = _create_read_only_agent(
        litellm.ChatLiteLLM(model="gpt-4o-mini", max_retries=0), MagicMock(), "system"
    )

    assert agent is not None


def test_host_system_instructions_remain_last(monkeypatch):
    monkeypatch.setitem(get_settings().config, "system_instructions", "HOST POLICY")
    captured = {}
    monkeypatch.setitem(sys.modules, "deepagents", SimpleNamespace(
        create_deep_agent=lambda **kwargs: captured.update(kwargs),
    ))
    monkeypatch.setitem(sys.modules, "deepagents.backends", SimpleNamespace(StateBackend=MagicMock()))
    monkeypatch.setitem(sys.modules, "deepagents.middleware", SimpleNamespace(
        FilesystemMiddleware=MagicMock(),
    ))

    from pr_agent.algo.deepagents_review import _create_read_only_agent

    _create_read_only_agent(MagicMock(), MagicMock(), "COMMAND POLICY")

    assert captured["system_prompt"].endswith("\n\nHOST POLICY")
    assert captured["system_prompt"].index("COMMAND POLICY") < captured["system_prompt"].index("Deepagents")


async def test_read_errors_are_returned_to_the_agent_without_aborting_the_review():
    pytest.importorskip("deepagents")
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    from pr_agent.algo.deepagents_review import _create_read_only_agent

    local = MagicMock()
    local.read_target_file.side_effect = ValueError("Could not read UTF-8 repository file: new.py")
    messages = iter([
        AIMessage(content="", tool_calls=[
            {"name": "read_target_file", "args": {"path": "new.py"}, "id": "read-1", "type": "tool_call"},
        ]),
        AIMessage(content="review:\n  key_issues_to_review: []\n"),
    ])
    class ToolCallingFakeChatModel(GenericFakeChatModel):
        def bind_tools(self, _tools, **_kwargs):
            return self

    agent = _create_read_only_agent(ToolCallingFakeChatModel(messages=messages), local, "system")

    result = await agent.ainvoke({"messages": [{"role": "user", "content": "review the diff"}]})

    tool_message = next(message for message in result["messages"] if message.type == "tool")
    assert tool_message.status == "error"
    assert "Could not read UTF-8 repository file: new.py" in tool_message.content
    assert _final_response(result) == "review:\n  key_issues_to_review: []"


async def test_mcp_transport_errors_are_returned_to_the_agent_without_aborting_the_review():
    pytest.importorskip("deepagents")
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool

    from pr_agent.algo.deepagents_review import _create_read_only_agent

    @tool("documentation_search")
    async def documentation_search() -> str:
        """Search external documentation."""
        raise ConnectionError("request to https://user:secret@example.test failed")

    messages = iter([
        AIMessage(content="", tool_calls=[
            {"name": "documentation_search", "args": {}, "id": "docs-1", "type": "tool_call"},
        ]),
        AIMessage(content="review:\n  key_issues_to_review: []\n"),
    ])

    class ToolCallingFakeChatModel(GenericFakeChatModel):
        def bind_tools(self, _tools, **_kwargs):
            return self

    agent = _create_read_only_agent(
        ToolCallingFakeChatModel(messages=messages), MagicMock(), "system",
        extra_tools=[documentation_search],
    )

    result = await agent.ainvoke({"messages": [{"role": "user", "content": "review the diff"}]})

    tool_message = next(message for message in result["messages"] if message.type == "tool")
    assert tool_message.status == "error"
    assert "ConnectionError" in tool_message.content
    assert "secret" not in tool_message.content
    assert _final_response(result) == "review:\n  key_issues_to_review: []"


def _publication_reviewer(diff_file):
    reviewer = _new_reviewer()
    reviewer.git_provider = MagicMock()
    reviewer.git_provider.get_files.return_value = ["app.py"]
    reviewer.git_provider.get_diff_files.return_value = [diff_file]
    reviewer.git_provider.get_pr_file_paths.return_value = ["app.py"]
    reviewer.git_provider.get_filtered_diff_file_names.return_value = []
    reviewer.git_provider.is_supported.side_effect = lambda capability: capability == "gfm_markdown"
    reviewer.git_provider.supports_review_finding_state.return_value = False
    reviewer.git_provider.supports_review_comment_identity.return_value = False
    reviewer.git_provider.should_publish_review_as_thread.return_value = False
    reviewer.git_provider.pr = SimpleNamespace()
    reviewer.patches_diff = "packed diff"
    reviewer.token_handler = MagicMock()
    reviewer.ai_handler = MagicMock()
    reviewer.ai_handler.chat_completion = AsyncMock()
    reviewer.prediction = None
    reviewer.prediction_data = None
    reviewer.remaining_files_list = []
    reviewer.partial_files_list = []
    reviewer.review_chunk_count = 1
    reviewer.review_failed_chunk_count = 0
    reviewer.low_confidence_filtered_count = 0
    reviewer.alias_notice = ""
    reviewer._review_commit = None
    reviewer._review_finding_state_in_play = lambda: False
    reviewer._review_comment_authorship_available = lambda: False
    reviewer._persistent_review_comment_exists = lambda: False
    reviewer._deliver_sink_output = AsyncMock()

    fitted = SimpleNamespace(system_prompt="system", user_prompt="user", optional_text="packed diff")
    budget = MagicMock()
    budget.fit_prompt_variable.return_value = fitted
    reviewer._review_attempt_budget = lambda _model: budget
    return reviewer


async def test_agent_prediction_uses_the_normal_persistent_review_output(monkeypatch):
    prediction = "review:\n  key_issues_to_review: []\n"
    diff_file = FilePatchInfo("answer = 40\n", "answer = 42\n", "@@ -1 +1 @@\n-answer = 40\n+answer = 42\n", "app.py")
    reviewer = _publication_reviewer(diff_file)
    settings = get_settings()
    monkeypatch.setitem(settings.config, "publish_output", True)
    monkeypatch.setitem(settings.config, "is_auto_command", True)
    monkeypatch.setitem(settings.pr_reviewer, "persistent_comment", True)
    monkeypatch.setitem(settings.pr_reviewer, "inline_key_issues", False)
    monkeypatch.setitem(settings.pr_reviewer, "enable_review_labels_effort", False)
    monkeypatch.setitem(settings.pr_reviewer, "enable_review_labels_security", False)
    monkeypatch.setitem(settings.pr_reviewer, "enable_help_text", False)
    monkeypatch.setitem(settings.pr_reviewer, "publish_output_no_suggestions", True)
    agent = AsyncMock(return_value=prediction)
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.run_deepagents_review", agent)
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.extract_and_cache_pr_tickets", AsyncMock())

    async def prepare(_model):
        reviewer.prediction = await reviewer._get_prediction("model")

    monkeypatch.setattr(reviewer, "_prepare_prediction", prepare)

    async def retry(callback, **_kwargs):
        await callback("model")

    monkeypatch.setattr("pr_agent.commands.pr_reviewer.retry_with_fallback_models", retry)

    await reviewer._run_review()

    agent.assert_awaited_once_with(reviewer, reviewer.git_provider, "model", "system", "user")
    reviewer.ai_handler.chat_completion.assert_not_called()
    reviewer.git_provider.publish_persistent_comment.assert_called_once()
    published = reviewer.git_provider.publish_persistent_comment.call_args.args[0]
    assert "PR Reviewer Guide" in published
    reviewer.git_provider.publish_comment.assert_not_called()


async def test_local_diff_failure_uses_review_failure_path_without_classic_fallback(monkeypatch):
    reviewer = _new_reviewer()
    reviewer._run_review = AsyncMock()
    reviewer._run_per_commit = AsyncMock()
    settings = get_settings()
    monkeypatch.setitem(settings.config, "publish_output", True)
    monkeypatch.setitem(settings.config, "is_auto_command", False)
    monkeypatch.setitem(settings.config, "propagate_command_errors", False)
    monkeypatch.setitem(settings.config, "enable_auto_approval", True)
    monkeypatch.setitem(settings.pr_reviewer, "publish_review_failure_comment", True)
    reviewer.git_provider.supports_comment_editing.return_value = False
    reviewer.git_provider.revoke_auto_approval.return_value = True

    @asynccontextmanager
    async def failed_context(_provider):
        raise RuntimeError("local comparison failed")
        yield

    monkeypatch.setattr("pr_agent.commands.pr_reviewer.local_review_provider", failed_context)

    await reviewer.run()

    reviewer._run_review.assert_not_called()
    reviewer._run_per_commit.assert_not_called()
    reviewer.git_provider.revoke_auto_approval.assert_called_once()
    reviewer.git_provider.publish_comment.assert_called_once_with("Failed to review PR")


def test_gitlab_search_retries_transient_connection_failures():
    provider, project = _gitlab_search_provider()
    project.search.side_effect = [RequestsConnectionError(), [{"path": "app.py"}]]

    assert provider.search_repository_files(
        query="needle", revision="source", sha="a" * 40, limit=10
    ) == [{"path": "app.py"}]
    assert project.search.call_count == 2


def test_gitlab_search_fails_after_two_connection_errors():
    provider, project = _gitlab_search_provider()
    project.search.side_effect = RequestsConnectionError()

    with pytest.raises(RequestsConnectionError):
        provider.search_repository_files(query="needle", revision="source", sha="a" * 40, limit=10)
    assert project.search.call_count == 2
