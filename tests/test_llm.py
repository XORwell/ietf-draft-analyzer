"""Tests for the provider-neutral language-model client."""

from __future__ import annotations

import json
import sys

import httpx
import pytest

from ietf_analyzer.config import Config
from ietf_analyzer.llm import CommandClient, LLMError, OpenAICompatClient, make_client


def _cfg(tmp_path, **kw) -> Config:
    return Config(data_dir=str(tmp_path), db_path=str(tmp_path / "t.db"), **kw)


def _openai(tmp_path, handler, **kw) -> OpenAICompatClient:
    cfg = _cfg(tmp_path, llm_provider="openai", llm_model="big", llm_model_cheap="small", **kw)
    return OpenAICompatClient(cfg, transport=httpx.MockTransport(handler))


def _answer(text="hello", finish="stop"):
    return {"choices": [{"message": {"content": text}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7}}


# ── model names ───────────────────────────────────────────────────────


def test_model_for_keeps_claude_defaults_and_honours_overrides(tmp_path):
    cfg = _cfg(tmp_path)
    assert cfg.model_for() == cfg.claude_model
    assert cfg.model_for(cheap=True) == cfg.claude_model_cheap

    other = _cfg(tmp_path, llm_provider="openai", llm_model="big")
    assert other.model_for() == "big"
    assert other.model_for(cheap=True) == "big"  # no cheap model set

    cli = _cfg(tmp_path, llm_provider="command", llm_command="codex exec -")
    assert cli.model_for() == "command:codex"


# ── OpenAI-compatible provider ────────────────────────────────────────


def test_openai_sends_model_system_prompt_and_key(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=_answer())

    client = _openai(tmp_path, handler, llm_base_url="https://llm.example/v1/")
    text, tokens_in, tokens_out = client.complete("hi", max_tokens=100, cheap=True, system="be brief")

    assert (text, tokens_in, tokens_out) == ("hello", 11, 7)
    assert seen["url"] == "https://llm.example/v1/chat/completions"
    assert seen["auth"] == "Bearer test-key"
    assert seen["body"]["model"] == "small"
    assert seen["body"]["messages"] == [
        {"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"},
    ]
    assert seen["body"]["max_completion_tokens"] == 100


def test_openai_falls_back_to_max_tokens_for_older_servers(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if "max_completion_tokens" in body:
            return httpx.Response(400, json={"error": "unknown field max_completion_tokens"})
        return httpx.Response(200, json=_answer())

    client = _openai(tmp_path, handler)
    assert client.complete("a")[0] == "hello"
    assert client.complete("b")[0] == "hello"

    assert ["max_tokens" in b for b in bodies] == [False, True, True]
    assert "authorization" not in {k.lower() for k in client.http.headers}


def test_openai_errors_become_llm_errors(tmp_path):
    with pytest.raises(LLMError, match="HTTP 401"):
        _openai(tmp_path, lambda r: httpx.Response(401, text="bad key")).complete("x")
    with pytest.raises(LLMError, match="output limit"):
        _openai(tmp_path, lambda r: httpx.Response(200, json=_answer("", "length"))).complete("x")
    with pytest.raises(LLMError, match="unexpected response"):
        _openai(tmp_path, lambda r: httpx.Response(200, json={"nope": 1})).complete("x")


def test_token_scale_raises_the_output_limit(tmp_path):
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=_answer())

    _openai(tmp_path, handler, llm_token_scale=4.0).complete("x", max_tokens=500)
    assert seen["max_completion_tokens"] == 2000


def test_openai_without_model_is_refused(tmp_path):
    with pytest.raises(LLMError, match="no model is set"):
        make_client(_cfg(tmp_path, llm_provider="openai"))


# ── command provider ──────────────────────────────────────────────────


def test_command_provider_pipes_prompt_and_reads_stdout(tmp_path):
    script = "import sys; print(sys.stdin.read().upper())"
    cfg = _cfg(tmp_path, llm_provider="command", llm_command=f'{sys.executable} -c "{script}"')
    client = make_client(cfg)

    assert isinstance(client, CommandClient)
    assert client.complete("ping", system="sys") == ("SYS\n\nPING", 0, 0)


def test_command_provider_reports_failures(tmp_path):
    failing = _cfg(tmp_path, llm_provider="command",
                   llm_command=f'{sys.executable} -c "import sys; sys.stderr.write(\'boom\'); sys.exit(3)"')
    with pytest.raises(LLMError, match="exited with 3: boom"):
        make_client(failing).complete("x")
    with pytest.raises(LLMError, match="llm_command is empty"):
        make_client(_cfg(tmp_path, llm_provider="command"))
    with pytest.raises(LLMError, match="unknown llm_provider"):
        make_client(_cfg(tmp_path, llm_provider="nope"))


# ── analyzer goes through the configured provider ─────────────────────


def test_analyzer_rates_a_draft_through_the_command_provider(tmp_db, sample_draft, tmp_path):
    reply = json.dumps({"n": 4, "m": 3, "o": 2, "mo": 3, "r": 5, "s": "ok", "c": ["A2A protocols"]})
    script = tmp_path / "fake_llm.py"
    script.write_text(f"import sys; sys.stdin.read(); print({reply!r})")
    tmp_db.config.llm_provider = "command"
    tmp_db.config.llm_command = f"{sys.executable} {script}"
    tmp_db.upsert_draft(sample_draft)

    from ietf_analyzer.analyzer import Analyzer

    rating = Analyzer(tmp_db.config, tmp_db).rate_draft(sample_draft.name)

    assert rating is not None and rating.novelty == 4 and rating.categories == ["A2A protocols"]
    cached = tmp_db.conn.execute("SELECT model FROM llm_cache").fetchone()
    assert cached["model"].startswith("command:")
