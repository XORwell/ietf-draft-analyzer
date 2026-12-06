"""Language-model access for the optional analysis steps, independent of one vendor.

Three providers, chosen with ``llm_provider`` (env ``IETF_ANALYZER_LLM_PROVIDER``):

``anthropic`` (default)
    The Anthropic API. Key: ``ANTHROPIC_API_KEY``. Models: ``claude_model`` and
    ``claude_model_cheap`` unless ``llm_model`` / ``llm_model_cheap`` are set.

``openai``
    Any server that speaks the OpenAI chat-completions protocol: OpenAI itself,
    OpenRouter, Mistral, Groq, a local Ollama (``http://localhost:11434/v1``),
    vLLM and others. Set ``llm_base_url`` and ``llm_model``; the key is read
    from the variable named in ``llm_api_key_env`` (default ``OPENAI_API_KEY``)
    and may be absent for local servers.

``command``
    Any command-line tool that reads a prompt on stdin and prints the answer,
    for example a coding-agent CLI in non-interactive mode. Set ``llm_command``.
    Token counts are not available and are recorded as 0.

Every provider returns ``(text, input_tokens, output_tokens)`` and raises
``LLMError`` on failure, so callers do not depend on a vendor SDK.
"""

from __future__ import annotations

import os
import shlex
import subprocess

import httpx

from .config import Config

PROVIDERS = ("anthropic", "openai", "command")


class LLMError(Exception):
    """A language-model call failed or the provider is not usable."""


class LLMClient:
    """Common interface of all providers."""

    def __init__(self, config: Config):
        self.config = config

    def _max_tokens(self, max_tokens: int) -> int:
        return max(1, int(max_tokens * self.config.llm_token_scale))

    def complete(self, prompt: str, max_tokens: int = 512, cheap: bool = False,
                 system: str | None = None) -> tuple[str, int, int]:
        raise NotImplementedError


class AnthropicClient(LLMClient):
    def __init__(self, config: Config):
        super().__init__(config)
        import anthropic

        self._anthropic = anthropic
        try:
            self.client = anthropic.Anthropic()
        except Exception as e:
            raise LLMError(
                "No Anthropic API key found. Set ANTHROPIC_API_KEY, or choose another "
                "provider with IETF_ANALYZER_LLM_PROVIDER (openai, command)."
            ) from e

    def complete(self, prompt, max_tokens=512, cheap=False, system=None):
        kwargs = {"system": system} if system else {}
        try:
            resp = self.client.messages.create(
                model=self.config.model_for(cheap),
                max_tokens=self._max_tokens(max_tokens),
                messages=[{"role": "user", "content": prompt}],
                **kwargs,
            )
        except self._anthropic.APIError as e:
            raise LLMError(f"Anthropic API error: {e}") from e
        # Newer models may emit a thinking block before the text block
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        return text, resp.usage.input_tokens, resp.usage.output_tokens


class OpenAICompatClient(LLMClient):
    """Chat completions against any OpenAI-compatible endpoint."""

    def __init__(self, config: Config, transport: httpx.BaseTransport | None = None):
        super().__init__(config)
        if not config.llm_model:
            raise LLMError(
                "llm_provider is 'openai' but no model is set. "
                "Set llm_model (and optionally llm_model_cheap), e.g. IETF_ANALYZER_LLM_MODEL."
            )
        headers = {}
        key = os.environ.get(config.llm_api_key_env, "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        self.http = httpx.Client(
            base_url=config.llm_base_url.rstrip("/"), headers=headers, timeout=300,
            transport=transport,
        )
        # Newer OpenAI models want max_completion_tokens, many compatible servers
        # only know max_tokens. Start with the new name and fall back once.
        self._limit_param = "max_completion_tokens"

    def complete(self, prompt, max_tokens=512, cheap=False, system=None):
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        body = {"model": self.config.model_for(cheap), "messages": messages}
        limit = self._max_tokens(max_tokens)
        try:
            resp = self.http.post("/chat/completions", json={**body, self._limit_param: limit})
            if (resp.status_code == 400 and self._limit_param == "max_completion_tokens"
                    and "max_completion_tokens" in resp.text):
                self._limit_param = "max_tokens"
                resp = self.http.post("/chat/completions", json={**body, "max_tokens": limit})
        except httpx.HTTPError as e:
            raise LLMError(f"request to {self.config.llm_base_url} failed: {e}") from e
        if resp.status_code != 200:
            raise LLMError(f"{self.config.llm_base_url} answered HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            data = resp.json()
            choice = data["choices"][0]
            text = (choice["message"].get("content") or "").strip()
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected response from {self.config.llm_base_url}: {resp.text[:300]}") from e
        if not text and choice.get("finish_reason") == "length":
            raise LLMError(
                "the model hit its output limit before producing any text "
                "(reasoning models spend output tokens on thinking); raise llm_token_scale"
            )
        usage = data.get("usage") or {}
        return text, int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)


class CommandClient(LLMClient):
    """Pipes the prompt to a command and reads the answer from its stdout."""

    def __init__(self, config: Config):
        super().__init__(config)
        self.argv = shlex.split(config.llm_command)
        if not self.argv:
            raise LLMError(
                "llm_provider is 'command' but llm_command is empty. Set it to a command "
                "that reads a prompt on stdin and prints the answer."
            )

    def complete(self, prompt, max_tokens=512, cheap=False, system=None):
        text_in = f"{system}\n\n{prompt}" if system else prompt
        try:
            proc = subprocess.run(
                self.argv, input=text_in, capture_output=True, text=True,
                timeout=self.config.llm_command_timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            raise LLMError(f"command {self.argv[0]!r} failed: {e}") from e
        if proc.returncode != 0:
            raise LLMError(
                f"command {self.argv[0]!r} exited with {proc.returncode}: {proc.stderr.strip()[:300]}"
            )
        return proc.stdout.strip(), 0, 0


def make_client(config: Config) -> LLMClient:
    """The client for the configured provider."""
    provider = config.llm_provider
    if provider == "anthropic":
        return AnthropicClient(config)
    if provider == "openai":
        return OpenAICompatClient(config)
    if provider == "command":
        return CommandClient(config)
    raise LLMError(f"unknown llm_provider {provider!r}; choose one of {', '.join(PROVIDERS)}")
