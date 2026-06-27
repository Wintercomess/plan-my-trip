"""Thin wrapper around an OpenAI-compatible chat endpoint.

Targets the NRP Managed LLMs (free for CSUF students), but works with any
OpenAI-compatible server. Configuration comes from environment variables, which
can also be supplied via a local `.env` file in the project root:

    NRP_API_KEY    your key
    NRP_BASE_URL   default https://ellm.nrp-nautilus.io/v1
    NRP_MODEL      default gpt-oss  (others: qwen3, minimax-m2, gemma, ...)

The wrapper is deliberately fail-soft: if the key is missing or a call errors,
`chat()` returns None and the caller falls back to a rule-based path. This keeps
the constraint solver and route optimizer (the project's core) fully usable
with no network access.
"""
from __future__ import annotations

import os
from typing import List, Optional


def load_env_file(path: Optional[str] = None) -> None:
    """Load KEY=VALUE lines from a local .env file into the environment.

    Existing environment variables take precedence (setdefault), so an explicit
    `set NRP_MODEL=...` still wins. Missing file is silently ignored. This avoids
    adding python-dotenv as a dependency.
    """
    if path is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, ".env")
    if not os.path.exists(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key:
                    os.environ.setdefault(key, val)
    except OSError:
        pass


# load .env as soon as this module is imported, before any client is built
load_env_file()


class LLMClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 60.0,
    ):
        self.api_key = api_key or os.getenv("NRP_API_KEY")
        self.base_url = base_url or os.getenv("NRP_BASE_URL", "https://ellm.nrp-nautilus.io/v1")
        self.model = model or os.getenv("NRP_MODEL", "gpt-oss")
        self.timeout = timeout
        self._client = None
        self._last_error: Optional[str] = None

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
        except ImportError as e:
            self._last_error = f"openai package not installed: {e}"
            return None
        try:
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)
        except Exception as e:
            self._last_error = str(e)
            return None
        return self._client

    def chat(
        self,
        messages: List[dict],
        temperature: float = 0.2,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> Optional[str]:
        """Return the assistant message text, or None if unavailable/errored."""
        if not self.available:
            self._last_error = "no API key configured"
            return None
        client = self._ensure_client()
        if client is None:
            return None
        kwargs = dict(model=self.model, messages=messages,
                      temperature=temperature, max_tokens=max_tokens)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content
        except Exception as e:
            self._last_error = str(e)
            if json_mode:
                try:
                    kwargs.pop("response_format", None)
                    resp = client.chat.completions.create(**kwargs)
                    return resp.choices[0].message.content
                except Exception as e2:
                    self._last_error = str(e2)
            return None

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error
