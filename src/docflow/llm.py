"""Optional LLM backend.

The pipeline runs fully offline by default (regex extraction + extractive
answers). Set DOCFLOW_LLM=anthropic and ANTHROPIC_API_KEY to let Claude handle
extraction and answer synthesis instead. The offline path is what the test
suite and CI exercise; the LLM path is a thin adapter and is not covered by CI.
"""
from __future__ import annotations

import os
from typing import Protocol


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class AnthropicLLM:
    def __init__(self, model: str | None = None):
        import anthropic  # imported lazily so the offline path needs no extra deps

        self._client = anthropic.Anthropic()
        self._model = model or os.environ.get("DOCFLOW_MODEL", "claude-sonnet-5-5")

    def complete(self, system: str, user: str) -> str:
        msg = self._client.messages.create(
            model=self._model, max_tokens=800, system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def get_llm() -> LLM | None:
    if os.environ.get("DOCFLOW_LLM", "").lower() == "anthropic":
        return AnthropicLLM()
    return None
