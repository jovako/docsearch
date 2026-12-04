"""Clients for the OpenAI-compatible Privatemode proxy: one place that builds
the connection, plus the chat model used to answer questions.

`openai` is imported lazily so the tests (which use fakes) never need it.
"""
import os
from typing import Protocol


def make_client(cfg: dict):
    from openai import OpenAI

    api = cfg["llm_api"]
    return OpenAI(
        base_url=api["base_url"],
        api_key=os.environ.get(api["api_key_env"], "") or "unset",
    )


class ChatModel(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> str: ...


class ApiChat:
    def __init__(self, cfg: dict, temperature: float = 0.2):
        self.client = make_client(cfg)
        self.model = cfg["llm_api"]["chat_model"]
        # Low temperature: we want faithful summaries of the excerpts, not creativity.
        self.temperature = temperature

    def complete(self, messages: list[dict[str, str]]) -> str:
        r = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=self.temperature
        )
        return r.choices[0].message.content or ""
