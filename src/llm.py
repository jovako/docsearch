"""Clients for the OpenAI-compatible Privatemode proxy: one place that builds
the connection, plus the chat model used to answer questions.

`openai` is imported lazily so the tests (which use fakes) never need it.
"""
import os
from dataclasses import dataclass, field
from typing import Any, Protocol


def make_client(cfg: dict):
    from openai import OpenAI

    api = cfg["llm_api"]
    return OpenAI(
        base_url=api["base_url"],
        api_key=os.environ.get(api["api_key_env"], "") or "unset",
    )


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text, exactly as the model wrote it; may be invalid


@dataclass
class Reply:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)


class ChatModel(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> str: ...


class ToolChatModel(Protocol):
    def chat(self, messages: list[dict[str, Any]], tools: list[dict] | None = None) -> Reply: ...


class ApiChat:
    def __init__(self, cfg: dict, temperature: float = 0.2):
        self.client = make_client(cfg)
        self.model = cfg["llm_api"]["chat_model"]
        # Low temperature: we want faithful summaries of the excerpts, not creativity.
        self.temperature = temperature

    def complete(self, messages: list[dict[str, str]]) -> str:
        return self.chat(messages).content or ""

    def chat(self, messages: list[dict[str, Any]], tools: list[dict] | None = None) -> Reply:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if tools:  # some servers reject an empty tools list
            kwargs["tools"] = tools
        m = self.client.chat.completions.create(**kwargs).choices[0].message
        return Reply(
            content=m.content,
            tool_calls=[ToolCall(c.id, c.function.name, c.function.arguments) for c in (m.tool_calls or [])],
        )
