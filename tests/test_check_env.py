"""Chat and tool-calling checks against a scripted fake of the OpenAI client."""
from types import SimpleNamespace as NS

from src.check_env import check_chat, check_tool_calling


def reply(content=None, tool_calls=None, **extra):
    return NS(choices=[NS(message=NS(content=content, tool_calls=tool_calls, **extra))])


def tool_call(name="count_pages", arguments='{"document": "MScModuleManual.pdf"}'):
    return NS(id="call_1", function=NS(name=name, arguments=arguments))


class FakeClient:
    """Returns the scripted replies in order (an Exception is raised instead)
    and records every request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_chat_ok(capsys):
    assert check_chat(FakeClient(reply("OK")), "glm") is True
    assert "replied: 'OK'" in capsys.readouterr().out


def test_chat_empty_or_error_fails():
    assert check_chat(FakeClient(reply("")), "glm") is False
    assert check_chat(FakeClient(RuntimeError("model not found")), "glm") is False


def test_chat_warns_about_inline_reasoning(capsys):
    assert check_chat(FakeClient(reply("<think>hmm</think>OK")), "glm") is True
    assert "<think>" in capsys.readouterr().out


def test_tool_round_trip_ok():
    client = FakeClient(reply(tool_calls=[tool_call()]), reply("It has 96 pages."))
    assert check_tool_calling(client, "glm") is True
    first, second = client.requests
    assert first["tools"][0]["function"]["name"] == "count_pages"
    # The tool result goes back linked to the model's call.
    assistant, tool = second["messages"][-2:]
    assert assistant["tool_calls"][0]["id"] == "call_1"
    assert tool == {"role": "tool", "tool_call_id": "call_1", "content": "96"}


def test_tools_rejected_by_server():
    assert check_tool_calling(FakeClient(RuntimeError("tool choice requires --enable-auto-tool-choice")), "glm") is False


def test_model_answers_without_calling_the_tool():
    assert check_tool_calling(FakeClient(reply("Probably 100 pages.")), "glm") is False


def test_broken_tool_arguments():
    assert check_tool_calling(FakeClient(reply(tool_calls=[tool_call(arguments="{document: x")])), "glm") is False


def test_answer_ignoring_tool_result():
    client = FakeClient(reply(tool_calls=[tool_call()]), reply("I can't tell."))
    assert check_tool_calling(client, "glm") is False
