"""Agent loop with a scripted model: tools run, results go back, limits hold."""
import io
import json

import pytest

from src.agent import MAX_READ_PAGES, RunLog, Toolbox, run_agent
from src.ingest import ingest
from src.llm import Reply, ToolCall
from src.store import Store
from tests.fakes import FakeEmbedder


class ScriptedChat:
    """Plays back replies in order; records the messages and tools of each request."""

    def __init__(self, *replies: Reply):
        self.replies = list(replies)
        self.requests: list[tuple[list, list | None]] = []

    def chat(self, messages, tools=None):
        self.requests.append(([dict(m) for m in messages], tools))
        return self.replies.pop(0)


def call(name, n=1, **args):
    return ToolCall(id=f"c{n}", name=name, arguments=json.dumps(args))


@pytest.fixture
def lib(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    docs = tmp_path / "docs"
    (docs / "Skripte").mkdir(parents=True)
    pdf = pymupdf.open()
    for i in range(1, 8):
        pdf.new_page().insert_text((72, 72), f"Seite {i}: Thermodynamik Kapitel {i}")
    pdf.save(docs / "Skripte" / "theorie1.pdf")
    (docs / "MScModuleManual.md").write_text("The module Statistical Physics awards 6 CP.")
    (tmp_path / "secret.txt").write_text("top secret")
    store = Store(tmp_path / "index.sqlite")
    emb = FakeEmbedder()
    ingest(docs, store, emb, max_tokens=500, overlap_tokens=60, log=lambda _: None)
    yield Toolbox(store, emb, docs), tmp_path
    store.close()


def quiet_log(tmp_path=None):
    return RunLog(tmp_path / "log.jsonl" if tmp_path else None, out=io.StringIO())


def tool_results(chat: ScriptedChat) -> list[str]:
    """Contents of the tool messages the model saw in its last request."""
    return [m["content"] for m in chat.requests[-1][0] if m["role"] == "tool"]


def test_direct_answer_needs_no_tools(lib):
    tools, _ = lib
    chat = ScriptedChat(Reply("Hallo."))
    r = run_agent(chat, tools, "Hi", quiet_log())
    assert (r.answer, r.tool_calls, r.finished) == ("Hallo.", 0, True)
    assert chat.requests[0][1]  # tools were offered


def test_search_result_goes_back_linked_to_the_call(lib):
    tools, _ = lib
    chat = ScriptedChat(
        Reply(None, [call("search", query="CP Statistical Physics")]),
        Reply("6 CP (MScModuleManual.md)."),
    )
    r = run_agent(chat, tools, "How many CP?", quiet_log())
    assert r.answer == "6 CP (MScModuleManual.md)." and r.tool_calls == 1
    msgs = chat.requests[1][0]
    assert msgs[-2]["role"] == "assistant" and msgs[-2]["tool_calls"][0]["id"] == "c1"
    assert msgs[-1]["role"] == "tool" and msgs[-1]["tool_call_id"] == "c1"
    assert "[MScModuleManual.md]" in msgs[-1]["content"]


def test_list_docs_and_read_pages(lib):
    tools, _ = lib
    chat = ScriptedChat(
        Reply(None, [call("list_docs", 1), call("read_doc", 2, doc="theorie1", first_page=2, last_page=3)]),
        Reply("done"),
    )
    run_agent(chat, tools, "q", quiet_log())
    listing, pages = tool_results(chat)
    assert "Skripte/theorie1.pdf (7 pages)" in listing and "MScModuleManual.md (no pages)" in listing
    assert "[Skripte/theorie1.pdf, p. 2]" in pages and "Kapitel 3" in pages and "Kapitel 4" not in pages


@pytest.mark.parametrize(
    "bad_call, message",
    [
        (call("read_doc", doc="theorie1", first_page=1, last_page=MAX_READ_PAGES + 1), "at most"),
        (call("read_doc", doc="theorie1"), "give first_page and last_page"),
        (call("read_doc", doc="theorie1", first_page=9), "has 7 pages"),
        (call("read_doc", doc="../secret.txt"), "no indexed document"),
        (call("search", doc="nope", query="x"), "no indexed document"),
        (call("search"), "wrong arguments"),
        (call("delete_everything"), "unknown tool"),
        (ToolCall("c1", "search", "{query: x"), "not valid JSON"),
    ],
)
def test_mistakes_become_error_results_and_the_loop_continues(lib, bad_call, message):
    tools, _ = lib
    chat = ScriptedChat(Reply(None, [bad_call]), Reply("sorry"))
    r = run_agent(chat, tools, "q", quiet_log())
    [result] = tool_results(chat)
    assert result.startswith("error:") and message in result
    assert r.finished and r.answer == "sorry"


def test_secret_outside_docs_is_never_returned(lib):
    tools, _ = lib
    chat = ScriptedChat(Reply(None, [call("read_doc", doc="secret")]), Reply("no"))
    run_agent(chat, tools, "q", quiet_log())
    assert "top secret" not in tool_results(chat)[0]


def test_call_limit_forces_an_answer_without_tools(lib):
    tools, _ = lib
    loop = [Reply(None, [call("list_docs", n)]) for n in range(1, 4)]
    chat = ScriptedChat(*loop, Reply("partial answer"))
    r = run_agent(chat, tools, "q", quiet_log(), max_tool_calls=3)
    assert (r.answer, r.tool_calls, r.finished) == ("partial answer", 3, False)
    final_messages, final_tools = chat.requests[-1]
    assert final_tools is None
    assert "limit" in final_messages[-1]["content"]


def test_calls_past_the_limit_in_one_reply_still_get_results(lib):
    tools, _ = lib
    chat = ScriptedChat(Reply(None, [call("list_docs", 1), call("list_docs", 2)]), Reply("ok"))
    r = run_agent(chat, tools, "q", quiet_log(), max_tool_calls=1)
    results = tool_results(chat)
    assert len(results) == 2 and results[1] == "error: tool call limit reached"
    assert not r.finished


def test_every_call_is_printed_and_logged(lib):
    tools, tmp_path = lib
    out = io.StringIO()
    log = RunLog(tmp_path / "logs" / "run.jsonl", out=out)
    chat = ScriptedChat(
        Reply(None, [call("search", 1, query="Thermodynamik", doc="theorie1"), call("read_doc", 2, doc="nope")]),
        Reply("Antwort"),
    )
    run_agent(chat, tools, "Was steht zur Thermodynamik?", log)

    printed = out.getvalue().splitlines()
    assert printed[0].startswith("[1] search(query='Thermodynamik', doc='theorie1') -> ")
    assert printed[1].startswith("[2] read_doc(doc='nope') -> error: no indexed document")

    events = [json.loads(line) for line in (tmp_path / "logs" / "run.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events] == ["question", "tool_call", "tool_call", "answer"]
    first = events[1]
    assert first["tool"] == "search" and first["ok"] is True
    assert json.loads(first["arguments"]) == {"query": "Thermodynamik", "doc": "theorie1"}
    assert "Kapitel" in first["result"]  # full result kept for inspection
    assert events[2]["ok"] is False
    assert events[3] == {**events[3], "answer": "Antwort", "tool_calls": 2, "finished": True}
