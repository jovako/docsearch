"""LangGraph version: routing, follow-ups from memory, agent subgraph, parallel
summaries, and the logging callback. Offline: a rule-based fake chat model."""
import io
import json
import os
from typing import Any, Callable

import pytest

pytest.importorskip("langgraph")

from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, BaseMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from pydantic import Field  # noqa: E402

from src.agent import RunLog, Toolbox  # noqa: E402
from src.graph import Deps, build_graph, parse_route, run_turn, split_parts  # noqa: E402
from src.ingest import ingest  # noqa: E402
from src.store import Store  # noqa: E402
from tests.fakes import FakeEmbedder  # noqa: E402


class RuleChat(BaseChatModel):
    """Answers with respond(kind, messages), where kind says which prompt is asking
    (router / answer / agent / part / combine / final). Records every request.
    Rule-based rather than scripted in order, because summary parts run in parallel."""

    respond: Callable[[str, list[BaseMessage]], AIMessage]
    requests: list[tuple[str, list[BaseMessage], bool]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "rule-chat"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        system = messages[0].content if messages and messages[0].type == "system" else ""
        if "You route" in system:
            kind = "router"
        elif "numbered document excerpts" in system:
            kind = "answer"
        elif "one part of a document" in system:
            kind = "part"
        elif "combine partial summaries" in system:
            kind = "combine"
        elif "tool limit is reached" in str(messages[-1].content):
            kind = "final"
        else:
            kind = "agent"
        self.requests.append((kind, list(messages), bool(kwargs.get("tools"))))
        return ChatResult(generations=[ChatGeneration(message=self.respond(kind, messages))])

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools)

    def of_kind(self, kind: str) -> list[tuple[list[BaseMessage], bool]]:
        return [(m, t) for k, m, t in self.requests if k == kind]


def route_json(route: str, question: str, doc: str | None = None, pages: str | None = None) -> AIMessage:
    return AIMessage(json.dumps({"route": route, "question": question, "doc": doc, "pages": pages}))


def tool_call(name: str, n: int = 1, **args) -> dict:
    return {"name": name, "args": args, "id": f"c{n}", "type": "tool_call"}


@pytest.fixture
def lib(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    docs = tmp_path / "docs"
    (docs / "Skripte").mkdir(parents=True)
    pdf = pymupdf.open()
    for i in range(1, 8):
        pdf.new_page().insert_text((72, 72), f"Seite {i}: Thermodynamik Kapitel {i}")
    pdf.save(docs / "Skripte" / "theorie1.pdf")
    (docs / "MScModuleManual.md").write_text("The module Statistical Physics awards 6 CP in the master.")
    (docs / "BScPhysik.md").write_text("Das Modul Quantenmechanik hat 8 LP im Bachelor.")
    store = Store(tmp_path / "index.sqlite")
    emb = FakeEmbedder()
    ingest(docs, store, emb, max_tokens=500, overlap_tokens=60, log=lambda _: None)
    yield Toolbox(store, emb, docs), tmp_path
    store.close()


def make(lib, respond, **kw):
    toolbox, tmp_path = lib
    chat = RuleChat(respond=respond)
    log = RunLog(tmp_path / "log.jsonl", out=io.StringIO())
    graph = build_graph(Deps(chat, toolbox, log, top_k=3, **kw), InMemorySaver())
    return chat, graph, log


def answer_of(state) -> str:
    return state["messages"][-1].content


def events(log: RunLog) -> list[dict]:
    return [json.loads(line) for line in log.path.read_text().splitlines()]


def test_tracing_to_langsmith_is_forced_off():
    assert os.environ["LANGSMITH_TRACING"] == "false" and os.environ["LANGCHAIN_TRACING_V2"] == "false"


def test_follow_up_sees_the_conversation_and_searches_a_standalone_question(lib):
    def respond(kind, messages):
        if kind == "router":
            if "Und im Master" in messages[-1].content:
                return route_json("answer", "Wie viele CP hat Statistical Physics im Master?")
            return route_json("answer", "Wie viele LP hat Quantenmechanik?")
        question = messages[-1].content.rsplit("Question: ", 1)[-1]
        return AIMessage("8 LP [1]" if "Quantenmechanik" in question else "6 CP [1]")

    chat, graph, log = make(lib, respond)
    first = run_turn(graph, log, "t1", "Wie viele LP hat Quantenmechanik?")
    assert answer_of(first) == "8 LP [1]" and first["route"] == "answer"
    second = run_turn(graph, log, "t1", "Und im Master?")
    assert answer_of(second) == "6 CP [1]"

    # The router saw the first exchange; the answer prompt got the rewritten question.
    router_msgs, _ = chat.of_kind("router")[1]
    assert [m.content for m in router_msgs[1:3]] == ["Wie viele LP hat Quantenmechanik?", "8 LP [1]"]
    answer_msgs, _ = chat.of_kind("answer")[1]
    assert answer_msgs[-1].content.endswith("Question: Wie viele CP hat Statistical Physics im Master?")
    assert second["sources"][0]["label"].startswith("[1] ")
    assert len(second["messages"]) == 4  # two questions, two answers; no tool traffic stored

    # A different thread starts empty.
    run_turn(graph, log, "t2", "Hallo?")
    router_msgs, _ = chat.of_kind("router")[2]
    assert len(router_msgs) == 2  # system prompt + latest question only


def test_agent_route_runs_tools_and_links_the_cited_pages(lib):
    def respond(kind, messages):
        if kind == "router":
            return route_json("agent", messages[-1].content)
        if messages[-1].type == "tool":
            return AIMessage("Kapitel 2 steht auf (theorie1.pdf, p. 2).")
        return AIMessage("", tool_calls=[tool_call("read_doc", doc="theorie1", first_page=2, last_page=2)])

    chat, graph, log = make(lib, respond)
    state = run_turn(graph, log, "t", "Wo steht Kapitel 2?")
    assert state["finished"] and answer_of(state) == "Kapitel 2 steht auf (theorie1.pdf, p. 2)."
    assert state["sources"] == [{"label": "Skripte/theorie1.pdf, p. 2", "path": "Skripte/theorie1.pdf", "page": 2}]
    last_agent_msgs, with_tools = chat.of_kind("agent")[-1]
    assert with_tools and "Kapitel 2" in last_agent_msgs[-1].content  # tool result went back
    printed = log.out.getvalue()
    assert "route: agent" in printed and "[1] read_doc(doc='theorie1', first_page=2, last_page=2) -> " in printed


def test_agent_limit_forces_a_final_answer_without_tools(lib):
    def respond(kind, messages):
        if kind == "router":
            return route_json("agent", "q")
        if kind == "final":
            return AIMessage("partial")
        n = sum(1 for m in messages if m.type == "tool") + 1
        return AIMessage("", tool_calls=[tool_call("list_docs", n)])

    chat, graph, log = make(lib, respond, max_tool_calls=2)
    state = run_turn(graph, log, "t", "q")
    assert answer_of(state) == "partial" and state["finished"] is False
    [(_, final_with_tools)] = chat.of_kind("final")
    assert final_with_tools is False


def test_invalid_tool_json_becomes_an_error_result(lib):
    def respond(kind, messages):
        if kind == "router":
            return route_json("agent", "q")
        if messages[-1].type == "tool":
            return AIMessage("sorry")
        return AIMessage("", invalid_tool_calls=[{"name": "search", "args": "{query: x", "id": "c1", "error": "bad", "type": "invalid_tool_call"}])

    chat, graph, log = make(lib, respond)
    run_turn(graph, log, "t", "q")
    msgs, _ = chat.of_kind("agent")[-1]
    assert msgs[-1].type == "tool" and msgs[-1].tool_call_id == "c1"
    assert msgs[-1].content.startswith("error: arguments are not valid JSON")


def test_summary_runs_parts_in_parallel_and_combines_in_page_order(lib):
    def respond(kind, messages):
        if kind == "router":
            return route_json("summarize", "Fasse theorie1 Seiten 2-6 zusammen", doc="theorie1", pages="2-6")
        if kind == "part":
            pages = [line for line in messages[-1].content.splitlines() if line.startswith("--- p.")]
            return AIMessage("summary of " + " ".join(p.strip("- ") for p in pages))
        if kind == "combine":
            return AIMessage("combined:\n" + messages[-1].content)
        raise AssertionError(kind)

    # Tiny parts: each page (~40 chars) becomes its own part.
    chat, graph, log = make(lib, respond, part_chars=50)
    state = run_turn(graph, log, "t", "Fasse theorie1 Seiten 2-6 zusammen")
    assert len(chat.of_kind("part")) == 5
    combined = answer_of(state)
    order = [combined.index(f"[Skripte/theorie1.pdf, p. {p}]") for p in range(2, 7)]
    assert order == sorted(order) and "summary of p. 4" in combined
    assert state["sources"][0]["page"] == 2
    assert "summarizing Skripte/theorie1.pdf: 5 part(s)" in log.out.getvalue()


def test_summary_without_a_known_document_asks_which(lib):
    chat, graph, log = make(lib, lambda kind, m: route_json("summarize", "Fasse zusammen", doc="nope"))
    state = run_turn(graph, log, "t", "Fasse zusammen")
    assert "Which document" in answer_of(state) and "BScPhysik.md" in answer_of(state)


def test_forced_mode_overrides_the_router(lib):
    def respond(kind, messages):
        return route_json("summarize", "x", doc="theorie1") if kind == "router" else AIMessage("direct")

    chat, graph, log = make(lib, respond)
    state = run_turn(graph, log, "t", "Hi", mode="agent")
    assert state["route"] == "agent" and answer_of(state) == "direct"


def test_callback_handler_logs_every_model_call_with_its_node(lib):
    def respond(kind, messages):
        if kind == "router":
            return route_json("answer", "Wie viele LP hat Quantenmechanik?")
        return AIMessage("8 LP [1]", usage_metadata={"input_tokens": 100, "output_tokens": 5, "total_tokens": 105})

    chat, graph, log = make(lib, respond)
    run_turn(graph, log, "t", "LP Quantenmechanik?")
    ev = events(log)
    assert [e["event"] for e in ev] == ["question", "model_call", "route", "model_call", "answer"]
    assert [e["node"] for e in ev if e["event"] == "model_call"] == ["router", "answer"]
    assert ev[3]["input_tokens"] == 100 and ev[3]["content"] == "8 LP [1]"
    assert ev[-1]["model_calls"] == 2 and ev[-1]["route"] == "answer"
    assert "model (answer)" in log.out.getvalue()


@pytest.mark.parametrize(
    "reply, expected",
    [
        ('{"route": "answer", "question": "Q?", "doc": "msc", "pages": null}', ("answer", "Q?", "msc", None)),
        ('<think>{maybe}</think> {"route": "summarize", "question": "S", "doc": "x", "pages": "3-10"}', ("summarize", "S", "x", [3, 10])),
        ('{"route": "summarize", "question": "S", "doc": "x", "pages": "7"}', ("summarize", "S", "x", [7, 7])),
        ("I think the agent should do it.", ("agent", "orig", None, None)),
        ('{"route": "dance", "question": ""}', ("agent", "orig", None, None)),
    ],
)
def test_parse_route_falls_back_safely(reply, expected):
    d = parse_route(reply, "orig")
    assert (d["route"], d["question"], d["doc"], d["pages"]) == expected


def test_split_parts_groups_pages_and_cuts_long_pageless_text():
    parts = split_parts([(1, "a" * 30), (2, "b" * 30), (3, "c" * 30)], part_chars=70)
    assert [(p["first"], p["last"]) for p in parts] == [(1, 2), (3, 3)]
    assert parts[0]["text"].startswith("--- p. 1 ---\naaa")
    long = split_parts([(None, "x" * 250)], part_chars=100)
    assert [len(p["text"]) for p in long] == [100, 100, 50] and long[0]["first"] is None
