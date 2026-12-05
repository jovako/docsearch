"""Environment check: run this before indexing anything.

    python -m src.check_env

Checks packages, folders, the proxy and the embedding model, then the chat
model `ask` uses, and finally whether the chat model supports tool calling
(only needed for the agent, so it doesn't fail the check).
"""
import json
import os
import sys
from pathlib import Path

from src.config import load_config
from src.extract import SUPPORTED
from src.llm import make_client


def check_packages() -> bool:
    ok = True
    for mod in ["pymupdf", "docx", "numpy", "openai", "yaml"]:
        try:
            __import__(mod)
            print(f"[ok]   package {mod}")
        except ImportError:
            print(f"[FAIL] package {mod} is missing")
            ok = False
    return ok


def check_docs(docs_dir: str) -> bool:
    p = Path(docs_dir)
    if not p.is_dir():
        print(f"[FAIL] docs folder not found: {p}")
        return False
    files = [f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED]
    print(f"[ok]   docs folder {p} contains {len(files)} supported files")
    by_type: dict[str, int] = {}
    for f in files:
        by_type[f.suffix.lower()] = by_type.get(f.suffix.lower(), 0) + 1
    for ext, n in sorted(by_type.items()):
        print(f"         {ext}: {n}")
    if not files:
        print("         (no files yet, which is fine for this step)")
    return True


def check_data_dir(data_dir: str) -> bool:
    p = Path(data_dir)
    p.mkdir(parents=True, exist_ok=True)
    print(f"[ok]   data folder {p} is writable: {os.access(p, os.W_OK)}")
    return os.access(p, os.W_OK)


def check_api(cfg: dict) -> bool:
    from openai import OpenAI

    key_name = cfg["llm_api"]["api_key_env"]
    api_key = os.environ.get(key_name, "")
    if not api_key:
        print(f"[warn] environment variable {key_name} is not set")
    client = OpenAI(base_url=cfg["llm_api"]["base_url"], api_key=api_key or "unset")
    try:
        models = [m.id for m in client.models.list().data]
        print(f"[ok]   proxy reachable, {len(models)} models listed")
        for m in models:
            print(f"         {m}")
    except Exception as e:
        print(f"[FAIL] proxy not reachable at {cfg['llm_api']['base_url']}: {e}")
        return False
    emb_model = cfg["llm_api"]["embedding_model"]
    if emb_model not in models:
        print(f"[warn] embedding model '{emb_model}' not in the list above")
    try:
        r = client.embeddings.create(model=emb_model, input=["test sentence"])
        print(f"[ok]   embedding works, dimension {len(r.data[0].embedding)}")
    except Exception as e:
        print(f"[FAIL] embedding call failed: {e}")
        return False
    return True


def check_chat(client, model: str) -> bool:
    """One plain chat call, as `ask` makes it."""
    try:
        r = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": "Reply with the single word OK."}]
        )
    except Exception as e:
        print(f"[FAIL] chat model '{model}': {e}")
        return False
    msg = r.choices[0].message
    content = (msg.content or "").strip()
    if not content:
        print(f"[FAIL] chat model '{model}' returned an empty reply")
        return False
    print(f"[ok]   chat model '{model}' replied: {content[:80]!r}")
    # Reasoning models may "think" first. Separate is fine; inside the answer text it would end up in `ask` output.
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
    if reasoning:
        print(f"         (returns its reasoning separately, {len(reasoning)} chars; ask shows only the answer)")
    if "<think>" in content:
        print("[warn] the reply contains <think> reasoning; ask would print it as part of the answer")
    return True


PAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "count_pages",
        "description": "Return the number of pages of a document in the library.",
        "parameters": {
            "type": "object",
            "properties": {"document": {"type": "string", "description": "file name of the document"}},
            "required": ["document"],
        },
    },
}


def check_tool_calling(client, model: str) -> bool:
    """The round trip an agent loop needs: the model asks for a tool, gets the
    result back, and uses it in its answer."""
    messages = [{"role": "user", "content": "How many pages does MScModuleManual.pdf have? Use the count_pages tool."}]
    try:
        r = client.chat.completions.create(model=model, messages=messages, tools=[PAGE_TOOL], tool_choice="auto")
    except Exception as e:  # e.g. the server has tool calling switched off
        print(f"[FAIL] tool calling: request with tools rejected: {e}")
        return False
    msg = r.choices[0].message
    calls = msg.tool_calls or []
    if not calls:
        print(f"[FAIL] tool calling: the model answered without calling the tool: {(msg.content or '')[:80]!r}")
        return False
    call = calls[0]
    try:
        args = json.loads(call.function.arguments)
    except (json.JSONDecodeError, TypeError):
        print(f"[FAIL] tool calling: arguments are not valid JSON: {call.function.arguments!r}")
        return False
    if call.function.name != "count_pages" or "document" not in args:
        print(f"[FAIL] tool calling: unexpected call {call.function.name}({args})")
        return False
    print(f"[ok]   tool calling: model called count_pages({args})")

    messages += [
        {
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in calls
            ],
        },
        {"role": "tool", "tool_call_id": call.id, "content": "96"},
    ]
    try:
        r = client.chat.completions.create(model=model, messages=messages, tools=[PAGE_TOOL])
    except Exception as e:
        print(f"[FAIL] tool calling: sending the tool result back failed: {e}")
        return False
    answer = r.choices[0].message.content or ""
    if "96" not in answer:
        print(f"[FAIL] tool calling: the answer ignores the tool result (96): {answer[:80]!r}")
        return False
    print(f"[ok]   tool calling: answer uses the result: {answer.strip()[:80]!r}")
    return True


def main() -> int:
    cfg = load_config()
    print(f"Python {sys.version.split()[0]}\n")
    results = {
        "packages": check_packages(),
        "documents": check_docs(cfg["paths"]["docs_dir"]),
        "data folder": check_data_dir(cfg["paths"]["data_dir"]),
        "api": check_api(cfg),
    }
    optional: dict[str, bool] = {}
    if results["api"]:
        client, chat_model = make_client(cfg), cfg["llm_api"]["chat_model"]
        results["chat"] = check_chat(client, chat_model)
        if results["chat"]:
            optional["tool calling (needed only for the agent)"] = check_tool_calling(client, chat_model)
    print()
    for name, ok in results.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    for name, ok in optional.items():
        print(f"{'PASS' if ok else 'NO  '}  {name}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
