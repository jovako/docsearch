# CLAUDE.md

Local document search: index PDFs/DOCX/TXT/MD from `docs/` into one SQLite file, then run hybrid (embedding + BM25) search. Embeddings come from a **Privatemode proxy** (OpenAI-compatible, confidential-computing LLM API), never from a public endpoint. Documents are largely German university module handbooks and lecture notes, so expect German queries.

## Commands

```bash
python -m pip install -r requirements.txt
python -m src.check_env               # packages, docs/, data/, proxy, embedding, chat; tool calling (optional)
python -m src.ingest                  # incremental index update
python -m src.ingest --rebuild        # wipe index, re-embed everything
python -m src.search "query"          # -k N, --json, --doc NAME
python -m src.ask "question"          # search + chat model answer with [n] citations; -k N, --show-context, --doc NAME
python -m src.read NAME -p 3-5        # print a document's text, whole or by page range
python -m src.agent "question"        # tool-using agent; --max-calls N, --no-log
python -m src.graph "question"        # LangGraph: routing, follow-ups (--thread T, --chat), summaries; --mode
python -m pytest                      # offline; uses FakeEmbedder, no proxy needed
python -m pytest tests/test_chunk.py::test_short_text_is_one_chunk
```

- All entry points are run as modules (`python -m src.x`) from the repo root; imports are `from src.x import ...`. There is no pytest config or `conftest.py`, so prefer `python -m pytest` (it puts the repo root on `sys.path`).
- Docker: `docker compose run --rm agent python -m src.ingest` (needs `.env`, see `.env.example`).

## Architecture

Pipeline: `extract` → `chunk` → `embed` → `store`, orchestrated by `ingest`; `search` reads from `store`; `ask` sends the top `search` hits to the chat model.

- [src/config.py](src/config.py) — loads `config.yaml`; resolves all `paths.*` to absolute paths relative to the repo root; `LLM_BASE_URL` env var overrides `llm_api.base_url` (used in Docker).
- [src/extract.py](src/extract.py) — file → `list[(page, text)]`. Page is 1-based for PDF, `None` for DOCX/TXT/MD. `pymupdf` and `docx` are imported lazily so tests don't need them. `SUPPORTED` is the single source of truth for file types. `clean_text()` repairs every extracted section: LaTeX PDFs store accents as separate characters before the letter ("L¨osung"), which become combining accents + NFC ("Lösung"; "¨x" becomes ẍ, the time derivative, not an umlaut), and ligatures (ﬁ, ﬂ) are split. Not NFKC: it would turn "x²" into "x2". **Changing extraction needs `ingest --rebuild`**: incremental ingest skips files by content hash, so it never re-reads unchanged PDFs.
- [src/chunk.py](src/chunk.py) — word-window chunking, no tokenizer (tokens ≈ words / 0.75). Each `Chunk` carries `page_start`/`page_end` for citations.
- [src/llm.py](src/llm.py) — `make_client(cfg)` builds the one OpenAI client for the proxy (used by embedding and chat); `ChatModel` Protocol (`complete(messages) -> str`) and `ApiChat` (`chat_model`, temperature 0.2).
- [src/embed.py](src/embed.py) — `Embedder` Protocol (`model` attr + `embed(texts) -> np.ndarray`); `ApiEmbedder` batches and retries with exponential backoff.
- [src/store.py](src/store.py) — SQLite schema: `meta`, `documents` (path + sha256), `chunks` (float32 L2-normalised embedding blobs), two external-content FTS5 tables over the chunk text, both kept in sync by triggers: `chunks_fts` (whole words) and `chunks_tri` (trigram). `keyword_search` sends query terms of ≤ 4 characters to the word index (abbreviations like CP/LP/ECTS must match as words, not inside "effects") and longer terms to trigram (matches inside German compounds: "Mechanik" → "Quantenmechanik"), then merges both rankings with `rank.fuse`. `keyword_terms()` strips punctuation, single letters and a German/English stopword list. Trigram `remove_diacritics 1` needs SQLite ≥ 3.45 and is dropped on older SQLite. An index without `chunks_tri` gets it created and filled on `Store()` open (one transaction, no re-embedding). Vector search is a brute-force dot product over the full matrix in numpy.
- [src/ingest.py](src/ingest.py) — discovers files, skips unchanged ones by SHA-256, replaces changed ones in a single transaction, deletes vanished ones. One failing file is logged and recorded in `Report.failed`, not fatal. Exit code 1 if anything failed.
- [src/rank.py](src/rank.py) — `fuse()`: reciprocal rank fusion (`RRF_K=60`), used for vector + keyword results and for the two keyword indexes.
- [src/search.py](src/search.py) — top 50 from each retriever, merged with `rank.fuse`. The `query_prefix` from config is added to **queries only**, not documents (Qwen3 embedding convention).
- [src/ask.py](src/ask.py) — RAG: hits become numbered excerpts `[1]..[k]` in the prompt; the system prompt demands answers only from them, with `[n]` citations, in the question's language. `Answer.sources[i]` is excerpt `[i+1]`, so keep prompt order and source order identical. Empty index → no model call.
- [src/read.py](src/read.py) — `read_doc(docs_dir, rel_path, first, last)`: a document's `(page, text)` sections, through the path guard; bad ranges raise `ValueError` naming the page count (meant as feedback for the planned agent's read tool).
- Document names: `Store.find_doc(name)` resolves an exact path or a unique case-insensitive part of one ("theorie1", "msc") and raises `ValueError` listing candidates otherwise. `search`/`ask`/`read` take such names; `search(doc=...)` restricts both the vector matrix and the keyword queries to that document.
- [src/check_env.py](src/check_env.py) — chat and tool-calling checks take the client as a parameter so they're tested with a scripted fake ([tests/test_check_env.py](tests/test_check_env.py)). Tool calling is reported but doesn't fail the check: only the agent needs it.
- [src/agent.py](src/agent.py) — tool-calling loop. `ApiChat.chat(messages, tools)` returns `llm.Reply`/`ToolCall` dataclasses, so the loop never sees OpenAI types and is tested with `ScriptedChat` ([tests/test_agent.py](tests/test_agent.py)). `Toolbox.run` maps `_tool_<name>` methods to tools and turns model mistakes (bad JSON, unknown tool or doc, bad page range) into `"error: ..."` results instead of raising; infrastructure errors (proxy down) still raise. Every `tool_call_id` must get a tool message, also past the limit. Limits: 10 tool calls (then one final call without tools), 6 hits per search, 5 pages per read, 15000 chars per result. `RunLog` prints each call to stderr and appends JSONL events (question, tool_call with full result, answer) to `data/logs/agent-<time>.jsonl`.
- [src/graph.py](src/graph.py) — LangGraph version on top of the same `Toolbox`/`SYSTEM_PROMPT`/`RunLog`: `router` (one model call: JSON route + standalone rewrite of a follow-up + doc + pages; unusable JSON falls back to `agent`) → `answer` (search + `ask.build_messages`) | `agent` (subgraph mirroring `run_agent`, incl. graceful limit; invalid tool JSON arrives as `invalid_tool_calls`) | `summarize` (subgraph: `split_parts` → one `Send` per part, parallel → `combine`, batched reduce if too long). The outer state keeps only questions and final answers; `SqliteSaver` stores it per thread in `data/graph-memory.sqlite`. Sets the LangSmith tracing env vars to `"false"` before importing LangChain (document text must not leave the machine); local logging is `LogCallbacks` (a `BaseCallbackHandler`: `model_call` events with graph node, time, tokens). Uses `ChatOpenAI`, not `ApiChat`; tests use `RuleChat` (rule-based fake `BaseChatModel`, since summary parts run in parallel) and `InMemorySaver`, and skip without langgraph.
- [src/links.py](src/links.py) — `doc_link` (`file://…/doc.pdf#page=N`, base from `DOC_LINK_BASE` env, then `links.base_url`, then `docs/`), `cited_pages` finds "(file, p. N)" citations in free-text answers. Printed by search, ask, agent and graph.
- **Agent tools stay read-only and inside `docs/`** (via `find_doc` + `read_doc`/`resolve_doc_path`). Document text reaches the model and may contain instructions; don't add tools that write, run commands, or reach the network.
- [src/safe_paths.py](src/safe_paths.py) — `resolve_doc_path` resolves symlinks and rejects anything outside `docs/` (`PathOutsideSandbox`).

## Invariants to preserve

- **Sandbox**: every file read from `docs/` must go through `resolve_doc_path`. Symlinks that escape `docs/` are skipped during discovery. Keep this for any new code that opens documents.
- **One embedding model per index**: the model name is stored in `meta`; `Store.check_embedding_model` raises if config changes. Changing `embedding_model` means `--rebuild`.
- **FTS safety**: `Store.keyword_search` reduces the query to `\w+` words via `keyword_terms()`, quotes each and ORs them (table names in its SQL are internal constants, never user input), so user input can't inject FTS5 syntax. Don't pass raw queries to `MATCH`.
- **Atomic per-document writes**: `replace_document` deletes and reinserts within one `with self.db:` transaction.
- Document identity is the POSIX path relative to `docs_dir`.
- Tests must stay offline: inject fakes instead of calling the API (`FakeEmbedder`, `FakeChat` in [tests/fakes.py](tests/fakes.py)).

## Security / deployment model

[docker-compose.yml](docker-compose.yml) is deliberately locked down: the `agent` container sits only on an `internal` network and can reach the proxy and nothing else. Only the proxy gets the real API key: it runs with `--api-key-fallback if-placeholder` (needed since proxy v1.65, which stopped adding its key by default) and the agent sends `PRIVATEMODE_API_KEY=placeholder`. The agent container runs as a non-root UID with a read-only root filesystem, all capabilities dropped, `docs/` mounted read-only, and `data/` as the only writable mount. Don't loosen these settings (network egress, writable mounts, capabilities) without being asked. `.devcontainer/` is the dev sandbox and is gitignored. Its `init-firewall.sh` is kept as an example only and is not run (nothing starts it), so the devcontainer has normal outbound access, including to PyPI. Don't wire it in or delete it.

## Repo notes

- `docs/*` and `data/*` are gitignored (only `.gitkeep` is tracked); real documents and `data/index.sqlite` live there locally. Never commit them or `.env`.
- Python 3.13 everywhere: the devcontainer (`node:24-trixie`, Debian's system Python) and the production image (`python:3.13-slim-trixie`). Keep the two in step when upgrading.
- Code style: modern typing (`X | None`, `Path.is_relative_to`), dataclasses, type hints, short module docstrings explaining the *why*. No linter/formatter is configured.
