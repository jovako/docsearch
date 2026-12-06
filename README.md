# docsearch

Ask questions about your own documents (PDF, DOCX, Markdown, text) and get answers that
cite the file and page, with links that open the page. Meant for documents that shouldn't
be sent to an ordinary AI service.

- **Confidential.** The only outside service is an LLM API reached through the
  [Privatemode](https://www.privatemode.ai/) proxy, which runs the models in confidential
  computing: the documents are encrypted on the way to the model and not visible to the
  provider. The index, search and logs stay on your machine in one SQLite file.
- **Good with German.** Built for German university module handbooks and lecture notes:
  keyword search finds words inside compounds ("Mechanik" finds "Quantenmechanik") and
  abbreviations like LP/CP/ECTS. Umlauts that LaTeX PDFs store as separate characters
  ("L¨osung") are repaired. English works as well.
- **Several ways to ask:** plain hybrid search (embeddings + BM25), a one-shot answer with
  citations, an agent that searches and reads pages itself, and a LangGraph version with
  follow-up questions, summaries of whole documents and automatic routing between them.
- **Locked down in Docker:** the container can reach the proxy and nothing else, and has
  read-only access to the documents. The model's tools can only read inside `docs/`.

Any OpenAI-compatible API with a chat model and an embedding model should work in principle
(set `llm_api` in `config.yaml`), but only Privatemode has been tested.

This is a personal project, not a maintained product.

## Setup (on your machine)

    python3 -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Start the Privatemode proxy

Follow the Privatemode quickstart to run the proxy on port 8080, then export your key:

    export PRIVATEMODE_API_KEY=your-api-token

## Check the environment

    python -m src.check_env

Everything up to the chat model must pass before indexing; the API checks need the proxy
running. The last check, tool calling, is optional: it only matters for the planned agent.

## Index the documents

    python -m src.ingest              # incremental: only new or changed files
    python -m src.ingest --rebuild    # re-read and re-embed everything

Files are tracked by path and SHA-256. Changed files are re-indexed, deleted files are
removed from the index. PDFs without a text layer (scans) are reported as "without text".
Run `--rebuild` after changing `embedding_model`, and after updates to the text extraction:
unchanged files are otherwise never read again.

## Search

    python -m src.search "Wie viele LP hat das Modul Quantenmechanik?"
    python -m src.search -k 3 --json "partition function"
    python -m src.search --doc theorie1 "Lösung der Schwingungsgleichung"

Search is hybrid: embedding similarity plus BM25 keyword ranking (SQLite FTS5), merged
with reciprocal rank fusion. Each hit shows the file, the page range, and its rank in
both lists. Keyword search matches long words inside German compounds ("Mechanik" finds
"Quantenmechanik") and short ones like "LP" or "CP" as whole words.

`--doc` limits the search to one document. Give its path or any unique part of it
(`theorie1`, `msc`); an ambiguous or unknown name lists the indexed documents.

## Ask

    python -m src.ask "Wie viele LP hat das Modul Quantenmechanik?"
    python -m src.ask -k 5 --show-context "partition function"
    python -m src.ask --doc MScModuleManual "What are the prerequisites for the master thesis?"

Runs the search, sends the top hits (`retrieval.top_k`, default 8) to `chat_model` as
numbered excerpts, and prints the answer with citations like [1], [2] followed by the
list of sources. The model is told to answer only from the excerpts and to say so when
they don't contain the answer. `--show-context` also prints the excerpts it was given;
`--doc` works as for search.

## Agent

    python -m src.agent "Vergleiche die Voraussetzungen von Theoretischer Physik I und II"
    python -m src.agent --max-calls 4 "Which modules in the BSc handbook have 8 LP?"

For questions that need more than one lookup. The chat model gets three read-only
tools and decides itself how to use them:

- `list_docs`: the documents and their page counts
- `search`: the hybrid search, optionally within one document
- `read_doc`: full text of up to 5 pages, e.g. a whole table or the context of a hit

It stops after 10 tool calls (`--max-calls`) and then answers with what it found.
Mistakes such as an unknown document or a bad page range are sent back to the model as
the tool result, so it can correct itself. Each tool call is printed as it happens:

    [1] search(query='Voraussetzungen Theoretische Physik', doc='BScPhysik') -> 8412 chars (0.6s)
    [2] read_doc(doc='BScPhysik', first_page=14, last_page=15) -> 5130 chars (0.2s)

and written with its full result to `data/logs/agent-<time>.jsonl`, one JSON object per
line (question, each tool call, answer). `--no-log` skips the file. Needs a chat model
with tool calling: `check_env` tests it.

## Conversation, summaries, routing (LangGraph)

    python -m src.graph "Wie viele LP hat das Modul Quantenmechanik?"
    python -m src.graph --thread t-20261206-101500 "Und im Master?"
    python -m src.graph --chat
    python -m src.graph "Fasse theorie1 Seiten 10-30 zusammen"

A version built with LangGraph that combines the commands above. A first model call
decides per question:

- `answer`: one search and one answer, as with `ask`;
- `agent`: the tool loop, as with `agent`;
- `summarize`: a summary of a document or page range. Its pages are split into parts that
  are summarized in parallel and then combined, with page references.

`--mode answer|agent|summarize` skips that decision. Each run is a conversation (printed at
the end); `--thread` continues one, so follow-ups like "und im Master?" work. `--chat` asks
repeatedly in one conversation. Conversations are stored in `data/graph-memory.sqlite`.

Every model call (which step, time, tokens) and tool call is printed and logged to
`data/logs/graph-<time>.jsonl`. LangSmith tracing is switched off in the code, so nothing is
sent anywhere except the proxy.

## Links to the sources

`search`, `ask`, `agent` and `graph` print a link per source that opens the file at the
cited page (`file:///…/doc.pdf#page=12`; browsers' PDF viewers jump to the page). If
the viewer can't reach that path, set `DOC_LINK_BASE` (in `.env` for Docker, where docs/
is `/app/docs` inside the container), for example:

    DOC_LINK_BASE=file:///home/you/docsearch/docs/
    DOC_LINK_BASE=http://localhost:8000/      # with: python -m http.server -d docs 8000

## Read

    python -m src.read MScModuleManual -p 12
    python -m src.read theorie1 -p 40-42

Prints a document's extracted text, whole or for a page range (pages exist for PDFs
only). Handy for checking a citation against the full page.

## In Docker

    docker compose run --build --rm agent python -m src.ingest
    docker compose run --build --rm agent python -m src.search "your question"
    docker compose run --build --rm agent python -m src.ask "your question"
    docker compose run --build --rm agent python -m src.agent "your question"
    docker compose run --build --rm agent python -m src.graph --chat

`--build` rebuilds the image first when the code has changed (otherwise it reuses the
cached one quickly). Without it, an image built from older code runs the old version.

## Tests

    python -m pytest                  # no API or proxy needed; uses fake embedder and chat model

## Layout

    config.yaml        settings: paths, model names, chunk sizes
    docs/              your documents (subfolders allowed)
    data/              index database and caches (generated)
    src/config.py      loads config.yaml
    src/check_env.py   environment check
    src/extract.py     PDF / DOCX / TXT / MD -> text per page
    src/chunk.py       text -> overlapping chunks with page ranges
    src/llm.py         proxy client and chat model
    src/embed.py       embedding client for the proxy
    src/store.py       SQLite index: documents, chunks, vectors, FTS5
    src/ingest.py      CLI: build / update the index
    src/search.py      CLI: hybrid search
    src/ask.py         CLI: answer a question from the search hits
    src/agent.py       CLI: tool-using agent (list_docs, search, read_doc), logs each call
    src/graph.py       CLI: LangGraph version: routing, follow-up questions, summaries
    src/links.py       links that open a document at a page
    src/read.py        CLI: print a document, whole or by page range
    src/rank.py        reciprocal rank fusion
    src/safe_paths.py  keeps every file access inside docs/

## License

MIT, see [LICENSE](LICENSE).
