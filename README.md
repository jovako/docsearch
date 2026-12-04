# Document search environment

## Setup (on your machine)

    python3 -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Start the Privatemode proxy

Follow the Privatemode quickstart to run the proxy on port 8080, then export your key:

    export PRIVATEMODE_API_KEY=your-api-token

## Check the environment

    python -m src.check_env

All four checks should pass before indexing. The API check needs the proxy running.

## Index the documents

    python -m src.ingest              # incremental: only new or changed files
    python -m src.ingest --rebuild    # re-embed everything (needed after changing embedding_model)

Files are tracked by path and SHA-256. Changed files are re-indexed, deleted files are
removed from the index. PDFs without a text layer (scans) are reported as "without text".

## Search

    python -m src.search "Wie viele ECTS hat das Modul Quantenmechanik?"
    python -m src.search -k 3 --json "partition function"

Search is hybrid: embedding similarity plus BM25 keyword ranking (SQLite FTS5), merged
with reciprocal rank fusion. Each hit shows the file, the page range, and its rank in
both lists.

## Ask

    python -m src.ask "Wie viele ECTS hat das Modul Quantenmechanik?"
    python -m src.ask -k 5 --show-context "partition function"

Runs the search, sends the top hits (`retrieval.top_k`, default 8) to `chat_model` as
numbered excerpts, and prints the answer with citations like [1], [2] followed by the
list of sources. The model is told to answer only from the excerpts and to say so when
they don't contain the answer. `--show-context` also prints the excerpts it was given.

## In Docker

    docker compose run --rm agent python -m src.ingest
    docker compose run --rm agent python -m src.search "your question"
    docker compose run --rm agent python -m src.ask "your question"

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
    src/safe_paths.py  keeps every file access inside docs/
