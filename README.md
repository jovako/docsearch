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

## Read

    python -m src.read MScModuleManual -p 12
    python -m src.read theorie1 -p 40-42

Prints a document's extracted text, whole or for a page range (pages exist for PDFs
only). Handy for checking a citation against the full page.

## In Docker

    docker compose run --build --rm agent python -m src.ingest
    docker compose run --build --rm agent python -m src.search "your question"
    docker compose run --build --rm agent python -m src.ask "your question"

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
    src/read.py        CLI: print a document, whole or by page range
    src/rank.py        reciprocal rank fusion
    src/safe_paths.py  keeps every file access inside docs/
