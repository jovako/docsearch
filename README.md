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

## Layout

    config.yaml        settings: paths, model names, chunk sizes
    docs/              your documents (subfolders allowed)
    data/              index database and caches (generated)
    src/config.py      loads config.yaml
    src/check_env.py   environment check
