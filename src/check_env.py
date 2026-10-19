"""Environment check: run this before indexing anything.

    python -m src.check_env
"""
import os
import sys
from pathlib import Path

from src.config import load_config

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}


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


def main() -> int:
    cfg = load_config()
    print(f"Python {sys.version.split()[0]}\n")
    results = {
        "packages": check_packages(),
        "documents": check_docs(cfg["paths"]["docs_dir"]),
        "data folder": check_data_dir(cfg["paths"]["data_dir"]),
        "api": check_api(cfg),
    }
    print()
    for name, ok in results.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
