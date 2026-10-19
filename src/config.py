"""Load config.yaml and resolve paths relative to the project root."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Path | None = None) -> dict:
    path = path or ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key, value in cfg["paths"].items():
        cfg["paths"][key] = str((ROOT / value).resolve())
    # Inside Docker the proxy has a different address; allow an override.
    import os
    if os.environ.get("LLM_BASE_URL"):
        cfg["llm_api"]["base_url"] = os.environ["LLM_BASE_URL"]
    return cfg
