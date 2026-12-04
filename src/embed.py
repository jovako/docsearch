"""Embedding client for the OpenAI-compatible Privatemode proxy."""
import time
from typing import Protocol

import numpy as np

from src.llm import make_client


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class ApiEmbedder:
    def __init__(self, cfg: dict, batch_size: int = 32, retries: int = 3):
        self.model = cfg["llm_api"]["embedding_model"]
        self.client = make_client(cfg)
        self.batch_size = batch_size
        self.retries = retries

    def embed(self, texts: list[str]) -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(self._batch(texts[i : i + self.batch_size]))
        return np.array(out, dtype=np.float32)

    def _batch(self, texts: list[str]) -> list[list[float]]:
        for attempt in range(self.retries):
            try:
                r = self.client.embeddings.create(model=self.model, input=texts)
                return [d.embedding for d in sorted(r.data, key=lambda d: d.index)]
            except Exception:
                if attempt == self.retries - 1:
                    raise
                time.sleep(2**attempt)
        raise AssertionError("unreachable")
