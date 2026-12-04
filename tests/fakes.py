"""Offline stand-ins for the proxy-backed clients, shared by the tests."""
import hashlib
import re

import numpy as np


class FakeEmbedder:
    """Hashed bag-of-words: texts sharing words get similar vectors."""

    model = "fake-embedding"
    dim = 256

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        return out


class FakeChat:
    """Returns a fixed reply and records every prompt it was sent."""

    def __init__(self, reply="Answer from the excerpts [1]."):
        self.reply = reply
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages):
        self.calls.append(messages)
        return self.reply
