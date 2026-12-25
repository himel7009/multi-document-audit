"""Stand-ins for the downloaded models, so the tests run offline in seconds."""
import hashlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def words(text):
    return {w.strip(".,?!").lower() for w in text.split()}


class SentenceTransformer:
    def __init__(self, name):
        pass

    def encode(self, texts):
        vectors = np.zeros((len(texts), 64))
        for row, text in zip(vectors, texts):
            for word in words(text):
                row[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1
        return vectors


class CrossEncoder:
    def __init__(self, name):
        pass

    def predict(self, pairs):
        return [len(words(a) & words(b)) for a, b in pairs]


sys.modules["sentence_transformers"] = types.SimpleNamespace(
    SentenceTransformer=SentenceTransformer, CrossEncoder=CrossEncoder
)


@pytest.fixture(autouse=True)
def empty_store(tmp_path, monkeypatch):
    import pipeline
    import store

    monkeypatch.setattr(store, "CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(pipeline, "LOG_PATH", tmp_path / "logs" / "queries.jsonl")
    monkeypatch.setattr(pipeline, "_genai_client", None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
