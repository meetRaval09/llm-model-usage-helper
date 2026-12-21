"""Shared test setup. Tests never need Ollama: embeddings are faked."""
import re
import zlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def fake_embed(texts):
    """A tiny stand-in for the real embedding model: counts words into 200 buckets."""
    out = []
    for t in texts:
        t = t.replace("search_document: ", "").replace("search_query: ", "")
        v = [0.0] * 200
        for w in re.findall(r"[a-z]+", t.lower()):
            v[zlib.crc32(w.encode()) % 200] += 1.0
        out.append(v)
    return out


@pytest.fixture
def api(tmp_path, monkeypatch):
    """A fresh backend with an empty database in a temporary folder."""
    from fastapi.testclient import TestClient

    monkeypatch.chdir(tmp_path)  # memory.db is created in the current folder
    sys.modules.pop("main", None)
    import embeddings

    monkeypatch.setattr(embeddings, "embed", fake_embed)
    import main

    return TestClient(main.app), main, embeddings
