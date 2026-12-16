"""
embeddings.py - Phase 2, Lesson 12.

Three jobs:
  1. embed():       ask Ollama to turn text into a list of numbers (an embedding)
  2. index_chat():  chunk a chat, embed the chunks, store them in the database
  3. search():      embed a question, then find the stored chunks whose numbers
                    point in the most similar direction (cosine similarity)

Uses only Python's built-in libraries, so there is nothing new to pip install.
"""
import json
import math
import urllib.request

from chunking import chunk_chat

OLLAMA_URL = "http://localhost:11434/api/embed"
MODEL = "nomic-embed-text"

# nomic-embed-text was trained to expect these labels in front of the text.
# Documents and questions get different labels, and results are better with them.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "

BATCH_SIZE = 16  # send chunks to Ollama in small groups, not all at once


def init_chunks_table(db):
    """One row per chunk, with its embedding stored as JSON text."""
    db.execute(
        "CREATE TABLE IF NOT EXISTS chunks ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "chat_id INTEGER, message_index INTEGER, part INTEGER, "
        "role TEXT, text TEXT, embedding TEXT)"
    )
    db.execute("CREATE INDEX IF NOT EXISTS idx_chunks_chat ON chunks(chat_id)")
    db.commit()


def embed(texts):
    """texts: list of strings -> list of embeddings (each a list of 768 numbers)."""
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        body = json.dumps({"model": MODEL, "input": texts[i : i + BATCH_SIZE], "keep_alive": "30m"}).encode()
        req = urllib.request.Request(
            OLLAMA_URL, data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            vectors.extend(json.loads(resp.read())["embeddings"])
    return vectors


def cosine(a, b):
    """1.0 = same direction (same meaning), near 0 = unrelated."""
    dot = sum(x * y for x, y in zip(a, b))
    len_a = math.sqrt(sum(x * x for x in a))
    len_b = math.sqrt(sum(y * y for y in b))
    if len_a == 0 or len_b == 0:
        return 0.0
    return dot / (len_a * len_b)


def index_chat(db, chat_id, messages):
    """
    Chunk the chat and store each chunk with its embedding.
    Chunks we already embedded earlier (same text) are reused, so saving a chat
    again only embeds what is NEW.
    """
    chunks = chunk_chat(chat_id, messages)

    old = {
        row[0]: row[1]
        for row in db.execute(
            "SELECT text, embedding FROM chunks WHERE chat_id = ?", (chat_id,)
        )
    }
    to_embed = list(dict.fromkeys(c["text"] for c in chunks if c["text"] not in old))

    # If Ollama is off, this line raises an error BEFORE we touch the database,
    # so a failed attempt never destroys what was stored earlier.
    vectors = embed([DOC_PREFIX + t for t in to_embed])
    fresh = {t: json.dumps(v) for t, v in zip(to_embed, vectors)}

    db.execute("DELETE FROM chunks WHERE chat_id = ?", (chat_id,))
    for c in chunks:
        db.execute(
            "INSERT INTO chunks (chat_id, message_index, part, role, text, embedding) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                chat_id,
                c["message_index"],
                c["part"],
                c["role"],
                c["text"],
                old.get(c["text"]) or fresh[c["text"]],
            ),
        )
    db.commit()
    return {"chunks": len(chunks), "embedded_now": len(to_embed)}


def search(db, query, k=5):
    """Return the k chunks whose meaning is closest to the question."""
    query_vec = embed([QUERY_PREFIX + query])[0]

    rows = db.execute(
        "SELECT c.chat_id, h.title, c.message_index, c.role, c.text, c.embedding "
        "FROM chunks c JOIN chats h ON h.id = c.chat_id"
    ).fetchall()

    scored = []
    for r in rows:
        score = cosine(query_vec, json.loads(r[5]))
        scored.append(
            {
                "score": round(score, 4),
                "chat_id": r[0],
                "chat_title": r[1],
                "message_index": r[2],
                "role": r[3],
                "text": r[4],
            }
        )
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]
