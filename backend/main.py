import json
import sqlite3
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from ask import AskError, ask, ask_stream, brief_stream, ollama_status
from embeddings import index_chat, init_chunks_table, search as search_chunks

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Message(BaseModel):
    role: str
    text: str


class Chat(BaseModel):
    title: str
    url: str
    messages: List[Message]


class Question(BaseModel):
    question: str
    k: int = 4


def get_db():
    conn = sqlite3.connect("memory.db")
    conn.row_factory = sqlite3.Row
    return conn


with get_db() as db:
    db.execute(
        "CREATE TABLE IF NOT EXISTS chats ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "title TEXT, url TEXT UNIQUE, messages TEXT)"
    )

init_chunks_table(get_db())


def fingerprint(m):
    return m["role"] + "|" + m["text"].strip()


DASHBOARD = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
def dashboard():
    """The web dashboard: open http://localhost:8000 in your browser."""
    if not DASHBOARD.exists():
        raise HTTPException(status_code=404, detail="static/index.html is missing")
    return FileResponse(DASHBOARD)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/status")
def status():
    """What the dashboard shows in its top-right corner."""
    return {"backend": "ok", **ollama_status()}


@app.post("/chats")
def save_chat(chat: Chat):
    if not chat.messages:
        raise HTTPException(status_code=400, detail="No messages to save")
    db = get_db()
    incoming = [m.model_dump() for m in chat.messages]

    old = db.execute("SELECT messages FROM chats WHERE url = ?", (chat.url,)).fetchone()
    merged = json.loads(old["messages"]) if old else []
    seen = {fingerprint(m) for m in merged}
    added = 0
    for m in incoming:
        if fingerprint(m) not in seen:
            merged.append(m)
            seen.add(fingerprint(m))
            added += 1

    db.execute(
        "INSERT INTO chats (title, url, messages) VALUES (?, ?, ?) "
        "ON CONFLICT(url) DO UPDATE SET "
        "title = excluded.title, messages = excluded.messages",
        (chat.title, chat.url, json.dumps(merged)),
    )
    db.commit()
    row = db.execute("SELECT id FROM chats WHERE url = ?", (chat.url,)).fetchone()

    # Make the chat searchable. If Ollama is off, the chat is still saved.
    try:
        indexing = index_chat(db, row["id"], merged)
    except Exception as err:
        indexing = {"error": f"not indexed yet: {err}"}

    return {"id": row["id"], "status": "saved", "new_messages": added,
            "messages_saved": len(merged), "indexing": indexing}


@app.get("/chats")
def list_chats():
    db = get_db()
    rows = db.execute(
        "SELECT id, title, url, json_array_length(messages) AS message_count, "
        "(SELECT COUNT(*) FROM chunks WHERE chunks.chat_id = chats.id) AS chunk_count "
        "FROM chats ORDER BY id DESC"
    ).fetchall()
    return [dict(r) for r in rows]


@app.get("/chats/{chat_id}")
def get_chat(chat_id: int):
    db = get_db()
    row = db.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Chat not found")
    data = dict(row)
    data["messages"] = json.loads(data["messages"])
    return data


@app.delete("/chats/{chat_id}")
def delete_chat(chat_id: int):
    db = get_db()
    cur = db.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
    db.execute("DELETE FROM chunks WHERE chat_id = ?", (chat_id,))
    db.commit()
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Chat not found")
    return {"status": "deleted"}


@app.get("/search")
def search_memory(q: str, k: int = 5):
    """Find the saved chunks closest in meaning to the question q."""
    if not q.strip():
        raise HTTPException(status_code=400, detail="Question is empty")
    try:
        return search_chunks(get_db(), q, k)
    except Exception as err:
        raise HTTPException(
            status_code=503, detail=f"Embedding service unavailable: {err}"
        )


@app.post("/reindex")
def reindex():
    """Index every saved chat (use once for chats saved before Phase 2)."""
    db = get_db()
    report = []
    for r in db.execute("SELECT id, messages FROM chats").fetchall():
        try:
            info = index_chat(db, r["id"], json.loads(r["messages"]))
            report.append({"chat_id": r["id"], **info})
        except Exception as err:
            report.append({"chat_id": r["id"], "error": str(err)})
    return report


@app.post("/ask")
def ask_memory(body: Question):
    """Answer a question from your saved memory using a local model."""
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question is empty")
    try:
        return ask(get_db(), body.question, body.k)
    except AskError as err:
        raise HTTPException(status_code=503, detail=str(err))


@app.post("/ask/stream")
def ask_question_stream(q: Question):
    """Same as /ask, but sends the answer piece by piece (one JSON object per line)."""
    question = q.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty")
    gen = ask_stream(get_db(), question, q.k)
    try:
        first = next(gen)  # retrieval errors surface here as a normal 503
    except AskError as err:
        raise HTTPException(status_code=503, detail=str(err))
    except StopIteration:
        first = {"done": True}

    def lines():
        yield json.dumps(first) + "\n"
        for piece in gen:
            yield json.dumps(piece) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.post("/chats/{chat_id}/brief")
def chat_brief(chat_id: int):
    """Write a handoff brief for one chat (streamed, one JSON object per line)."""
    row = get_db().execute(
        "SELECT title, messages FROM chats WHERE id = ?", (chat_id,)
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Chat not found")
    gen = brief_stream(row["title"], json.loads(row["messages"]))

    def lines():
        for piece in gen:
            yield json.dumps(piece) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")
