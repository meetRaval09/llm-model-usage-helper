"""
ask.py - Phase 3 (v0.3.0): answer a question using YOUR saved memory.

The recipe is called RAG (retrieval-augmented generation). Like an open-book exam:
  1. RETRIEVE: find the chunks of your memory closest to the question (search())
  2. AUGMENT:  paste those chunks into a prompt, next to the question
  3. GENERATE: a local chat model writes the answer from those chunks

The model never "knows" your chats. It only reads the excerpts we hand it,
which is why the same memory can be given to ANY model.
"""
import json
import urllib.error
import urllib.request

from embeddings import MODEL as EMBED_MODEL, search

CHAT_URL = "http://localhost:11434/api/chat"
TAGS_URL = "http://localhost:11434/api/tags"  # lists downloaded models
CHAT_MODEL = "llama3.2:3b"  # light model that fits an 8 GB laptop
CONTEXT_CHARS = 3500  # how much memory text we hand the model (small = faster)

SYSTEM_PROMPT = (
    "You answer questions using ONLY the memory excerpts the user provides. "
    "If the excerpts do not contain the answer, say you do not have that in "
    "memory. Do not invent facts. Keep the answer short and clear."
)


class AskError(Exception):
    """A problem we can explain to the user in plain words."""


def build_messages(question, hits, max_chars=CONTEXT_CHARS):
    """Turn search hits + question into the messages the chat model receives."""
    blocks, used = [], 0
    for i, h in enumerate(hits, 1):
        block = f"[{i}] (from chat '{h['chat_title']}', said by {h['role']})\n{h['text']}"
        if blocks and used + len(block) > max_chars:
            break  # stop before the prompt gets too long for a small model
        blocks.append(block)
        used += len(block)

    user_text = (
        "Memory excerpts:\n\n"
        + "\n\n".join(blocks)
        + f"\n\nQuestion: {question}\n\nAnswer using only the excerpts above."
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    return messages, len(blocks)


def ask(db, question, k=4, model=CHAT_MODEL):
    # 1) RETRIEVE
    try:
        hits = search(db, question, k)
    except Exception as err:
        raise AskError(
            "Could not search memory. Is Ollama running, and is "
            f"nomic-embed-text downloaded? ({err})"
        )
    if not hits:
        return {
            "answer": "Your memory is empty. Save a chat with the extension first.",
            "model": model,
            "sources": [],
        }

    # 2) AUGMENT
    messages, used = build_messages(question, hits)

    # 3) GENERATE
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": "30m",  # keep the model in memory so the next question is fast
            "options": {"temperature": 0.2},  # low = stick to the excerpts
        }
    ).encode()
    req = urllib.request.Request(
        CHAT_URL, data=body, headers={"Content-Type": "application/json"}
    )
    try:
        # A small model on a laptop CPU can be slow, so we wait up to 10 minutes.
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as err:  # must come before URLError
        detail = err.read().decode(errors="ignore")[:200]
        raise AskError(
            f"Ollama said {err.code}: {detail}  -> Is the model downloaded? "
            f"Run: ollama pull {model}"
        )
    except urllib.error.URLError:
        raise AskError("Cannot reach Ollama. Is it running?")
    except TimeoutError:
        raise AskError("The model took too long. Try a smaller model.")

    return {
        "answer": data["message"]["content"].strip(),
        "model": model,
        "sources": [
            {
                "n": i + 1,
                "chat_id": h["chat_id"],
                "chat_title": h["chat_title"],
                "role": h["role"],
                "score": h["score"],
                "preview": h["text"][:160],
            }
            for i, h in enumerate(hits[:used])
        ],
    }


def _sources(hits, used):
    return [
        {
            "n": i + 1,
            "chat_id": h["chat_id"],
            "chat_title": h["chat_title"],
            "role": h["role"],
            "score": h["score"],
            "preview": h["text"][:160],
        }
        for i, h in enumerate(hits[:used])
    ]


def ask_stream(db, question, k=4, model=CHAT_MODEL):
    """Like ask(), but yields pieces as they are written:
    {"sources": [...]}  once, then {"token": "..."} many times, then {"done": True}.
    Raises AskError before the first yield if retrieval fails."""
    try:
        hits = search(db, question, k)
    except Exception as err:
        raise AskError(
            "Could not search memory. Is Ollama running, and is "
            f"nomic-embed-text downloaded? ({err})"
        )
    if not hits:
        yield {"sources": [], "model": model}
        yield {"token": "Your memory is empty. Save a chat with the extension first."}
        yield {"done": True}
        return

    messages, used = build_messages(question, hits)
    yield {"sources": _sources(hits, used), "model": model}

    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": "30m",
            "options": {"temperature": 0.2},
        }
    ).encode()
    req = urllib.request.Request(
        CHAT_URL, data=body, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for line in resp:  # Ollama sends one JSON object per line
                if not line.strip():
                    continue
                piece = json.loads(line)
                token = piece.get("message", {}).get("content", "")
                if token:
                    yield {"token": token}
                if piece.get("done"):
                    break
    except urllib.error.HTTPError as err:
        detail = err.read().decode(errors="ignore")[:200]
        yield {"error": f"Ollama said {err.code}: {detail}  -> Run: ollama pull {model}"}
        return
    except urllib.error.URLError:
        yield {"error": "Cannot reach Ollama. Is it running?"}
        return
    except TimeoutError:
        yield {"error": "The model took too long. Try a smaller model."}
        return
    yield {"done": True}


BRIEF_CHARS = 7000  # how much of the chat the model reads (small = fast)
BRIEF_PROMPT = (
    "You write handoff briefs. Read the conversation and write a brief another AI "
    "can use to continue the work without seeing the original chat. Use exactly "
    "these headings:\n"
    "Goal: one or two sentences on what the person is trying to do.\n"
    "Key facts and decisions: short bullet points of what was established.\n"
    "Open questions and next steps: short bullet points of what is still unresolved.\n"
    "Use only what is in the conversation. Do not invent anything. Be concise."
)
BRIEF_INTRO = (
    "Below is a summary of an earlier conversation I had with another AI. "
    "Use it as background and continue from where it stops.\n\n"
)


def build_transcript(messages, max_chars=BRIEF_CHARS, per_message=1200):
    """Turn a chat into plain text. If it is too long, keep the start and the end."""
    lines = []
    for m in messages:
        who = "User" if m.get("role") == "user" else "Assistant"
        text = (m.get("text") or "").strip()
        if len(text) > per_message:
            text = text[:per_message] + " [cut]"
        if text:
            lines.append(f"{who}: {text}")
    if sum(len(x) for x in lines) <= max_chars:
        return "\n\n".join(lines)
    head, budget = lines[:2], max_chars - sum(len(x) for x in lines[:2])
    tail = []
    for line in reversed(lines[2:]):
        if budget - len(line) < 0:
            break
        tail.append(line)
        budget -= len(line)
    tail.reverse()
    return "\n\n".join(head + ["[middle of the conversation left out]"] + tail)


def brief_stream(title, messages, model=CHAT_MODEL):
    """Yields {"token": "..."} pieces, then {"done": True} (or {"error": "..."})."""
    transcript = build_transcript(messages)
    if not transcript:
        yield {"error": "This chat has no messages to summarize."}
        return
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": BRIEF_PROMPT},
                {"role": "user", "content": f"Chat title: {title}\n\nConversation:\n\n{transcript}\n\nWrite the handoff brief."},
            ],
            "stream": True,
            "keep_alive": "30m",
            "options": {"temperature": 0.2, "num_ctx": 4096},
        }
    ).encode()
    req = urllib.request.Request(
        CHAT_URL, data=body, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for line in resp:
                if not line.strip():
                    continue
                piece = json.loads(line)
                token = piece.get("message", {}).get("content", "")
                if token:
                    yield {"token": token}
                if piece.get("done"):
                    break
    except urllib.error.HTTPError as err:
        detail = err.read().decode(errors="ignore")[:200]
        yield {"error": f"Ollama said {err.code}: {detail}  -> Run: ollama pull {model}"}
        return
    except urllib.error.URLError:
        yield {"error": "Cannot reach Ollama. Is it running?"}
        return
    except TimeoutError:
        yield {"error": "The model took too long. Try a smaller model."}
        return
    yield {"done": True, "intro": BRIEF_INTRO}


def ollama_status():
    """Is Ollama running, and are the two models we need downloaded?"""
    result = {
        "ollama": False,
        "chat_model": CHAT_MODEL,
        "embed_model": EMBED_MODEL,
        "chat_model_ready": False,
        "embed_model_ready": False,
    }
    try:
        with urllib.request.urlopen(TAGS_URL, timeout=2) as resp:
            names = [m["name"] for m in json.loads(resp.read()).get("models", [])]
    except Exception:
        return result

    def has(model):
        return any(n == model or n.startswith(model + ":") for n in names)

    result["ollama"] = True
    result["chat_model_ready"] = has(CHAT_MODEL)
    result["embed_model_ready"] = has(EMBED_MODEL)
    return result
