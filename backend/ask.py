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

from embeddings import search

CHAT_URL = "http://localhost:11434/api/chat"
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
