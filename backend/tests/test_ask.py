import io
import json
import urllib.error

import pytest

import ask as askmod

HITS = [
    {"score": 0.63 - i / 100, "chat_id": 5, "chat_title": "India Facts", "message_index": 3,
     "role": "assistant", "text": f"Chunk {i}. " + "Chandrayaan-3 landed near the Moon south pole. " * 8}
    for i in range(6)
]


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def reply(payload):
    return FakeResponse(json.dumps(payload).encode())


def test_prompt_respects_the_size_limit_and_keeps_order():
    messages, used = askmod.build_messages("who landed?", HITS, max_chars=1000)
    text = messages[1]["content"]
    assert 1 <= used < 6
    assert "ONLY" in messages[0]["content"]
    assert "Question: who landed?" in text and text.index("[1]") < text.index("[2]")


def test_ask_returns_answer_and_sources(monkeypatch):
    monkeypatch.setattr(askmod, "search", lambda db, q, k: HITS[:k])
    monkeypatch.setattr(askmod.urllib.request, "urlopen",
                        lambda req, timeout=None: reply({"message": {"content": "  India.  "}}))
    result = askmod.ask(None, "which country reached the lunar south pole")
    assert result["answer"] == "India." and 1 <= len(result["sources"]) <= 4


def test_empty_memory_never_calls_the_model(monkeypatch):
    monkeypatch.setattr(askmod, "search", lambda db, q, k: [])

    def never(*args, **kwargs):
        raise AssertionError("the model must not be called")

    monkeypatch.setattr(askmod.urllib.request, "urlopen", never)
    assert "empty" in askmod.ask(None, "anything")["answer"]


@pytest.mark.parametrize("error, expected", [
    (urllib.error.URLError("refused"), "Cannot reach Ollama"),
    (TimeoutError(), "too long"),
    (urllib.error.HTTPError("u", 404, "nf", {}, io.BytesIO(b"{}")), "ollama pull"),
])
def test_ollama_problems_become_friendly_errors(monkeypatch, error, expected):
    monkeypatch.setattr(askmod, "search", lambda db, q, k: HITS[:2])

    def boom(req, timeout=None):
        raise error

    monkeypatch.setattr(askmod.urllib.request, "urlopen", boom)
    with pytest.raises(askmod.AskError, match=expected):
        askmod.ask(None, "q")


def test_streaming_sends_sources_then_words_then_done(monkeypatch):
    monkeypatch.setattr(askmod, "search", lambda db, q, k: HITS[:2])
    lines = b"".join(json.dumps(x).encode() + b"\n" for x in [
        {"message": {"content": "Gir "}},
        {"message": {"content": "is in Gujarat."}, "done": True},
    ])
    monkeypatch.setattr(askmod.urllib.request, "urlopen", lambda req, timeout=None: FakeResponse(lines))
    pieces = list(askmod.ask_stream(None, "where is gir?"))
    assert "sources" in pieces[0]
    assert "".join(p.get("token", "") for p in pieces) == "Gir is in Gujarat."
    assert pieces[-1] == {"done": True}


def test_long_chats_keep_their_start_and_end_for_the_brief():
    messages = [{"role": "user" if i % 2 == 0 else "assistant", "text": f"message {i} " + "x" * 900}
                for i in range(30)]
    transcript = askmod.build_transcript(messages)
    assert len(transcript) < 8000
    assert transcript.startswith("User: message 0") and "[middle of the conversation left out]" in transcript
    assert "message 29" in transcript


def test_brief_of_an_empty_chat_is_an_error():
    assert "no messages" in list(askmod.brief_stream("T", []))[0]["error"]
