from chunking import MAX_CHARS, chunk_chat, split_text

REPLY = """Here are some facts.

3. Science and space

11. India became the first country to land near the Moon's south polar region.

Chandrayaan-3 successfully landed on 23 August 2023.

12. India reached Mars on its first attempt.

Mangalyaan entered Mars orbit in 2014.

One thought: the future could be even more interesting."""


def test_each_numbered_fact_gets_its_own_chunk():
    parts = split_text(REPLY)
    moon = [p for p in parts if "Chandrayaan" in p]
    assert len(moon) == 1
    assert moon[0].startswith("3. Science and space")  # heading keeps the topic
    assert "Mars" not in moon[0]
    assert len([p for p in parts if "Mangalyaan" in p]) == 1


def test_nothing_is_lost_or_reordered():
    assert " ".join(split_text(REPLY)).split() == REPLY.split()


def test_no_chunk_is_too_long():
    long_text = "word " * 1000
    assert all(len(p) <= MAX_CHARS for p in split_text(long_text))


def test_chunks_never_mix_messages():
    chunks = chunk_chat(1, [
        {"role": "user", "text": "hello there"},
        {"role": "assistant", "text": "general kenobi"},
    ])
    assert [c["role"] for c in chunks] == ["user", "assistant"]
    assert [c["message_index"] for c in chunks] == [0, 1]
