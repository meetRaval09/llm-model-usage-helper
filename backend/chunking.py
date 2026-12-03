"""
chunking.py - cut a saved chat into small pieces ("chunks") that are good for search.

Why not embed a whole chat as one piece?
  One embedding = ONE point of meaning. A 25-fact reply about many topics becomes
  one blurry average. Small focused chunks give sharp, findable points.

Rules (v0.3.1):
  1. Never mix two messages in one chunk (we always know who said what).
  2. Split at blank lines (paragraphs) first - that is where the topic changes.
  3. NUMBERED FACTS ("11. India became the first...") each get their OWN chunk,
     together with the explanation paragraph(s) that follow them.
  4. A short heading line ("3. Science, technology and space") is glued to the
     fact after it, so the chunk keeps its topic.
  5. Ordinary paragraphs are glued together up to TARGET_CHARS.
  6. Nothing is ever longer than MAX_CHARS; a longer paragraph is cut at a space.
"""
import re

MAX_CHARS = 800  # hard ceiling for any chunk
TARGET_CHARS = 400  # how big glued-together ordinary paragraphs may get
MIN_UNIT = 60  # a numbered line shorter than this is a heading, not a fact

# A paragraph that starts with a number and a dot: "11. ..." (an emoji may come first)
NUMBERED = re.compile(r"^\W{0,4}\d{1,3}\.\s")


def _hard_split(paragraph, max_chars):
    """Cut one long paragraph at spaces so no piece exceeds max_chars."""
    pieces = []
    p = paragraph
    while len(p) > max_chars:
        cut = p.rfind(" ", 0, max_chars)
        if cut <= 0:  # no space found, cut hard
            cut = max_chars
        pieces.append(p[:cut].strip())
        p = p[cut:].strip()
    if p:
        pieces.append(p)
    return pieces


def split_text(text, max_chars=MAX_CHARS, target_chars=TARGET_CHARS):
    """Cut ONE message's text into pieces of at most max_chars characters."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    # Step 1: group paragraphs into "units": [text, is_numbered_fact]
    units = []
    for p in paragraphs:
        if NUMBERED.match(p):
            units.append([p, True])
        elif (
            units
            and units[-1][1]
            and len(units[-1][0]) >= MIN_UNIT  # previous line is a real fact
            and len(units[-1][0]) + 2 + len(p) <= max_chars
        ):
            units[-1][0] += "\n\n" + p  # the explanation belongs to its fact
        else:
            units.append([p, False])

    # Step 2: turn units into chunks
    pieces, buf, heading = [], "", ""

    def flush():
        nonlocal buf
        if buf:
            pieces.append(buf)
            buf = ""

    for unit_text, is_fact in units:
        if heading:  # glue a pending heading onto whatever comes next
            unit_text = heading + "\n\n" + unit_text
            heading = ""
        if is_fact:
            if len(unit_text) < MIN_UNIT:  # just a heading: keep for the next unit
                heading = unit_text
                continue
            flush()
            pieces.extend(_hard_split(unit_text, max_chars))  # each fact = own chunk
        else:
            for part in _hard_split(unit_text, max_chars):
                if buf and len(buf) + 2 + len(part) > target_chars:
                    flush()
                buf = buf + "\n\n" + part if buf else part

    flush()
    if heading:  # a heading with nothing after it
        pieces.append(heading)
    return pieces


def chunk_chat(chat_id, messages):
    """
    messages: a list like [{"role": "user", "text": "..."}, ...]
    returns:  a list of chunk dicts, in the original chat order.
    """
    chunks = []
    for message_index, m in enumerate(messages):
        for part, piece in enumerate(split_text(m["text"])):
            chunks.append(
                {
                    "chat_id": chat_id,
                    "message_index": message_index,  # which message it came from
                    "part": part,  # which piece of that message
                    "role": m["role"],
                    "text": piece,
                }
            )
    return chunks
