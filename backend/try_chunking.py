"""
try_chunking.py - see chunking on one of YOUR saved chats.

Run from the backend folder (venv on):
    python try_chunking.py 5
where 5 is the chat id from http://localhost:8000/chats
"""
import json
import sqlite3
import sys

from chunking import chunk_chat

chat_id = int(sys.argv[1]) if len(sys.argv) > 1 else 5

db = sqlite3.connect("memory.db")
row = db.execute("SELECT messages FROM chats WHERE id = ?", (chat_id,)).fetchone()
if row is None:
    print(f"No chat with id {chat_id}. Open http://localhost:8000/chats to see ids.")
    sys.exit(1)

messages = json.loads(row[0])
chunks = chunk_chat(chat_id, messages)
lengths = [len(c["text"]) for c in chunks]

print(f"{len(messages)} messages  ->  {len(chunks)} chunks")
print(f"shortest: {min(lengths)} chars | longest: {max(lengths)} chars | "
      f"average: {sum(lengths) // len(lengths)} chars")

for c in chunks[:3]:
    print("\n--- chunk (message", c["message_index"], "| part", c["part"],
          "|", c["role"], "|", len(c["text"]), "chars) ---")
    print(c["text"][:300])
