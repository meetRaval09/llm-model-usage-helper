# LLM Model Usage Helper

Your AI chats, saved on your own computer, searchable by meaning, and usable with a local model when a provider's usage limit runs out.

A Chrome extension saves your ChatGPT and Claude conversations. A small local backend stores them, searches them by meaning, and answers questions from them using a model that runs on your machine. When a paid plan hits its limit, you can keep working: ask your memory, or create a short brief and paste it into any other AI to continue where you stopped.

![Demo](docs/demo.gif)

[Watch the demo video (mp4)](docs/demo.mp4). The demo uses sample chats and a scripted stand-in for the local model.

## Why this exists

AI chats are locked inside each provider. When you hit a usage limit, switch tools, or just want to find something you discussed last month, the context is gone or stuck in one app. This project keeps that context in a place you own, in a form any model can use.

## What it does

- **Capture:** a Chrome extension reads the open ChatGPT or Claude chat and saves it locally. Saving the same chat again merges new messages instead of overwriting old ones.
- **Search by meaning:** chats are cut into small chunks and turned into embeddings, so "ancient planned city" finds a passage about Dholavira even if those exact words were never used.
- **Ask your memory:** retrieval-augmented generation (RAG). The best matching chunks are given to a local model, which answers only from them and says so when the answer is not in memory.
- **Handoff brief:** one click turns a long chat into a short summary (goal, key facts and decisions, open questions) to paste into any AI.
- **Dashboard:** Ask, Search and Library views at `http://localhost:8000`, with streamed answers.

## How it works

```mermaid
flowchart LR
    A[ChatGPT / Claude tab] -->|Chrome extension| B[FastAPI backend]
    B --> C[(SQLite: chats and chunks)]
    B -->|chunk text| D[Ollama: nomic-embed-text]
    D -->|embeddings| C
    E[Dashboard] -->|question| B
    B -->|top matching chunks| F[Ollama: llama3.2:3b]
    F -->|answer| E
```

1. **Chunking** (`chunking.py`): each message is split at paragraph boundaries. Numbered facts get their own chunk so one chunk means one idea.
2. **Embedding** (`embeddings.py`): each chunk becomes a vector from `nomic-embed-text`. Vectors are cached by text, so re-saving a chat only embeds what is new.
3. **Search**: cosine similarity between the question vector and every chunk vector, in plain Python.
4. **Answering** (`ask.py`): the top chunks and the question go to `llama3.2:3b` with an instruction to use only those excerpts.

## Tech stack

Python, FastAPI, SQLite, Ollama (`nomic-embed-text`, `llama3.2:3b`), Chrome Extension (Manifest V3), plain HTML/CSS/JavaScript for the dashboard. The backend uses only the standard library to talk to Ollama, so there are no heavy machine-learning dependencies.

## Quick start (Windows)

You need Python 3.10 or newer, Google Chrome and [Ollama](https://ollama.com).

```
ollama pull nomic-embed-text
ollama pull llama3.2:3b

cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Then:

1. Open `http://localhost:8000` for the dashboard.
2. In Chrome, open `chrome://extensions`, turn on **Developer mode**, click **Load unpacked**, and choose the `extension` folder.
3. Open a ChatGPT or Claude chat, click the extension, and press **Save this chat**.
4. In the dashboard Library, press **Re-index** if a chat was saved while Ollama was off, then use Ask or Search.

On macOS or Linux the steps are the same, except activate the environment with `source venv/bin/activate`.

## Tests

```
cd backend
pip install -r requirements-dev.txt
pytest
```

The tests do not need Ollama. They cover chunking, saving and merging chats, search ranking, the embedding cache, behavior when Ollama is off, re-indexing, deleting, streaming answers and the handoff brief.

## Privacy

Everything stays on your computer. Chats are stored in `backend/memory.db`, which is listed in `.gitignore` and must never be committed. The only network calls are to Ollama on `localhost`. Nothing is sent to a cloud service.

## Project structure

```
extension/        Chrome extension (content script and popup)
backend/
  main.py         API routes and the dashboard
  chunking.py     splits chats into search-sized chunks
  embeddings.py   embeddings, similarity search, cache
  ask.py          RAG answers, streaming, handoff brief
  static/         the dashboard page
  tests/          automated tests
```

## Limitations

Known and deliberate for a small project:

- **ChatGPT is the most tested.** Claude support is included but has had less real-world testing. Both sites change their page structure often, so the extension's selectors may need updating.
- **Long ChatGPT chats:** ChatGPT only draws messages near the screen. Saving merges what is visible with what was saved before, but messages recovered later are added at the end, so their order can differ from the original.
- **Small local model:** `llama3.2:3b` runs on an ordinary laptop but is less accurate than large hosted models. Answers are shown with their sources so you can check them.
- **Brute-force search:** similarity is computed against every chunk. This is fast for thousands of chunks and is not meant for millions.
- **Local only:** no accounts, sync or cloud storage. That is a feature for privacy and a limit for multi-device use.

## Roadmap

- Desktop app capture (not only the browser)
- Optional encrypted sync between devices
- Switchable local models from the dashboard
- Better handling of images, code blocks and attachments in chats

## Versions

See [CHANGELOG.md](CHANGELOG.md). Each version is tagged in git.

## License

MIT. See [LICENSE](LICENSE).
