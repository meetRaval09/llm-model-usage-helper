# LLM Model Usage Helper

Save your AI chats locally and search them by meaning.

**v0.2.0 - Semantic search.** Saved chats are split into chunks, turned into embeddings by a local Ollama model (`nomic-embed-text`), and searched by similarity.

## Run
```
ollama pull nomic-embed-text
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```
Then open http://localhost:8000/docs and try `GET /search?q=...`. Use `POST /reindex` once for chats saved earlier.
