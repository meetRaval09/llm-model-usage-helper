# LLM Model Usage Helper

Save your AI chats locally, search them by meaning, and ask questions answered from them by a local model.

**v0.3.0 - Ask your memory.** Retrieval-augmented generation (RAG): the best matching chunks are given to a local model (`llama3.2:3b` via Ollama), which answers only from them.

## Run
```
ollama pull nomic-embed-text
ollama pull llama3.2:3b
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```
Open http://localhost:8000/docs and try `POST /ask` with `{"question": "..."}`.
