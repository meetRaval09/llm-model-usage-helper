# LLM Model Usage Helper

Save your AI chats locally, search them by meaning, and ask questions answered from them by a local model.

**v0.4.0 - Dashboard.** A web dashboard at http://localhost:8000 with Ask (streamed answers), Search and Library (read and delete saved chats, re-index).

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
Then open http://localhost:8000.
