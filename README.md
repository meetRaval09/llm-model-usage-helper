# LLM Model Usage Helper

Save your AI chats locally, search them by meaning, and keep working with a local model when a provider's usage limit runs out.

**v0.5.0 - Handoff brief.** Open a saved chat in the Library and select Create brief. A local model writes a short summary (goal, key facts and decisions, open questions) that you paste into any AI chat to continue where you stopped.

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
