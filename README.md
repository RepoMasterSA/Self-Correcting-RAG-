# Self-Correcting RAG Agent (CRAG)

LangGraph agent over ChromaDB with two feedback loops:

1. **Document relevance grader** (LLM, Pydantic-structured) -> if no chunk is relevant: **query rewrite -> Tavily web-search fallback**
2. **Answer groundedness check** -> if hallucinated: **regenerate** (max 2 retries)

```
START -> retrieve -> grade_documents --relevant--> generate -> check_groundedness --grounded--> END
                          |                          ^                |
                          | none relevant            +--- regenerate -+
                          v
                   rewrite_query -> web_search -> generate
```

## Run locally
```bash
pip install -r requirements.txt
# .env file:
# GROQ_API_KEY=...
# TAVILY_API_KEY=...
mkdir docs   # put 1+ PDFs here (or upload in the UI)
streamlit run app.py
```

## Deploy for a shareable link (free)
1. Push these files (+ a small `docs/` folder of PDFs you are allowed to share) to a **public GitHub repo**.
2. Go to https://share.streamlit.io -> New app -> pick the repo, main file `app.py`.
3. Advanced settings -> Secrets:
   ```toml
   GROQ_API_KEY = "..."
   TAVILY_API_KEY = "..."
   ```
4. Deploy. You get a `https://<name>.streamlit.app` link.

Alternative: Hugging Face Spaces (SDK: Streamlit), same files, add keys under Settings -> Secrets.

## Notes
- Do NOT commit API keys. Do NOT publish copyrighted textbooks in a public repo; use open papers (e.g. arXiv PDFs).
- Uses the Groq free tier; heavy use can hit rate limits.
- Model is configurable via the `GROQ_MODEL` env var (default `openai/gpt-oss-20b`).
