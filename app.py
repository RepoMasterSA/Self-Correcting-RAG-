"""Streamlit chat UI for the Self-Correcting RAG (CRAG) agent."""
import hashlib
import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Self-Correcting RAG Agent", page_icon="🔁", layout="wide")


def _secret(name: str):
    try:
        return st.secrets[name]
    except Exception:
        return os.getenv(name)


for _k in ("GROQ_API_KEY", "TAVILY_API_KEY"):
    _v = _secret(_k)
    if _v:
        os.environ[_k] = _v

if not os.getenv("GROQ_API_KEY") or not os.getenv("TAVILY_API_KEY"):
    st.error("Missing GROQ_API_KEY or TAVILY_API_KEY. Add them in Streamlit secrets or a .env file.")
    st.stop()

from crag_graph import build_graph, build_retriever, initial_state  # noqa: E402

ALLOWED_TYPES = ["pdf", "txt", "md"]

LABELS = {
    "retrieve": "🔎 Retrieve",
    "grade_documents": "🧪 Grade documents",
    "rewrite_query": "✍️ Rewrite query",
    "web_search": "🌐 Tavily web search",
    "generate": "💬 Generate",
    "check_groundedness": "🛡️ Groundedness check",
}


@st.cache_resource(show_spinner="Indexing documents into ChromaDB (first run downloads the embedding model)...")
def get_agent(key: str, paths: tuple):
    return build_graph(build_retriever(list(paths)))


def save_uploads(files) -> tuple:
    digest = hashlib.md5()
    for f in files:
        digest.update(f.name.encode())
        digest.update(f.getvalue())
    key = digest.hexdigest()
    folder = Path(tempfile.gettempdir()) / "crag_uploads" / key
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in files:
        p = folder / f.name
        if not p.exists():
            p.write_bytes(f.getvalue())
        paths.append(str(p))
    return key, tuple(paths)


def format_sources(docs) -> list:
    seen, out = set(), []
    for d in docs:
        m = d.metadata or {}
        if m.get("url"):
            label = f"🌐 [{m.get('title') or m['url']}]({m['url']})"
        else:
            name = Path(str(m.get("source", "document"))).name
            label = f"📄 {name}, page {int(m['page']) + 1}" if "page" in m else f"📄 {name}"
        if label not in seen:
            seen.add(label)
            out.append(label)
    return out


# ------------------------------ sidebar -------------------------------------
with st.sidebar:
    st.header("🔁 Self-Correcting RAG")
    st.caption("LangGraph · LangChain · ChromaDB · Tavily")
    uploads = st.file_uploader(
        "Upload your documents (PDF, TXT, MD)", type=ALLOWED_TYPES, accept_multiple_files=True, key="sidebar_up"
    )
    st.markdown(
        "**How it works**\n"
        "1. Retrieve chunks from ChromaDB\n"
        "2. LLM grades each chunk for relevance\n"
        "3. None relevant → rewrite query → Tavily web search\n"
        "4. Generate answer from context\n"
        "5. Groundedness check → regenerate if hallucinated"
    )
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ------------------------------ documents -----------------------------------
default_files = sorted(str(p) for ext in ALLOWED_TYPES for p in Path("docs").glob(f"*.{ext}"))

if not uploads and not default_files:
    # Empty state: show the uploader front and center
    st.title("Self-Correcting RAG Agent (CRAG)")
    st.info("Upload your own documents to start chatting with them.")
    uploads = st.file_uploader(
        "Upload documents (PDF, TXT, MD)", type=ALLOWED_TYPES, accept_multiple_files=True, key="main_up"
    )
    if not uploads:
        st.stop()

if uploads:
    key, paths = save_uploads(uploads)
else:
    key, paths = "default", tuple(default_files)

agent = get_agent(key, paths)

# ------------------------------ chat ----------------------------------------
st.title("Self-Correcting RAG Agent (CRAG)")
st.caption("Ask about your documents. If they don't cover it, the agent rewrites the query and searches the web.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("steps"):
            with st.expander("Agent steps"):
                st.markdown("\n".join(m["steps"]))
        if m.get("sources"):
            with st.expander("Sources"):
                st.markdown("\n".join(f"- {s}" for s in m["sources"]))

question = st.chat_input("Ask a question...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        status = st.status("Running CRAG agent...", expanded=True)
        final, steps = {}, []
        try:
            for update in agent.stream(initial_state(question), stream_mode="updates"):
                for node, out in update.items():
                    final.update(out)
                    line = f"**{LABELS.get(node, node)}**: {out.get('log', '')}"
                    steps.append(line)
                    status.write(line)
            status.update(label="Done", state="complete", expanded=False)
            answer = final.get("answer", "No answer produced.")
            sources = format_sources(final.get("good_docs", []))
        except Exception as e:  # e.g. API rate limit
            status.update(label="Error", state="error")
            answer, sources = f"Something went wrong: `{e}`", []

        st.markdown(answer)
        if sources:
            with st.expander("Sources"):
                st.markdown("\n".join(f"- {s}" for s in sources))

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "steps": steps, "sources": sources}
    )
