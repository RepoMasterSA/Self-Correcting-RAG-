"""
Self-Correcting RAG Agent (CRAG-style)
LangGraph + LangChain + ChromaDB + Groq LLM + Tavily web search.

Two feedback loops:
  1. Document relevance grader  -> if no relevant chunks: rewrite query -> Tavily web search
  2. Answer groundedness check  -> if hallucinated: regenerate (bounded retries)

Graph:
  START -> retrieve -> grade_documents -+-> generate -> check_groundedness -+-> END
                                        |        ^                        |
                                        |        +---- (not grounded) ----+
                                        +-> rewrite_query -> web_search -> generate
"""
import os
import uuid
from typing import List, Literal, TypedDict

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

TOP_K = 4
MAX_REGENERATIONS = 2  # regenerate at most this many times after the first answer
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ----------------------------------------------------------------------------
# Structured outputs (Pydantic) for the two graders
# ----------------------------------------------------------------------------
class GradeDocument(BaseModel):
    """Is this retrieved chunk relevant to the question?"""
    relevant: Literal["yes", "no"] = Field(
        description="'yes' if the chunk contains information useful for answering the question, else 'no'."
    )


class GradeGroundedness(BaseModel):
    """Is the answer fully supported by the context?"""
    grounded: Literal["yes", "no"] = Field(
        description="'yes' only if every claim in the answer is supported by the context."
    )


# ----------------------------------------------------------------------------
# Graph state
# ----------------------------------------------------------------------------
class State(TypedDict, total=False):
    original_question: str
    query: str                 # may be rewritten
    docs: List[Document]       # raw retrieval
    good_docs: List[Document]  # relevant chunks OR web results
    used_web: bool
    context: str
    answer: str
    grounded: bool
    generations: int
    feedback: str
    log: str                   # human-readable note for the UI


# ----------------------------------------------------------------------------
# Indexing
# ----------------------------------------------------------------------------
_embeddings = None


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings


def _load_file(path: str) -> List[Document]:
    if path.lower().endswith(".pdf"):
        return PyPDFLoader(path).load()
    return TextLoader(path, encoding="utf-8", autodetect_encoding=True).load()  # .txt / .md


def build_retriever(file_paths: List[str]):
    """Load PDF/TXT/MD files -> chunk -> embed -> store in ChromaDB -> return a retriever."""
    docs: List[Document] = []
    for path in file_paths:
        docs.extend(_load_file(path))
    if not docs:
        raise ValueError("No readable text found in the uploaded files.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    for c in chunks:
        c.page_content = c.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")

    vectorstore = Chroma.from_documents(
        chunks,
        embedding=get_embeddings(),
        collection_name=f"crag_{uuid.uuid4().hex[:8]}",  # unique: avoids mixing collections in-process
    )
    return vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": TOP_K})


# ----------------------------------------------------------------------------
# Graph
# ----------------------------------------------------------------------------
def build_graph(retriever):
    llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), temperature=0)
    tavily = TavilySearchResults(max_results=4)

    # --- chains -------------------------------------------------------------
    doc_grader = (
        ChatPromptTemplate.from_messages([
            ("system",
             "You are a strict relevance grader for a RAG system. Given a question and ONE retrieved "
             "chunk, answer 'yes' only if the chunk contains information that helps answer the question."),
            ("human", "Question: {question}\n\nChunk:\n{chunk}"),
        ])
        | llm.with_structured_output(GradeDocument)
    )

    rewriter = (
        ChatPromptTemplate.from_messages([
            ("system",
             "Rewrite the user's question into a concise, keyword-rich web search query. "
             "Output ONLY the query, nothing else."),
            ("human", "Question: {question}"),
        ])
        | llm
        | StrOutputParser()
    )

    generator = (
        ChatPromptTemplate.from_messages([
            ("system",
             "Answer the question using ONLY the provided context. Be concise and accurate. "
             "If the context is insufficient, say you don't know. {feedback}"),
            ("human", "Question: {question}\n\nContext:\n{context}"),
        ])
        | llm
        | StrOutputParser()
    )

    groundedness_grader = (
        ChatPromptTemplate.from_messages([
            ("system",
             "You are a hallucination detector. Given a context and an answer, reply 'yes' only if "
             "EVERY factual claim in the answer is supported by the context. Otherwise reply 'no'."),
            ("human", "Context:\n{context}\n\nAnswer:\n{answer}"),
        ])
        | llm.with_structured_output(GradeGroundedness)
    )

    # --- nodes --------------------------------------------------------------
    def retrieve(state: State) -> State:
        docs = retriever.invoke(state["query"])
        return {"docs": docs, "log": f"Retrieved {len(docs)} chunks from ChromaDB"}

    def grade_documents(state: State) -> State:
        good: List[Document] = []
        for d in state["docs"]:
            try:
                verdict = doc_grader.invoke({"question": state["original_question"], "chunk": d.page_content})
                keep = verdict.relevant == "yes"
            except Exception:
                keep = True  # fail open: a grader error shouldn't throw away evidence
            if keep:
                good.append(d)
        return {"good_docs": good, "log": f"{len(good)}/{len(state['docs'])} chunks graded relevant"}

    def rewrite_query(state: State) -> State:
        new_q = rewriter.invoke({"question": state["original_question"]}).strip().strip('"')
        return {"query": new_q, "log": f"No relevant chunks. Rewrote query -> \"{new_q}\""}

    def web_search(state: State) -> State:
        try:
            results = tavily.invoke({"query": state["query"]})
        except Exception as e:
            return {"good_docs": [], "used_web": True, "log": f"Tavily search failed: {e}"}
        web_docs: List[Document] = []
        if isinstance(results, list):
            for r in results:
                if isinstance(r, dict) and r.get("content"):
                    web_docs.append(Document(
                        page_content=r["content"],
                        metadata={"url": r.get("url", ""), "title": r.get("title", "")},
                    ))
        return {"good_docs": web_docs, "used_web": True, "log": f"Tavily returned {len(web_docs)} web results"}

    def generate(state: State) -> State:
        context = "\n\n".join(d.page_content for d in state.get("good_docs", [])).strip()
        n = state.get("generations", 0) + 1
        if not context:
            return {"answer": "I couldn't find reliable information to answer that.",
                    "context": "", "generations": n, "log": "No context available"}
        answer = generator.invoke({
            "question": state["original_question"],
            "context": context,
            "feedback": state.get("feedback", ""),
        })
        return {"answer": answer, "context": context, "generations": n,
                "log": f"Generated answer (attempt {n})"}

    def check_groundedness(state: State) -> State:
        if not state.get("context"):
            return {"grounded": True, "log": "No context -> skipping groundedness check"}
        try:
            verdict = groundedness_grader.invoke({"context": state["context"], "answer": state["answer"]})
            grounded = verdict.grounded == "yes"
        except Exception:
            grounded = True  # fail open
        if grounded:
            return {"grounded": True, "log": "Answer is grounded in the context"}
        if state["generations"] > MAX_REGENERATIONS:
            return {
                "grounded": True,  # stop looping
                "answer": state["answer"] + "\n\n_Note: this answer could not be fully verified against the sources._",
                "log": "Hallucination detected, retry limit reached",
            }
        return {
            "grounded": False,
            "feedback": ("Your previous answer contained claims NOT supported by the context. "
                         "Remove them and use only facts stated in the context."),
            "log": "Hallucination detected -> regenerating",
        }

    # --- routing ------------------------------------------------------------
    def after_grading(state: State) -> Literal["generate", "rewrite_query"]:
        return "generate" if state.get("good_docs") else "rewrite_query"

    def after_check(state: State) -> Literal["generate", "__end__"]:
        return END if state.get("grounded") else "generate"

    # --- wiring -------------------------------------------------------------
    g = StateGraph(State)
    g.add_node("retrieve", retrieve)
    g.add_node("grade_documents", grade_documents)
    g.add_node("rewrite_query", rewrite_query)
    g.add_node("web_search", web_search)
    g.add_node("generate", generate)
    g.add_node("check_groundedness", check_groundedness)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges("grade_documents", after_grading,
                            {"generate": "generate", "rewrite_query": "rewrite_query"})
    g.add_edge("rewrite_query", "web_search")
    g.add_edge("web_search", "generate")
    g.add_edge("generate", "check_groundedness")
    g.add_conditional_edges("check_groundedness", after_check, {"generate": "generate", END: END})
    return g.compile()


def initial_state(question: str) -> State:
    return {"original_question": question, "query": question, "generations": 0,
            "used_web": False, "feedback": "", "good_docs": []}
