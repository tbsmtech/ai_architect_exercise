import os
import re
import ssl
import certifi
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st
from neo4j import GraphDatabase
from rank_bm25 import BM25Okapi

from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

load_dotenv()

BASE_DIR = Path(r"C:\Python-Bala\Python-Exercise\ai_architect_exercise\Hybrid_RAG")
FAISS_INDEX_DIR = BASE_DIR / "vector_store" / "faiss_index"

st.set_page_config(page_title="TNAU Vector vs KG RAG", layout="wide")
st.title("TNAU Paddy Schemes — Vector RAG (BM25 Rerank) vs KG RAG")


@st.cache_resource
def load_vector_store():
    """Loads the persisted FAISS index once and caches it."""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    return FAISS.load_local(
        str(FAISS_INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )


@st.cache_resource
def get_neo4j_driver():
    """Exact copy of your working Neo4j connection (certifi + neo4j.env + bolt://)."""
    load_dotenv("neo4j.env", override=True)

    uri = os.getenv("NEO4J_URI").strip()
    username = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")

    ssl_context = ssl.create_default_context(cafile=certifi.where())
    direct_uri = uri.replace("neo4j+s://", "bolt://", 1)

    return GraphDatabase.driver(
        direct_uri,
        auth=(username, password),
        encrypted=True,
        ssl_context=ssl_context,
    )


def tokenize(text: str) -> list[str]:
    """Lowercases and extracts alphanumeric words for BM25 matching."""
    return re.findall(r"\w+", text.lower())


def query_vector_db(question: str, fetch_k: int = 10, top_k: int = 3) -> str:
    """
    2-stage Vector RAG:
    1. Fetch top `fetch_k` candidates from FAISS (semantic recall).
    2. Rerank those candidates with BM25Okapi (exact-term precision).
    3. Return the top `top_k` reranked chunks.
    """
    vector_store = load_vector_store()
    candidates = vector_store.similarity_search(question, k=fetch_k)

    if not candidates:
        return "No matching chunks found in FAISS."

    tokenized_docs = [tokenize(doc.page_content) for doc in candidates]
    tokenized_query = tokenize(question)

    bm25 = BM25Okapi(tokenized_docs)
    scores = bm25.get_scores(tokenized_query)

    # Pair each chunk with its BM25 score and sort highest -> lowest
    ranked = sorted(
        zip(candidates, scores),
        key=lambda x: x[1],
        reverse=True,
    )

    top_results = []
    for doc, score in ranked[:top_k]:
        top_results.append(f"[BM25 Score: {score:.2f}]\n{doc.page_content}")

    return "\n\n---\n\n".join(top_results)


def query_graph_db(question: str) -> str:
    """Retrieves matching relationships from Neo4j."""
    stop_words = {
        "what", "which", "when", "where", "with", "that", "this",
        "from", "schemes", "scheme", "about", "under", "paddy",
    }
    keywords = [
        w.strip("?.,!").lower()
        for w in question.split()
        if len(w.strip("?.,!")) > 3 and w.strip("?.,!").lower() not in stop_words
    ]
    if not keywords:
        return "No specific graph keywords extracted."

    driver = get_neo4j_driver()
    with driver.session() as session:
        rows = session.run(
            """
            MATCH (n:Entity)-[r:RELATED_TO]->(m:Entity)
            WHERE any(kw IN $keywords WHERE toLower(n.id) CONTAINS kw OR toLower(m.id) CONTAINS kw)
            RETURN n.id AS source, r.predicate AS rel, m.id AS target
            LIMIT 25
            """,
            keywords=keywords,
        ).data()

    if not rows:
        return "No matching relationships found in Neo4j."

    return "\n".join(
        [f"({row['source']}) -[{row['rel']}]-> ({row['target']})" for row in rows]
    )


def generate_answer(question: str, vector_context: str, graph_context: str) -> str:
    """Generates the final answer using Gemini based on enabled contexts."""
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

    context_blocks = []
    if vector_context:
        context_blocks.append(f"### VECTOR DB (FAISS + BM25 RERANK) CONTEXT:\n{vector_context}")
    if graph_context:
        context_blocks.append(f"### KNOWLEDGE GRAPH (NEO4J) CONTEXT:\n{graph_context}")

    if context_blocks:
        full_context = "\n\n".join(context_blocks)
        prompt = (
            "You are an agriculture scheme advisor. Answer using ONLY the context below.\n"
            "If the context does not contain the answer, say you do not have enough information.\n\n"
            f"{full_context}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )
    else:
        prompt = (
            "Answer the user's question briefly from general knowledge "
            "(note: no database context was provided).\n\n"
            f"Question: {question}\n"
            "Answer:"
        )

    return llm.invoke(prompt).content


# --- Sidebar Toggles ---
st.sidebar.header("RAG Controls")
use_vector = st.sidebar.toggle("Enable Vector RAG (FAISS + BM25 Rerank)", value=True)
use_graph = st.sidebar.toggle("Enable KG RAG (Neo4j)", value=True)

if use_vector and use_graph:
    mode = "Vector RAG (BM25 Rerank) + KG RAG"
elif use_vector:
    mode = "Vector RAG (BM25 Rerank) Only"
elif use_graph:
    mode = "KG RAG Only"
else:
    mode = "No RAG (LLM Only)"

st.sidebar.markdown("---")
st.sidebar.caption(f"Active Mode: **{mode}**")

# --- Main UI ---
question = st.text_input(
    "Ask about TNAU Paddy Schemes:",
    placeholder="e.g., What is crop loan? or What is KCCS?",
)

if st.button("Get Answer") and question:
    vector_context = ""
    graph_context = ""

    if use_vector:
        with st.spinner("Searching FAISS and reranking with BM25..."):
            vector_context = query_vector_db(question)

    if use_graph:
        with st.spinner("Querying Neo4j Knowledge Graph..."):
            graph_context = query_graph_db(question)

    with st.spinner("Generating answer with Gemini..."):
        answer = generate_answer(question, vector_context, graph_context)

    st.subheader(f"Answer ({mode})")
    st.write(answer)

    col1, col2 = st.columns(2)
    with col1:
        with st.expander("Vector RAG (FAISS + BM25 Reranked Chunks)", expanded=use_vector):
            st.text(vector_context if vector_context else "Vector RAG toggle is OFF.")
    with col2:
        with st.expander("KG RAG (Neo4j) Retrieved Relationships", expanded=use_graph):
            st.text(graph_context if graph_context else "KG RAG toggle is OFF.")