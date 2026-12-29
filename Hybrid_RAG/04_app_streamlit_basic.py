import os
import ssl
import certifi
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st
from neo4j import GraphDatabase

from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

load_dotenv()

BASE_DIR = Path(r"C:\Python-Bala\Python-Exercise\ai_architect_exercise\Hybrid_RAG")
FAISS_INDEX_DIR = BASE_DIR / "vector_store" / "faiss_index"

st.set_page_config(page_title="TNAU Vector vs KG RAG", layout="wide")
st.title("TNAU Paddy Schemes — Vector RAG vs KG RAG")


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


def query_vector_db(question: str, k: int = 3) -> str:
    """Retrieves top-k similar text chunks from FAISS."""
    vector_store = load_vector_store()
    docs = vector_store.similarity_search(question, k=k)
    return "\n\n---\n\n".join([d.page_content for d in docs])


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
        context_blocks.append(f"### VECTOR DB (FAISS) CONTEXT:\n{vector_context}")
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
use_vector = st.sidebar.toggle("Enable Vector RAG (FAISS)", value=True)
use_graph = st.sidebar.toggle("Enable KG RAG (Neo4j)", value=True)

if use_vector and use_graph:
    mode = "Vector RAG + KG RAG"
elif use_vector:
    mode = "Vector RAG Only"
elif use_graph:
    mode = "KG RAG Only"
else:
    mode = "No RAG (LLM Only)"

st.sidebar.markdown("---")
st.sidebar.caption(f"Active Mode: **{mode}**")

# --- Main UI ---
question = st.text_input(
    "Ask about TNAU Paddy Schemes:",
    placeholder="e.g., Who should farmers contact for the Seed Multiplication Scheme of Paddy?",
)

if st.button("Get Answer") and question:
    vector_context = ""
    graph_context = ""

    if use_vector:
        with st.spinner("Searching FAISS Vector DB..."):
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
        with st.expander("Vector RAG (FAISS) Retrieved Chunks", expanded=use_vector):
            st.text(vector_context if vector_context else "Vector RAG toggle is OFF.")
    with col2:
        with st.expander("KG RAG (Neo4j) Retrieved Relationships", expanded=use_graph):
            st.text(graph_context if graph_context else "KG RAG toggle is OFF.")