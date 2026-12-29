import os
import re
import ssl
from pathlib import Path
from typing import Any

import certifi
import streamlit as st
from dotenv import load_dotenv
from neo4j import GraphDatabase
from rank_bm25 import BM25Okapi

from langchain_community.vectorstores import FAISS
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

BASE_DIR = Path(
    r"C:\Python-Bala\Python-Exercise\ai_architect_exercise\Hybrid_RAG"
)
ENV_FILE = BASE_DIR / ".env"
NEO4J_ENV_FILE = BASE_DIR / "neo4j.env"
FAISS_INDEX_DIR = BASE_DIR / "vector_store" / "faiss_index"

# Use the previously inspected graph. v3 extraction has not been loaded.
NEO4J_PROJECT = "tnau_paddy_v2_staging"

EMBEDDING_MODEL = "models/gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"

load_dotenv(ENV_FILE)

# ---------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="TNAU Paddy Schemes — Hybrid RAG",
    page_icon="🌾",
    layout="wide",
)

st.title("🌾 TNAU Paddy Schemes — Hybrid RAG Assistant")
st.caption(
    "Compare document retrieval (FAISS + BM25) with Knowledge Graph "
    "retrieval (Neo4j), or combine both."
)

st.sidebar.header("RAG Controls")
use_vector = st.sidebar.toggle(
    "Enable Vector RAG (FAISS + BM25)", value=True
)
use_graph = st.sidebar.toggle(
    "Enable Knowledge Graph RAG (Neo4j)", value=True
)

st.sidebar.markdown("---")
st.sidebar.subheader("Retrieval settings")

fetch_k = st.sidebar.slider(
    "FAISS candidates", 5, 30, 10, 1,
    help="Semantic candidates sent to BM25 reranking.",
)
vector_top_k = st.sidebar.slider(
    "Final vector chunks", 1, 10, 3, 1
)
graph_limit = st.sidebar.slider(
    "Maximum graph relationships", 5, 100, 40, 5
)

st.sidebar.markdown("---")
st.sidebar.caption(f"Neo4j graph: `{NEO4J_PROJECT}`")

if use_vector and use_graph:
    active_mode = "Vector RAG + Knowledge Graph RAG"
elif use_vector:
    active_mode = "Vector RAG (FAISS + BM25) only"
elif use_graph:
    active_mode = "Knowledge Graph RAG only"
else:
    active_mode = "LLM only — no retrieval context"

st.sidebar.markdown(f"**Active mode:** {active_mode}")


# ---------------------------------------------------------------------
# FAISS
# ---------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_vector_store():
    """Load the persisted FAISS index once per Streamlit process."""
    if not FAISS_INDEX_DIR.exists():
        raise FileNotFoundError(
            f"FAISS index directory was not found: {FAISS_INDEX_DIR}"
        )

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL
    )
    return FAISS.load_local(
        str(FAISS_INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )


# ---------------------------------------------------------------------
# Neo4j connection — retain the user's proven Bolt + Certifi approach
# ---------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_neo4j_driver():
    """
    Uses neo4j.env, Certifi and encrypted direct Bolt, matching the
    user's previously successful connection code.
    """
    load_dotenv(NEO4J_ENV_FILE, override=True)

    uri = os.getenv("NEO4J_URI", "").strip()
    username = os.getenv("NEO4J_USERNAME", "").strip()
    password = os.getenv("NEO4J_PASSWORD", "")

    if not uri or not username or not password:
        raise RuntimeError(
            "Neo4j configuration is incomplete. Check NEO4J_URI, "
            "NEO4J_USERNAME and NEO4J_PASSWORD in neo4j.env."
        )

    ssl_context = ssl.create_default_context(
        cafile=certifi.where()
    )
    direct_uri = uri.replace("neo4j+s://", "bolt://", 1)

    driver = GraphDatabase.driver(
        direct_uri,
        auth=(username, password),
        encrypted=True,
        ssl_context=ssl_context,
    )
    driver.verify_connectivity()
    return driver


# ---------------------------------------------------------------------
# Vector retrieval: FAISS candidate search + BM25 reranking
# ---------------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def format_document_metadata(metadata: dict[str, Any]) -> str:
    if not metadata:
        return "Metadata: not available"

    preferred = [
        "state", "category", "scheme", "component", "source", "chunk_id"
    ]
    parts = []

    for key in preferred:
        value = metadata.get(key)
        if value is not None and str(value).strip():
            parts.append(f"{key}={value}")

    for key, value in metadata.items():
        if key not in preferred and value is not None and str(value).strip():
            parts.append(f"{key}={value}")

    return " | ".join(parts) if parts else "Metadata: not available"


def query_vector_db(
    question: str,
    fetch_k: int = 10,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """
    1. FAISS retrieves semantically relevant candidate chunks.
    2. BM25 reranks those candidates using query-term overlap.
    """
    vector_store = load_vector_store()
    candidates = vector_store.similarity_search(question, k=fetch_k)

    if not candidates:
        return []

    tokenized_docs = [tokenize(doc.page_content) for doc in candidates]
    tokenized_query = tokenize(question)

    bm25 = BM25Okapi(tokenized_docs)
    scores = bm25.get_scores(tokenized_query)

    ranked = sorted(
        enumerate(zip(candidates, scores)),
        key=lambda item: item[1][1],
        reverse=True,
    )

    results = []
    for faiss_rank, (doc, score) in ranked[:top_k]:
        results.append({
            "document": doc,
            "bm25_score": float(score),
            "faiss_rank": faiss_rank + 1,
            "metadata_text": format_document_metadata(doc.metadata),
        })

    return results


def build_vector_context(results: list[dict[str, Any]]) -> str:
    if not results:
        return "No matching document chunks were found in FAISS."

    blocks = []
    for index, result in enumerate(results, start=1):
        doc = result["document"]
        blocks.append(
            f"[Vector chunk {index}]\n"
            f"FAISS candidate rank: {result['faiss_rank']}\n"
            f"BM25 score: {result['bm25_score']:.3f}\n"
            f"Metadata: {result['metadata_text']}\n"
            f"Content:\n{doc.page_content}"
        )

    return "\n\n---\n\n".join(blocks)


# ---------------------------------------------------------------------
# Knowledge Graph retrieval — actual native relationship types
# ---------------------------------------------------------------------

GRAPH_STOP_WORDS = {
    "what", "which", "when", "where", "who", "whom", "whose",
    "with", "that", "this", "from", "about", "under", "over",
    "into", "there", "their", "them", "they", "have", "has",
    "does", "are", "was", "were", "will", "would", "could",
    "should", "can", "for", "the", "and", "but", "not", "you",
    "your", "please", "tell", "explain", "list", "give",
    "scheme", "schemes", "paddy", "rice", "available",
}


def extract_graph_keywords(question: str) -> list[str]:
    keywords = []
    for token in tokenize(question):
        if len(token) < 3 or token in GRAPH_STOP_WORDS:
            continue
        if token not in keywords:
            keywords.append(token)
    return keywords


def query_graph_db(
    question: str,
    limit: int = 40,
) -> list[dict[str, Any]]:
    """
    Search all native relationship types in the selected project graph.
    Both endpoints must belong to the selected staging namespace.
    Uses the default Neo4j session, as in the user's working code.
    """
    keywords = extract_graph_keywords(question)
    if not keywords:
        return []

    driver = get_neo4j_driver()

    query = """
    MATCH (source:Entity {project: $project})-[r]->
          (target:Entity {project: $project})
    WITH source, r, target,
         [kw IN $keywords
          WHERE
            toLower(coalesce(source.name, source.id, '')) CONTAINS kw
            OR toLower(coalesce(target.name, target.id, '')) CONTAINS kw
         ] AS matched_keywords
    WHERE size(matched_keywords) > 0
    RETURN
        coalesce(source.name, source.id, 'Unknown') AS source,
        coalesce(source.type, 'Unknown') AS source_type,
        type(r) AS relationship,
        coalesce(target.name, target.id, 'Unknown') AS target,
        coalesce(target.type, 'Unknown') AS target_type,
        matched_keywords
    ORDER BY size(matched_keywords) DESC
    LIMIT $limit
    """

    with driver.session() as session:
        return session.run(
            query,
            project=NEO4J_PROJECT,
            keywords=keywords,
            limit=limit,
        ).data()


def build_graph_context(
    relationships: list[dict[str, Any]],
) -> str:
    if not relationships:
        return "No matching relationships were found in Neo4j."

    return "\n".join(
        (
            f"({row['source']} [{row['source_type']}]) "
            f"-[{row['relationship']}]-> "
            f"({row['target']} [{row['target_type']}]) "
            f"| matched keywords: {', '.join(row['matched_keywords'])}"
        )
        for row in relationships
    )


# ---------------------------------------------------------------------
# Answer generation
# ---------------------------------------------------------------------

def generate_answer(
    question: str,
    vector_context: str,
    graph_context: str,
    vector_enabled: bool,
    graph_enabled: bool,
) -> str:
    llm = ChatGoogleGenerativeAI(
        model=GENERATION_MODEL,
        temperature=0,
    )

    context_blocks = []

    if vector_enabled:
        context_blocks.append(
            "### DOCUMENT CONTEXT — FAISS + BM25 RERANKING\n"
            f"{vector_context or 'No document context was retrieved.'}"
        )

    if graph_enabled:
        context_blocks.append(
            "### KNOWLEDGE GRAPH CONTEXT — NEO4J\n"
            f"{graph_context or 'No graph context was retrieved.'}"
        )

    if context_blocks:
        prompt = f"""
You are an assistant that explains TNAU paddy schemes.

Answer the user's question using only the supplied retrieval context.

Rules:
1. Do not invent scheme names, eligibility criteria, subsidy amounts,
   benefits, departments, officers or locations.
2. Treat document chunks and graph relationships as evidence.
3. Combine information from both sources only when consistent.
4. If information is incomplete, clearly identify what is missing.
5. If sources conflict, mention the conflict.
6. Do not infer facts beyond what a graph relationship expresses.
7. If the context does not answer the question, say that the available
   TNAU data does not provide enough information.

RETRIEVED CONTEXT:
{chr(10).join(context_blocks)}

USER QUESTION:
{question}

ANSWER:
"""
    else:
        prompt = f"""
Answer briefly using general knowledge. State that the answer was not
retrieved from the TNAU database.

Question: {question}
Answer:
"""

    response = llm.invoke(prompt)
    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                text_parts.append(item["text"])
            else:
                text_parts.append(str(item))
        return "\n".join(text_parts)

    return str(content)


# ---------------------------------------------------------------------
# Main question flow
# ---------------------------------------------------------------------

with st.form("tnau_question_form"):
    question = st.text_input(
        "Ask about TNAU Paddy Schemes",
        placeholder=(
            "e.g. Which subsidies are available for paddy seed "
            "production in Tamil Nadu?"
        ),
    )
    submitted = st.form_submit_button(
        "Get Answer",
        type="primary",
        use_container_width=True,
    )

if submitted:
    if not question.strip():
        st.warning("Please enter a question.")
        st.stop()

    vector_results: list[dict[str, Any]] = []
    graph_results: list[dict[str, Any]] = []
    vector_context = ""
    graph_context = ""
    vector_error = None
    graph_error = None

    if use_vector:
        try:
            with st.spinner("Searching FAISS and reranking with BM25..."):
                vector_results = query_vector_db(
                    question, fetch_k=fetch_k, top_k=vector_top_k
                )
                vector_context = build_vector_context(vector_results)
        except Exception as exc:
            vector_error = str(exc)
            st.error(f"Vector RAG failed: {vector_error}")

    if use_graph:
        try:
            with st.spinner("Querying the Neo4j Knowledge Graph..."):
                graph_results = query_graph_db(
                    question, limit=graph_limit
                )
                graph_context = build_graph_context(graph_results)
        except Exception as exc:
            graph_error = str(exc)
            st.error(f"Knowledge Graph RAG failed: {graph_error}")

    retrieval_enabled = use_vector or use_graph
    retrieval_succeeded = (
        (use_vector and vector_error is None)
        or (use_graph and graph_error is None)
    )

    if not retrieval_enabled or retrieval_succeeded:
        try:
            with st.spinner("Generating an answer with Gemini..."):
                answer = generate_answer(
                    question=question,
                    vector_context=vector_context,
                    graph_context=graph_context,
                    vector_enabled=use_vector,
                    graph_enabled=use_graph,
                )
            st.subheader(f"Answer — {active_mode}")
            st.markdown(answer)
        except Exception as exc:
            st.error(f"Answer generation failed: {exc}")
    else:
        st.warning(
            "Neither enabled retrieval method completed successfully. "
            "Check the errors above."
        )

    st.markdown("---")
    st.subheader("Retrieved evidence")
    vector_col, graph_col = st.columns(2)

    with vector_col:
        with st.expander(
            "Vector RAG — FAISS + BM25 reranked chunks",
            expanded=use_vector,
        ):
            if not use_vector:
                st.info("Vector RAG is disabled.")
            elif vector_error:
                st.error(vector_error)
            elif not vector_results:
                st.info("No matching document chunks were retrieved.")
            else:
                st.caption(
                    f"Retrieved {len(vector_results)} reranked chunk(s)."
                )
                for index, result in enumerate(vector_results, start=1):
                    doc = result["document"]
                    st.markdown(
                        f"**Chunk {index}** · "
                        f"BM25 score: `{result['bm25_score']:.3f}` · "
                        f"FAISS rank: `{result['faiss_rank']}`"
                    )
                    st.caption(result["metadata_text"])
                    st.write(doc.page_content)
                    if index < len(vector_results):
                        st.divider()

    with graph_col:
        with st.expander(
            "Knowledge Graph RAG — Neo4j relationships",
            expanded=use_graph,
        ):
            if not use_graph:
                st.info("Knowledge Graph RAG is disabled.")
            elif graph_error:
                st.error(graph_error)
            elif not graph_results:
                st.info("No matching graph relationships were retrieved.")
            else:
                st.caption(
                    f"Retrieved {len(graph_results)} relationship(s) "
                    f"from `{NEO4J_PROJECT}`."
                )
                for row in graph_results:
                    st.markdown(
                        f"**{row['source']}** `[{row['source_type']}]`"
                    )
                    st.markdown(
                        f"— **{row['relationship']}** → "
                        f"**{row['target']}** `[{row['target_type']}]`"
                    )
                    st.caption(
                        "Matched: " + ", ".join(row["matched_keywords"])
                    )
                    st.divider()

st.markdown("---")
st.caption(
    "TNAU Paddy Schemes Hybrid RAG | "
    "Vector: FAISS + BM25 | "
    f"Knowledge Graph: Neo4j ({NEO4J_PROJECT}) | "
    f"Answer model: {GENERATION_MODEL}"
)
