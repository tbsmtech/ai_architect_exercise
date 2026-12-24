"""
008_graph_streamlit_app.py
Simple hybrid Graph RAG: PDF chunks + NetworkX + OpenAI + Streamlit.
"""

from pathlib import Path
import re

import streamlit as st
import networkx as nx
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_experimental.graph_transformers import LLMGraphTransformer


# 1. Streamlit page settings and project paths
st.set_page_config(page_title="Tamil Nadu Farmers Chatbot", page_icon="🌾")
st.title("🌾 Tamil Nadu Farmers - Knowledge Graph Chatbot")
st.write("Ask questions using information from the Tamil Nadu Farmers PDF.")

PROJECT_FOLDER = Path(__file__).resolve().parent
PDF_PATH = PROJECT_FOLDER / "documents" / "tamilnadu farmers.pdf"
load_dotenv(PROJECT_FOLDER / ".env")


# 2. Load the PDF, split it, and create a NetworkX graph
@st.cache_resource(show_spinner="Reading PDF and building the knowledge graph...")
def create_knowledge_graph():
    loader = PyPDFLoader(str(PDF_PATH))
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80
    )
    chunks = splitter.split_documents(documents)

    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
    transformer = LLMGraphTransformer(llm=llm)
    graph_documents = transformer.convert_to_graph_documents(chunks)

    graph = nx.DiGraph()

    for graph_doc in graph_documents:
        source_text = graph_doc.source.page_content
        page_number = graph_doc.source.metadata.get("page", "Unknown")

        for node in graph_doc.nodes:
            if not graph.has_node(node.id):
                graph.add_node(node.id, node_type=node.type, sources=[])

            graph.nodes[node.id]["sources"].append({
                "page": page_number,
                "text": source_text
            })

        for relationship in graph_doc.relationships:
            graph.add_edge(
                relationship.source.id,
                relationship.target.id,
                relationship=relationship.type,
                source_page=page_number,
                source_text=source_text
            )

    return graph, chunks


# 3. Simple keyword matching to retrieve original PDF chunks
def clean_words(text):
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    common_words = {
        "how", "what", "when", "where", "who", "why", "which",
        "the", "is", "are", "of", "to", "for", "a", "an", "and",
        "in", "on", "by", "can", "i", "we", "do", "does", "under",
        "please", "tell", "me", "about", "avail", "get"
    }
    return [word for word in words if word not in common_words]


def find_relevant_chunks(question, chunks):
    question_words = set(clean_words(question))
    scored_chunks = []

    for chunk in chunks:
        chunk_words = set(clean_words(chunk.page_content))
        matching_words = question_words.intersection(chunk_words)
        score = len(matching_words)

        if score > 0:
            scored_chunks.append((score, chunk))

    scored_chunks.sort(key=lambda item: item[0], reverse=True)

    # Use the three best matching chunks as evidence.
    selected_chunks = [item[1] for item in scored_chunks[:3]]

    sources = []
    for chunk in selected_chunks:
        page = chunk.metadata.get("page", "Unknown")
        if isinstance(page, int):
            page += 1  # PyPDFLoader page metadata starts at zero.

        sources.append({
            "page": page,
            "text": chunk.page_content
        })

    return selected_chunks, sources


# 4. Find graph entities and their connected relationships
def find_graph_information(question, graph):
    question_words = set(clean_words(question))
    graph_information = []

    for node in graph.nodes:
        node_words = set(clean_words(node))

        if node_words and node_words.intersection(question_words):
            node_type = graph.nodes[node].get("node_type", "Entity")
            graph_information.append(f"Entity: {node} (Type: {node_type})")

            for neighbour in graph.successors(node):
                relation = graph[node][neighbour].get("relationship", "RELATED_TO")
                graph_information.append(
                    f"Relationship: {node} --{relation}--> {neighbour}"
                )

            for neighbour in graph.predecessors(node):
                relation = graph[neighbour][node].get("relationship", "RELATED_TO")
                graph_information.append(
                    f"Relationship: {neighbour} --{relation}--> {node}"
                )

    return "\n".join(graph_information)


# 5. Ask the LLM to answer only from the retrieved PDF passages
def get_answer(question, selected_chunks, graph_information):
    if not selected_chunks:
        return (
            "I could not find a relevant passage in the PDF for this question. "
            "Try using the scheme name or wording from the document."
        )

    evidence_text = ""
    for chunk in selected_chunks:
        page = chunk.metadata.get("page", "Unknown")
        if isinstance(page, int):
            page += 1
        evidence_text += f"\n\nPDF page {page}:\n{chunk.page_content}"

    llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

    prompt = f"""
You answer questions using ONLY the supplied Tamil Nadu Farmers PDF excerpts.

Instructions:
- Do not use outside knowledge or make assumptions.
- Identify what the user is asking for: application procedure, application
  location, eligibility, benefit amount, required documents, or another detail.
- Answer that specific aspect. Do not substitute a subsidy amount for an
  application procedure, or eligibility for a benefit amount.
- Do not combine details from different schemes unless the excerpts clearly
  connect them to the same scheme.
- If the excerpts do not answer the question, say so.
- Do not invent page numbers.
- ALWAYS MAP THE SCHEMES, FUNDING PATTERN , HOW TO AVAIL AND DESCRIPTION TO MAKE MEANINGFUL CHUNKS

Graph context:
{graph_information if graph_information else "No matching graph relationship found."}

Original PDF excerpts:
{evidence_text}

Question:
{question}

Answer clearly and simply. Separate procedure, eligibility and benefit amount
when the PDF provides those details.
"""

    response = llm.invoke(prompt)
    return response.content


# 6. Build the graph and display basic statistics
if not PDF_PATH.exists():
    st.error(f"PDF file not found: {PDF_PATH}")
    st.info("Place 'tamilnadu farmers.pdf' inside the project's documents folder.")
    st.stop()

try:
    graph, chunks = create_knowledge_graph()
except Exception as error:
    st.error("Could not build the knowledge graph.")
    st.exception(error)
    st.stop()

with st.sidebar:
    st.subheader("Knowledge Graph")
    st.write(f"PDF chunks: {len(chunks)}")
    st.write(f"Entities (nodes): {graph.number_of_nodes()}")
    st.write(f"Relationships (edges): {graph.number_of_edges()}")


# 7. Chat interface and visible PDF sources
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("📄 PDF passages used for this answer"):
                for source in message["sources"]:
                    st.caption(f"PDF page {source['page']}")
                    st.write(source["text"])

question = st.chat_input("Ask a question about Tamil Nadu farmers...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.write(question)

    # Retrieve relevant text from the PDF, not only graph node matches.
    selected_chunks, sources = find_relevant_chunks(question, chunks)
    graph_information = find_graph_information(question, graph)

    with st.chat_message("assistant"):
        with st.spinner("Searching the PDF and knowledge graph..."):
            try:
                answer = get_answer(question, selected_chunks, graph_information)
                st.write(answer)

                if sources:
                    with st.expander("📄 PDF passages used for this answer"):
                        for source in sources:
                            st.caption(f"PDF page {source['page']}")
                            st.write(source["text"])
                else:
                    st.warning("No matching PDF passage was retrieved.")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as error:
                st.error(f"Could not generate an answer: {error}")
