"""
008_graph_streamlit_app.py

Beginner-friendly Knowledge Graph chatbot with source/page references.

PDF -> chunks -> LLM graph extraction -> NetworkX -> graph retrieval
-> answer with evidence from the original PDF.
"""

from pathlib import Path

import streamlit as st
import networkx as nx
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_experimental.graph_transformers import LLMGraphTransformer


# ---------------------------------------------------------
# 1. Basic application settings
# ---------------------------------------------------------

st.set_page_config(
    page_title="Tamil Nadu Farmers - Knowledge Graph Chatbot",
    page_icon="🌾"
)

st.title("🌾 Tamil Nadu Farmers - Knowledge Graph Chatbot")
st.write("Ask questions using information extracted from the Tamil Nadu Farmers PDF.")

PROJECT_FOLDER = Path(__file__).resolve().parent
PDF_PATH = PROJECT_FOLDER / "documents" / "tamilnadu farmers.pdf"

load_dotenv(PROJECT_FOLDER / ".env")


# ---------------------------------------------------------
# 2. Read the PDF and create the NetworkX graph
# ---------------------------------------------------------

@st.cache_resource(show_spinner="Reading PDF and building the knowledge graph...")
def create_knowledge_graph():

    # Read the PDF. PyPDFLoader adds the PDF page number to metadata.
    loader = PyPDFLoader(str(PDF_PATH))
    documents = loader.load()

    # Split each page into smaller text chunks.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80
    )
    chunks = splitter.split_documents(documents)

    # Configure the language model.
    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0
    )

    # Extract entities and relationships from the chunks.
    transformer = LLMGraphTransformer(llm=llm)
    graph_documents = transformer.convert_to_graph_documents(chunks)

    # Create a directed graph in NetworkX.
    graph = nx.DiGraph()

    for graph_doc in graph_documents:

        # The source is the original chunk used for this graph extraction.
        source_text = graph_doc.source.page_content
        page_number = graph_doc.source.metadata.get("page", "Unknown")

        # Add entities and remember which PDF page supports them.
        for node in graph_doc.nodes:
            if not graph.has_node(node.id):
                graph.add_node(
                    node.id,
                    node_type=node.type,
                    sources=[]
                )

            graph.nodes[node.id]["sources"].append({
                "page": page_number,
                "text": source_text
            })

        # Add relationships and remember their source page and text.
        for relationship in graph_doc.relationships:
            graph.add_edge(
                relationship.source.id,
                relationship.target.id,
                relationship=relationship.type,
                source_page=page_number,
                source_text=source_text
            )

    return graph, chunks


# ---------------------------------------------------------
# 3. Find matching graph information and its PDF sources
# ---------------------------------------------------------

def find_graph_information(question, graph):

    question_words = set(question.lower().split())
    matched_nodes = []

    # Find entities whose names match words in the user's question.
    for node in graph.nodes:
        node_words = set(node.lower().split())

        if node_words and node_words.issubset(question_words):
            matched_nodes.append(node)

    # Do not use the entire graph as a fallback.
    # That could produce unrelated or misleading answers.
    if not matched_nodes:
        return "", []

    graph_information = []
    source_evidence = []

    for node in matched_nodes[:5]:

        node_type = graph.nodes[node].get("node_type", "Entity")
        graph_information.append(
            f"Entity: {node} (Type: {node_type})"
        )

        # Add the original PDF chunks supporting this entity.
        for source in graph.nodes[node].get("sources", []):
            source_evidence.append(source)

        # Add outgoing relationships.
        for neighbour in graph.successors(node):
            edge = graph[node][neighbour]
            relationship = edge.get("relationship", "RELATED_TO")

            graph_information.append(
                f"Relationship: {node} --{relationship}--> {neighbour}"
            )

            source_evidence.append({
                "page": edge.get("source_page", "Unknown"),
                "text": edge.get("source_text", "")
            })

        # Add incoming relationships.
        for neighbour in graph.predecessors(node):
            edge = graph[neighbour][node]
            relationship = edge.get("relationship", "RELATED_TO")

            graph_information.append(
                f"Relationship: {neighbour} --{relationship}--> {node}"
            )

            source_evidence.append({
                "page": edge.get("source_page", "Unknown"),
                "text": edge.get("source_text", "")
            })

    # Remove duplicate source excerpts.
    unique_sources = []
    seen_sources = set()

    for source in source_evidence:
        key = (source["page"], source["text"])

        if key not in seen_sources and source["text"].strip():
            seen_sources.add(key)
            unique_sources.append(source)

    return "\n".join(graph_information), unique_sources


# ---------------------------------------------------------
# 4. Generate an answer using only the retrieved PDF evidence
# ---------------------------------------------------------

def get_answer(question, graph_information, source_evidence):

    if not graph_information or not source_evidence:
        return (
            "I could not find a matching entity and supporting information "
            "in the knowledge graph. Try asking with the exact name or topic "
            "used in the PDF."
        )

    # Give the LLM the original PDF text, not just graph labels.
    evidence_text = "\n\n".join(
        f"PDF page {source['page']}:\n{source['text']}"
        for source in source_evidence
    )

    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0
    )

    prompt = f"""
You are an assistant answering questions about Tamil Nadu farmers.

Answer ONLY from the PDF evidence provided below.
The graph information helps identify relevant entities and relationships.
The original PDF excerpts are the supporting evidence.

Do not use outside knowledge.
Do not guess or add facts that are not stated in the evidence.
If the evidence does not answer the question, say:
"I could not find this information in the provided PDF excerpts."

Knowledge graph information:
{graph_information}

Original PDF evidence:
{evidence_text}

User question:
{question}

Give a clear, simple answer. Do not invent page references.
"""

    response = llm.invoke(prompt)
    return response.content


# ---------------------------------------------------------
# 5. Load the graph and display basic information
# ---------------------------------------------------------

if not PDF_PATH.exists():
    st.error(f"PDF file not found: {PDF_PATH}")
    st.info(
        "Place 'tamilnadu farmers.pdf' inside the project's documents folder."
    )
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

    if st.button("Show extracted graph details"):
        st.write("Entities")
        st.write(list(graph.nodes(data=True)))
        st.write("Relationships")
        st.write(list(graph.edges(data=True)))


# ---------------------------------------------------------
# 6. Simple chatbot interface with source references
# ---------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display earlier questions, answers and their sources.
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])

        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("📄 Sources from Tamil Nadu Farmers PDF"):
                for source in message["sources"]:
                    st.caption(f"PDF page {source['page']}")
                    st.write(source["text"])


question = st.chat_input("Ask a question about Tamil Nadu farmers...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    # Retrieve graph facts and their original PDF source excerpts.
    graph_information, source_evidence = find_graph_information(
        question,
        graph
    )

    with st.chat_message("assistant"):

        with st.spinner("Checking the knowledge graph and PDF sources..."):

            try:
                answer = get_answer(
                    question,
                    graph_information,
                    source_evidence
                )

                st.write(answer)

                # Display the supporting PDF pages beside the answer.
                if source_evidence:
                    with st.expander("📄 Sources from Tamil Nadu Farmers PDF"):
                        for source in source_evidence:
                            st.caption(f"PDF page {source['page']}")
                            st.write(source["text"])

                else:
                    st.warning(
                        "No matching graph entity or PDF source was found. "
                        "The answer above is not based on retrieved PDF evidence."
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": source_evidence
                })

            except Exception as error:
                st.error(f"Could not generate an answer: {error}")
