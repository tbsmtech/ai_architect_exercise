"""
008_graph_streamlit_app.py

A beginner-friendly Knowledge Graph chatbot:
PDF -> text chunks -> LLM graph extraction -> NetworkX -> graph retrieval -> LLM answer.

Expected project structure:
KG Learning/
    .env
    documents/
        tamilnadu farmers.pdf
    008_graph_streamlit_app.py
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
st.write("Ask questions about the information in the PDF.")


# Find the project folder and load the OpenAI API key
PROJECT_FOLDER = Path(__file__).resolve().parent
PDF_PATH = PROJECT_FOLDER / "documents" / "tamilnadu farmers.pdf"

load_dotenv(PROJECT_FOLDER / ".env")


# ---------------------------------------------------------
# 2. Create the Knowledge Graph from the PDF
# ---------------------------------------------------------

@st.cache_resource(show_spinner="Reading PDF and building the knowledge graph...")
def create_knowledge_graph():

    # Read the PDF
    loader = PyPDFLoader(str(PDF_PATH))
    documents = loader.load()

    # Split the PDF text into smaller chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80
    )
    chunks = splitter.split_documents(documents)

    # Configure the LLM
    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0
    )

    # Extract entities and relationships
    transformer = LLMGraphTransformer(llm=llm)
    graph_documents = transformer.convert_to_graph_documents(chunks)

    # Create a directed NetworkX graph
    graph = nx.DiGraph()

    for graph_doc in graph_documents:

        # Add entities as graph nodes
        for node in graph_doc.nodes:
            graph.add_node(
                node.id,
                node_type=node.type
            )

        # Add relationships as graph edges
        for relationship in graph_doc.relationships:
            graph.add_edge(
                relationship.source.id,
                relationship.target.id,
                relationship=relationship.type
            )

    return graph, chunks


# ---------------------------------------------------------
# 3. Find relevant information in the NetworkX graph
# ---------------------------------------------------------

def find_graph_information(question, graph):

    question_words = set(question.lower().split())
    matched_nodes = []

    # Find graph nodes whose names appear in the question
    for node in graph.nodes:
        node_words = set(node.lower().split())

        if node_words and node_words.intersection(question_words):
            matched_nodes.append(node)

    # If no node name matches, use all graph nodes as a simple fallback
    if not matched_nodes:
        matched_nodes = list(graph.nodes)

    # Collect matching nodes and their connected relationships
    graph_information = []

    for node in matched_nodes[:5]:

        node_type = graph.nodes[node].get("node_type", "Entity")
        graph_information.append(
            f"Entity: {node} (Type: {node_type})"
        )

        # Include relationships going out from this node
        for neighbour in graph.successors(node):
            relationship = graph[node][neighbour].get(
                "relationship", "RELATED_TO"
            )
            graph_information.append(
                f"Relationship: {node} --{relationship}--> {neighbour}"
            )

        # Include relationships coming into this node
        for neighbour in graph.predecessors(node):
            relationship = graph[neighbour][node].get(
                "relationship", "RELATED_TO"
            )
            graph_information.append(
                f"Relationship: {neighbour} --{relationship}--> {node}"
            )

    return "\n".join(graph_information)


# ---------------------------------------------------------
# 4. Ask the LLM to answer using the graph information
# ---------------------------------------------------------

def get_answer(question, graph_information):

    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0
    )

    prompt = f"""
You are an assistant answering questions about Tamil Nadu farmers.

Use only the knowledge graph information below to answer.
If the information does not contain the answer, say:
"I could not find this information in the knowledge graph."

Knowledge graph information:
{graph_information}

User question:
{question}

Answer in clear and simple language.
"""

    response = llm.invoke(prompt)
    return response.content


# ---------------------------------------------------------
# 5. Build the graph once and show basic graph information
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
# 6. Simple chatbot interface
# ---------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display earlier chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


# Capture a new question
question = st.chat_input("Ask a question about Tamil Nadu farmers...")

if question:

    # Display and store the user's question
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.write(question)

    # Retrieve information from NetworkX
    graph_information = find_graph_information(question, graph)

    # Generate an answer using the retrieved graph information
    with st.chat_message("assistant"):
        with st.spinner("Searching the knowledge graph..."):
            try:
                answer = get_answer(question, graph_information)
                st.write(answer)

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )

            except Exception as error:
                st.error(f"Could not generate an answer: {error}")
