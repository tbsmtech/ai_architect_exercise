"""
007_graph_networkx.py

Build and visualise the Knowledge Graph using NetworkX.
This is a separate alternative to the Neo4j storage script.
It does not modify or connect to Neo4j.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.graph_transformers import LLMGraphTransformer


# 1. Load the OpenAI API key from the project's .env file
project_folder = Path(__file__).resolve().parent
load_dotenv(project_folder / ".env")


# 2. Load the source document
file_path = project_folder / "documents" / "banking.txt"
text = file_path.read_text(encoding="utf-8")

docs = [
    Document(
        page_content=text,
        metadata={"source": str(file_path)}
    )
]


# 3. Split the document into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=80
)
chunks = splitter.split_documents(docs)

print(f"Total chunks: {len(chunks)}")


# 4. Configure the LLM and extract graph information
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

llm_transformer = LLMGraphTransformer(llm=llm)
graph_documents = llm_transformer.convert_to_graph_documents(chunks)


# 5. Create a directed NetworkX graph from the extracted graph documents
graph = nx.DiGraph()

for graph_doc in graph_documents:
    for node in graph_doc.nodes:
        graph.add_node(
            node.id,
            node_type=node.type
        )

    for relationship in graph_doc.relationships:
        graph.add_edge(
            relationship.source.id,
            relationship.target.id,
            relationship=relationship.type
        )


# 6. Print the extracted graph contents
print("\n--- NETWORKX NODES ---")
for node, attributes in graph.nodes(data=True):
    print(f"{node} | {attributes.get('node_type', 'Unknown')}")

print("\n--- NETWORKX RELATIONSHIPS ---")
for source, target, attributes in graph.edges(data=True):
    print(
        f"{source} -- {attributes.get('relationship', 'RELATED_TO')} --> {target}"
    )


# 7. Visualise the graph
plt.figure(figsize=(12, 8))

positions = nx.spring_layout(graph, seed=42)

nx.draw_networkx_nodes(
    graph,
    positions,
    node_size=2600,
    node_color="lightblue",
    edgecolors="navy"
)

nx.draw_networkx_labels(
    graph,
    positions,
    font_size=9,
    font_weight="bold"
)

nx.draw_networkx_edges(
    graph,
    positions,
    arrows=True,
    arrowstyle="-|>",
    arrowsize=20,
    width=1.8,
    connectionstyle="arc3,rad=0.08"
)

edge_labels = {
    (source, target): attributes.get("relationship", "")
    for source, target, attributes in graph.edges(data=True)
}

nx.draw_networkx_edge_labels(
    graph,
    positions,
    edge_labels=edge_labels,
    font_size=8,
    label_pos=0.5
)

plt.title("Banking Knowledge Graph - NetworkX")
plt.axis("off")
plt.tight_layout()
plt.show()
