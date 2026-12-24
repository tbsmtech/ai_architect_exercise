import os
import ssl
import certifi

from dotenv import load_dotenv
from neo4j import GraphDatabase

from pathlib import Path
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_experimental.graph_transformers import LLMGraphTransformer

# 1. Load API key from .env
load_dotenv()


# 2. Load banking document
file_path = Path("documents/banking.txt")
text = file_path.read_text(encoding="utf-8")

docs = [
    Document(
        page_content=text,
        metadata={"source": str(file_path)}
    )
]

# 3. Split document into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=80
)

chunks = splitter.split_documents(docs)

print("Total chunks:", len(chunks))

# 4. Initialize OpenAI model
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

# 5. Initialize graph transformer
llm_transformer = LLMGraphTransformer(llm=llm)

# 6. Extract nodes and relationships
graph_documents = llm_transformer.convert_to_graph_documents(chunks)

# 7. Display extracted graph
for graph_doc in graph_documents:

    print("\n--- EXTRACTED NODES ---")

    for node in graph_doc.nodes:
        print(node.id, "|", node.type)

    print("\n--- EXTRACTED RELATIONSHIPS ---")

    for relationship in graph_doc.relationships:
        print(
            relationship.source.id,
            "--", relationship.type, "-->",
            relationship.target.id
        )



# 8. Load Neo4j credentials
load_dotenv("neo4j.env", override=True)

uri = os.getenv("NEO4J_URI").strip()
username = os.getenv("NEO4J_USERNAME")
password = os.getenv("NEO4J_PASSWORD")
database = os.getenv("NEO4J_DATABASE")

# 9. Configure secure connection using Certifi
ssl_context = ssl.create_default_context(
    cafile=certifi.where()
)

direct_uri = uri.replace("neo4j+s://", "bolt://", 1)

driver = GraphDatabase.driver(
    direct_uri,
    auth=(username, password),
    encrypted=True,
    ssl_context=ssl_context
)

# 10. Store graph in Neo4j
try:
    driver.verify_connectivity()

    # with driver.session(database=database) as session:
    with driver.session() as session:

        for graph_doc in graph_documents:

            # Create nodes
            for node in graph_doc.nodes:
                session.run(
                    """
                    MERGE (n:Entity {id: $id})
                    SET n.name = $name,
                        n.type = $type
                    """,
                    id=node.id,
                    name=node.id,
                    type=node.type
                )

            # Create relationships
            for rel in graph_doc.relationships:
                session.run(
                    """
                    MATCH (source:Entity {id: $source})
                    MATCH (target:Entity {id: $target})
                    MERGE (source)-[r:RELATED_TO
                        {predicate: $predicate}]->(target)
                    """,
                    source=rel.source.id,
                    target=rel.target.id,
                    predicate=rel.type
                )

    print("\nKnowledge graph successfully stored in Neo4j!")

finally:
    driver.close()
