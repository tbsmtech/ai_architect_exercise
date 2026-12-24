
import os

from pathlib import Path
from typing import List, Literal

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI

from pydantic import BaseModel, Field
# -----------------------------------------
# 1. Load environment variables
# -----------------------------------------

load_dotenv()
# -----------------------------------------
# 2. Load document
# -----------------------------------------

file_path = Path("documents/banking.txt")
text = file_path.read_text(encoding="utf-8")
docs = [
    Document(
        page_content=text,
        metadata={"source": str(file_path)}
    )
]


# -----------------------------------------
# 3. Split document into chunks
# -----------------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=80,
    separators=["\n\n", "\n", ". ", " ", ""]
)
chunks = splitter.split_documents(docs)
print("Total chunks:", len(chunks))

# -----------------------------------------
# 4. Define Entity Structure
# -----------------------------------------
class Entity(BaseModel):
    name: str = Field(
        description="Name of the extracted entity"
    )

    entity_type: Literal[
        "Person",
        "Organization",
        "Location",
        "Service"
    ] = Field(
        description="Category of the entity"
    )


class EntityExtraction(BaseModel):

    entities: List[Entity] = Field(
        description="List of entities extracted from the text"
    )


# -----------------------------------------
# 5. Initialize OpenAI LLM
# -----------------------------------------

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)


# -----------------------------------------
# 6. Configure structured output
# -----------------------------------------

entity_extractor = llm.with_structured_output(
    EntityExtraction
)

# -----------------------------------------
# 7. Extract entities from chunks
# -----------------------------------------

all_entities = []
for i, chunk in enumerate(chunks):

    print(f"\nProcessing Chunk {i+1}")

    result = entity_extractor.invoke(
        chunk.page_content
    )

    print("\nExtracted Entities:")

    for entity in result.entities:

        print(
            entity.name,
            " --> ",
            entity.entity_type
        )

        all_entities.append(entity)


# -----------------------------------------
# 8. Remove duplicate entities
# -----------------------------------------

unique_entities = {}

for entity in all_entities:

    key = (entity.name.lower(), entity.entity_type)

    unique_entities[key] = entity


print("\n========== UNIQUE ENTITIES ==========")

# for entity in unique_entities.values():

#     print(entity.name, "-->", entity.entity_type)

nodes = {}

for entity in unique_entities.values():

    nodes[entity.name] = {
        "name": entity.name,
        "entity_type": entity.entity_type
    }

print(nodes)


from pydantic import BaseModel, Field
from typing import List, Literal

class Relationship(BaseModel):

    subject: str = Field(
        description="Starting entity of the relationship"
    )

    predicate: Literal[
        "CEO_OF",
        "HEADQUARTERED_IN",
        "PROVIDES"
    ] = Field(
        description="Type of relationship"
    )

    object: str = Field(
        description="Target entity of the relationship"
    )


class RelationshipExtraction(BaseModel):

    relationships: List[Relationship] = Field(
        description="List of relationships extracted from the text"
    )

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

relationship_extractor = llm.with_structured_output(
    RelationshipExtraction
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Extract relationships from the given text.`

        Identify:
        1. Subject
        2. Predicate
        3. Object

        Use only these relationship types:
        CEO_OF,
        HEADQUARTERED_IN,
        PROVIDES.

        Extract only relationships explicitly supported
        by the text.

        Use the exact entity names appearing in the text.
        """
    ),
    ("human", "{input}")
])

relationship_chain = prompt | relationship_extractor

#Execute relationship extraction
# result = relationship_chain.invoke({
#     "input": text
# })

# for relationship in result.relationships:

#     print(
#         relationship.subject,
#         "-->",
#         relationship.predicate,
#         "-->",
#         relationship.object
#     )

#Capturing the relationship extraction output under seperate variable
relationship_result = relationship_chain.invoke({
    "input": text
})

#Creating Edges
edges = []

for relationship in relationship_result.relationships:

    edge = {
        "source": relationship.subject,
        "relationship": relationship.predicate,
        "target": relationship.object
    }

    edges.append(edge)

print(edges)

#Connect nodes and edges
for edge in edges:

    source = edge["source"]
    target = edge["target"]

    if source in nodes and target in nodes:

        print(
            source,
            "-->",
            edge["relationship"],
            "-->",
            target
        )

    else:
        print("Missing node:", source, target)