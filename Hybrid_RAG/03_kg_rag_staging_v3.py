
import os
import ssl
import certifi
import json
import re

from pathlib import Path
from collections import defaultdict

from dotenv import load_dotenv
from neo4j import GraphDatabase

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.graphs.graph_document import Node, Relationship
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.graph_transformers import LLMGraphTransformer


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

PROJECT_NAME = "tnau_paddy_v3_staging"
MODEL_NAME = "gemini-3.5-flash-lite"
BATCH_SIZE = 4
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j").strip() or "neo4j"

# Rebuild only the v3 project namespace. The existing v2 staging graph is preserved.
RESET_TARGET_PROJECT = True  # Deletes only this staging project before reload.

BASE_DIR = Path(
    r"C:\Python-Bala\Python-Exercise\ai_architect_exercise\Hybrid_RAG"
)

INPUT_MD = BASE_DIR / "data" / "tnau_paddy_schemes.md"

REPORT_FILE = BASE_DIR / "data" / "kg_validation_report_v3.json"


KNOWN_STATE_NAMES = {
    "tamil nadu": "Tamil Nadu",
    "kerala": "Kerala",
    "karnataka": "Karnataka",
}

ALLOWED_NODES = {
    "State",
    "District",
    "Scheme",
    "Component",
    "Benefit",
    "Subsidy",
    "Eligibility",
    "Officer",
    "Department",
}

ALLOWED_RELATIONSHIP_PAIRS = {
    "APPLICABLE_IN": {
        ("Scheme", "State"),
        ("Scheme", "District"),
        ("Component", "State"),
        ("Component", "District"),
    },
    "INCLUDES_COMPONENT": {
        ("Scheme", "Component"),
    },
    "PROVIDES": {
        ("Scheme", "Benefit"),
        ("Component", "Benefit"),
    },
    "HAS_SUBSIDY": {
        ("Scheme", "Subsidy"),
        ("Component", "Subsidy"),
    },
    "ELIGIBLE_FOR": {
        ("Scheme", "Eligibility"),
        ("Component", "Eligibility"),
    },
    "CONTACT_OFFICER": {
        ("Scheme", "Officer"),
        ("Component", "Officer"),
    },
    "MANAGED_BY": {
        ("Scheme", "Department"),
        ("Component", "Department"),
    },
}

ALLOWED_RELATIONSHIPS = set(ALLOWED_RELATIONSHIP_PAIRS)

# LLMGraphTransformer accepts relationship triples. Supplying triples rather
# than relationship names constrains both the relationship type and direction.
ALLOWED_RELATIONSHIP_TRIPLES = [
    (source_type, relationship, target_type)
    for relationship, pairs in ALLOWED_RELATIONSHIP_PAIRS.items()
    for source_type, target_type in sorted(pairs)
]


# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def normalize_text(value):
    return " ".join(str(value).casefold().split())


def make_node_key(node):
    return f"{node.type.casefold()}::{normalize_text(node.id)}"


# ============================================================
# 3. LOAD MARKDOWN AND CREATE CHUNKS
# ============================================================

def load_and_chunk_markdown(md_path):

    if not md_path.exists():
        raise FileNotFoundError(f"File not found: {md_path}")

    lines = md_path.read_text(encoding="utf-8").splitlines()

    chunks = []

    current_scope = ""
    current_category = ""
    current_scheme = ""

    scheme_info_lines = []
    component_name = ""
    component_lines = []

    def add_chunk(component=None, content_lines=None):

        if not content_lines:
            return

        content = (
            f"## Geographical Scope: {current_scope}\n\n"
            f"### Scheme Category: {current_category}\n\n"
            f"#### Scheme: {current_scheme}\n\n"
        )

        if component:
            content += f"##### Component: {component}\n\n"

        content += "\n".join(content_lines).strip()

        chunks.append(
            Document(
                page_content=content,
                metadata={
                    "project": PROJECT_NAME,
                    "chunk_id": len(chunks) + 1,
                    "scope": current_scope,
                    "category": current_category,
                    "scheme": current_scheme,
                    "component": component or "",
                },
            )
        )

    def save_component():

        nonlocal component_name, component_lines

        if component_name and component_lines:
            add_chunk(component_name, component_lines)

        component_name = ""
        component_lines = []

    def save_scheme():

        nonlocal scheme_info_lines

        # Save scheme-level information first.
        if scheme_info_lines:
            add_chunk(content_lines=scheme_info_lines)

        scheme_info_lines = []

        save_component()

    for line in lines:

        if line.startswith("## Geographical Scope:"):

            save_scheme()

            current_scope = line.split(":", 1)[1].strip()
            current_category = ""
            current_scheme = ""

        elif line.startswith("### Scheme Category:"):

            save_scheme()

            current_category = line.split(":", 1)[1].strip()
            current_scheme = ""

        elif line.startswith("#### Scheme:"):

            save_scheme()

            current_scheme = line.split(":", 1)[1].strip()

        elif line.startswith("##### Component:"):

            save_component()

            component_name = line.split(":", 1)[1].strip()

        elif component_name:

            component_lines.append(line)

        elif current_scheme:

            scheme_info_lines.append(line)

    save_scheme()

    print(f"\nCreated {len(chunks)} chunks.")

    return chunks


# ============================================================
# 4. VALIDATE INPUT CHUNKS
# ============================================================

def validate_chunks(chunks):

    issues = []

    for index, chunk in enumerate(chunks, start=1):

        metadata = chunk.metadata
        content = chunk.page_content

        for field in ["scope", "category", "scheme"]:

            if not metadata.get(field):
                issues.append(
                    f"Chunk {index}: Missing {field}"
                )

        component = metadata.get("component", "")

        if component:
            if f"##### Component: {component}" not in content:
                issues.append(
                    f"Chunk {index}: Component heading mismatch"
                )

        if not content.strip():
            issues.append(
                f"Chunk {index}: Empty content"
            )

    print("\n========== INPUT VALIDATION ==========")

    if issues:

        for issue in issues:
            print("-", issue)

        return False

    print(f"All {len(chunks)} chunks passed validation.")

    return True


# ============================================================
# 5. CREATE GRAPH TRANSFORMER
# ============================================================

def create_graph_transformer():

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME
    )

    # The Markdown contains explicit Scheme and Component headings.
    # Use those headings as the authority for entity names and hierarchy.
    extraction_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an information-extraction system building a precise knowledge graph from TNAU paddy scheme content.

Follow these rules strictly:

1. ENTITY TYPES
Use only these node types: State, District, Scheme, Component, Benefit, Subsidy, Eligibility, Officer, Department.

2. SCHEME AND COMPONENT HIERARCHY
- The exact text following '#### Scheme:' is the canonical Scheme name for this chunk.
- The exact text following '##### Component:' is the canonical Component name when present.
- Never append explanatory text, districts, operating areas, eligibility wording, or descriptions to a Scheme or Component name.
- Do not turn a sentence such as 'National Food Security Mission Rice operated in ... districts' into a new Scheme name. Use the scheme heading as the name and represent the geography separately when supported.
- A Component belongs to its parent Scheme.

3. OPTION A: SCHEME-LEVEL AND COMPONENT-LEVEL DETAILS ARE BOTH VALID
- Details under Scheme Description or Scheme-Level Information, and statements clearly applying to the whole scheme, belong to the Scheme.
- Details inside a Component section belong to that Component when they specifically describe that component.
- A scheme may independently have Benefit, Subsidy, Eligibility, Officer, and Department relationships even when it has Components.
- Do not automatically move every detail to the Component or every detail to the Scheme. Follow the section and wording in the source.

4. RELATIONSHIP DIRECTIONS AND TYPES
Use only these directions:
- Scheme or Component --APPLICABLE_IN--> State or District
- Scheme --INCLUDES_COMPONENT--> Component
- Scheme or Component --PROVIDES--> Benefit
- Scheme or Component --HAS_SUBSIDY--> Subsidy
- Scheme or Component --ELIGIBLE_FOR--> Eligibility
- Scheme or Component --CONTACT_OFFICER--> Officer
- Scheme or Component --MANAGED_BY--> Department
Never reverse these directions.

5. GEOGRAPHY IS NOT ELIGIBILITY
- APPLICABLE_IN is for geographical scope, state, or district.
- ELIGIBLE_FOR is for people, farmer categories, groups, or qualifying conditions.
- Do not classify a list of districts as Eligibility.
- Do not classify 'All States' or a state name as Eligibility; use APPLICABLE_IN when the source supports it.

6. FACTUALITY AND NAMES
- Extract only information explicitly supported by the supplied text.
- Do not invent missing values, officers, benefits, subsidy amounts, eligibility rules, departments, states, or districts.
- Do not create nodes for 'Not specified', 'None', or similar placeholders.
- Preserve meaningful names and amounts from the source. Avoid creating duplicate variants of the same entity within one chunk.
- Do not infer a Department solely from an Officer's job title.

Return only the structured graph extraction requested by the graph extraction schema.""",
        ),
        ("human", "Extract the knowledge graph from this source text:\n{input}"),
    ])

    transformer = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=sorted(ALLOWED_NODES),
        allowed_relationships=ALLOWED_RELATIONSHIP_TRIPLES,
        prompt=extraction_prompt,
        strict_mode=True,
    )

    return transformer


# ============================================================
# 6. EXTRACT GRAPH FROM ALL CHUNKS
# ============================================================

def extract_graph(chunks):

    transformer = create_graph_transformer()

    all_graph_documents = []

    total_chunks = len(chunks)

    print("\n========== GRAPH EXTRACTION ==========")

    for start in range(0, total_chunks, BATCH_SIZE):

        end = min(start + BATCH_SIZE, total_chunks)

        batch = chunks[start:end]

        print(
            f"Processing chunks {start + 1} to {end} "
            f"of {total_chunks}..."
        )

        graph_documents = (
            transformer.convert_to_graph_documents(batch)
        )

        all_graph_documents.extend(graph_documents)

    total_nodes = sum(
        len(doc.nodes) for doc in all_graph_documents
    )

    total_relationships = sum(
        len(doc.relationships) for doc in all_graph_documents
    )

    print("\n========== EXTRACTION SUMMARY ==========")

    print(f"Graph documents: {len(all_graph_documents)}")
    print(f"Extracted nodes: {total_nodes}")
    print(f"Extracted relationships: {total_relationships}")

    return all_graph_documents


def add_markdown_hierarchy_anchors(graph_documents):
    """Add Scheme/Component anchors directly from the authoritative headings.

    The Markdown hierarchy itself proves the parent-child relationship. This
    avoids depending on the LLM to repeat the heading entities in every chunk.
    """
    for graph_doc in graph_documents:
        source_doc = graph_doc.source
        if source_doc is None:
            continue

        metadata = source_doc.metadata or {}
        scheme_name = (metadata.get("scheme") or "").strip()
        component_name = (metadata.get("component") or "").strip()

        if not scheme_name:
            continue

        scheme_node = Node(id=scheme_name, type="Scheme")
        existing_nodes = {
            (normalize_text(node.id), node.type)
            for node in graph_doc.nodes
        }

        if (normalize_text(scheme_name), "Scheme") not in existing_nodes:
            graph_doc.nodes.append(scheme_node)
            existing_nodes.add((normalize_text(scheme_name), "Scheme"))

        # The Geographical Scope heading is authoritative. For the three
        # state scopes in this source, add the scheme-to-state edge directly.
        scope_name = normalize_text(metadata.get("scope", ""))
        canonical_state = KNOWN_STATE_NAMES.get(scope_name)
        if canonical_state:
            state_node = Node(id=canonical_state, type="State")
            if (normalize_text(canonical_state), "State") not in existing_nodes:
                graph_doc.nodes.append(state_node)
                existing_nodes.add((normalize_text(canonical_state), "State"))

            scope_edge = (
                normalize_text(scheme_name),
                "APPLICABLE_IN",
                normalize_text(canonical_state),
            )
            existing_relationships = {
                (
                    normalize_text(rel.source.id),
                    rel.type,
                    normalize_text(rel.target.id),
                )
                for rel in graph_doc.relationships
            }
            if scope_edge not in existing_relationships:
                graph_doc.relationships.append(
                    Relationship(
                        source=scheme_node,
                        target=state_node,
                        type="APPLICABLE_IN",
                    )
                )

        if component_name:
            component_node = Node(id=component_name, type="Component")

            if (normalize_text(component_name), "Component") not in existing_nodes:
                graph_doc.nodes.append(component_node)

            existing_relationships = {
                (
                    normalize_text(rel.source.id),
                    rel.type,
                    normalize_text(rel.target.id),
                )
                for rel in graph_doc.relationships
            }
            expected_edge = (
                normalize_text(scheme_name),
                "INCLUDES_COMPONENT",
                normalize_text(component_name),
            )

            if expected_edge not in existing_relationships:
                graph_doc.relationships.append(
                    Relationship(
                        source=scheme_node,
                        target=component_node,
                        type="INCLUDES_COMPONENT",
                    )
                )

    return graph_documents


# ============================================================
# 7. VALIDATE EXTRACTED GRAPH
# ============================================================

def validate_graph_documents(graph_documents):

    allowed_pairs = ALLOWED_RELATIONSHIP_PAIRS

    owner_relationships = {
        "PROVIDES",
        "HAS_SUBSIDY",
        "ELIGIBLE_FOR",
        "CONTACT_OFFICER",
        "MANAGED_BY",
    }

    known_states = set(KNOWN_STATE_NAMES)

    placeholders = {
        "not specified",
        "none",
        "null",
        "n/a",
        "not applicable",
    }

    issues = []

    for doc_index, graph_doc in enumerate(
        graph_documents, start=1
    ):

        source_doc = graph_doc.source

        if source_doc is None:

            issues.append(
                f"Document {doc_index}: Missing source document"
            )

            continue

        metadata = source_doc.metadata

        scheme = metadata.get("scheme", "")
        component = metadata.get("component", "")
        scope = metadata.get("scope", "")
        content = source_doc.page_content

        signatures = {
            (normalize_text(node.id), node.type)
            for node in graph_doc.nodes
        }

        # Validate node types and placeholders.

        for node in graph_doc.nodes:

            name = normalize_text(node.id)

            if not name or name in placeholders:

                issues.append(
                    f"Document {doc_index}: Invalid node {node.id}"
                )

            if node.type not in ALLOWED_NODES:

                issues.append(
                    f"Document {doc_index}: Invalid node type "
                    f"{node.type}"
                )

            if normalize_text(node.id) == normalize_text(scheme) and node.type != "Scheme":
                issues.append(
                    f"Document {doc_index}: Scheme heading '{scheme}' "
                    f"was also extracted as {node.type}"
                )

            if component and normalize_text(node.id) == normalize_text(component) and node.type != "Component":
                issues.append(
                    f"Document {doc_index}: Component heading '{component}' "
                    f"was also extracted as {node.type}"
                )

            if (
                name in known_states
                and node.type != "State"
            ):

                issues.append(
                    f"Document {doc_index}: "
                    f"{node.id} should be State"
                )

        # Ensure the parent scheme exists.

        if (normalize_text(scheme), "Scheme") not in signatures:

            issues.append(
                f"Document {doc_index}: Missing scheme node: {scheme}"
            )

        # Ensure the component exists where applicable.

        if component:

            if (
                normalize_text(component),
                "Component",
            ) not in signatures:

                issues.append(
                    f"Document {doc_index}: "
                    f"Missing component node: {component}"
                )

        # Validate relationship types, directions and ownership.

        for rel in graph_doc.relationships:

            source_type = rel.source.type
            target_type = rel.target.type

            if rel.type not in allowed_pairs:

                issues.append(
                    f"Document {doc_index}: Unknown relationship "
                    f"{rel.type}"
                )

                continue

            if (source_type, target_type) not in allowed_pairs[rel.type]:

                issues.append(
                    f"Document {doc_index}: Invalid direction or types: "
                    f"{source_type} --{rel.type}--> {target_type}"
                )

            # Both endpoints should exist in the graph document.

            if (
                normalize_text(rel.source.id),
                source_type,
            ) not in signatures:

                issues.append(
                    f"Document {doc_index}: Source node missing"
                )

            if (
                normalize_text(rel.target.id),
                target_type,
            ) not in signatures:

                issues.append(
                    f"Document {doc_index}: Target node missing"
                )

            # Option A: both the parent Scheme and the current Component
            # may own their own details. A component chunk can therefore
            # legitimately contain relationships sourced from either level.
            if rel.type in owner_relationships:

                expected_owners = {normalize_text(scheme)} if scheme else set()
                if component:
                    expected_owners.add(normalize_text(component))

                if normalize_text(rel.source.id) not in expected_owners:
                    expected_display = [value for value in [scheme, component] if value]
                    issues.append(
                        f"Document {doc_index}: "
                        f"{rel.type} has incorrect source {rel.source.id}; "
                        f"expected Scheme/Component owner from {expected_display}"
                    )

            # Check whether an applicable-location statement
            # has been incorrectly extracted as eligibility.

            if rel.type == "ELIGIBLE_FOR":

                marker = "###### Applicable Locations"

                if marker in content:

                    location_text = normalize_text(
                        content.split(marker, 1)[1]
                    )

                    target_name = normalize_text(rel.target.id)

                    if (
                        target_name
                        and target_name in location_text
                    ):

                        issues.append(
                            f"Document {doc_index}: "
                            f"Location incorrectly classified "
                            f"as Eligibility: {rel.target.id}"
                        )

    print("\n========== GRAPH VALIDATION ==========")

    print(f"Graph documents checked: {len(graph_documents)}")

    if issues:

        print(f"Validation failed: {len(issues)} issue(s)")

        for issue in issues:
            print("-", issue)

    else:

        print("All graph validation checks passed.")

    return issues


# ============================================================
# 8. SAVE VALIDATION REPORT
# ============================================================

def save_validation_report(graph_documents, issues):

    total_nodes = sum(
        len(doc.nodes) for doc in graph_documents
    )

    total_relationships = sum(
        len(doc.relationships) for doc in graph_documents
    )

    report = {
        "project": PROJECT_NAME,
        "graph_documents": len(graph_documents),
        "nodes": total_nodes,
        "relationships": total_relationships,
        "validation_passed": not issues,
        "issues": issues,
    }

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with REPORT_FILE.open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nValidation report saved: {REPORT_FILE}")


# ============================================================
# 9. CONNECT TO NEO4J
# ============================================================

def get_neo4j_driver():

    uri = os.environ["NEO4J_URI"].strip()

    username = os.environ["NEO4J_USERNAME"]
    password = os.environ["NEO4J_PASSWORD"]

    ssl_context = ssl.create_default_context(
        cafile=certifi.where()
    )

    direct_uri = uri.replace(
        "neo4j+s://",
        "bolt://",
        1
    )

    return GraphDatabase.driver(
        direct_uri,
        auth=(username, password),
        encrypted=True,
        ssl_context=ssl_context,
    )


# ============================================================
# 10. PREPARE NODES AND RELATIONSHIPS
# ============================================================

def prepare_graph_data(graph_documents):

    nodes = {}
    edges = {}

    for graph_doc in graph_documents:

        source_doc = graph_doc.source

        metadata = source_doc.metadata

        chunk_id = metadata.get("chunk_id")
        source_text = source_doc.page_content

        for node in graph_doc.nodes:

            node_key = make_node_key(node)

            nodes[node_key] = {
                "id": node_key,
                "name": node.id,
                "type": node.type,
            }

        for rel in graph_doc.relationships:

            source_key = make_node_key(rel.source)
            target_key = make_node_key(rel.target)

            # Include relationship endpoints in the node collection.

            nodes.setdefault(
                source_key,
                {
                    "id": source_key,
                    "name": rel.source.id,
                    "type": rel.source.type,
                },
            )

            nodes.setdefault(
                target_key,
                {
                    "id": target_key,
                    "name": rel.target.id,
                    "type": rel.target.type,
                },
            )

            edge_key = (
                source_key,
                rel.type,
                target_key,
            )

            if edge_key not in edges:

                edges[edge_key] = {
                    "source_id": source_key,
                    "target_id": target_key,
                    "type": rel.type,
                    "source_chunk_ids": [],
                    "source_evidence": [],
                }

            edge = edges[edge_key]

            if chunk_id is not None:
                if chunk_id not in edge["source_chunk_ids"]:
                    edge["source_chunk_ids"].append(chunk_id)

            if source_text not in edge["source_evidence"]:
                edge["source_evidence"].append(source_text)

    return list(nodes.values()), list(edges.values())


# ============================================================
# 11. LOAD GRAPH INTO NEO4J
# ============================================================

def load_graph_to_neo4j(graph_documents, validation_issues):

    nodes, relationships = prepare_graph_data(
        graph_documents
    )

    relationships_by_type = defaultdict(list)

    for rel in relationships:

        relationships_by_type[rel["type"]].append(rel)

    print("\n========== NEO4J LOADING ==========")

    print(f"Unique nodes: {len(nodes)}")
    print(f"Unique relationships: {len(relationships)}")

    driver = get_neo4j_driver()

    try:

        driver.verify_connectivity()

        with driver.session(database=NEO4J_DATABASE) as session:

            session.run(
                """
                CREATE CONSTRAINT entity_project_id IF NOT EXISTS
                FOR (n:Entity)
                REQUIRE (n.project, n.id) IS UNIQUE
                """
            ).consume()

            def write_transaction(
                tx,
                project,
                node_rows,
                edge_groups,
                reset_project,
                validation_issues,
            ):

                # Delete only the new project namespace.
                # The original tnau_paddy graph is untouched.

                if reset_project:

                    tx.run(
                        """
                        MATCH (n:Entity {project: $project})
                        DETACH DELETE n
                        """,
                        project=project,
                    ).consume()

                # Create nodes.

                tx.run(
                    """
                    UNWIND $rows AS row

                    MERGE (n:Entity {
                        project: $project,
                        id: row.id
                    })

                    SET n.name = row.name,
                        n.type = row.type
                    """,
                    project=project,
                    rows=node_rows,
                ).consume()

                # Create relationships using their actual types.

                for rel_type, rows in edge_groups.items():

                    if rel_type not in ALLOWED_RELATIONSHIPS:
                        raise ValueError(
                            f"Unsafe relationship type: {rel_type}"
                        )

                    query = f"""
                    UNWIND $rows AS row

                    MATCH (source:Entity {{
                        project: $project,
                        id: row.source_id
                    }})

                    MATCH (target:Entity {{
                        project: $project,
                        id: row.target_id
                    }})

                    MERGE (source)-[r:`{rel_type}` {{
                        project: $project
                    }}]->(target)

                    SET r.source_chunk_ids = row.source_chunk_ids,
                        r.source_evidence = row.source_evidence
                    """

                    tx.run(
                        query,
                        project=project,
                        rows=rows,
                    ).consume()

                # Record build status separately from the extracted entities.
                # This makes it clear that this is a staging graph, not approved
                # for production Graph RAG retrieval.
                tx.run(
                    """
                    MERGE (b:GraphBuild {project: $project})
                    SET b.status = $status,
                        b.validation_passed = $validation_passed,
                        b.validation_issue_count = $issue_count,
                        b.node_count = $node_count,
                        b.relationship_count = $relationship_count,
                        b.loaded_at = datetime()
                    """,
                    project=project,
                    status="STAGING_VALIDATION_FAILED" if validation_issues else "STAGING_VALIDATION_PASSED",
                    validation_passed=(len(validation_issues) == 0),
                    issue_count=len(validation_issues),
                    node_count=len(node_rows),
                    relationship_count=sum(len(rows) for rows in edge_groups.values()),
                ).consume()

            session.execute_write(
                write_transaction,
                PROJECT_NAME,
                nodes,
                relationships_by_type,
                RESET_TARGET_PROJECT,
                validation_issues,
            )

        print("\nNeo4j loading completed successfully.")

    finally:

        driver.close()


# ============================================================
# 12. VERIFY NEO4J GRAPH
# ============================================================

def verify_neo4j_graph():

    driver = get_neo4j_driver()

    try:

        driver.verify_connectivity()

        with driver.session(database=NEO4J_DATABASE) as session:

            build = session.run(
                """
                MATCH (b:GraphBuild {project: $project})
                RETURN b.status AS status,
                       b.validation_passed AS validation_passed,
                       b.validation_issue_count AS issue_count,
                       b.node_count AS node_count,
                       b.relationship_count AS relationship_count
                """,
                project=PROJECT_NAME,
            ).single()

            print("\\n========== GRAPH BUILD STATUS ==========")
            if build:
                print("Status:", build["status"])
                print("Validation passed:", build["validation_passed"])
                print("Validation issues:", build["issue_count"])
                print("Stored nodes:", build["node_count"])
                print("Stored relationships:", build["relationship_count"])
            else:
                print("No GraphBuild record found.")

            result = session.run(
                """
                MATCH (n:Entity {project: $project})
                RETURN n.type AS type, count(n) AS total
                ORDER BY type
                """,
                project=PROJECT_NAME,
            )

            print("\n========== NODE SUMMARY ==========")

            for row in result:
                print(row["type"], ":", row["total"])

            result = session.run(
                """
                MATCH (s:Entity {project: $project})
                      -[r]->(t:Entity {project: $project})

                RETURN type(r) AS relationship,
                       count(r) AS total

                ORDER BY relationship
                """,
                project=PROJECT_NAME,
            )

            print("\n========== RELATIONSHIP SUMMARY ==========")

            for row in result:
                print(
                    row["relationship"],
                    ":",
                    row["total"],
                )

            result = session.run(
                """
                MATCH (s:Entity {project: $project})
                      -[r]->(t:Entity {project: $project})

                RETURN s.name AS source,
                       type(r) AS relationship,
                       t.name AS target

                LIMIT 10
                """,
                project=PROJECT_NAME,
            )

            print("\n========== SAMPLE RELATIONSHIPS ==========")

            for row in result:

                print(
                    f"{row['source']} "
                    f"--[{row['relationship']}]--> "
                    f"{row['target']}"
                )

    finally:

        driver.close()


# ============================================================
# 13. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    print("Starting TNAU Knowledge Graph rebuild.")
    print("Target project:", PROJECT_NAME)
    print("Neo4j database:", NEO4J_DATABASE)

    # Step 1: Load and chunk Markdown.

    chunks = load_and_chunk_markdown(INPUT_MD)

    # Step 2: Validate input.

    if not validate_chunks(chunks):

        raise SystemExit(
            "Input validation failed. Neo4j not modified."
        )

    # Step 3: Extract graph using Gemini.

    graph_documents = extract_graph(chunks)

    # Step 3b: Add hierarchy nodes/edges grounded in Markdown headings.
    graph_documents = add_markdown_hierarchy_anchors(graph_documents)

    # Step 4: Validate graph.

    issues = validate_graph_documents(graph_documents)

    # Step 5: Save validation report.

    save_validation_report(graph_documents, issues)

    # Step 6: Load into an isolated staging namespace.
    # Validation failures are retained in the report and recorded on
    # the GraphBuild node. The existing tnau_paddy graph is untouched.
    if issues:
        print(
            f"\\nWARNING: {len(issues)} validation issue(s) found. "
            "Loading into the isolated STAGING namespace only."
        )
    else:
        print("\\nGraph validation passed. Loading into staging namespace.")

    load_graph_to_neo4j(graph_documents, issues)

    # Step 8: Verify the new graph.

    verify_neo4j_graph()

    print("\n========== PROCESS COMPLETED ==========")

    print("TNAU Knowledge Graph staging load completed.")
    print("Staging project:", PROJECT_NAME)
    print("Do not connect Graph RAG retrieval to this staging project until validation is approved.")
