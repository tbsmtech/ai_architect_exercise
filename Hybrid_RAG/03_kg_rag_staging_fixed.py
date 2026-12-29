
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
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.graph_transformers import LLMGraphTransformer


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

PROJECT_NAME = "tnau_paddy_v2_staging"
MODEL_NAME = "gemini-3.5-flash-lite"
BATCH_SIZE = 4

# Rebuild only the v2 project namespace.
RESET_TARGET_PROJECT = True  # Deletes only this staging project before reload.

BASE_DIR = Path(
    r"C:\Python-Bala\Python-Exercise\ai_architect_exercise\Hybrid_RAG"
)

INPUT_MD = BASE_DIR / "data" / "tnau_paddy_schemes.md"

REPORT_FILE = BASE_DIR / "data" / "kg_validation_report.json"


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

ALLOWED_RELATIONSHIPS = {
    "APPLICABLE_IN",
    "INCLUDES_COMPONENT",
    "PROVIDES",
    "HAS_SUBSIDY",
    "ELIGIBLE_FOR",
    "CONTACT_OFFICER",
    "MANAGED_BY",
}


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

    transformer = LLMGraphTransformer(

        llm=llm,

        allowed_nodes=sorted(ALLOWED_NODES),

        allowed_relationships=sorted(ALLOWED_RELATIONSHIPS),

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


# ============================================================
# 7. VALIDATE EXTRACTED GRAPH
# ============================================================

def validate_graph_documents(graph_documents):

    allowed_pairs = {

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

    owner_relationships = {
        "PROVIDES",
        "HAS_SUBSIDY",
        "ELIGIBLE_FOR",
        "CONTACT_OFFICER",
        "MANAGED_BY",
    }

    known_states = {
        "tamil nadu",
        "kerala",
        "karnataka",
    }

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

            # Enforce scheme/component ownership.

            if rel.type in owner_relationships:

                expected_owner = component if component else scheme

                if normalize_text(rel.source.id) != normalize_text(
                    expected_owner
                ):

                    issues.append(
                        f"Document {doc_index}: "
                        f"{rel.type} has incorrect source "
                        f"{rel.source.id}; expected {expected_owner}"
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

        with driver.session() as session:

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

        with driver.session() as session:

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

    # Step 1: Load and chunk Markdown.

    chunks = load_and_chunk_markdown(INPUT_MD)

    # Step 2: Validate input.

    if not validate_chunks(chunks):

        raise SystemExit(
            "Input validation failed. Neo4j not modified."
        )

    # Step 3: Extract graph using Gemini.

    graph_documents = extract_graph(chunks)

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
