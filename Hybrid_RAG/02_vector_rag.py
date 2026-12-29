from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# 1. Load GOOGLE_API_KEY from .env
load_dotenv()

BASE_DIR = Path(r"C:\Python-Bala\Python-Exercise\ai_architect_exercise\Hybrid_RAG")
INPUT_MD = BASE_DIR / "data" / "tnau_paddy_schemes.md"
FAISS_INDEX_DIR = BASE_DIR / "vector_store" / "faiss_index"


def load_and_chunk_markdown(md_path: Path):
    """Loads the .md file and splits it into overlapping chunks."""
    if not md_path.exists():
        raise FileNotFoundError(f"Markdown file not found: {md_path}")

    loader = TextLoader(str(md_path), encoding="utf-8")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Loaded {len(docs)} document(s) -> split into {len(chunks)} chunks.")
    return chunks


def build_and_save_faiss(chunks, index_dir: Path) -> FAISS:
    """Converts chunks into Gemini embeddings and saves the FAISS index locally."""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    vector_store = FAISS.from_documents(chunks, embeddings)
    index_dir.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(index_dir))
    print(f"Saved FAISS Vector DB to: {index_dir}")
    return vector_store


def test_vector_search(vector_store: FAISS, query: str, k: int = 3) -> None:
    """Quick sanity check: retrieve top k similar chunks."""
    print(f"\n--- Test Query: {query} ---")
    results = vector_store.similarity_search(query, k=k)
    for i, doc in enumerate(results, start=1):
        print(f"\n[Match {i}] (length: {len(doc.page_content)} chars)")
        print(doc.page_content[:400], "...")


if __name__ == "__main__":
    chunks = load_and_chunk_markdown(INPUT_MD)
    vector_store = build_and_save_faiss(chunks, FAISS_INDEX_DIR)
    test_vector_search(vector_store, "What subsidy is given for Conoweeder under NFSM?")