from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load banking.txt
raw_documents = TextLoader(
    "documents/banking.txt",
    encoding="utf-8"
).load()

# 2. Split document into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=125,
    chunk_overlap=20,
    separators=["\n\n", "\n", ". ", " ", ""]
)

chunks = text_splitter.split_documents(raw_documents)

# 3. Print total chunks
print("Total chunks:", len(chunks))

# 4. Print individual chunks
for i, chunk in enumerate(chunks):

    print(f"\n--- Chunk {i+1} ---")

    print("Content:")
    print(chunk.page_content)

    print("\nMetadata:")
    print(chunk.metadata)