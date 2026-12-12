#Huggingface Embeddings using InMemoryVectorStore for storing Vector details
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
# Note: If langchain-huggingface is not installed, keep your original import:
# from langchain_community.embeddings import HuggingFaceEmbeddings
#for splitting and storing in Vector DB
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Our small knowledge base (a list of sentences)
texts = [
    "Python is a programming language.",
    "Streamlit is used to build web apps.",
    "Dogs are friendly animals.",
    "Cats like to sleep a lot."
]

# 1. Use a smaller chunk_size (150) so long paragraphs split mid-block and trigger overlap
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=40,
    length_function=len,
    separators=["\n\n", "\n", " ", ""]
)
#Below code to split the text in chunks and overlap not working , hence using the for loop to brose through text and store those in chunk list vairable
# 2. Split the documents
# chunks = text_splitter.split_documents(texts)
# print(f"Total chunks created: {len(chunks)}\n")

# Free, local embedding model
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
print("Ready!")

# Drop-in replacement for FAISS.from_texts
# vector_store=FAISS.from_texts(texts,embeddings)

#vector_store = InMemoryVectorStore.from_texts(chunks, embeddings)
# Split each string into smaller string chunks
chunks = []
for text in texts:
    chunks.extend(text_splitter.split_text(text))
print(f"Total chunks created: {len(chunks)}\n")

# Store plain string chunks
vector_store = InMemoryVectorStore.from_texts(chunks, embeddings)
print("All texts are stored in vector store")

# Save the vector store to a JSON file in your VS Code project folder
vector_store.dump("vector_index.json")
print("Vector store saved to vector_index.json")

query = "Tell me about pets"
results = vector_store.similarity_search(query, k=2)

print("Top matches for:", query)
for r in results:
    print("-", r.page_content)
