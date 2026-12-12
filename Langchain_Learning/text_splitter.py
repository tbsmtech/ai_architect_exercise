from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load the text file
loader = TextLoader("sample.txt", encoding="utf-8")
documents = loader.load()

# 2. Use a smaller chunk_size (150) so long paragraphs split mid-block and trigger overlap
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=150,
    chunk_overlap=40,
    length_function=len,
    separators=["\n\n", "\n", " ", ""]
)

# 3. Split the documents
chunks = text_splitter.split_documents(documents)

print(f"Total chunks created: {len(chunks)}\n")

# 4. Print each chunk and highlight the exact overlap with the previous chunk
for i, chunk in enumerate(chunks):
    print(f"=== Chunk {i + 1} (Length: {len(chunk.page_content)} chars) ===")
    print(chunk.page_content)

    if i > 0:
        prev_text = chunks[i - 1].page_content
        curr_text = chunk.page_content
        # Find the exact shared substring between the end of prev_text and start of curr_text
        overlap = ""
        for length in range(min(len(prev_text), len(curr_text)), 0, -1):
            if prev_text.endswith(curr_text[:length]):
                overlap = curr_text[:length]
                break
        print(f"\n[Overlap with Chunk {i}]: '{overlap}'")

    print("-" * 50)
