from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """Paragraph one contains information about banking.

Paragraph two contains information about Jamie Dimon and JPMorgan Chase.

Paragraph three contains information about investment banking and commercial banking.
"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=30,
    separators=["\n\n", "\n", ". ", " ", ""]
)

chunks = splitter.split_text(text)

print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks):

    print(f"\n--- Chunk {i+1} ---")
    print("Characters:", len(chunk))
    print(chunk)