from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader

import warnings
warnings.filterwarnings("ignore")

# 1. Initialize the loader with your file path
loader = TextLoader("sample.txt", encoding="utf-8")

# 2. Load the data into a list of LangChain Document objects
documents = loader.load()

# 3. Print the loaded content and metadata
for doc in documents:
    print("--- Content ---")
    print(doc.page_content)
    print("\n--- Metadata ---")
    print(doc.metadata)

# # 1. Initialize the loader with your PDF file path
# loader = PyPDFLoader("BalasubramanianIyer_Resume_20261210_PM.pdf")

# # 2. Load the PDF pages into a list of Document objects
# pages = loader.load()

# # 3. Print total page count, content, and metadata
# print(f"Total pages loaded: {len(pages)}\n")

# for page in pages:
#     print(f"--- Page {page.metadata.get('page', 0) + 1} ---")
#     print(page.page_content)
#     print("Metadata:", page.metadata)
#     print()


