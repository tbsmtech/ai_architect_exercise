import langchain
import time
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
print("Langchain Version ",langchain.__version__)

from dotenv import load_dotenv
import os
load_dotenv()
api_key=os.getenv("GOOGLE_API_KEY")
print
if api_key:
    model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    prompt = ChatPromptTemplate.from_template(
        "Reply in exactly 20 words or lesser: Why Basel end game is required"
     )
    messages=prompt.format_messages()
    response=model.invoke(messages)    
    textprompt=response.text.strip()
    print("Generated Text:", textprompt)
    
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    # Generate embeddings for a single query or a list of documents
    #query_vector = embeddings.embed_query("What is semantic search?")
    # Retry up to 3 times if Google's server returns a temporary 500 error
    for attempt in range(3):
        try:
            print("attempting to embedd",attempt+1)
            query_vector = embeddings.embed_query(textprompt)
            print("successfully embedded in",attempt+1, " attempt")
            break
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            time.sleep(2)
    else:
        raise RuntimeError("Embedding failed after 3 attempts.")

    doc_vectors = embeddings.embed_documents([
    "LangChain helps build LLM applications.",
    "Embeddings turn text into numerical vectors."
    ])
    print(f"Vector length: {len(query_vector)}")
    print("First 5 numbers:", query_vector[:5])

else:
    print("Skipping real model test no API keys found")
