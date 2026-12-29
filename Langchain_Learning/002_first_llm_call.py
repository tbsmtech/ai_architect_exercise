# Import OpenAI integration from LangChain
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

from dotenv import load_dotenv
import os

# Step 1: Load environment variables from .env
load_dotenv()

# Step 2: Read OpenAI API key
openai_api_key = os.getenv("OPENAI_API_KEY")

# Step 3: Validate API key
if not openai_api_key:
    raise ValueError("Openai API key not found in .env file")

# Step 4: Initialize Gemini model
model = ChatOpenAI(
    model="gpt-6-luna",  # Replace with a model ID enabled on your OpenAI account
    api_key=openai_api_key,
)

# Step 4.5 Forming a chain to send the model and get response using strOutputParser()
chain=model | StrOutputParser()
text=chain.invoke( "Explain Basel III in simple terms in 3 sentences.")

# Step 6 : Display the response
print(text)