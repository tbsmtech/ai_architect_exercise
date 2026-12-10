import langchain
print("Langchain Version ",langchain.__version__)
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

import warnings
warnings.filterwarnings("ignore")

from dotenv import load_dotenv
import os
load_dotenv()

if os.getenv("OPENAI_API_KEY"):
    model=ChatOpenAI(model="gpt-5-mini")
    prompt = ChatPromptTemplate.from_template(
        "Reply in exactly 5 words: Langchain makes development"
    )
    messages=prompt.format_messages()
    response=model.invoke(messages)    
    print(response.content)
else:
    print("Skipping real model test no API keys found")
#print("Key Loaded", bool(os.getenv("OPENAI_API_KEY")))




