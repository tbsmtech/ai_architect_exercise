import warnings
warnings.filterwarnings("ignore")

import langchain
from langchain_core.prompts import ChatPromptTemplate
#from langchain_openai import ChatOpenAI #OpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
print("Langchain Version ",langchain.__version__)

from dotenv import load_dotenv
import os
load_dotenv()

if os.getenv("GOOGLE_API_KEY"):
    #model=ChatOpenAI(model="gpt-5-mini")
    model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    prompt = ChatPromptTemplate.from_template(
        "Reply in exactly 20 words or lesser: Why Basel end game is required"
     )
    messages=prompt.format_messages()
    response=model.invoke(messages)    
    print(response.text)
else:
    print("Skipping real model test no API keys found")
#print("Key Loaded", bool(os.getenv("GOOGLE_API_KEY")))




