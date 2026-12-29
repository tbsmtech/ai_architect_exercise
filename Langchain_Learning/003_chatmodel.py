import os
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core import structured_query
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Initialize Chat Model
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.7,
    api_key=os.getenv("OPENAI_API_KEY")
)
#question = "Explain the difference between RWA and EAD."
system_prompt="You are Basel 3 risk expert and i need response in less than 10 words"
user_question = "Explain EAD."
#prompt = ChatPromptTemplate.from_messages([("system","{system_prompt}"), ("user","{question}")])  
prompt = ChatPromptTemplate.from_messages([("system","You are Basel 3 risk expert and i need response in less than 10 words"), ("user","{question}")])  

chain = prompt | llm

response = chain.invoke({
#    "system_prompt": system_prompt,
    "question": user_question
})

# Display response
print("AI Answer:")
print(response.content)
print("\n\n Response")
print("Type:", type(response))
print("\n\n Metadata")
print(response.content)
print("Usage metadata:", response.usage_metadata)