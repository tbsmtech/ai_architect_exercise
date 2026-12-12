import os
import warnings
from dotenv import load_dotenv

warnings.filterwarnings("ignore")
load_dotenv()
print("Key Loaded:",os.getenv("GOOGLE_API_KEY")is not None)

#import langchain component and initializre deterministic model
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",temperature=0)
print("Model initialized with Gemini-3.5-flash lite" )

#define reliastic multi variable application input
customer="Mannaran company"
product_area="Dashboard"
platform="Windows laptop"
symptoms="Loads in 20 to 30 seconds, sometime TIMEOUT_504"
timeline="Started after yesterday's update"


# Build raw string prompt manually using direct formatting
raw_prompt = (
f"You are a technical support assistant. Keep output short and structured. \n\n"
f"Customer: {customer}\n"
f"Product area: {product_area}\n"
f"Platform: {platform}\n\n"
f"Symptoms: {symptoms}\n"
f"Timeline: {timeline}\n\n"
f"Return exactly three lines:\n"
f"Severity: <Low|Medium|High>\n"
f"Summary: <one line>\n"
f"Next: <one action>"
)
print(" === RAW STRING PROMPT === ")
print(raw_prompt)

raw_response=model.invoke(raw_prompt).content
print(raw_response)

print(" === RAW STRING response (0) === ")
print(raw_response[0])  # first character (indexes start at 0)

# Define shared instructions so both prompts ask for the same output
system_instruction = "You are a technical support assistant. Keep output short and structured."
human_instruction = (
    "Customer: {customer}\n"
    "Product area: {product_area}\n"
    "Platform: {platform}\n\n"
    "Symptoms: {symptoms}\n"
    "Timeline: {timeline}\n\n"
    "Return exactly three lines:\n"
    "Severity: <Low|Medium|High>\n"
    "Summary: <one line>\n"
    "Next: <one action>"
)

# Build ChatPromptTemplate (placeholders preserved)
chat_prompt = ChatPromptTemplate.from_messages([
    ("system", system_instruction),
    ("human", human_instruction),
])

print("\n=== CHAT PROMPT TEMPLATE DEFINITION ===")
print(chat_prompt)

# Execute ChatPromptTemplate via LCEL
chain = chat_prompt | model
chat_result = chain.invoke({
    "customer": customer,
    "product_area": product_area,
    "platform": platform,
    "symptoms": symptoms,
    "timeline": timeline
})
chat_response = chat_result.content

print("\n === CHAT PROMPT TEMPLATE OUTPUT === ")

if isinstance(chat_response, list):
    first_block = chat_response[0]
    response_text = first_block.get("text", "")
    signature = first_block.get("extras", {}).get("signature")
else:
    response_text = chat_response
    signature = None

for line in response_text.splitlines():
    print(line)

if signature:
    print("\nSignature:", signature)
