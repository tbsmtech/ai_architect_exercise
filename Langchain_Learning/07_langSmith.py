'''
#   Langchain app to connect to LLM model using API keys and used Langsmith for trace 
#   Used Google Gemini API keys instead of OpenAI API keys
#   used function ChatGoogleGenerativeAI from langchain_google_genai to open or use Model used is "gemini-3.5-flash-lite" 
#   used langchain_core for using ChatPromptTemplate, which is used for formatting prompt template
#   used langchain_core.output_parsers to use StrOutputParser for parsing the response from LLM
#   For Langsmith , imported traceable for self trace logs in langsmith
#   Imported OS to get environment variable details like API keys from .env file using getenv()
#   Enabled all environment requirements like tracing to Yes,
#   setting up app name for logging and API keys for LLM and Langsmith
#   Two functions 1. for configuring langsmith environment  and second one as Main()
# three valriable used 
#   1. Prompt: used a ChatPromptTempalte to format and used a placeholder "{question}"to pass the prompts 
#   2. model : used ChatGoogleGenerativeAI and passed gemini model (model="gemini-3.5-flash-lite")
#   3. chain = prompt | model | StrOutputParser(). StrOutputParser to format the response from LLM through langchain
# To have 3 different questions, i used list varialbe "Prompts" and  Loop through every item in prompts variable .
# using enumerate() which provides a number and prompt in each iteration 
# and set the index start position as 1 instead of 0.
# Within the for loop to iterate all list elements, used response = chain.invoke({"question": prompt_text})
# Print the prompt number, prompt text, and matching answer by using 
        print(f"\nPrompt {index}: {prompt_text}") from loop
        print(f"Answer {index}: {response}") from LLM response


'''

import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langsmith import traceable

@traceable
def configure_environment():
    # Read API keys from environment variables instead of storing them in code.
    langsmith_api_key = os.getenv("LANGSMITH_API_KEY")
    google_api_key = os.getenv("GOOGLE_API_KEY")

    # Stop with a clear message if either key is missing.
    if not langsmith_api_key:
        raise RuntimeError("Set the LANGSMITH_API_KEY environment variable.")
    if not google_api_key:
        raise RuntimeError("Set the GOOGLE_API_KEY environment variable.")

    # Configure LangSmith tracing for this application.
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_PROJECT"] = "traced_app"
    os.environ["LANGSMITH_API_KEY"] = langsmith_api_key
    os.environ["GOOGLE_API_KEY"] = google_api_key
    print("Langsmith environment set")

def main():
    # Run environment setup before creating the LangChain components.
    configure_environment()

    # prompt formats the question, model calls Gemini, and parser returns plain text.
    prompt = ChatPromptTemplate.from_template("{question}")
    model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    chain = prompt | model | StrOutputParser()

    # Store exactly three prompts to send to the LLM in this run.
    prompts = [
        "Explain LangSmith in one simple sentence.",
        "List three benefits of LLM observability.",
        "Explain prompt tracing in one simple sentence.",
    ]
    # Loop through every prompt.
    # enumerate() provides a number and prompt in each iteration.
    # start=1 makes the first prompt number 1 instead of the default 0.
    for index, prompt_text in enumerate(prompts, start=1):
        # Send the current prompt to the LLM and save its text response.
        response = chain.invoke({"question": prompt_text})
        # Print the prompt number, prompt text, and matching answer.
        print(f"\nPrompt {index}: {prompt_text}")
        print(f"Answer {index}: {response}")

# Call main() only when this file is run directly.
if __name__ == "__main__":
    main()
