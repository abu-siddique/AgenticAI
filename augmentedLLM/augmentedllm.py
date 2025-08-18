from langchain_openai.chat_models import AzureChatOpenAI

import logging

# Configure logging to ONLY show Azure OpenAI HTTP calls
logging.basicConfig(level=logging.DEBUG)
logging.getLogger("openai").setLevel(logging.DEBUG)  # Azure OpenAI SDK
logging.getLogger("httpx").setLevel(logging.WARNING)   # HTTP traffic

# Disable LangSmith and other noisy loggers
logging.getLogger("langsmith").setLevel(logging.CRITICAL)  # Mute LangSmith
logging.getLogger("httpcore").setLevel(logging.WARNING)    # Mute HTTP internals
logging.getLogger("urllib3").setLevel(logging.WARNING) 


import os
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
os.environ["LANGCHAIN_API_KEY"] = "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"
os.environ["LANGCHAIN_PROJECT"] = "AgenticAiFoundation"




llm = AzureChatOpenAI(
    api_version="2024-12-01-preview",
    api_key="",
    azure_endpoint="https://ai.openai.azure.com/",
    azure_deployment="gpt-4o-mini"
)

messages = [
    (
        "system",
        "You are a helpful translator. Translate the user sentence to French.",
    ),
    ("human", "I love programming."),
]
# msg = llm.invoke(messages)
# print(msg.content)

from pydantic import BaseModel, Field


class SearchQuery(BaseModel):
    search_query: str = Field(None, description="Query that is optimized web search.")
    justification: str = Field(
        None, description="Why this query is relevant to the user's request.")
    
    
structured_llm = llm.with_structured_output(SearchQuery)


# output = structured_llm.invoke("How does Calcium CT score relate to high cholesterol?")

# print(output)

#Define a tool
def multiply(a: int, b: int) -> int:
    return a * b

#Define a tool
def addition(a: int, b: int) -> int:
    return a + b


llm_with_tools = llm.bind_tools([multiply, addition])

# Invoke the LLM with input that triggers the tool call
# msg = llm_with_tools.invoke("What is 2 times 3 ans 2 plus 3?")

msg = llm_with_tools.invoke("Calculate 15 * 4 and then add 10 to that result")
# llm will give me tools need to call for the above query
tool_calls = msg.tool_calls

print("Tool Calls:")
for tool_call in tool_calls:
    print(f"Tool: {tool_call['name']}, Arguments: {tool_call['args']}")
    