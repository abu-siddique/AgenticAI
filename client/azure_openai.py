
from langchain_openai.chat_models import AzureChatOpenAI

llm = AzureChatOpenAI(
    api_version="2024-12-01-preview",
    api_key="4d7138c094224872a1fe8962ce21bd27",
    azure_endpoint="https://uho-openai-dev.openai.azure.com/",
    azure_deployment="gpt-4o-mini"
)