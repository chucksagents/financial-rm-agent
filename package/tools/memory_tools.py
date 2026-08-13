from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from ibm_watsonx_orchestrate_sdk import Client


@tool
def recall_customer_notes(query: str, config: RunnableConfig) -> dict:
    """
    Search long-term memory for prior notes, preferences, or facts
    learned about a customer in past conversations.

    Use this when you need context that isn't in the customer's
    static profile — things learned or discussed in earlier meetings.
    Include the customer's name in the query for best results.
    """

    client = Client.from_runnable_config(config)
    results = client.memory.search(query=query, limit=5)

    return {
        "memories": [
            {"content": item.content, "type": item.memory_type}
            for item in results.results
        ]
    }
