from typing import Annotated, List, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables.config import RunnableConfig
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from ibm_watsonx_orchestrate_sdk import Client
from ibm_watsonx_orchestrate_sdk.langchain import ChatWxO

from tools.customer_tools import get_customer_profile
from tools.memory_tools import recall_customer_notes

from dotenv import load_dotenv
from langfuse import get_client
from langfuse.langchain import CallbackHandler

# Reads package/.env into this process's environment (LANGFUSE_SECRET_KEY,
# LANGFUSE_PUBLIC_KEY, LANGFUSE_BASE_URL). Must run before get_client()/
# CallbackHandler() below, since both read those values from os.environ
# at construction time, not lazily.
load_dotenv()


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]


tools = [get_customer_profile, recall_customer_notes]


def create_agent(config: RunnableConfig):

    # TEMPORARY DIAGNOSTIC: Langfuse wiring disabled to isolate whether its
    # network calls (to us.cloud.langfuse.com, an external public host —
    # unlike ChatWxO/MemoryClient, which stay on Orchestrate's own internal
    # gateway) are what's hanging inside this sandboxed runtime. Re-enable
    # once confirmed either way.
    # langfuse = get_client()
    # langfuse_handler = CallbackHandler()

    system_message = SystemMessage(
        content="""
        You are a Financial Relationship Manager assistant.

        Your role is to help financial relationship managers
        understand their customers and prepare for customer
        interactions.

        Use the available tools whenever you need factual
        customer information.

        Never invent customer-specific financial information.
        """
    )

    def agent_node(state: AgentState, config: RunnableConfig):
        # Unchanged: from_runnable_config only ever reads
        # configurable.execution_context off whatever config it's given —
        # it has no use for "callbacks", so this stays the plain incoming
        # config, not a merged one.
        llm = ChatWxO.from_runnable_config(
            config=config,
            model="groq/openai/gpt-oss-120b"
        )

        llm_with_tools = llm.bind_tools(tools)

        # TEMPORARY DIAGNOSTIC: back to plain config, no callbacks merge,
        # while Langfuse is disabled above.
        response = llm_with_tools.invoke(
            [system_message] + state["messages"]
        )

        return {
            "messages": [response]
        }

    def should_continue(state: AgentState):
        last_message = state["messages"][-1]

        if getattr(last_message, "tool_calls", None):
            return "tools"

        return END

    def save_memory_node(state: AgentState, config: RunnableConfig):
        human_message = next(
            (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
            None
        )
        final_message = state["messages"][-1]

        if human_message and isinstance(final_message, AIMessage) and final_message.content:
            client = Client.from_runnable_config(config)
            client.memory.add_messages(
                messages=[
                    {"role": "user", "content": human_message.content},
                    {"role": "assistant", "content": final_message.content},
                ],
                infer=True
            )

        # TEMPORARY DIAGNOSTIC: langfuse.flush() disabled along with the
        # rest of the Langfuse wiring above.
        # langfuse.flush()

        return {"messages": []}

    tool_node = ToolNode(tools)

    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("save_memory", save_memory_node)

    graph.add_edge(START, "agent")

    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            END: "save_memory",
        }
    )

    graph.add_edge("tools", "agent")
    graph.add_edge("save_memory", END)

    return graph
