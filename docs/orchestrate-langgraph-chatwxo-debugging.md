# Getting a Custom LangGraph Agent Running in watsonx Orchestrate

Reference notes for `financial_rm_agent_test`, a custom LangGraph agent on
watsonx Orchestrate ADK calling `groq/openai/gpt-oss-120b` via `ChatWxO`,
with tool calling, checkpointing, and long-term memory. Keep for any future
custom LangGraph agent on this platform.

**Environment**: macOS, Python 3.11, `financial-rm-agent/.venv`,
`ibm-watsonx-orchestrate` (ADK/CLI) `2.14.0`. Deployed code lives in
`financial-rm-agent/package/`.

## TL;DR — rules for working on this agent

- Only deploy with `orchestrate agents import --package-root package`.
  Never `--file agent.yaml` alone — wrong parser for custom code agents,
  can corrupt the server-side record (root cause #3).
- If a request comes back as `"Agent X is not ready..."` with a ~100s delay
  and empty `--capture-logs`: don't debug the code. Run
  `orchestrate agents remove --name <agent> --kind native` then reimport
  fresh (root cause #4). This is the single most common failure mode.
- Build `ChatWxO` / `Client.from_runnable_config(config)` **inside node
  functions**, using that node's own `config` argument — never inside
  `create_agent(config)` (root cause #2).
- `orchestrate chat ask` drops into an interactive REPL after the first
  response — run it in a real terminal, not a non-TTY subprocess (it'll
  spin on `EOF when reading a line` otherwise).

## Root causes hit, in order

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | `ChatWxO` import alone kills readiness, zero logs | `requirements.txt` had `ibm-watsonx-orchestrate` (the ADK/CLI) instead of `ibm-watsonx-orchestrate-sdk` (the runtime package that actually contains `ChatWxO`) — `ModuleNotFoundError` at import time, before any logging starts | `ibm-watsonx-orchestrate-sdk==2.14.0` in `package/requirements.txt` |
| 2 | "not ready" returned as literal chat text after ~100s | `ChatWxO.from_runnable_config(config)` built inside `create_agent(config)` — that `config` is the graph-*build*-time config and has no `execution_context` yet; it's only injected into the `config` LangGraph passes to individual **node** functions | Build `ChatWxO` inside the node, using the node's own `config` parameter |
| 3 | `import --package-root` fails with `Invalid config.yaml in package: kind: Field required` | Ran `orchestrate agents import --file agent.yaml` alone at some point — wrong parser for custom code agents, partially corrupted the agent's server-side record | `orchestrate agents remove --name <agent> --kind native` then fresh `import --package-root package` |
| 4 | (recurring) generic "not ready", ~100–103s, `--capture-logs` empty, trace shows zero child spans | A plain `--package-root` update against an *existing* agent doesn't reliably force a fresh container — request never reaches a live backend | Same fix as #3: remove + reimport fresh. Confirm via `orchestrate observability traces search --last 20m` — a cluster of near-identical ~100s durations across unrelated requests is the signature of a stuck container, not real execution time |
| 5 | Same signature as #4, but on a freshly-created agent | The custom-agent runtime sandbox can only reach Orchestrate's own internal gateway (`wo-api.dj.svc.cluster.local`) — a direct call to a public host (`us.cloud.langfuse.com`, via Langfuse's `CallbackHandler`) just hangs until the external ~100s timeout kills it | Turned out to be unnecessary work — see "Langfuse" section below |

**Diagnostic technique for #4/#5-shaped failures**: `--capture-logs` returns
nothing when the container never came up, so use the observability CLI
instead — it reads real trace data independent of container logs.
```bash
orchestrate observability traces search --last 20m --limit 20   # duration column — uniform ~100s = stuck container
orchestrate observability traces export --trace-id <ID> -o trace.json  # zero child spans = never executed
```

**Surfacing real exceptions when `--capture-logs` isn't enough**: Orchestrate
shows the same generic "not ready" text for *any* uncaught exception during
graph invocation. Temporarily wrap a node body to get the real traceback
back as the chat response instead:
```python
try:
    ...
except Exception:
    return {"messages": [AIMessage(content=f"DEBUG:\n{traceback.format_exc()}")]}
```
Remove once root-caused — debugging aid, not production error handling.

## Working `package/agent/graph.py`

```python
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


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]


tools = [get_customer_profile, recall_customer_notes]


def create_agent(config: RunnableConfig):

    system_message = SystemMessage(content="""
        You are a Financial Relationship Manager assistant.
        Use the available tools whenever you need factual customer information.
        Never invent customer-specific financial information.
    """)

    def agent_node(state: AgentState, config: RunnableConfig):
        # config is per-node, not create_agent's — this is what gives ChatWxO
        # a real execution_context. See root cause #2.
        llm = ChatWxO.from_runnable_config(config=config, model="groq/openai/gpt-oss-120b")
        llm_with_tools = llm.bind_tools(tools)
        response = llm_with_tools.invoke([system_message] + state["messages"])
        return {"messages": [response]}

    def should_continue(state: AgentState):
        last_message = state["messages"][-1]
        return "tools" if getattr(last_message, "tool_calls", None) else END

    def save_memory_node(state: AgentState, config: RunnableConfig):
        # Runs exactly once per turn — see "Memory" section for why.
        human_message = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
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
        return {"messages": []}

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("save_memory", save_memory_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: "save_memory"})
    graph.add_edge("tools", "agent")
    graph.add_edge("save_memory", END)

    return graph
```

`package/requirements.txt`:
```
langgraph
langchain
ibm-watsonx-orchestrate-sdk==2.14.0
```

**Known confirmed-working example** (prompt: `"Tell me about Sarah Chen."`):
captured logs show `HTTP Request: POST .../chat/completions "200 OK"` →
`on_tool_start` → `Tool response: get_customer_profile` → a second
`200 OK` → `Streaming completed`. Real profile data came back and was used
in the response.

## Long-term (cross-thread) memory

`Client.from_runnable_config(config).memory` (same construction pattern as
`ChatWxO`) is a mem0-backed managed service: `add_messages()`, `search()`,
`list()`, `delete()`, `delete_all()`. Types: `conversational`,
`profile_fact`, `preference`, `tool`, `outcome`.

- **Writing is a graph node, not a tool** — letting the LLM decide whether
  to call a "save" tool is unreliable (it can just forget). `save_memory_node`
  runs automatically on the `END` branch of `should_continue`'s conditional
  edges, so it fires exactly once per turn, always on the true final message
  — guaranteed by graph topology, not node logic.
- **Reading is a tool** (`recall_customer_notes` in `tools/memory_tools.py`)
  — the model decides when prior context is relevant, same as any tool call.
  Confirmed tools invoked via `ToolNode` do get `config: RunnableConfig`
  auto-injected with the real `execution_context`, stripped from the schema
  shown to the LLM — same mechanism as node injection.
- **Limitation**: `search()` is free-text only, no customer/agent filter —
  scope by putting the customer's name in the query text.
- **Storage**: IBM's managed service, not local. Scoped per authenticated
  user, not per customer/thread. No CLI surface and no "edit" — only
  `list`/`search`/`delete`/`delete_all`. To manage it: add another tool
  (same pattern as `recall_customer_notes`), or a standalone script via
  `Client.from_instance_credentials(...)` for bulk cleanup.
- **Verified cross-thread**: told the agent in one thread that a customer
  prefers tech stocks; in a brand-new thread (no shared LangGraph state),
  asked about that customer's stock preference — model called
  `recall_customer_notes`, got the fact back, used it correctly.

**Bug hit once**: after adding `save_memory_node`, responses came back
correct but with `"Error details: argument of type 'NoneType' is not
iterable"` appended. Trace showed every node completed cleanly and the
`POST /v1/memories` call returned `201` — the write succeeded; the error
was `GeneratorExit` on the *outer* graph span, after everything finished
(platform-side response teardown, not our code). Fix: `save_memory_node`
was returning `{}`; changed to `{"messages": []}` and it stopped recurring.

## Turn continuity isn't the graph looping back to START

Each user message triggers a **fresh** `create_agent(config)` call and graph
build (confirmed: `Loading agent function create_agent...` logs on every
turn, not just the first). Within one invocation it's a straight
`START → ... → END` pass — `agent ⇄ tools` is the only real cycle, and
nothing routes back to `START`. Continuity across turns comes from
Orchestrate's Thread/Run Manager replaying accumulated message history into
each fresh invocation (`Extracting message history from N parts`, growing
each turn) — not from graph looping.

`checkpointer: type: memory` (in `agent.yaml`) is unrelated to this — it
would let a later invocation resume from a paused `interrupt()` mid-node,
which this graph doesn't currently use.

## Langfuse: what we tried, and why we stopped

Tried wiring the deployed agent directly to a personal Langfuse Cloud
project via `langfuse.langchain.CallbackHandler`, so LLM calls would appear
in that dashboard. Got as far as working `load_dotenv()` + `CallbackHandler`
wiring (two real bugs fixed along the way: merge `callbacks` into the
existing `config` rather than replacing it, and call `langfuse.flush()`
before returning since Langfuse batches in the background and a short-lived
process can exit before the 5s auto-flush fires) — then hit root cause #5:
the deployed agent's sandbox can't reach public internet hosts, only
Orchestrate's own internal gateway, so any call to Langfuse Cloud just hangs.

Turned out to be unnecessary: Orchestrate's own telemetry data model is
already Langfuse-shaped (every trace carries `langfuse.session.id`/
`langfuse.user.id`), pullable via `orchestrate observability traces`. The
project brief also listed "LangChain (Local lab) & LangFuse" separately from
the Orchestrate ADK agent — reads as a standalone local exercise, not
something meant to be wired into the deployed sandboxed agent.

**Current state**: `graph.py` still has the Langfuse imports/`load_dotenv()`
present but the actual usage commented out as `TEMPORARY DIAGNOSTIC` —
cleanup still pending (see Next steps). `package/requirements.txt` still
lists `langfuse`/`python-dotenv`.

## Aside: the local Developer Edition server (evaluated, not needed)

Set up while chasing local execution context for the Langfuse work, before
realizing it wasn't necessary. Worth knowing about for future local-dev work:

- Even "local" mode needs real cloud credentials (`WO_INSTANCE`, `WO_API_KEY`
  — an IBM Cloud IAM key) since LLM calls still route through a real model
  provider. Must pass a `.env` explicitly: `orchestrate server start -e .env
  --accept-terms-and-conditions` — the flag is required, a `.env` in the
  working directory isn't picked up automatically.
- It's a full local clone of the backend (~40 Docker containers, ~200 DB
  migrations via a Lima VM), not a lightweight shim.
- `--with-langfuse` does **not** connect to a personal Langfuse Cloud
  account — it spins up a separate, self-hosted Langfuse instance with
  auto-generated local credentials, for Orchestrate's own internal tracing.
- Agents are per-environment — a fresh local server has an empty tenant;
  had to `import --package-root package` again after `orchestrate env
  activate local`.
- **Real platform bug found**: unlike the cloud (which runs custom agents
  in-process), the local server executes them via subprocess, and its
  entrypoint resolution is broken for this package layout — it looks for a
  literal file `agent.graph.py` instead of walking `agent/graph.py` as a
  package path:
  ```
  ERROR: Subprocess execution error: Module file not found:
  /shared-data/<agent_id>/agent.graph.py
  ```
  Not something fixable in this codebase. **Verdict: abandoned** — never
  actually required for the real goal, and confirmed not worth debugging
  IBM's local runtime internals for a detour that had stopped paying for
  itself.

## `scripts/summarize_trace.py`

`orchestrate observability traces export` dumps deep, unreadable JSON. This
script collapses it into a scannable per-span timeline (offset, duration,
type, name, LangGraph node), LLM token usage, tool activity, and errors.

```bash
python3 scripts/summarize_trace.py --trace-id <ID>
python3 scripts/summarize_trace.py --last 5 --window 1h   # auto-discovers recent trace IDs
```

Lives at the project root, not in `package/` — local dev tool, not part of
the deployed bundle. Confirmed empirically while building it: tool calls get
their own observation `type: "TOOL"`, and `GENERATION`-type observations
carry real token counts in `usage`.

## Next steps

Done: tool calling, checkpointing, long-term cross-thread memory, and
`scripts/summarize_trace.py` — all confirmed working, see above.

1. Clean up the abandoned Langfuse wiring in `graph.py` (remove the disabled
   code, drop `langfuse`/`python-dotenv` from `requirements.txt`) — or
   restore it cleanly if a future attempt seems worth revisiting.
2. The separate local LangChain + Langfuse lab from the project brief is
   still open — plain LangChain, a plain LLM client, no Orchestrate runtime,
   no sandbox-egress concerns.
3. No memory-management tool yet (`list`/`delete`/`delete_all`) — add one if
   needed.
4. No `interrupt()` calls yet, so the checkpointer isn't doing anything
   beyond being attached — relevant if a human-in-the-loop step gets added.
5. If root cause #4 keeps recurring on genuinely new code (not just repeated
   redeploys), or #5 blocks a future real need for external calls from a
   custom agent, both are worth reporting to IBM as platform behavior.
