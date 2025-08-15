# pip install -U langgraph langchain langchain-openai pydantic

from __future__ import annotations

from typing import Annotated, Literal, TypedDict, List, Optional
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, END
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


# --------------------------- Tools (real functions) ---------------------------

@tool
def read_file(path: str) -> str:
    """Read a UTF-8 text file from the local filesystem and return its contents."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"READ_FILE_ERROR: {e}"

@tool
def write_file(path: str, content: str, mode: Literal["w", "a"] = "w") -> str:
    """Write text to a local UTF-8 file. Returns a status string."""
    try:
        with open(path, mode, encoding="utf-8") as f:
            f.write(content)
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"WRITE_FILE_ERROR: {e}"

@tool
def python_eval(code: str) -> str:
    """Run a small Python snippet (no internet). Prints are captured; set `_result` to return values."""
    import io, sys, textwrap, contextlib
    buf = io.StringIO()
    local = {}
    code = textwrap.dedent(code)
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, {"__builtins__": {"print": print, "range": range, "len": len}}, local)
        out = buf.getvalue()
        if not out and "_result" in local:
            out = repr(local["_result"])
        return out or "OK"
    except Exception as e:
        return f"PYTHON_EVAL_ERROR: {e}"

@tool
def search_web(query: str, k: int = 5) -> str:
    """Search the web (stub). Replace body with your provider (Tavily, Serper, Bing, etc.)."""
    try:
        # TODO: call your real search provider here and return JSON/text
        return f'{{"query": {query!r}, "results": []}}'
    except Exception as e:
        return f"SEARCH_ERROR: {e}"

ALL_TOOLS = [read_file, write_file, python_eval, search_web]


# --------------------------- Graph state & routing ---------------------------

class GraphState(TypedDict):
    # Streaming-safe message list (LangGraph will append to this)
    messages: Annotated[List[AnyMessage], add_messages]
    # Where the supervisor wants to go next
    route: Optional[str]

class Route(BaseModel):
    next: Literal["research", "code", "execute", "critic", "final"] = Field(
        ..., description="The next node: research | code | execute | critic | final"
    )
    reason: str


# --------------------------- Agent node factory ---------------------------

def make_agent(name: str, system_prompt: str, tools):
    llm = ChatOpenAI(model="gpt-4o", temperature=0).bind_tools(tools)
    sysmsg = SystemMessage(content=system_prompt)

    def node(state: GraphState):
        msgs = [sysmsg, *state["messages"]]
        res = llm.invoke(msgs)
        return {"messages": [res]}

    node.__name__ = f"{name}_node"
    return node


# --------------------------- Supervisor (router) ---------------------------

router_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def supervisor(state: GraphState):
    instr = SystemMessage(content=(
        "You are the supervisor. Read the conversation and pick the next specialist:\n"
        "- research (for fact-finding/search)\n"
        "- code (for authoring/refactoring files)\n"
        "- execute (to run tools/code/tests)\n"
        "- critic (to review and suggest fixes)\n"
        "- final (if the user likely has their answer)\n"
        "Return JSON with fields: next, reason."
    ))
    r: Route = router_llm.with_structured_output(Route).invoke([instr, *state["messages"]])
    decision = AIMessage(content=f"[route -> {r.next}] {r.reason}")
    return {"messages": [decision], "route": r.next}


# --------------------------- Role prompts ---------------------------

researcher = make_agent(
    "research",
    "You are Researcher. Find accurate facts and cite sources succinctly. "
    "Use the search_web tool when needed. Return crisp notes.",
    [search_web],
)

coder = make_agent(
    "code",
    "You are Coder. Produce clean, runnable code with inline comments. "
    "Use write_file to save artifacts and read_file to inspect context.",
    [read_file, write_file],
)

executor = make_agent(
    "execute",
    "You are Executor. Run minimal Python checks or transforms using python_eval. "
    "Keep outputs short and useful.",
    [python_eval],
)

critic = make_agent(
    "critic",
    "You are Critic. Review the last assistant response for safety, correctness, clarity, and completeness. "
    "Suggest specific, minimal fixes; if everything looks good, reply 'LGTM'.",
    [],
)


# --------------------------- Build the LangGraph ---------------------------

graph = StateGraph(GraphState)

graph.add_node("supervisor", supervisor)
graph.add_node("research", researcher)
graph.add_node("code", coder)
graph.add_node("execute", executor)
graph.add_node("critic", critic)

# One shared ToolNode for all tool calls
graph.add_node("tools", ToolNode(ALL_TOOLS))

# If an agent requested tools, go to tools; otherwise back to supervisor
for node in ["research", "code", "execute"]:
    graph.add_conditional_edges(node, tools_condition, {
        "tools": "tools",
        "end": "supervisor",
    })

# After tools run, return to supervisor
graph.add_edge("tools", "supervisor")

# Critic: if it said LGTM, let supervisor decide next; otherwise bounce to code for fixes
def critic_router(state: GraphState):
    last = (state["messages"][-1].content or "").lower()
    return "supervisor" if "lgtm" in last else "code"

graph.add_conditional_edges("critic", critic_router, {
    "supervisor": "supervisor",
    "code": "code",
})

# Supervisor routes to the chosen node or ends
graph.add_conditional_edges("supervisor", lambda s: s["route"], {
    "research": "research",
    "code": "code",
    "execute": "execute",
    "critic": "critic",
    "final": END,
})

graph.set_entry_point("supervisor")
app = graph.compile()


# --------------------------- Example usage ---------------------------

if __name__ == "__main__":
    # Optional: add a checkpointer if you want resumability
    # from langgraph.checkpoint.memory import MemorySaver
    # app = graph.compile(checkpointer=MemorySaver())

    # Threaded runs (persist state per user/thread id)
    config = {"configurable": {"thread_id": "demo-thread-1"}}

    user_msg = "LangGraph flow with tool functions so it slots straight into a multi-agent stack. " \
               "Generate boilerplate and explain where to plug tools."
    inputs = {"messages": [HumanMessage(content=user_msg)]}

    # Stream node-by-node updates (great for logs/telemetry)
    for update in app.stream(inputs, config=config, stream_mode="updates"):
        for node, state in update.items():
            print(f"\n[{node}]")
            print(state["messages"][-1].content[:600])

    # Final state when done
    final_state = app.invoke(inputs, config=config)
    print("\n--- FINAL ---")
    print(final_state["messages"][-1].content)
