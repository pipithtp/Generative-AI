import json
import operator
import os
import sys
from pathlib import Path
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.tools import TOOL_FUNCTIONS, TOOL_SCHEMAS

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")

SYSTEM_PROMPT = """You are an autonomous AI agent with access to tools: calculator, python_repl, web_search, get_datetime, and save_note.
Use tools whenever they will improve accuracy:
- calculator: for any math
- python_repl: for complex data processing or code generation
- web_search: for current events or facts you are uncertain about
- get_datetime: when the current time is needed
- save_note: to record important findings mid-task
Think step by step. Always verify numerical results with the calculator. When done, give a clear, complete final answer."""

MAX_ITERATIONS = 15


class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    iteration: int
    session_id: str


def make_agent(model: str = "qwen2.5:3b") -> tuple:
    """Build and compile the LangGraph ReAct agent backed by local Ollama."""
    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key=os.getenv("OPENAI_API_KEY", "ollama"))

    def llm_node(state: AgentState) -> dict:
        api_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + state["messages"]
        response = client.chat.completions.create(
            model=model,
            messages=api_messages,
            tools=TOOL_SCHEMAS,
            temperature=0.2,
        )
        msg = response.choices[0].message
        assistant_msg: dict = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
        return {
            "messages": [assistant_msg],
            "iteration": state["iteration"] + 1,
        }

    def tool_node(state: AgentState) -> dict:
        last_msg = state["messages"][-1]
        tool_calls = last_msg.get("tool_calls", [])
        tool_messages = []
        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            raw_args = tc["function"]["arguments"]
            fn_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            if fn_name == "save_note":
                fn_args["session_id"] = state.get("session_id", "default")
            fn = TOOL_FUNCTIONS.get(fn_name)
            try:
                result = fn(**fn_args) if fn else f"Unknown tool: {fn_name}"
            except Exception as e:
                result = f"Tool error: {e}"
            tool_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": fn_name,
                    "content": str(result),
                }
            )
        return {"messages": tool_messages}

    def route(state: AgentState) -> str:
        if state["iteration"] >= MAX_ITERATIONS:
            return END
        last = state["messages"][-1]
        if last.get("tool_calls"):
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("llm", llm_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "llm")

    checkpointer = MemorySaver()
    app = graph.compile(checkpointer=checkpointer)
    return app, checkpointer


def extract_final_answer(messages: list[dict]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "assistant" and not msg.get("tool_calls"):
            content = msg.get("content", "")
            if content:
                return content
    return "No final answer produced."


def extract_tool_calls(messages: list[dict]) -> list[dict]:
    calls = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            calls.append({"tool": fn.get("name", "unknown"), "input": parsed_args})
    return calls


if __name__ == "__main__":
    print("=== Test 4: backend/agent.py (LangGraph ReAct Loop with Ollama) ===")
    agent_app, _ = make_agent()
    cfg = {"configurable": {"thread_id": "test_agent_cli"}}
    init = {
        "messages": [{"role": "user", "content": "What is 15% of 47,832? Use the calculator tool."}],
        "iteration": 0,
        "session_id": "test_agent_cli",
    }
    res = agent_app.invoke(init, config=cfg)
    print("Iterations :", res["iteration"])
    print("Tool Calls :", extract_tool_calls(res["messages"]))
    print("Final Ans  :", extract_final_answer(res["messages"]))
