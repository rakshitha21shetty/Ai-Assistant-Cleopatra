"""
Shared helper to build a LangGraph "react agent" (LLM + tools, LLM decides
which tool to call based on the user's message) and run it with per-session
conversation memory.
"""
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from agents import memory


def _content_to_text(content) -> str:
    """Normalizes an AIMessage.content into plain text.

    Some providers (e.g. Gemini, after a tool call) return content as a list
    of content blocks like [{"type": "text", "text": "..."}] instead of a
    plain string.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(block["text"])
        return "".join(parts)
    return str(content)


def run_agent(session_id: str, agent_name: str, llm, tools, system_prompt: str, user_text: str) -> str:
    agent = create_react_agent(llm, tools)

    history = memory.get_history(session_id, agent_name)
    messages = [SystemMessage(content=system_prompt)]
    for turn in history:
        if turn["role"] == "user":
            messages.append(HumanMessage(content=turn["content"]))
        else:
            messages.append(AIMessage(content=turn["content"]))
    messages.append(HumanMessage(content=user_text))

    result = agent.invoke({"messages": messages})
    final_message = result["messages"][-1]
    reply = _content_to_text(final_message.content)

    memory.add_message(session_id, agent_name, "user", user_text)
    memory.add_message(session_id, agent_name, "assistant", reply)
    return reply
