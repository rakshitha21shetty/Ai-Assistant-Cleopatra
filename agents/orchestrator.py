"""
Orchestrator: applies guardrails, then routes the message to the agent that
matches the option the user picked on the main menu (a/b/c/d).
"""
from config import get_llm
from agents.guardrails import check_guardrails
from agents.supermarket_agent import handle_supermarket_message
from agents.reminder_agent import handle_reminder_message
from agents.weather_agent import handle_weather_message
from agents.qa_agent import handle_qa_message

_LLM = None


def get_shared_llm():
    global _LLM
    if _LLM is None:
        _LLM = get_llm()
    return _LLM


AGENT_HANDLERS = {
    "supermarket": handle_supermarket_message,
    "reminder": handle_reminder_message,
    "weather": handle_weather_message,
    "qa": handle_qa_message,
}


def route_message(session_id: str, agent: str, user_text: str) -> dict:
    """Returns {"reply": str, "blocked": bool}"""
    llm = get_shared_llm()

    is_safe, refusal = check_guardrails(user_text, llm=llm)
    if not is_safe:
        return {"reply": refusal, "blocked": True}

    handler = AGENT_HANDLERS.get(agent)
    if handler is None:
        return {"reply": f"Unknown agent '{agent}'.", "blocked": False}

    try:
        reply = handler(session_id, llm, user_text)
    except Exception as e:
        reply = f"Something went wrong in the {agent} agent: {e}"

    return {"reply": reply, "blocked": False}
