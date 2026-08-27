"""
Simple in-process conversation memory, keyed by session_id.

For a production app you'd back this with Redis/a database (and LangGraph's
own checkpointer can do that too), but an in-memory dict is enough for a
single-process demo app and keeps the code easy to follow.
"""
from collections import defaultdict
from typing import Dict, List

MAX_TURNS = 12  # how many past messages we keep per session/agent

# session_id -> agent_name -> list of {"role": "user"/"assistant", "content": str}
_HISTORY: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))

# session_id -> cart list (shared across the supermarket agent's tools)
_CARTS: Dict[str, List[dict]] = defaultdict(list)

# session_id -> arbitrary scratch state (e.g. "awaiting_address")
_STATE: Dict[str, dict] = defaultdict(dict)


def get_history(session_id: str, agent_name: str) -> List[dict]:
    return _HISTORY[session_id][agent_name]


def add_message(session_id: str, agent_name: str, role: str, content: str):
    hist = _HISTORY[session_id][agent_name]
    hist.append({"role": role, "content": content})
    if len(hist) > MAX_TURNS:
        del hist[0 : len(hist) - MAX_TURNS]


def clear_history(session_id: str, agent_name: str = None):
    if agent_name:
        _HISTORY[session_id][agent_name] = []
    else:
        _HISTORY[session_id] = defaultdict(list)


def get_cart(session_id: str) -> List[dict]:
    return _CARTS[session_id]


def clear_cart(session_id: str):
    _CARTS[session_id] = []


def get_state(session_id: str) -> dict:
    return _STATE[session_id]
