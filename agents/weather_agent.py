"""
Weather Agent - demonstrates the MCP (Model Context Protocol) pattern.
It spawns mcp_server.py as a subprocess over stdio and uses its `get_weather`
tool through langchain-mcp-adapters, wrapped in the same LangGraph react-agent
pattern as the other agents. Falls back to the plain LangChain tool (no MCP)
if the MCP subprocess can't start, so the app still works either way.
"""
import os
import asyncio
from agents.agent_factory import run_agent
from tools.weather_tools import make_weather_tools

SYSTEM_PROMPT = """You are the Weather Agent. Ask the user which place in the
world they want the weather for if they haven't said, then call the
get_weather tool with that place name. Report the result in a friendly way.
"""

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_CACHED_TOOLS = None  # fetched once per process, not per message (see _get_tools)


async def _get_mcp_tools():
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient(
        {
            "weather": {
                "command": "python",
                "args": [os.path.join(BASE_DIR, "mcp_server.py")],
                "transport": "stdio",
            }
        }
    )
    return await client.get_tools()


def _get_tools():
    """Fetching MCP tools spawns a subprocess and does a protocol handshake,
    which is too slow to repeat on every chat message. Each returned tool
    manages its own short-lived session per actual call, so the tool list
    itself is safe to fetch once and reuse for the life of the process."""
    global _CACHED_TOOLS
    if _CACHED_TOOLS is not None:
        return _CACHED_TOOLS

    try:
        tools = asyncio.run(_get_mcp_tools())
        if not tools:
            raise RuntimeError("MCP server returned no tools")
    except Exception as e:
        print(f"[weather_agent] MCP unavailable ({e}), falling back to direct tool.")
        tools = make_weather_tools()

    _CACHED_TOOLS = tools
    return _CACHED_TOOLS


def handle_weather_message(session_id: str, llm, user_text: str) -> str:
    tools = _get_tools()
    return run_agent(session_id, "weather", llm, tools, SYSTEM_PROMPT, user_text)
