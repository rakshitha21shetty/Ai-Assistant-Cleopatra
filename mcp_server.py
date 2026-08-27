"""
A minimal MCP (Model Context Protocol) server that exposes the weather
lookup as an MCP tool over stdio. The Flask app's weather agent connects to
this as an MCP *client* (see agents/weather_agent.py), which is the pattern
the task asked for ("implement MCP server use").

You normally do NOT run this file directly - the weather agent spawns it
automatically as a subprocess via langchain-mcp-adapters' stdio client.
You *can* run it standalone to test it with any MCP client/inspector:

    python mcp_server.py
"""
from mcp.server.fastmcp import FastMCP
from tools.weather_tools import get_weather_for_place

mcp = FastMCP("weather-server")


@mcp.tool()
def get_weather(place: str) -> str:
    """Get the current weather for a named place (city, region, or country)."""
    return get_weather_for_place(place)


if __name__ == "__main__":
    mcp.run(transport="stdio")
