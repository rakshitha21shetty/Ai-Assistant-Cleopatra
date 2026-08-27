"""
Weather lookup using Open-Meteo - a completely free, no-API-key weather API.
Two-step: geocode the place name to lat/lon, then fetch current weather.
This module has a plain function (used by the MCP server) and a LangChain
@tool wrapper (used when NOT going through MCP).
"""
import requests
from langchain_core.tools import tool

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
    80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with heavy hail",
}


def get_weather_for_place(place: str) -> str:
    """Looks up current weather for a place name. Returns a human-readable string."""
    try:
        geo_resp = requests.get(GEOCODE_URL, params={"name": place, "count": 1}, timeout=10)
        geo_resp.raise_for_status()
        results = geo_resp.json().get("results")
        if not results:
            return f"Sorry, I couldn't find a place called '{place}'."

        loc = results[0]
        lat, lon = loc["latitude"], loc["longitude"]
        place_label = f"{loc.get('name')}, {loc.get('country', '')}".strip(", ")

        weather_resp = requests.get(
            WEATHER_URL,
            params={"latitude": lat, "longitude": lon, "current_weather": True},
            timeout=10,
        )
        weather_resp.raise_for_status()
        current = weather_resp.json().get("current_weather", {})

        temp = current.get("temperature")
        wind = current.get("windspeed")
        code = current.get("weathercode")
        condition = WEATHER_CODES.get(code, "Unknown conditions")

        return (
            f"Weather in {place_label}: {condition}, {temp}°C, "
            f"wind speed {wind} km/h."
        )
    except requests.RequestException as e:
        return f"Could not fetch weather right now ({e})."


def make_weather_tools():
    @tool
    def get_weather(place: str) -> str:
        """Get the current weather for a named place (city, region, or country)."""
        return get_weather_for_place(place)

    return [get_weather]
