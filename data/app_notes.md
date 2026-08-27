# AI Agent App - Internal Notes

## Overview
This application demonstrates a multi-agent assistant built with LangChain
and LangGraph. It exposes four agents behind a single Flask API:

1. **Supermarket Agent** - search menu, manage cart, calculate price, place order.
2. **Reminder Agent** - adds events to Google Calendar.
3. **Weather Agent** - fetches live weather via the free Open-Meteo API, and
   is exposed through an MCP (Model Context Protocol) server.
4. **Q&A Agent** - retrieval-augmented generation over local documents, with
   a Wikipedia/DuckDuckGo web-search fallback.

## Guardrails
All incoming user messages pass through a two-layer guardrail:
- a fast regex/keyword blocklist for clearly unsafe topics (weapons,
  malware, self-harm, illegal drugs), and
- an LLM-based safety classifier as a second check.

If either layer flags a message as unsafe, the app refuses to process it and
shows a polite refusal message instead of forwarding it to any agent.

## Delivery promise
Every supermarket order is promised for delivery within **30 minutes**, and
a Google Calendar reminder is automatically created for that delivery time.

## Supported free LLM providers
- OpenRouter free-tier models (any model id ending in `:free`)
- Google Gemini free tier (`gemini-1.5-flash`)
