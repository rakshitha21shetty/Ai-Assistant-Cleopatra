import re
import datetime as dt
from agents.agent_factory import run_agent
from tools.supermarket_tools import make_supermarket_tools
from tools.calendar_tools import add_calendar_event
from agents import memory

SYSTEM_PROMPT = """You are the Supermarket Agent for a grocery delivery app.
You have tools to search the menu, add items to a cart, view the cart,
calculate the total price, and place the order. Decide which tool(s) to call
based on what the user says. A few rules:
- If the user names a product, use search_menu or add_to_cart as appropriate.
- If the user asks what's in their cart or the total, use view_cart / calculate_price.
- Only call place_order once the user has clearly given a delivery address.
  If they say "place order" / "checkout" but have NOT given an address yet,
  ask them for their delivery address first instead of calling any tool.
- Keep replies short and friendly.
"""


def handle_supermarket_message(session_id: str, llm, user_text: str) -> str:
    tools = make_supermarket_tools(session_id)
    reply = run_agent(session_id, "supermarket", llm, tools, SYSTEM_PROMPT, user_text)

    if "ORDER_PLACED" in reply:
        # Parse our tool's structured marker out and turn it into a friendly message
        # plus a Google Calendar reminder for the delivery.
        match = re.search(r"address=(.*?) \| total=(\$[\d.]+) \| items=(.*)", reply)
        address = match.group(1) if match else "your address"
        total = match.group(2) if match else ""
        items = match.group(3) if match else ""

        delivery_time = dt.datetime.now() + dt.timedelta(minutes=30)
        calendar_result = add_calendar_event(
            summary="Supermarket delivery arriving",
            start_dt=delivery_time,
            duration_minutes=15,
            description=f"Order: {items} | Total: {total} | Deliver to: {address}",
        )

        reply = (
            f"Your order has been placed! Items: {items}. Total: {total}.\n"
            f"It will be delivered to {address} in 30 minutes.\n"
            f"{calendar_result}"
        )
        # overwrite the last stored assistant message with the friendly version
        hist = memory.get_history(session_id, "supermarket")
        if hist and hist[-1]["role"] == "assistant":
            hist[-1]["content"] = reply

    return reply
