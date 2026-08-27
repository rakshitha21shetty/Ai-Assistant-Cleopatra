import datetime as dt

from agents.agent_factory import run_agent
from tools.calendar_tools import make_reminder_tools

SYSTEM_PROMPT_TEMPLATE = """You are the Reminder Agent. Your job is to add reminders to
the user's Google Calendar. You need two things from the user: a reminder
title/name, and a date+time. If either is missing, ask a short follow-up
question instead of calling the tool. The current date and time, in the
user's own local timezone, is {now}. Resolve relative times ("today",
"tomorrow", "5pm", "in an hour", etc.) against that. Once you have both,
convert the time into ISO-8601 format (YYYY-MM-DDTHH:MM:SS), in the user's
local time (no timezone offset needed), and call add_reminder. Keep replies
short.
"""


def handle_reminder_message(session_id: str, llm, user_text: str) -> str:
    tools = make_reminder_tools()
    now = dt.datetime.now().strftime("%A, %Y-%m-%d %H:%M")
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(now=now)
    return run_agent(session_id, "reminder", llm, tools, system_prompt, user_text)
