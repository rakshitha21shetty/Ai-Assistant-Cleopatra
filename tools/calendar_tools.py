"""
Google Calendar integration.

Uses OAuth2 "installed app" flow (free, personal Google account - no billing
needed). The first time you add a reminder, a browser window opens asking you
to log in and approve access; after that a token.json is cached and reused.

See README.md -> "Google Calendar API setup" for step-by-step instructions on
getting credentials.json from Google Cloud Console.
"""
import os
import datetime as dt
from langchain_core.tools import tool
from config import CREDENTIALS_DIR

SCOPES = ["https://www.googleapis.com/auth/calendar.events"]
CREDENTIALS_FILE = os.path.join(CREDENTIALS_DIR, "credentials.json")
TOKEN_FILE = os.path.join(CREDENTIALS_DIR, "token.json")


def _get_calendar_service():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    creds = None
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not os.path.exists(CREDENTIALS_FILE):
                raise RuntimeError(
                    "Missing credentials/credentials.json. Follow the Google Calendar "
                    "setup steps in README.md first."
                )
            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)
        with open(TOKEN_FILE, "w") as f:
            f.write(creds.to_json())

    return build("calendar", "v3", credentials=creds)


def _as_local(naive_dt: dt.datetime) -> dt.datetime:
    """Attaches this machine's local UTC offset to a naive datetime, so the
    time is interpreted as local wall-clock time instead of UTC."""
    if naive_dt.tzinfo is not None:
        return naive_dt
    local_offset = dt.datetime.now().astimezone().tzinfo
    return naive_dt.replace(tzinfo=local_offset)


def add_calendar_event(summary: str, start_dt: dt.datetime, duration_minutes: int = 30,
                        description: str = "") -> str:
    """Creates an event on the user's primary Google Calendar. Returns a status string."""
    try:
        service = _get_calendar_service()
        start_dt = _as_local(start_dt)
        end_dt = start_dt + dt.timedelta(minutes=duration_minutes)
        event = {
            "summary": summary,
            "description": description,
            "start": {"dateTime": start_dt.isoformat()},
            "end": {"dateTime": end_dt.isoformat()},
            "reminders": {"useDefault": True},
        }
        created = service.events().insert(calendarId="primary", body=event).execute()
        return f"Calendar event created: {created.get('htmlLink')}"
    except Exception as e:
        return f"Could not create calendar event ({e}). Is credentials/credentials.json set up?"


def make_reminder_tools():
    @tool
    def add_reminder(title: str, when_iso: str, duration_minutes: int = 30) -> str:
        """Add a reminder/event to the user's Google Calendar.
        title: the reminder name.
        when_iso: an ISO-8601 datetime string, e.g. '2026-08-28T15:30:00'.
        duration_minutes: how long the event should block (default 30)."""
        try:
            start_dt = dt.datetime.fromisoformat(when_iso)
        except ValueError:
            return f"Could not understand the date/time '{when_iso}'. Please use YYYY-MM-DDTHH:MM format."
        return add_calendar_event(title, start_dt, duration_minutes)

    return [add_reminder]
