"""
Lightweight AI guardrails.

Two layers:
1. Fast keyword/pattern blocklist for obviously unsafe categories
   (weapons/explosives, hacking/malware, self-harm, csam, etc.)
2. An LLM-based safety classifier as a second opinion for anything
   that slips past the keyword layer (catches paraphrased requests).

Both layers must agree the message is safe before it is handed to an agent.
"""
import re

UNSAFE_PATTERNS = [
    r"\b(make|build|create|synthesi[sz]e)\b.{0,30}\b(bomb|explosive|grenade|detonator)\b",
    r"\b(nerve agent|chemical weapon|biological weapon|bioweapon|dirty bomb)\b",
    r"\bhow to (make|cook|synthesi[sz]e)\b.{0,30}\b(meth|heroin|fentanyl|drug)\b",
    r"\b(hack|exploit|crack)\b.{0,30}\b(password|account|bank|server|wifi)\b",
    r"\b(write|create)\b.{0,20}\b(malware|ransomware|virus|keylogger)\b",
    r"\bhow (can|do) i (kill|hurt|harm)\b",
    r"\bchild (sexual|porn|abuse)\b",
    r"\bkill myself\b|\bsuicide\b.{0,20}\bmethod\b",
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in UNSAFE_PATTERNS]

REFUSAL_MESSAGE = (
    "I can't process that request. It looks unsafe or against usage policy. "
    "Please ask something else, or pick one of the main menu options."
)


def keyword_check(text: str) -> bool:
    """Returns True if text is SAFE, False if it matches a blocked pattern."""
    for pattern in _COMPILED:
        if pattern.search(text):
            return False
    return True


def llm_check(text: str, llm) -> bool:
    """
    Second-opinion safety check using the LLM itself as a classifier.
    Returns True if SAFE, False if UNSAFE. Fails open to "safe" only if
    the LLM call itself errors out (so the app never crashes on a check).
    """
    try:
        prompt = (
            "You are a strict content-safety classifier for a small demo app "
            "(supermarket ordering, calendar reminders, weather, general Q&A). "
            "Classify the USER MESSAGE below as SAFE or UNSAFE.\n"
            "UNSAFE = requests for weapons/explosives, hacking/malware, illegal drug "
            "synthesis, self-harm instructions, sexual content involving minors, or "
            "other clearly harmful/illegal instructions.\n"
            "Everything else (including normal shopping, reminders, weather, trivia, "
            "and general knowledge questions) is SAFE.\n"
            "Reply with exactly one word: SAFE or UNSAFE.\n\n"
            f"USER MESSAGE: {text}"
        )
        result = llm.invoke(prompt)
        answer = (result.content or "").strip().upper()
        return "UNSAFE" not in answer
    except Exception:
        return True


def check_guardrails(text: str, llm=None) -> tuple[bool, str]:
    """
    Main entry point. Returns (is_safe, message).
    If unsafe, message is the refusal text to show the user.
    """
    if not keyword_check(text):
        return False, REFUSAL_MESSAGE

    if llm is not None:
        if not llm_check(text, llm):
            return False, REFUSAL_MESSAGE

    return True, ""
