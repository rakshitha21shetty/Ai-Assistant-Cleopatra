"""
Central configuration + LLM factory.
Reads the .env file and builds a LangChain chat model from either
OpenRouter (free models) or Google Gemini (free tier) - whichever
the user picked with LLM_PROVIDER.
"""
import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CREDENTIALS_DIR = os.path.join(BASE_DIR, "credentials")
VECTOR_STORE_DIR = os.path.join(BASE_DIR, "vector_store")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()

# Optional LangSmith tracing (free tier) - only turns on if the user sets it.
if os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true":
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "cleopatra-assistant")
    if os.getenv("LANGCHAIN_API_KEY"):
        os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")


def get_llm(temperature: float = 0.2):
    """Returns a LangChain chat model using whichever free provider is configured."""
    if LLM_PROVIDER == "openrouter":
        from langchain_openai import ChatOpenAI

        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is missing in your .env file")
        model = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free")
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=temperature,
            timeout=20,
            max_retries=2,
            default_headers={
                # OpenRouter asks for these for free-tier usage/rate-limit tracking
                "HTTP-Referer": "http://localhost:5000",
                "X-Title": "Cleopatra Assistant",
            },
        )

    elif LLM_PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY is missing in your .env file")
        model = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=temperature,
            timeout=20,
            max_retries=2,
        )

    else:
        raise RuntimeError(f"Unknown LLM_PROVIDER '{LLM_PROVIDER}'. Use 'openrouter' or 'gemini'.")
