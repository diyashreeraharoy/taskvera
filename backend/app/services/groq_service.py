import os
import logging
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
BACKEND_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = BACKEND_DIR / ".env"
load_dotenv(dotenv_path=ENV_FILE)
logger = logging.getLogger(__name__)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_MESSAGE_LENGTH = 12000
if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY is missing. Check your backend .env file."
    )
client = Groq(
    api_key=GROQ_API_KEY,
    timeout=30.0,
    max_retries=1
)
class GroqServiceError(Exception):
    """Safe error raised when the AI service cannot complete a request."""
    pass
def ask_groq(message: str) -> str:
    if not isinstance(message, str) or not message.strip():
        raise ValueError("AI message cannot be empty.")
    if len(message) > MAX_MESSAGE_LENGTH:
        raise ValueError("AI message is too long.")
    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": message
                }
            ]
        )
        content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise GroqServiceError(
                "The AI service returned an empty response."
            )
        return content.strip()
    except GroqServiceError:
        raise
    except Exception as exc:
        logger.error(
            "Groq request failed: %s",
            type(exc).__name__
        )
        raise GroqServiceError(
            "The AI service is temporarily unavailable. Please try again."
        ) from None