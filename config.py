import math
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _flag(name, default=False):
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _number(name, default, cast, *, minimum, maximum=None):
    raw = os.getenv(name)
    if raw is None:
        return default
    contract = f"between {minimum} and {maximum}" if maximum is not None else f"at least {minimum}"
    try:
        parsed = cast(raw)
        valid = math.isfinite(parsed) and parsed >= minimum
    except (ValueError, OverflowError):
        valid = False
    if not valid or (maximum is not None and parsed > maximum):
        kind = "an integer" if cast is int else "a finite number"
        raise ValueError(f"{name} must be {kind} {contract}.")
    return parsed


OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
ALLOW_REMOTE_OLLAMA = _flag("ALLOW_REMOTE_OLLAMA")
OLLAMA_TIMEOUT = _number("OLLAMA_TIMEOUT", 120.0, float, minimum=0.001)

CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")

DATA_FILE = Path(os.getenv("DATA_FILE", BASE_DIR / "data" / "faq.txt"))
CHROMA_DIR = os.getenv("CHROMA_DIR", str(BASE_DIR / "chroma_db"))
COLLECTION = os.getenv("COLLECTION", "support_faqs_v2")

TOP_K = _number("TOP_K", 3, int, minimum=1, maximum=5)
MAX_DISTANCE = _number("MAX_DISTANCE", 0.5, float, minimum=0.1, maximum=1.0)

MAX_QUERY_CHARS = 500
MIN_SECONDS_BETWEEN_QUERIES = 2
MAX_QUERIES_PER_MINUTE = 12
MAX_NEW_TOKENS = 400
NO_ANSWER_MARKER = "NO_ANSWER"
