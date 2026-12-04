cat > config.py << 'EOF'
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _flag(name, default=False):
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
ALLOW_REMOTE_OLLAMA = _flag("ALLOW_REMOTE_OLLAMA")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))

CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")

DATA_FILE = Path(os.getenv("DATA_FILE", BASE_DIR / "data" / "faqs.txt"))
CHROMA_DIR = os.getenv("CHROMA_DIR", str(BASE_DIR / "chroma_db"))
COLLECTION = os.getenv("COLLECTION", "support_faqs_v2")

TOP_K = int(os.getenv("TOP_K", "3"))
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "0.5"))

MAX_QUERY_CHARS = 500
MIN_SECONDS_BETWEEN_QUERIES = 2
MAX_QUERIES_PER_MINUTE = 12
MAX_NEW_TOKENS = 400
NO_ANSWER_MARKER = "NO_ANSWER"
EOF
