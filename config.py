OLLAMA_HOST = "http://localhost:11434"   # local Ollama server only
CHAT_MODEL = "llama3.2:3b"               # swap for "mistral" if you prefer
EMBED_MODEL = "nomic-embed-text"

DATA_FILE = "data/faqs.txt"
CHROMA_DIR = "chroma_db"
COLLECTION = "support_faqs"

TOP_K = 3
# Cosine distance (0 = identical). Chunks farther than this count as "not relevant".
MAX_DISTANCE = 0.55

REFUSAL = (
    "Sorry, I can only answer questions about our customer support topics, "
    "and I don't have information about that."
)
