"""Load FAQs from data/faqs.txt, clean, embed locally, and store in ChromaDB."""

import chromadb
from chromadb.config import Settings

import config
import rag


def load_chunks(path: str) -> list[str]:
    """Each FAQ is a block separated by a blank line (one chunk per FAQ)."""
    with open(path, encoding="utf-8") as f:
        blocks = [b.strip() for b in f.read().split("\n\n")]
    return [b for b in blocks if b]


def run() -> int:
    chunks = load_chunks(config.DATA_FILE)

    db = chromadb.PersistentClient(
        path=config.CHROMA_DIR, settings=Settings(anonymized_telemetry=False)
    )
    try:
        db.delete_collection(config.COLLECTION)  # start fresh for idempotent re-runs
    except Exception:  # noqa: BLE001
        pass
    collection = db.create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})

    cleaned = [rag.clean_text(c).cleaned for c in chunks]
    embeddings = [rag.embed(text) for text in cleaned]

    collection.add(
        ids=[f"faq-{i}" for i in range(len(cleaned))],
        documents=cleaned,
        embeddings=embeddings,
    )
    return len(cleaned)


if __name__ == "__main__":
    error = rag.check_ollama()
    if error:
        raise SystemExit(error)
    print(f"Ingested {run()} FAQ chunks into '{config.CHROMA_DIR}'.")"""Load FAQs from data/faqs.txt, clean, embed locally, and store in ChromaDB."""

import chromadb
from chromadb.config import Settings

import config
import rag


def load_chunks(path: str) -> list[str]:
    """Each FAQ is a block separated by a blank line (one chunk per FAQ)."""
    with open(path, encoding="utf-8") as f:
        blocks = [b.strip() for b in f.read().split("\n\n")]
    return [b for b in blocks if b]


def run() -> int:
    chunks = load_chunks(config.DATA_FILE)

    db = chromadb.PersistentClient(
        path=config.CHROMA_DIR, settings=Settings(anonymized_telemetry=False)
    )
    try:
        db.delete_collection(config.COLLECTION)  # start fresh for idempotent re-runs
    except Exception:  # noqa: BLE001
        pass
    collection = db.create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})

    cleaned = [rag.clean_text(c).cleaned for c in chunks]
    embeddings = [rag.embed(text) for text in cleaned]

    collection.add(
        ids=[f"faq-{i}" for i in range(len(cleaned))],
        documents=cleaned,
        embeddings=embeddings,
    )
    return len(cleaned)


if __name__ == "__main__":
    error = rag.check_ollama()
    if error:
        raise SystemExit(error)
    print(f"Ingested {run()} FAQ chunks into '{config.CHROMA_DIR}'.")
