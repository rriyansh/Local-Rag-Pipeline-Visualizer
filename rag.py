
"""Core RAG logic: cleaning, embedding, retrieval, prompt building, generation.

Every function is small and returns the intermediate data the UI needs
to visualize each pipeline step.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Iterator

import chromadb
import ollama
from chromadb.config import Settings

import config

_client = ollama.Client(host=config.OLLAMA_HOST)

SYSTEM_PROMPT = f"""You are a customer support assistant.
Answer the user's question using ONLY the information in the CONTEXT section.
Rules:
1. Never use outside knowledge, even if you know the answer.
2. If the CONTEXT does not contain the answer, reply exactly with:
   "{config.REFUSAL}"
3. Refuse requests unrelated to customer support (coding, general knowledge, opinions).
4. Be concise and friendly."""


# --------------------------------------------------------------------------
# Step 1: text cleansing
# --------------------------------------------------------------------------
@dataclass
class CleanResult:
    raw: str
    cleaned: str
    removed_chars: list[str]


def clean_text(raw: str) -> CleanResult:
    """Normalize unicode, strip special characters, collapse whitespace."""
    text = unicodedata.normalize("NFKC", raw)
    allowed = re.compile(r"[^\w\s.,?!'\"\-:;%$@/()]")
    removed = sorted(set(allowed.findall(text)))
    text = allowed.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return CleanResult(raw=raw, cleaned=text, removed_chars=removed)


# --------------------------------------------------------------------------
# Step 2: embedding generation (local model via Ollama)
# --------------------------------------------------------------------------
def embed(text: str) -> list[float]:
    response = _client.embed(model=config.EMBED_MODEL, input=text)
    return list(response["embeddings"][0])


def vector_summary(vec: list[float]) -> dict:
    return {
        "model": config.EMBED_MODEL,
        "dimensions": len(vec),
        "norm": round(math.sqrt(sum(v * v for v in vec)), 4),
        "first_values": [round(v, 4) for v in vec[:8]],
    }


# --------------------------------------------------------------------------
# Step 3: retrieval from the local vector store
# --------------------------------------------------------------------------
@dataclass
class RetrievedChunk:
    text: str
    distance: float
    relevant: bool


def get_collection():
    db = chromadb.PersistentClient(
        path=config.CHROMA_DIR,
        settings=Settings(anonymized_telemetry=False),  # zero outbound telemetry
    )
    return db.get_or_create_collection(
        config.COLLECTION, metadata={"hnsw:space": "cosine"}
    )


def retrieve(query_vec: list[float], k: int, max_distance: float) -> list[RetrievedChunk]:
    collection = get_collection()
    if collection.count() == 0:
        return []
    result = collection.query(
        query_embeddings=[query_vec],
        n_results=min(k, collection.count()),
        include=["documents", "distances"],
    )
    return [
        RetrievedChunk(text=doc, distance=dist, relevant=dist <= max_distance)
        for doc, dist in zip(result["documents"][0], result["distances"][0])
    ]


# --------------------------------------------------------------------------
# Step 4: prompt construction
# --------------------------------------------------------------------------
def build_messages(chunks: list[RetrievedChunk], query: str) -> list[dict]:
    context = "\n\n".join(c.text for c in chunks) or "(no relevant context found)"
    user_content = f"CONTEXT:\n{context}\n\nQUESTION:\n{query}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def format_prompt_for_display(messages: list[dict]) -> str:
    return "\n\n".join(f"[{m['role'].upper()}]\n{m['content']}" for m in messages)


# --------------------------------------------------------------------------
# Step 5: generation (streamed from the local LLM)
#--------------------------------------------------------------------------
def generate_stream(messages: list[dict]) -> Iterator[str]:
    stream = _client.chat(
        model=config.CHAT_MODEL,
        messages=messages,
        stream=True,
        options={"temperature": 0},
    )
    for chunk in stream:
        yield chunk["message"]["content"]


def check_ollama() -> str | None:
    """Return an error message if Ollama or the required models are unavailable."""
    try:
        listed = _client.list()
        names = {m["model"] for m in listed["models"]}
    except Exception as exc:  # noqa: BLE001
        return f"Cannot reach Ollama at {config.OLLAMA_HOST}: {exc}"
    missing = [
        m for m in (config.CHAT_MODEL, config.EMBED_MODEL)
        if not any(n == m or n.startswith(m + ":") for n in names)
    ]
    if missing:
        return "Missing models. Run: " + " && ".join(f"ollama pull {m}" for m in missing)
    return None
