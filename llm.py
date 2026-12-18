from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import ollama

import config
import security

_client = None


@dataclass
class HealthStatus:
    ok: bool
    code: str = "ok"
    detail: str = ""


@dataclass
class EmbeddingResult:
    vector: list
    prompt_tokens: int | None
    millis: float


@dataclass
class BatchEmbedding:
    vectors: list
    prompt_tokens: int | None
    millis: float


@dataclass
class GenerationRecord:
    pieces: list = field(default_factory=list)
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    total_seconds: float | None = None
    eval_seconds: float | None = None

    @property
    def tokens_per_second(self):
        if self.output_tokens and self.eval_seconds:
            return self.output_tokens / self.eval_seconds
        return None


def client():
    global _client
    if security.check_host(config.OLLAMA_HOST):
        raise RuntimeError("Remote Ollama hosts are disabled.")
    if _client is None:
        _client = ollama.Client(host=config.OLLAMA_HOST, timeout=config.OLLAMA_TIMEOUT)
    return _client


def health_check():
    if security.check_host(config.OLLAMA_HOST):
        return HealthStatus(False, "host", config.OLLAMA_HOST)
    try:
        installed = {model.model for model in client().list().models}
    except Exception as exc:
        return HealthStatus(False, "unreachable", str(exc))
    missing = [
        name
        for name in (config.CHAT_MODEL, config.EMBED_MODEL)
        if not any(found == name or found.startswith(name + ":") for found in installed if found)
    ]
    if missing:
        return HealthStatus(False, "missing", " && ".join(f"ollama pull {name}" for name in missing))
    return HealthStatus(True)


def _validated_embeddings(response, expected, dimension=None):
    raw = getattr(response, "embeddings", None)
    if not isinstance(raw, (list, tuple)) or len(raw) != expected:
        raise ValueError("Ollama returned an unexpected number of embeddings.")
    vectors = []
    for row in raw:
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError("Ollama returned an empty or invalid embedding.")
        if dimension is None:
            dimension = len(row)
        if len(row) != dimension:
            raise ValueError("Ollama returned inconsistent embedding dimensions.")
        try:
            valid = all(
                type(value) in (int, float) and math.isfinite(value)
                for value in row
            )
        except OverflowError:
            valid = False
        if not valid or not any(row):
            raise ValueError("Ollama returned a non-finite, non-numeric, or zero embedding.")
        vectors.append(list(row))
    return vectors, dimension


def embed(text):
    started = time.perf_counter()
    response = client().embed(model=config.EMBED_MODEL, input=text)
    millis = (time.perf_counter() - started) * 1000
    vectors, _ = _validated_embeddings(response, 1)
    return EmbeddingResult(
        vector=vectors[0],
        prompt_tokens=getattr(response, "prompt_eval_count", None),
        millis=millis,
    )


def embed_batch(texts, size=16):
    started = time.perf_counter()
    vectors = []
    total_tokens = 0
    counted = bool(texts)
    dimension = None
    for start in range(0, len(texts), size):
        inputs = texts[start : start + size]
        response = client().embed(model=config.EMBED_MODEL, input=inputs)
        batch, dimension = _validated_embeddings(response, len(inputs), dimension)
        vectors.extend(batch)
        count = getattr(response, "prompt_eval_count", None)
        if type(count) is int and count >= 0:
            total_tokens += count
        else:
            counted = False
    millis = (time.perf_counter() - started) * 1000
    return BatchEmbedding(
        vectors=vectors,
        prompt_tokens=total_tokens if counted else None,
        millis=millis,
    )


def stream_chat(messages, record):
    stream = client().chat(
        model=config.CHAT_MODEL,
        messages=messages,
        stream=True,
        options={"temperature": 0, "num_predict": config.MAX_NEW_TOKENS},
    )
    try:
        for chunk in stream:
            piece = chunk.message.content or ""
            if piece:
                record.pieces.append(piece)
                yield piece
            if chunk.done:
                record.prompt_tokens = chunk.prompt_eval_count
                record.output_tokens = chunk.eval_count
                record.total_seconds = (chunk.total_duration or 0) / 1e9 or None
                record.eval_seconds = (chunk.eval_duration or 0) / 1e9 or None
                return
        raise RuntimeError("Ollama ended the chat stream before the final done chunk.")
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            close()
