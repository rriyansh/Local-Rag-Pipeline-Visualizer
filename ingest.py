from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

import config
import llm
import text_processing
import vector_store

MAX_FILE_BYTES = 200_000
MAX_CHUNKS = 200
MAX_CHUNK_CHARS = 2000


@dataclass
class PreparedChunk:
    index: int
    title: str
    raw: str
    cleaned: str
    removed: list
    tokens: list


@dataclass
class SelfTestRow:
    title: str
    rank: int | None
    distance: float | None


@dataclass
class IndexReport:
    source_bytes: int = 0
    blocks: int = 0
    skipped: int = 0
    chunks: list = field(default_factory=list)
    dims: int = 0
    embed_millis: float = 0.0
    model_tokens: int | None = None
    norms: list = field(default_factory=list)
    sample_vector: list = field(default_factory=list)
    map_rows: list = field(default_factory=list)
    stored: int = 0
    info: dict = field(default_factory=dict)
    selftest: list = field(default_factory=list)


def parse_chunks(text):
    if len(text.encode("utf-8")) > MAX_FILE_BYTES:
        raise ValueError(f"File is larger than {MAX_FILE_BYTES} bytes.")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = [block.strip() for block in re.split(r"\n(?:[^\S\n]*\n)+", normalized)]
    blocks = [block for block in blocks if block]
    if not blocks:
        raise ValueError("No FAQ blocks found.")
    if len(blocks) > MAX_CHUNKS:
        raise ValueError(f"More than {MAX_CHUNKS} FAQ blocks.")
    for block in blocks:
        if len(block) > MAX_CHUNK_CHARS:
            raise ValueError(f"A block is longer than {MAX_CHUNK_CHARS} characters.")
    return blocks


def title_of(block):
    first = block.splitlines()[0].strip()
    title = (first[2:].strip() if first[:2].upper() == "Q:" else first) or "Untitled FAQ"
    return title[:120]


def read_data_file():
    try:
        with config.DATA_FILE.open("rb") as source:
            raw = source.read(MAX_FILE_BYTES + 1)
        if len(raw) > MAX_FILE_BYTES:
            raise ValueError(f"File is larger than {MAX_FILE_BYTES} bytes.")
        return raw.decode("utf-8-sig")
    except FileNotFoundError:
        return ""


def save_data_file(text):
    config.DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=config.DATA_FILE.parent,
            prefix=".faq-", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
        os.replace(temporary, config.DATA_FILE)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare(blocks):
    prepared = []
    for block in blocks:
        cleaning = text_processing.clean(block, mask=False)
        if not cleaning.cleaned:
            continue
        prepared.append(
            PreparedChunk(
                index=len(prepared),
                title=title_of(block),
                raw=block,
                cleaned=cleaning.cleaned,
                removed=cleaning.removed,
                tokens=text_processing.tokenize(cleaning.cleaned),
            )
        )
    return prepared


def _embed_self_test_questions(chunks):
    questions = [
        text_processing.clean(chunk.title, mask=False).cleaned or chunk.cleaned
        for chunk in chunks
    ]
    return llm.embed_batch(questions).vectors


def self_test(chunks, query_vectors):
    ids, distances = vector_store.query_many(query_vectors, 3)
    rows = []
    for index, chunk in enumerate(chunks):
        expected = f"faq-{index}"
        found = ids[index]
        if expected in found:
            position = found.index(expected)
            rows.append(SelfTestRow(chunk.title, position + 1, float(distances[index][position])))
        else:
            rows.append(SelfTestRow(chunk.title, None, None))
    return rows


def run(text=None, on_stage=None):
    report = IndexReport()

    def emit(key):
        if on_stage:
            on_stage(key, report)

    source = read_data_file() if text is None else text
    blocks = parse_chunks(source)
    report.source_bytes = len(source.encode("utf-8"))
    report.blocks = len(blocks)
    report.chunks = prepare(blocks)
    report.skipped = len(blocks) - len(report.chunks)
    if not report.chunks:
        raise ValueError("No usable text after cleaning.")
    emit("i1")
    emit("i2")
    emit("i3")

    batch = llm.embed_batch([chunk.cleaned for chunk in report.chunks])
    matrix = np.asarray(batch.vectors, dtype=float)
    report.dims = int(matrix.shape[1])
    report.embed_millis = batch.millis
    report.model_tokens = batch.prompt_tokens
    report.norms = [float(value) for value in np.linalg.norm(matrix, axis=1)]
    report.sample_vector = [float(value) for value in matrix[0][:64]]
    report.map_rows = vector_store.project_vectors(matrix)
    emit("i4")

    query_vectors = _embed_self_test_questions(report.chunks)
    if any(len(vector) != report.dims for vector in query_vectors):
        raise ValueError("Ollama returned a different embedding dimension for the index self-test.")

    vector_store.replace_collection(
        [chunk.cleaned for chunk in report.chunks],
        batch.vectors,
        [chunk.title for chunk in report.chunks],
    )
    report.stored = vector_store.count()
    report.info = vector_store.collection_info()
    emit("i5")

    report.selftest = self_test(report.chunks, query_vectors)
    emit("i6")

    if text is not None:
        save_data_file(source)
    return report


if __name__ == "__main__":
    status = llm.health_check()
    if not status.ok:
        raise SystemExit(f"{status.code}: {status.detail}")
    result = run()
    hits = sum(1 for row in result.selftest if row.rank == 1)
    print(f"Chunks stored   : {result.stored}")
    print(f"Vector size     : {result.dims}")
    print(f"Embedding time  : {result.embed_millis / 1000:.2f}s")
    print(f"Self-test top-1 : {hits}/{len(result.selftest)}")
