import os

import config
import llm
import text_processing
import vector_store

MAX_FILE_BYTES = 200_000
MAX_CHUNKS = 200
MAX_CHUNK_CHARS = 2000


def parse_chunks(text):
    if len(text.encode("utf-8")) > MAX_FILE_BYTES:
        raise ValueError(f"File is larger than {MAX_FILE_BYTES} bytes.")
    blocks = [block.strip() for block in text.replace("\r\n", "\n").split("\n\n")]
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
    title = first[2:].strip() if first[:2].upper() == "Q:" else first
    return title[:120]


def read_data_file():
    try:
        return config.DATA_FILE.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


def save_data_file(text):
    config.DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = config.DATA_FILE.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, config.DATA_FILE)


def run(text=None):
    source = read_data_file() if text is None else text
    blocks = parse_chunks(source)
    prepared = [
        (title_of(block), text_processing.clean(block, mask=False).cleaned)
        for block in blocks
    ]
    prepared = [(title, cleaned) for title, cleaned in prepared if cleaned]
    if not prepared:
        raise ValueError("No usable text after cleaning.")
    titles = [title for title, _ in prepared]
    texts = [cleaned for _, cleaned in prepared]
    embeddings = llm.embed_batch(texts)
    vector_store.replace_collection(texts, embeddings, titles)
    if text is not None:
        save_data_file(source)
    return len(texts)


if __name__ == "__main__":
    status = llm.health_check()
    if not status.ok:
        raise SystemExit(f"{status.code}: {status.detail}")
    print(f"Ingested {run()} FAQ chunks into '{config.CHROMA_DIR}'.")
