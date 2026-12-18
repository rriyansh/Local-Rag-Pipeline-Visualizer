from dataclasses import dataclass
from functools import lru_cache

import chromadb
import numpy as np
from chromadb.config import Settings

import config


@dataclass
class RetrievedChunk:
    chunk_id: str
    title: str
    text: str
    distance: float
    similarity: float
    relevant: bool


@dataclass
class Points:
    ids: list
    titles: list
    matrix: np.ndarray


@lru_cache(maxsize=1)
def _db():
    return chromadb.PersistentClient(
        path=config.CHROMA_DIR,
        settings=Settings(anonymized_telemetry=False),
    )


def get_collection():
    try:
        return _db().get_collection(config.COLLECTION)
    except Exception:
        return None


def index_problem():
    collection = get_collection()
    if collection is None or collection.count() == 0:
        return "empty"
    if (collection.metadata or {}).get("embed_model") != config.EMBED_MODEL:
        return "mismatch"
    return None


def count():
    collection = get_collection()
    return collection.count() if collection else 0


def collection_info():
    collection = get_collection()
    if collection is None:
        return {}
    metadata = collection.metadata or {}
    return {
        "name": config.COLLECTION,
        "count": collection.count(),
        "space": metadata.get("hnsw:space", "cosine"),
        "embed_model": metadata.get("embed_model", config.EMBED_MODEL),
        "path": config.CHROMA_DIR,
    }


def replace_collection(texts, embeddings, titles):
    if not texts or len(texts) != len(embeddings) or len(texts) != len(titles):
        raise ValueError("FAQ texts, embeddings, and titles must be nonempty and have the same length.")
    try:
        matrix = np.asarray(embeddings, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("FAQ embeddings must have consistent numeric dimensions.") from exc
    if matrix.ndim != 2 or not np.isfinite(matrix).all() or not np.any(matrix != 0, axis=1).all():
        raise ValueError("FAQ embeddings must contain finite, nonzero vectors.")
    db = _db()
    try:
        db.delete_collection(config.COLLECTION)
    except Exception:
        pass
    collection = db.create_collection(
        config.COLLECTION,
        metadata={"hnsw:space": "cosine", "embed_model": config.EMBED_MODEL},
    )
    collection.add(
        ids=[f"faq-{index}" for index in range(len(texts))],
        documents=texts,
        embeddings=matrix.tolist(),
        metadatas=[{"title": title} for title in titles],
    )


def retrieve(query_vector, k, max_distance):
    collection = get_collection()
    if collection is None or collection.count() == 0:
        return []
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=min(k, collection.count()),
        include=["documents", "distances", "metadatas"],
    )
    chunks = []
    for chunk_id, text, distance, meta in zip(
        result["ids"][0],
        result["documents"][0],
        result["distances"][0],
        result["metadatas"][0],
    ):
        chunks.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                title=(meta or {}).get("title", ""),
                text=text,
                distance=float(distance),
                similarity=float(1 - distance),
                relevant=distance <= max_distance,
            )
        )
    return chunks


def query_many(query_vectors, k):
    collection = get_collection()
    result = collection.query(
        query_embeddings=query_vectors,
        n_results=min(k, collection.count()),
        include=["distances"],
    )
    return result["ids"], result["distances"]


def load_points():
    collection = get_collection()
    data = collection.get(include=["embeddings", "metadatas"])
    matrix = np.asarray(data["embeddings"], dtype=float)
    titles = [(meta or {}).get("title", "") for meta in data["metadatas"]]
    return Points(ids=list(data["ids"]), titles=titles, matrix=matrix)


def _pca(matrix):
    centered = matrix - matrix.mean(axis=0)
    _, _, components = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ components[:2].T
    if coords.shape[1] < 2:
        padding = np.zeros((coords.shape[0], 2 - coords.shape[1]))
        coords = np.hstack([coords, padding])
    return coords


def project_vectors(matrix):
    coords = _pca(np.asarray(matrix, dtype=float))
    return [(float(x), float(y)) for x, y in coords]


def build_views(points, query_vector, chunks):
    query = np.asarray(query_vector, dtype=float)
    norms = np.linalg.norm(points.matrix, axis=1) * np.linalg.norm(query) + 1e-12
    similarities = points.matrix @ query / norms
    labels = [f"{index + 1:02d}. {title[:38]}" for index, title in enumerate(points.titles)]
    similarity_rows = list(zip(labels, [float(value) for value in similarities]))

    used = {chunk.chunk_id for chunk in chunks if chunk.relevant}
    coords = _pca(np.vstack([points.matrix, query]))
    map_rows = [
        (float(x), float(y), "used" if chunk_id in used else "faq")
        for (x, y), chunk_id in zip(coords[:-1], points.ids)
    ]
    map_rows.append((float(coords[-1][0]), float(coords[-1][1]), "query"))
    return map_rows, similarity_rows
