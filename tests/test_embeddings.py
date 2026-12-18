from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import ingest
import llm
import vector_store


@pytest.mark.parametrize(
    "vectors",
    ([], [[1.0], [2.0]], [[]], [[0.0]], [[float("nan")]], [[float("inf")]], [[True]]),
)
def test_single_embedding_rejects_invalid_provider_vector(monkeypatch, vectors):
    provider = Mock()
    provider.embed.return_value = SimpleNamespace(embeddings=vectors)
    monkeypatch.setattr(llm, "client", lambda: provider)
    with pytest.raises(ValueError, match="Ollama returned"):
        llm.embed("synthetic question")


def test_batch_rejects_partial_results_before_replacing_existing_index(monkeypatch):
    provider = Mock()
    provider.embed.return_value = SimpleNamespace(embeddings=[[1.0, 0.0]])
    replace = Mock()
    monkeypatch.setattr(llm, "client", lambda: provider)
    monkeypatch.setattr(vector_store, "replace_collection", replace)
    with pytest.raises(ValueError, match="Ollama returned"):
        ingest.run("Q: A?\nA: One.\n\nQ: B?\nA: Two.")
    replace.assert_not_called()


def test_batch_checks_dimension_across_requests(monkeypatch):
    provider = Mock()
    provider.embed.side_effect = [
        SimpleNamespace(embeddings=[[1.0, 0.0]], prompt_eval_count=2),
        SimpleNamespace(embeddings=[[1.0]], prompt_eval_count=3),
    ]
    monkeypatch.setattr(llm, "client", lambda: provider)
    with pytest.raises(ValueError, match="inconsistent embedding dimensions"):
        llm.embed_batch(["one", "two"], size=1)


def test_valid_batch_keeps_order_and_token_counts(monkeypatch):
    provider = Mock()
    provider.embed.side_effect = [
        SimpleNamespace(embeddings=[[1.0, 0.0]], prompt_eval_count=2),
        SimpleNamespace(embeddings=[[0.0, 1.0]], prompt_eval_count=3),
    ]
    monkeypatch.setattr(llm, "client", lambda: provider)
    result = llm.embed_batch(["one", "two"], size=1)
    assert result.vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert result.prompt_tokens == 5


@pytest.mark.parametrize(
    "second_result,error,match",
    [
        (RuntimeError("mock Ollama timeout"), RuntimeError, "timeout"),
        (SimpleNamespace(embeddings=[[1.0]]), ValueError, "different embedding dimension"),
    ],
)
def test_self_test_embedding_failure_keeps_the_existing_index(monkeypatch, second_result, error, match):
    provider = Mock()
    provider.embed.side_effect = [
        SimpleNamespace(embeddings=[[1.0, 0.0]]),
        second_result,
    ]
    replace = Mock()
    query = Mock(return_value=([["faq-0"]], [[0.0]]))
    save = Mock()
    monkeypatch.setattr(llm, "client", lambda: provider)
    monkeypatch.setattr(vector_store, "replace_collection", replace)
    monkeypatch.setattr(vector_store, "query_many", query)
    monkeypatch.setattr(vector_store, "count", lambda: 1)
    monkeypatch.setattr(vector_store, "collection_info", lambda: {})
    monkeypatch.setattr(ingest, "save_data_file", save)

    with pytest.raises(error, match=match):
        ingest.run("Q: A?\nA: One.")

    assert provider.embed.call_count == 2
    replace.assert_not_called()
    query.assert_not_called()
    save.assert_not_called()


def test_batch_does_not_present_partial_token_usage_as_a_total(monkeypatch):
    provider = Mock()
    provider.embed.side_effect = [
        SimpleNamespace(embeddings=[[1.0, 0.0]], prompt_eval_count=2),
        SimpleNamespace(embeddings=[[0.0, 1.0]]),
    ]
    monkeypatch.setattr(llm, "client", lambda: provider)

    result = llm.embed_batch(["one", "two"], size=1)
    assert result.vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert result.prompt_tokens is None


@pytest.mark.parametrize("texts,vectors,titles", [
    ([], [], []),
    (["FAQ"], [], ["Title"]),
    (["FAQ"], [[1.0]], []),
])
def test_invalid_replacement_never_opens_existing_index(monkeypatch, texts, vectors, titles):
    open_db = Mock()
    monkeypatch.setattr(vector_store, "_db", open_db)
    with pytest.raises(ValueError, match="nonempty and have the same length"):
        vector_store.replace_collection(texts, vectors, titles)
    open_db.assert_not_called()


@pytest.mark.parametrize("vectors", [
    [[1.0], [0.0, 1.0]],
    [[1.0, 0.0], [0.0, 0.0]],
    [[1.0], [float("nan")]],
    [[1.0], [10**400]],
    [[1.0], [1e-50]],
])
def test_invalid_chroma_vectors_do_not_touch_the_existing_collection(monkeypatch, vectors):
    open_db = Mock()
    monkeypatch.setattr(vector_store, "_db", open_db)
    with pytest.raises(ValueError, match="FAQ embeddings"):
        vector_store.replace_collection(["first", "second"], vectors, ["One", "Two"])
    open_db.assert_not_called()
