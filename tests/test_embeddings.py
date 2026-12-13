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
