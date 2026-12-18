from types import SimpleNamespace

import pytest

import llm


def chunk(content, *, done=False):
    return SimpleNamespace(
        message=SimpleNamespace(content=content),
        done=done,
        prompt_eval_count=9,
        eval_count=4,
        total_duration=2_000_000_000,
        eval_duration=1_000_000_000,
    )


def mock_stream(monkeypatch, chunks):
    monkeypatch.setattr(llm, "client", lambda: SimpleNamespace(chat=lambda **kwargs: iter(chunks)))


def test_terminal_chunk_finishes_stream_and_preserves_text_and_timing(monkeypatch):
    mock_stream(monkeypatch, [chunk("first "), chunk("last", done=True)])
    record = llm.GenerationRecord()

    assert list(llm.stream_chat([], record)) == ["first ", "last"]
    assert record.pieces == ["first ", "last"]
    assert record.prompt_tokens == 9
    assert record.output_tokens == 4
    assert record.total_seconds == 2.0
    assert record.tokens_per_second == 4.0


@pytest.mark.parametrize("chunks", [[], [chunk("partial")]])
def test_stream_missing_terminal_chunk_is_not_a_completed_answer(monkeypatch, chunks):
    mock_stream(monkeypatch, chunks)
    record = llm.GenerationRecord()

    with pytest.raises(RuntimeError, match="before the final done chunk"):
        list(llm.stream_chat([], record))

    assert record.output_tokens is None
    assert record.total_seconds is None


def test_finished_stream_releases_its_iterator_immediately(monkeypatch):
    closed = []

    def stream():
        try:
            yield chunk("last", done=True)
            pytest.fail("terminal chunk must not be read past")
        finally:
            closed.append(True)

    iterator = stream()
    monkeypatch.setattr(llm, "client", lambda: SimpleNamespace(chat=lambda **kwargs: iterator))
    assert list(llm.stream_chat([], llm.GenerationRecord())) == ["last"]
    assert closed == [True]
