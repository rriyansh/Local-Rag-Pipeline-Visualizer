from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from llm import HealthStatus


def test_workbench_renders_without_ollama_and_loads_the_sample_faq(tmp_path):
    with (
        patch("config.CHROMA_DIR", str(tmp_path)),
        patch("llm.health_check", return_value=HealthStatus(False, "unreachable")),
    ):
        app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=20)
        assert not app.exception
        assert "Local RAG Pipeline Visualizer" in app.title[0].value
        assert any("Ollama" in error.value for error in app.error)

        app.radio(key="view").set_value("kb").run(timeout=20)
        assert not app.exception
        assert app.text_area(key="kb_text").value.startswith("Q: How do I reset my password?")

        app.radio(key="view").set_value("guide").run(timeout=20)
        assert not app.exception
        assert len(app.code) >= 2


def test_knowledge_base_draft_survives_navigation_without_saving(tmp_path):
    source = tmp_path / "faq.txt"
    original = "Q: What is on the menu?\nA: Tea.\n"
    draft = "Q: What is on the menu?\nA: Tea and biscuits.\n"
    source.write_text(original, encoding="utf-8")
    path = Path(__file__).resolve().parents[1] / "app.py"

    with (
        patch("config.CHROMA_DIR", str(tmp_path / "chroma")),
        patch("config.DATA_FILE", source),
        patch("llm.health_check", return_value=HealthStatus(False, "unreachable")),
    ):
        app = AppTest.from_file(path).run(timeout=20)
        app.radio(key="view").set_value("kb").run(timeout=20)
        assert app.text_area(key="kb_text").value == original

        app.text_area(key="kb_text").set_value(draft).run(timeout=20)
        app.radio(key="view").set_value("guide").run(timeout=20)
        app.radio(key="view").set_value("kb").run(timeout=20)
        assert not app.exception
        assert app.text_area(key="kb_text").value == draft
        assert source.read_text(encoding="utf-8") == original

        other = AppTest.from_file(path).run(timeout=20)
        other.radio(key="view").set_value("kb").run(timeout=20)
        assert not other.exception
        assert other.text_area(key="kb_text").value == original


def test_chat_history_and_traces_remain_readable_when_new_answers_are_unavailable():
    import rag
    import security
    import streamlit as st

    path = Path(__file__).resolve().parents[1] / "app.py"
    healthy = HealthStatus(True, "ok")
    with (
        patch("llm.health_check", return_value=healthy) as health,
        patch("vector_store.index_problem", return_value=None) as index_problem,
    ):
        st.cache_data.clear()
        app = AppTest.from_file(path).run(timeout=20)
        query = "What is on the menu?"
        app.session_state.history = [
            {"role": "user", "content": query},
            {"role": "assistant", "content": "Tea and biscuits.",
             "trace": rag.Trace(query, security.Verdict(True), outcome="answered")},
        ]
        app.run(timeout=20)
        assert len(app.chat_input) == 1
        for availability, problem, output, reason in (
            (HealthStatus(False, "unreachable"), None, "error", "Cannot reach Ollama"),
            (healthy, "empty", "warning", "vector store is empty"),
            (healthy, "mismatch", "warning", "different embedding model"),
        ):
            st.cache_data.clear()
            health.return_value = availability
            index_problem.return_value = problem
            app.run(timeout=20)
            assert not app.exception
            assert not app.chat_input
            assert any("New questions are paused" in caption.value for caption in app.caption)
            assert any(reason in message.value for message in getattr(app, output))
            assert any(message.value == query for message in app.markdown)
            assert any(message.value == "Tea and biscuits." for message in app.markdown)
            assert any(expander.label == "Pipeline for this answer" for expander in app.expander)

        st.cache_data.clear()
        health.return_value = healthy
        index_problem.return_value = None
        app.run(timeout=20)
        assert len(app.chat_input) == 1
        assert sum(message.value == "Tea and biscuits." for message in app.markdown) == 1
        st.cache_data.clear()


@pytest.mark.parametrize("blank_after_filtering", [False, True])
def test_rejected_draft_is_never_rendered_or_saved(blank_after_filtering):
    from contextlib import ExitStack
    from types import SimpleNamespace

    import streamlit as st
    from streamlit.delta_generator import DeltaGenerator

    path = Path(__file__).resolve().parents[1] / "app.py"
    draft = "![Unreviewed draft sentinel.](https://example.invalid/image.png)" if blank_after_filtering else "Unreviewed draft sentinel."
    sent = []
    original = DeltaGenerator.markdown

    def markdown(self, body, *args, **kwargs):
        sent.append(str(body))
        return original(self, body, *args, **kwargs)

    def generate(messages, record):
        from config import NO_ANSWER_MARKER

        record.pieces.append(draft)
        yield draft
        if not blank_after_filtering:
            record.pieces.append(NO_ANSWER_MARKER)
            yield NO_ANSWER_MARKER

    with ExitStack() as stack:
        for name, value in {
            "llm.health_check": HealthStatus(True, "ok"),
            "llm.embed": SimpleNamespace(vector=[1.0]),
            "vector_store.index_problem": None,
            "vector_store.load_points": [],
            "vector_store.retrieve": [SimpleNamespace(relevant=True)],
            "vector_store.build_views": ([], []),
            "rag.build_messages": [{"content": "system"}, {"content": "user"}],
            "ui_components.render_embedding": None,
            "ui_components.render_retrieval": None,
        }.items():
            stack.enter_context(patch(name, return_value=value))
        stack.enter_context(patch("llm.stream_chat", side_effect=generate))
        stack.enter_context(patch.object(DeltaGenerator, "markdown", markdown))
        st.cache_data.clear()
        app = AppTest.from_file(path).run(timeout=20)
        app.chat_input[0].set_value("What is on the menu?").run(timeout=20)
        assert not app.exception
        result = app.session_state.history[-1]
        assert result["trace"].outcome == "refused"
        assert not result["trace"].record.pieces
        assert not any(draft in value for value in sent)
        st.cache_data.clear()


def test_unreadable_faq_reports_error_and_cannot_be_replaced(tmp_path):
    import streamlit as st

    source = tmp_path / "faq.txt"
    original = b"not UTF-8: \xff\n"
    source.write_bytes(original)
    path = Path(__file__).resolve().parents[1] / "app.py"

    with (
        patch("config.DATA_FILE", source),
        patch("llm.health_check", return_value=HealthStatus(True, "ok")),
        patch("vector_store.index_problem", return_value=None),
    ):
        st.cache_data.clear()
        app = AppTest.from_file(path).run(timeout=20)
        app.radio(key="view").set_value("kb").run(timeout=20)
        assert not app.exception
        assert app.error
        assert not app.text_area
        assert not any(button.label == "Build index" for button in app.button)
        assert source.read_bytes() == original
        st.cache_data.clear()
