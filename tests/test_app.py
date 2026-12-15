from pathlib import Path
from unittest.mock import patch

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
