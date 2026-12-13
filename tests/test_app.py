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
