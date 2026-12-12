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
