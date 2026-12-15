from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from llm import HealthStatus



def test_saved_answers_keep_trace_details_out_of_the_closed_transcript():
    from rag import Trace
    from security import Verdict
    from streamlit import cache_data

    cache_data.clear()
    path = Path(__file__).resolve().parents[1] / "app.py"
    with (
        patch("llm.health_check", return_value=HealthStatus(True)),
        patch("vector_store.index_problem", return_value=None),
    ):
        app = AppTest.from_file(path).run(timeout=20)
        app.session_state["history"] = [{
            "role": "assistant",
            "content": "Fixture answer",
            "trace": Trace(query="fixture question", verdict=Verdict(True), timings={"s1": 1.5}),
            "trace_id": 1,
        }]
        app.run(timeout=20)
        assert not app.exception
        assert app.chat_message[0].markdown[0].value == "Fixture answer"
        assert len(app.expander) == 1
        assert app.expander[0].label == "Pipeline for this answer"
        assert not any(item.label == "Stage to inspect" for item in app.radio)
        assert not app.metric


def test_trace_browser_offers_only_recorded_stages_and_loads_the_selection():
    app = AppTest.from_string("""
import streamlit as st
from i18n import translator
from rag import Trace
from security import Verdict
from ui_components import render_trace_browser

trace = Trace(query="test question", verdict=Verdict(True), timings={"s1": 2.5, "s3": 5.0})
render_trace_browser(trace, translator("en"), False, "fixture")
""").run(timeout=20)
    assert not app.exception
    stages = app.radio(key="fixture-stage")
    assert stages.options == ["Overview", "Step 1 · Security check", "Step 3 · Tokenization"]
    assert app.metric[0].value == "2 / 7"
    assert "Step 1 · Security check: 2.5 ms" in app.code[0].value
    assert not app.success

    stages.set_value("s1").run(timeout=20)
    assert not app.exception
    assert app.success[0].value == "Passed"
    assert app.metric[0].label == "Characters"
    assert not app.code
