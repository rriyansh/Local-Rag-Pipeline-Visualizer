import time
from dataclasses import dataclass

import streamlit as st

import config
import i18n
import ingest
import llm
import rag
import security
import text_processing
import ui_components as ui
import vector_store

st.set_page_config(page_title="Local RAG Pipeline Visualizer V2.1", page_icon="🔍", layout="wide")


@dataclass
class Settings:
    top_k: int
    cutoff: float
    answer_lang: str
    show_help: bool


@st.cache_data(ttl=5, show_spinner=False)
def cached_health():
    return llm.health_check()


def health_message(status, t):
    if status.code == "host":
        return t("err_host")
    if status.code == "missing":
        return t("err_missing", commands=status.detail)
    return t("err_unreachable")


def build_sidebar():
    with st.sidebar:
        lang = st.selectbox(
            "🌐 Language / Idioma / भाषा",
            list(i18n.LANGUAGES),
            format_func=i18n.LANGUAGES.get,
            key="ui_lang",
        )
        t = i18n.translator(lang)
        view = st.radio(
            "view",
            ["chat", "kb", "guide"],
            format_func=lambda key: t(f"tab_{key}"),
            label_visibility="collapsed",
            key="view",
        )
        st.divider()
        st.subheader(t("settings"))
        answer_lang = st.selectbox(
            t("answer_language"),
            ["auto", *i18n.LANGUAGES],
            format_func=lambda key: t("answer_auto") if key == "auto" else i18n.LANGUAGES[key],
            key="answer_lang",
        )
        top_k = st.slider(t("top_k"), 1, 5, config.TOP_K, key="top_k")
        cutoff = st.slider(
            t("cutoff"), 0.10, 1.00, config.MAX_DISTANCE, 0.01, help=t("cutoff_help"), key="cutoff"
        )
        show_help = st.toggle(t("show_help"), value=True, key="show_help")
        st.divider()
        status = cached_health()
        if status.ok:
            st.success(t("ollama_ok"))
        st.caption(f"Chat: `{config.CHAT_MODEL}`  \nEmbeddings: `{config.EMBED_MODEL}`")
        st.caption(f"Host: `{config.OLLAMA_HOST}`")
        if st.button(t("clear_chat")):
            st.session_state.history = []
            st.rerun()
    return t, view, Settings(top_k, cutoff, answer_lang, show_help), status


def finish(trace, answer, outcome):
    trace.answer = answer
    trace.outcome = outcome
    history = st.session_state.history
    trace_id = st.session_state.get("next_trace_id", 0)
    st.session_state.next_trace_id = trace_id + 1
    history.append({"role": "assistant", "content": answer, "trace": trace, "trace_id": trace_id})
    del history[:-20]


def run_pipeline(trace, t, settings):
    allowed = trace.verdict.allowed
    with st.status(t("s1"), expanded=True) as box:
        ui.render_security(trace, t, settings.show_help)
        box.update(
            label=f"{t('s1')} {'✅' if allowed else '⛔'}",
            state="complete" if allowed else "error",
        )
    if not allowed:
        st.markdown(t("blocked"))
        finish(trace, t("blocked"), "blocked")
        return

    with st.status(t("s2"), expanded=True) as box:
        with rag.timed(trace, "s2"):
            trace.cleaning = text_processing.clean(trace.query)
        ui.render_cleaning(trace, t, settings.show_help)
        box.update(label=f"{t('s2')} ✅", state="complete")
    cleaned = trace.cleaning.cleaned

    with st.status(t("s3"), expanded=True) as box:
        with rag.timed(trace, "s3"):
            trace.tokens = text_processing.tokenize(cleaned)
        ui.render_tokens(trace, t, settings.show_help)
        box.update(label=f"{t('s3')} ✅", state="complete")

    with st.status(t("s4"), expanded=True) as box:
        with rag.timed(trace, "s4"):
            trace.embedding = llm.embed(cleaned)
        ui.render_embedding(trace, t, settings.show_help)
        box.update(label=f"{t('s4')} ✅", state="complete")

    with st.status(t("s5"), expanded=True) as box:
        vector = trace.embedding.vector
        with rag.timed(trace, "s5"):
            trace.chunks = vector_store.retrieve(vector, settings.top_k, settings.cutoff)
            trace.map_rows, trace.similarity_rows = vector_store.build_views(
                vector_store.load_points(), vector, trace.chunks
            )
        ui.render_retrieval(trace, t, settings.show_help)
        relevant = [chunk for chunk in trace.chunks if chunk.relevant]
        box.update(label=f"{t('s5')} ✅ ({len(relevant)})", state="complete")

    if not relevant:
        st.info(t("no_relevant"))
        st.markdown(t("refusal"))
        ui.render_timings(trace, t)
        finish(trace, t("refusal"), "no_context")
        return

    with st.status(t("s6"), expanded=True) as box:
        with rag.timed(trace, "s6"):
            trace.messages = rag.build_messages(relevant, cleaned, settings.answer_lang)
        ui.render_prompt(trace, t, settings.show_help)
        box.update(label=f"{t('s6')} ✅", state="complete")

    trace.record = llm.GenerationRecord()
    placeholder = st.empty()
    placeholder.caption(t("generating"))
    # Stream internally for timings, but never send unreviewed model text to the browser.
    try:
        with rag.timed(trace, "s7"):
            final = "".join(llm.stream_chat(trace.messages, trace.record)).strip()
    except Exception:
        trace.record.pieces.clear()
        placeholder.empty()
        raise

    refused = (
        not final
        or config.NO_ANSWER_MARKER in final
        or security.leaks_prompt(final, trace.messages[0]["content"])
    )
    sanitized = security.strip_links(final)
    refused = refused or not sanitized.strip()
    answer = t("refusal") if refused else sanitized
    # Trace panels must not expose refused drafts or text removed from the answer.
    if refused or answer != final:
        trace.record.pieces.clear()
    placeholder.markdown(answer)

    with st.status(t("s7"), expanded=True) as box:
        ui.render_generation(trace, t, settings.show_help)
        box.update(label=f"{t('s7')} ✅", state="complete")
    ui.render_timings(trace, t)
    finish(trace, answer, "refused" if refused else "answered")


def answer_query(query, t, settings):
    history = st.session_state.history
    history.append({"role": "user", "content": security.strip_links(query)})
    with st.chat_message("user"):
        st.markdown(history[-1]["content"])

    started = time.perf_counter()
    now = time.monotonic()
    stamps = st.session_state.setdefault("request_times", [])
    verdict = security.inspect(query)
    if verdict.allowed:
        verdict = security.check_rate(stamps, now)
        if verdict.allowed:
            stamps.append(now)
    trace = rag.Trace(query=query, verdict=verdict)
    trace.timings["s1"] = (time.perf_counter() - started) * 1000

    with st.chat_message("assistant"):
        try:
            run_pipeline(trace, t, settings)
        except Exception as exc:
            message = t("err_runtime", error=str(exc))
            st.error(message)
            finish(trace, message, "error")


def show_chat_readiness(t, status):
    if not status.ok:
        st.error(health_message(status, t))
        if status.code == "unreachable" and status.detail:
            st.caption(status.detail)
        return False
    problem = vector_store.index_problem()
    if problem == "empty":
        st.warning(t("err_empty_store"))
        return False
    if problem == "mismatch":
        st.warning(t("err_mismatch"))
        return False
    return True


def render_chat(t, status, settings):
    ready = show_chat_readiness(t, status)
    history = st.session_state.setdefault("history", [])
    if not ready and history:
        st.caption(t("chat_history_read_only"))
    for item in history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
            trace = item.get("trace")
            if trace:
                trace_id = item.get("trace_id", f"legacy-{id(trace)}")
                ui.render_saved_trace(trace, t, settings.show_help, f"answer-trace-{trace_id}")

    if not ready:
        return
    query = st.chat_input(t("chat_placeholder"), max_chars=config.MAX_QUERY_CHARS)
    if query:
        answer_query(query, t, settings)


def save_kb_draft():
    st.session_state.kb_draft = st.session_state.kb_text


def render_kb(t, status, settings):
    st.subheader(t("tab_kb"))
    st.info(t("rag_note"))
    st.caption(t("kb_help"))
    st.caption(t("kb_stats", count=vector_store.count(), model=config.EMBED_MODEL))
    # Streamlit clears widget-bound state when the user switches views.
    if "kb_draft" not in st.session_state:
        try:
            st.session_state.kb_draft = ingest.read_data_file()
        except (OSError, ValueError) as exc:
            st.error(t("err_runtime", error=str(exc)))
            return
    if "kb_text" not in st.session_state:
        st.session_state.kb_text = st.session_state.kb_draft
    text = st.text_area(
        "faqs",
        height=340,
        label_visibility="collapsed",
        key="kb_text",
        on_change=save_kb_draft,
    )
    if not status.ok:
        st.error(health_message(status, t))

    if st.button(t("kb_build"), type="primary", disabled=not status.ok):
        st.subheader(t("idx_title"))

        def on_stage(key, report):
            with st.status(t(key), expanded=True) as box:
                ui.INDEX_RENDERERS[key](report, t, settings.show_help)
                box.update(label=f"{t(key)} ✅", state="complete")

        try:
            with st.spinner(t("kb_working")):
                report = ingest.run(text, on_stage=on_stage)
            st.session_state.last_index = report
            st.success(t("kb_ok", count=len(report.chunks)))
        except Exception as exc:
            st.error(t("kb_fail", error=str(exc)))
    elif st.session_state.get("last_index") is not None:
        st.subheader(t("idx_last"))
        ui.render_index_report(st.session_state.last_index, t, settings.show_help)


def render_guide(t):
    st.markdown(t("guide_intro"))
    st.markdown(f"### {t('guide_index')}")
    st.code(t("flow_index"), language=None, wrap_lines=True)
    for index in range(1, 7):
        st.markdown(f"#### {t(f'i{index}')}")
        st.write(t(f"ie{index}"))
    st.info(t("rag_note"))
    st.markdown(f"### {t('guide_query')}")
    st.code(t("flow_query"), language=None, wrap_lines=True)
    for index in range(1, 8):
        st.markdown(f"#### {t(f's{index}')}")
        st.write(t(f"e{index}"))


def main():
    t, view, settings, status = build_sidebar()
    st.title(f"🔍 {t('app_title')}")
    st.caption(t("app_caption"))
    if view == "guide":
        render_guide(t)
    elif view == "kb":
        render_kb(t, status, settings)
    else:
        st.caption(t("flow_query"))
        render_chat(t, status, settings)


main()
