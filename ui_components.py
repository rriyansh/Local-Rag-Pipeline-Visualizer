import numpy as np
import pandas as pd
import streamlit as st

import text_processing


def _explain(t, key, enabled):
    if enabled:
        st.info(t(key), icon="💡")


def _na(value):
    return value if value is not None else "n/a"


def render_security(tr, t, show_help):
    _explain(t, "e1", show_help)
    verdict = tr.verdict
    if verdict.allowed:
        st.success(t("v_ok"))
    else:
        st.error(t(f"v_{verdict.code}"))
        if verdict.detail:
            st.code(verdict.detail, language=None)
    st.metric(t("chars"), len(tr.query))


def render_cleaning(tr, t, show_help):
    _explain(t, "e2", show_help)
    cleaning = tr.cleaning
    if cleaning is None:
        st.caption(t("skipped"))
        return
    stages = (
        ("raw", cleaning.raw),
        ("normalized", cleaning.normalized),
        ("masked", cleaning.masked),
        ("cleaned", cleaning.cleaned),
    )
    for key, value in stages:
        st.markdown(f"**{t(key)}**")
        st.code(value.strip() or " ", language=None, wrap_lines=True)
    if cleaning.pii:
        details = ", ".join(f"{kind} × {count}" for kind, count in cleaning.pii.items())
        st.warning(f"{t('pii')}: {details}")
    else:
        st.caption(t("no_pii"))
    if cleaning.removed:
        st.markdown(f"**{t('removed')}**")
        st.code("   ".join(cleaning.removed), language=None)
    else:
        st.caption(t("none_removed"))


def render_tokens(tr, t, show_help):
    _explain(t, "e3", show_help)
    if not tr.tokens:
        st.caption(t("skipped"))
        return
    stats = text_processing.token_stats(tr.tokens)
    columns = st.columns(4)
    columns[0].metric(t("tok_lexical"), len(tr.tokens))
    columns[1].metric(t("tok_words"), stats["word"])
    columns[2].metric(t("tok_numbers"), stats["number"])
    columns[3].metric(t("tok_symbols"), stats["symbol"])
    st.code("  │  ".join(tr.tokens[:150]), language=None, wrap_lines=True)


def render_embedding(tr, t, show_help):
    _explain(t, "e4", show_help)
    embedding = tr.embedding
    if embedding is None:
        st.caption(t("skipped"))
        return
    vector = np.asarray(embedding.vector)
    columns = st.columns(4)
    columns[0].metric(t("dims"), int(vector.size))
    columns[1].metric(t("norm"), f"{np.linalg.norm(vector):.3f}")
    columns[2].metric(t("tok_model"), _na(embedding.prompt_tokens))
    columns[3].metric(t("seconds"), f"{embedding.millis / 1000:.2f}")
    st.caption(t("vec_first"))
    st.bar_chart(pd.DataFrame({"value": vector[:64]}))


def render_retrieval(tr, t, show_help):
    _explain(t, "e5", show_help)
    if not tr.chunks:
        st.caption(t("skipped"))
        return
    for index, chunk in enumerate(tr.chunks, start=1):
        icon = "🟢" if chunk.relevant else "🔴"
        state = t("used") if chunk.relevant else t("discarded")
        st.markdown(
            f"{icon} **{t('match')} {index}** · {t('distance')} `{chunk.distance:.3f}` · "
            f"{t('similarity')} `{chunk.similarity:.3f}` · {state}"
        )
        st.progress(float(min(1.0, max(0.0, chunk.similarity))))
        st.code(chunk.text, language=None, wrap_lines=True)
    if tr.similarity_rows:
        st.caption(t("sim_all"))
        frame = pd.DataFrame(tr.similarity_rows, columns=["FAQ", "similarity"]).set_index("FAQ")
        st.bar_chart(frame, horizontal=True)
    if tr.map_rows:
        st.caption(t("vec_map"))
        names = {"faq": t("k_faq"), "used": t("k_used"), "query": t("k_query")}
        sizes = {"faq": 60, "used": 160, "query": 280}
        frame = pd.DataFrame(
            [
                {"x": x, "y": y, "kind": names[role], "size": sizes[role]}
                for x, y, role in tr.map_rows
            ]
        )
        st.scatter_chart(frame, x="x", y="y", color="kind", size="size")


def render_prompt(tr, t, show_help):
    _explain(t, "e6", show_help)
    if not tr.messages:
        st.caption(t("skipped"))
        return
    system, user = tr.messages
    st.metric(t("chars"), len(system["content"]) + len(user["content"]))
    st.markdown(f"**{t('p_system')}**")
    st.code(system["content"], language=None, wrap_lines=True)
    st.markdown(f"**{t('p_user')}**")
    st.code(user["content"], language=None, wrap_lines=True)


def render_generation(tr, t, show_help):
    _explain(t, "e7", show_help)
    record = tr.record
    if record is None:
        st.caption(t("skipped"))
        return
    speed = record.tokens_per_second
    columns = st.columns(4)
    columns[0].metric(t("p_tokens"), _na(record.prompt_tokens))
    columns[1].metric(t("o_tokens"), _na(record.output_tokens))
    columns[2].metric(t("speed"), f"{speed:.1f}" if speed else "n/a")
    columns[3].metric(t("seconds"), f"{record.total_seconds:.2f}" if record.total_seconds else "n/a")
    if record.pieces:
        st.markdown(f"**{t('pieces')}**")
        shown = [piece.replace("\n", "\\n") for piece in record.pieces[:200]]
        st.code("│".join(shown), language=None, wrap_lines=True)


STAGES = (
    ("s1", render_security),
    ("s2", render_cleaning),
    ("s3", render_tokens),
    ("s4", render_embedding),
    ("s5", render_retrieval),
    ("s6", render_prompt),
    ("s7", render_generation),
)


def render_trace(tr, t, show_help):
    for key, renderer in STAGES:
        st.markdown(f"##### {t(key)}")
        renderer(tr, t, show_help)
