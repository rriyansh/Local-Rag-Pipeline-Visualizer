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
    columns[2].metric(t("speed"), f"{speed:.1f}" if speed is not None else "n/a")
    columns[3].metric(t("seconds"), f"{record.total_seconds:.2f}" if record.total_seconds is not None else "n/a")
    if record.pieces:
        st.markdown(f"**{t('pieces')}**")
        shown = [piece.replace("\n", "\\n") for piece in record.pieces[:200]]
        st.code("│".join(shown), language=None, wrap_lines=True)


def render_timings(tr, t):
    if len(tr.timings) < 2:
        return
    st.caption(t("timings"))
    frame = pd.DataFrame(
        {"ms": [round(value, 1) for value in tr.timings.values()]},
        index=[t(key) for key in tr.timings],
    )
    st.bar_chart(frame, horizontal=True)


STAGES = (
    ("s1", render_security),
    ("s2", render_cleaning),
    ("s3", render_tokens),
    ("s4", render_embedding),
    ("s5", render_retrieval),
    ("s6", render_prompt),
    ("s7", render_generation),
)


def render_trace_browser(tr, t, show_help, key):
    recorded = tuple((stage, renderer) for stage, renderer in STAGES if stage in tr.timings)
    selected = st.radio(
        t("trace_stage"), ["overview", *(stage for stage, _ in recorded)],
        format_func=lambda stage: t("trace_overview") if stage == "overview" else t(stage),
        key=f"{key}-stage",
    )
    if selected == "overview":
        st.metric(t("trace_recorded"), f"{len(recorded)} / {len(STAGES)}")
        if recorded:
            st.code(
                "\n".join(f"{t(stage)}: {tr.timings[stage]:.1f} ms" for stage, _ in recorded),
                language=None, wrap_lines=True,
            )
        return
    for stage, renderer in recorded:
        if stage == selected:
            renderer(tr, t, show_help)
            break


def render_saved_trace(tr, t, show_help, key):
    # Streamlit's default expander evaluates and sends children while closed.
    # Tracking open state lets us render only the requested answer and stage.
    panel = st.expander(t("pipeline_of_answer"), key=key, on_change="rerun")
    if panel.open:
        with panel:
            render_trace_browser(tr, t, show_help, key)


def render_index_split(report, t, show_help):
    _explain(t, "ie1", show_help)
    columns = st.columns(4)
    columns[0].metric(t("idx_bytes"), report.source_bytes)
    columns[1].metric(t("idx_blocks"), report.blocks)
    columns[2].metric(t("idx_chunks"), len(report.chunks))
    columns[3].metric(t("idx_skipped"), report.skipped)
    frame = pd.DataFrame(
        {
            "#": [chunk.index + 1 for chunk in report.chunks],
            t("col_title"): [chunk.title for chunk in report.chunks],
            t("col_chars"): [len(chunk.raw) for chunk in report.chunks],
        }
    )
    st.dataframe(frame, hide_index=True)


def render_index_clean(report, t, show_help):
    _explain(t, "ie2", show_help)
    sample = report.chunks[0]
    st.markdown(f"**{t('raw')}**")
    st.text(sample.title)
    st.code(sample.raw, language=None, wrap_lines=True)
    st.markdown(f"**{t('cleaned')}**")
    st.code(sample.cleaned, language=None, wrap_lines=True)
    removed = sorted({char for chunk in report.chunks for char in chunk.removed})
    if removed:
        st.markdown(f"**{t('removed')}**")
        st.code("   ".join(removed), language=None)
    else:
        st.caption(t("none_removed"))


def render_index_tokens(report, t, show_help):
    _explain(t, "ie3", show_help)
    counts = [len(chunk.tokens) for chunk in report.chunks]
    columns = st.columns(3)
    columns[0].metric(t("idx_total_tokens"), sum(counts))
    columns[1].metric(t("idx_avg_tokens"), f"{sum(counts) / len(counts):.1f}")
    columns[2].metric(t("idx_max_tokens"), max(counts))
    frame = pd.DataFrame(
        {"tokens": counts},
        index=[f"{chunk.index + 1:02d}" for chunk in report.chunks],
    )
    st.bar_chart(frame)
    st.caption(t("idx_sample"))
    st.code("  │  ".join(report.chunks[0].tokens[:80]), language=None, wrap_lines=True)


def render_index_embed(report, t, show_help):
    _explain(t, "ie4", show_help)
    average = sum(report.norms) / len(report.norms) if report.norms else 0.0
    columns = st.columns(4)
    columns[0].metric(t("idx_dims"), report.dims)
    columns[1].metric(t("tok_model"), _na(report.model_tokens))
    columns[2].metric(t("idx_embed_time"), f"{report.embed_millis / 1000:.2f}")
    columns[3].metric(t("idx_avg_norm"), f"{average:.3f}")
    st.caption(t("vec_first"))
    st.bar_chart(pd.DataFrame({"value": report.sample_vector}))
    st.caption(t("idx_map"))
    frame = pd.DataFrame([{"x": x, "y": y, "kind": t("k_faq")} for x, y in report.map_rows])
    st.scatter_chart(frame, x="x", y="y", color="kind")


def render_index_store(report, t, show_help):
    _explain(t, "ie5", show_help)
    info = report.info
    columns = st.columns(4)
    columns[0].metric(t("idx_stored"), report.stored)
    columns[1].metric(t("idx_space"), info.get("space", "cosine"))
    columns[2].metric(t("idx_model"), info.get("embed_model", ""))
    columns[3].metric(t("idx_dims"), report.dims)
    st.caption(t("idx_path"))
    st.code(info.get("path", ""), language=None)


def render_index_test(report, t, show_help):
    _explain(t, "ie6", show_help)
    rows = report.selftest
    if not rows:
        st.caption(t("skipped"))
        return
    hits = sum(1 for row in rows if row.rank == 1)
    st.metric(t("idx_acc"), f"{hits}/{len(rows)}")
    frame = pd.DataFrame(
        {
            t("col_title"): [row.title for row in rows],
            t("col_rank"): [str(row.rank) if row.rank else "-" for row in rows],
            t("col_distance"): [f"{row.distance:.3f}" if row.distance is not None else "-" for row in rows],
            t("col_result"): [
                f"✅ {t('idx_pass')}" if row.rank == 1 else f"❌ {t('idx_fail')}" for row in rows
            ],
        }
    )
    st.dataframe(frame, hide_index=True)


INDEX_STAGES = (
    ("i1", render_index_split),
    ("i2", render_index_clean),
    ("i3", render_index_tokens),
    ("i4", render_index_embed),
    ("i5", render_index_store),
    ("i6", render_index_test),
)

INDEX_RENDERERS = dict(INDEX_STAGES)


def render_index_report(report, t, show_help):
    for key, renderer in INDEX_STAGES:
        st.markdown(f"##### {t(key)}")
        renderer(report, t, show_help)
