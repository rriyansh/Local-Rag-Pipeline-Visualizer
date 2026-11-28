"""Streamlit UI that shows every RAG pipeline step for each query."""

import streamlit as st

import config
import ingest
import rag

st.set_page_config(page_title="Local RAG Pipeline Visualizer", page_icon="🔍", layout="wide")
st.title("🔍 Local RAG Pipeline Visualizer")
st.caption("100% offline: Ollama + ChromaDB. Answers come only from the local FAQ data.")

# ---------------------------- sidebar ----------------------------
with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 5, config.TOP_K)
    max_distance = st.slider(
        "Relevance cutoff (cosine distance)", 0.1, 1.0, config.MAX_DISTANCE, 0.01,
        help="Chunks farther than this are treated as irrelevant. Lower = stricter.",
    )
    st.divider()
    st.write(f"**Chat model:** `{config.CHAT_MODEL}`")
    st.write(f"**Embedding model:** `{config.EMBED_MODEL}`")
    if st.button("Re-ingest FAQs"):
        with st.spinner("Embedding FAQs locally..."):
            count = ingest.run()
        st.success(f"Ingested {count} chunks.")

error = rag.check_ollama()
if error:
    st.error(error)
    st.stop()

if rag.get_collection().count() == 0:
    st.warning("The vector store is empty. Click **Re-ingest FAQs** in the sidebar.")
    st.stop()

# ---------------------------- chat history ----------------------------
if "history" not in st.session_state:
    st.session_state.history = []

for item in st.session_state.history:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])

# ---------------------------- pipeline ----------------------------
query = st.chat_input("Ask a customer support question...")

if query:
    st.session_state.history.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        # Step 1: text cleansing
        with st.status("Step 1: Text cleansing", expanded=True) as s1:
            cleaned = rag.clean_text(query)
            col_a, col_b = st.columns(2)
            col_a.markdown("**Raw input**")
            col_a.code(cleaned.raw, language=None)
            col_b.markdown("**Cleaned text**")
            col_b.code(cleaned.cleaned, language=None)
            if cleaned.removed_chars:
                st.write("Removed characters:", " ".join(f"`{c}`" for c in cleaned.removed_chars))
            else:
                st.write("No special characters needed removal.")
            s1.update(label="Step 1: Text cleansing ✅", state="complete")

        # Step 2: embedding generation
        with st.status("Step 2: Embedding generation (local)", expanded=True) as s2:
            st.write(f"Converting text to a vector with `{config.EMBED_MODEL}` via Ollama...")
            vec = rag.embed(cleaned.cleaned)
            info = rag.vector_summary(vec)
            c1, c2, c3 = st.columns(3)
            c1.metric("Dimensions", info["dimensions"])
            c2.metric("Vector norm", info["norm"])
            c3.metric("Model", info["model"])
            st.write("First 8 values:", info["first_values"])
            s2.update(label="Step 2: Embedding generation ✅", state="complete")

        # Step 3: retrieval match
        with st.status("Step 3: Retrieval match (ChromaDB)", expanded=True) as s3:
            retrieved = rag.retrieve(vec, top_k, max_distance)
            for i, chunk in enumerate(retrieved, start=1):
                icon = "🟢" if chunk.relevant else "🔴"
                st.markdown(
                    f"{icon} **Match {i}** · cosine distance `{chunk.distance:.3f}` "
                    f"({'used' if chunk.relevant else 'below relevance cutoff, discarded'})"
                )
                st.code(chunk.text, language=None)
            relevant = [c for c in retrieved if c.relevant]
            s3.update(
                label=f"Step 3: Retrieval match ✅ ({len(relevant)} relevant)",
                state="complete",
            )

        # Step 4: prompt construction
        with st.status("Step 4: Prompt construction", expanded=True) as s4:
            messages = rag.build_messages(relevant, cleaned.cleaned)
            st.code(rag.format_prompt_for_display(messages), language=None)
            s4.update(label="Step 4: Prompt construction ✅", state="complete")

        # Step 5: generation
        if not relevant:
            # Strict grounding: nothing relevant was found, so skip the model entirely.
            st.info("No relevant context found. The model was not called.")
            answer = config.REFUSAL
            st.markdown(answer)
        else:
            st.caption(f"Step 5: Generating with `{config.CHAT_MODEL}` (offline)")
            answer = st.write_stream(rag.generate_stream(messages))

    st.session_state.history.append({"role": "assistant", "content": answer})
