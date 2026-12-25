from pathlib import Path

import streamlit as st

from rag import (ask_question, create_llm, create_vector_store,
                 generate_example_questions, source_label)

st.set_page_config(page_title="AI Docs", page_icon="🤖", layout="wide",
                   initial_sidebar_state="expanded")

css = Path(__file__).with_name("style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

for key, default in {"kb": None, "llm": None, "history": [], "examples": []}.items():
    st.session_state.setdefault(key, default)
state = st.session_state


def show_sources(docs, searched_for):
    with st.expander(f"📎 Sources ({len(docs)} passages)"):
        st.caption(f"Searched for: {searched_for}")
        for number, doc in enumerate(docs, 1):
            st.markdown(f"**[{number}] {source_label(doc)}**")
            st.text(doc.page_content)


# ---------- Sidebar ----------
with st.sidebar:
    st.header("📚 Knowledge base")
    files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)

    if st.button("⚡ Build knowledge base", type="primary", disabled=not files):
        try:
            with st.status("Building your knowledge base...") as status:
                st.write("📄 Reading and indexing documents")
                kb = create_vector_store(files)
                llm = create_llm()
                st.write("💡 Preparing example questions")
                examples = generate_example_questions(kb, llm)
                status.update(label="Knowledge base ready", state="complete")
            state.kb, state.llm, state.examples, state.history = kb, llm, examples, []
        except Exception as error:
            st.error(f"Error processing documents: {error}")

    st.divider()
    st.subheader("⚙️ Retrieval")
    modes = {"Hybrid + reranking": "hybrid_rerank",
             "Hybrid (vector + keyword)": "hybrid",
             "Vector only": "vector"}
    mode = modes[st.selectbox("Search method", list(modes))]
    multi_query = st.toggle("Multi-query expansion", value=True)
    top_k = st.slider("Passages sent to the model", 2, 8, 4)

    if state.history and st.button("🗑 Clear chat"):
        state.history = []
        st.rerun()

# ---------- Hero ----------
st.markdown("""
<div class="aurora"><i></i><i></i><i></i></div>
<div class="hero">
  <span class="badge">✦ ADVANCED RAG ASSISTANT</span>
  <h1>Your documents,<br>now conversational.</h1>
  <p>Cited answers from your PDFs, powered by Groq.</p>
</div>
<div class="pipeline">
  <span>✍️ Rewrite</span><span>🔀 Multi-query</span><span>🔎 Hybrid search</span>
  <span>🎯 Rerank</span><span>✨ Answer</span>
</div>
""", unsafe_allow_html=True)

# ---------- Main area ----------
clicked = None

if state.kb is None:
    st.info("👈 Upload a PDF in the sidebar and build the knowledge base to start.")
else:
    chunks = state.kb.chunks
    documents = len({c.metadata.get("source") for c in chunks})
    pages = len({(c.metadata.get("source"), c.metadata.get("page")) for c in chunks})
    cards = "".join(
        f'<div class="stat"><b>{value}</b><small>{label}</small></div>'
        for value, label in [(documents, "Documents"), (pages, "Pages"), (len(chunks), "Chunks")]
    )
    st.markdown(f'<div class="stats">{cards}</div>', unsafe_allow_html=True)

    if not state.history and state.examples:
        st.caption("✨ Try one of these")
        for i, (column, text) in enumerate(zip(st.columns(len(state.examples)), state.examples)):
            if column.button(text, key=f"example_{i}"):
                clicked = text

for message in state.history:
    with st.chat_message("user", avatar="👤"):
        st.write(message["user"])
    with st.chat_message("assistant", avatar="🤖"):
        st.write(message["ai"])
        show_sources(message["sources"], message["standalone"])

typed = st.chat_input("Ask anything about your documents...", disabled=state.kb is None)
question = (typed or clicked or "").strip()

if question and state.kb is not None:
    with st.chat_message("user", avatar="👤"):
        st.write(question)
    with st.chat_message("assistant", avatar="🤖"):
        try:
            with st.status("Working on it...") as status:
                stream, sources, standalone = ask_question(
                    question, state.kb, state.llm, state.history,
                    on_step=lambda text: status.update(label=text),
                    mode=mode, multi_query=multi_query, top_k=top_k,
                )
                status.update(label="Passages found", state="complete")
            answer = st.write_stream(stream)
        except Exception as error:
            st.error(f"Could not answer: {error}")
            st.stop()
    state.history.append({"user": question, "ai": answer,
                          "sources": sources, "standalone": standalone})
    st.rerun()
