
import streamlit as st
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))
from rag_engine import HRPolicyRAG, HARD_MAX_DISTANCE

st.set_page_config(
    page_title="HR Policy Q&A Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("📄 HR Policy Q&A Assistant")
st.caption(
    "An extractive Retrieval-Augmented Generation (RAG) portfolio prototype"
)

st.info(
    "This demo uses fictional sample HR policies for learning purposes. "
    "Do not use it to make real employment, legal, or HR decisions."
)

with st.sidebar:
    st.header("Document")

    uploaded = st.file_uploader(
        "Upload an HR policy PDF",
        type=["pdf"]
    )

    top_k = st.slider(
        "Retrieved passages",
        min_value=1,
        max_value=5,
        value=3
    )

    max_distance = st.slider(
        "Retrieval distance threshold",
        min_value=0.30,
        max_value=HARD_MAX_DISTANCE,
        value=0.50,
        step=0.05,
        help=(
            "The default is 0.50 to reduce false rejections. "
            "Sentence-level keyword matching still guards against "
            "unsupported answers."
        )
    )

    st.caption("Embedding model: all-MiniLM-L6-v2")
    st.caption("Answer method: extractive sentence selection")


if "rag" not in st.session_state:
    st.session_state.rag = None

if "indexed_name" not in st.session_state:
    st.session_state.indexed_name = None


if uploaded:
    if st.session_state.indexed_name != uploaded.name:

        with st.spinner(
            "Loading the embedding model and indexing the PDF..."
        ):
            try:
                rag = HRPolicyRAG()

                count = rag.index_pdf(
                    uploaded.getvalue(),
                    uploaded.name
                )

                st.session_state.rag = rag
                st.session_state.indexed_name = uploaded.name

                st.success(
                    f"Indexed {count} policy passages from {uploaded.name}."
                )

            except Exception as exc:
                st.session_state.rag = None
                st.error(f"Could not process this PDF: {exc}")


if st.session_state.rag:

    st.subheader("Ask a question about the policy")

    question = st.text_input(
        "Your question",
        placeholder="How many annual leave days do employees receive?"
    )

    if st.button(
        "Get answer",
        type="primary",
        disabled=not question.strip()
    ):

        with st.spinner("Searching the policy..."):

            try:
                result = st.session_state.rag.answer(
                    question,
                    top_k=top_k,
                    max_distance=max_distance
                )

                st.markdown("### Answer")
                st.write(result["answer"])

                if result["sources"]:

                    st.markdown("### Sources")

                    for source in result["sources"]:

                        st.markdown(
                            f"**{source.source} — page {source.page}** "
                            f"(distance: `{source.distance:.3f}`)"
                        )

                        st.write(source.text)

                else:

                    st.warning(
                        "No sufficiently relevant supporting sentence was found. "
                        "The assistant abstained instead of guessing."
                    )

                    with st.expander("See retrieved passages"):

                        for item in result["retrieved"]:

                            st.markdown(
                                f"**Page {item.page}** — "
                                f"distance `{item.distance:.3f}`"
                            )

                            st.write(item.text)

            except Exception as exc:
                st.error(f"Something went wrong: {exc}")


else:

    st.markdown(
        """
        ### What this prototype demonstrates

        1. Upload a policy PDF.
        2. Extract and split its text into policy-specific passages.
        3. Convert passages into semantic embeddings.
        4. Retrieve relevant passages using ChromaDB.
        5. Select answer sentences directly from the retrieved source text.
        6. Display source pages so answers can be verified.
        """
    )
