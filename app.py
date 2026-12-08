import streamlit as st

from config.settings import (
    INDEX_CACHE_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SAMPLE_DATA_DIR,
    SMALL_CSV_FILES,
)
from src.chunking.text_chunking import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    estimate_chunk_count,
)
from src.embeddings.embedding_model import EmbeddingModel
from src.ingestion.document_loader import load_all_documents
from src.pipeline.rag_pipeline import RAGPipeline
from src.retrieval.retriever import Retriever


def load_project_documents(status_callback=None):
    if status_callback is not None:
        status_callback("Loading sample documents...")
    documents = load_all_documents(SAMPLE_DATA_DIR)
    if status_callback is not None:
        status_callback("Loading processed documents...")
    documents.extend(load_all_documents(PROCESSED_DATA_DIR))
    if status_callback is not None:
        status_callback("Loading selected CSV data...")
    documents.extend(
        load_all_documents(RAW_DATA_DIR, file_names=SMALL_CSV_FILES)
    )
    return documents


@st.cache_resource(show_spinner=False)
def get_embedding_model():
    return EmbeddingModel()


def format_duration(seconds):
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    if minutes >= 60:
        hours, minutes = divmod(minutes, 60)
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def initialize_pipeline(chunk_size, overlap, progress_callback, status_callback):
    documents = load_project_documents(status_callback)
    status_callback("Estimating index size...")
    estimated_chunks = estimate_chunk_count(documents, chunk_size, overlap)

    def report_progress(indexed_chunks, elapsed):
        progress_callback(indexed_chunks, elapsed, estimated_chunks)

    status_callback("Loading embedding model...")
    pipeline = RAGPipeline(
        retriever=Retriever(embedding_model=get_embedding_model()),
        chunk_size=chunk_size,
        overlap=overlap,
        index_cache_dir=INDEX_CACHE_DIR,
    )
    status_callback("Checking saved index and preparing document search...")
    total_chunks = pipeline.index_documents(
        documents,
        batch_size=128,
        progress_callback=report_progress,
    )

    counts = {
        "documents": len(documents),
        "pdfs": sum(
            document["metadata"]["file_type"] == "pdf"
            for document in documents
        ),
        "csv_rows": sum(
            document["metadata"]["file_type"] == "csv"
            for document in documents
        ),
        "text_files": sum(
            document["metadata"]["file_type"] == "txt"
            for document in documents
        ),
        "chunks": total_chunks,
        "cache_hit": pipeline.index_cache_hit,
    }
    return pipeline, counts


def source_label(chunk):
    metadata = chunk.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    source = chunk.get("filename") or metadata.get("source") or "Unknown source"
    row_number = metadata.get("row_number")
    if row_number is not None:
        source = f"{source}, row {row_number}"
    return source


def render_sources(results):
    if not results:
        return

    with st.expander("Retrieved sources"):
        for index, result in enumerate(results, start=1):
            chunk = result["chunk"]
            st.markdown(
                f"**{index}. {source_label(chunk)}** "
                f"— similarity {result['score']:.3f}"
            )
            st.write(chunk["content"])


def apply_custom_styles():
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background: #181818;
            color: #e6e6e6;
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        .block-container {
            max-width: 1080px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        [data-testid="stSidebar"] {
            background: #252526;
            border-right: 1px solid #a51818;
        }
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        label {
            color: #e0e0e0;
        }
        h1 {
            color: #f2f2f2;
            font-weight: 750;
            letter-spacing: -0.045em;
        }
        .medrag-eyebrow {
            color: #a51818;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.15em;
            margin-bottom: -0.5rem;
            text-transform: uppercase;
        }
        [data-testid="stCaptionContainer"] {
            color: #7e7e7e;
        }
        [data-testid="stChatMessage"] {
            background: #252526;
            border: 1px solid #3a3a3b;
            border-radius: 14px;
            box-shadow: 0 5px 18px rgba(0, 0, 0, 0.18);
            margin-bottom: 0.8rem;
            padding: 1rem 1.2rem;
        }
        [data-testid="stChatInput"] {
            background: #252526 !important;
            border: 1px solid #a51818 !important;
            border-radius: 14px;
        }
        [data-testid="stChatInput"] > div:first-child {
            background: #252526 !important;
            border-color: transparent !important;
        }
        [data-testid="stChatInput"]:focus-within {
            border-color: #a51818 !important;
            box-shadow: 0 0 0 1px #a51818;
        }
        [data-testid="stChatInput"] textarea {
            background: #252526 !important;
            color: #f2f2f2;
        }
        [data-testid="stChatInput"] textarea::placeholder {
            color: #7e7e7e;
            font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
            opacity: 1;
        }
        [data-testid="stChatInputSubmitButton"] {
            background: #a51818 !important;
            border: 1px solid #a51818 !important;
            border-radius: 50% !important;
            color: #fff !important;
        }
        [data-testid="stChatInputSubmitButton"] svg {
            display: none;
        }
        [data-testid="stChatInputSubmitButton"]::after {
            content: "✈︎";
            font-family: "Segoe UI Symbol", sans-serif;
            font-size: 1.1rem;
        }
        [data-testid="stChatInputSubmitButton"]:disabled {
            background: #7e7e7e !important;
            border-color: #7e7e7e !important;
        }
        [data-testid="stButton"] > button {
            background: #252526;
            border: 1px solid #a51818;
            border-radius: 11px;
            color: #e6e6e6;
            transition: background-color 120ms ease, border-color 120ms ease;
        }
        [data-testid="stButton"] > button:hover {
            background: #a51818;
            border-color: #a51818;
            color: #fff;
        }
        [data-testid="stExpander"] {
            background: #252526;
            border: 1px solid #3a3a3b;
            border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="MedRag", page_icon="🩺")
    apply_custom_styles()
    st.markdown(
        '<div class="medrag-eyebrow">Local medical knowledge</div>',
        unsafe_allow_html=True,
    )
    st.title("MedRag")
    st.caption(
        "Search your local medical documents. Answers are grounded in retrieved "
        "passages and generated with LM Studio."
    )

    with st.sidebar:
        st.header("Index settings")
        st.write(f"Chunk size: **{DEFAULT_CHUNK_SIZE} words**")
        st.write(f"Overlap: **{DEFAULT_OVERLAP} words**")
        top_k = st.slider("Sources to retrieve", min_value=1, max_value=10, value=3)
        if st.button("Reload documents"):
            st.session_state.pop("rag_pipeline", None)
            st.session_state.pop("index_info", None)
            st.rerun()
        st.caption(
            "Reload checks your local documents and reuses the saved index "
            "when the content is unchanged."
        )
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.rerun()

    progress = st.progress(0, text="Loading local documents and index...")
    status_text = st.empty()

    def report_progress(indexed_chunks, elapsed, estimated_chunks):
        completion = (
            min(indexed_chunks / estimated_chunks, 1.0)
            if estimated_chunks
            else 1.0
        )
        chunks_per_second = indexed_chunks / elapsed if elapsed > 0 else 0
        remaining_chunks = max(estimated_chunks - indexed_chunks, 0)
        eta = (
            format_duration(remaining_chunks / chunks_per_second)
            if chunks_per_second
            else "estimating"
        )
        progress.progress(
            completion,
            text=(
                f"Indexed {indexed_chunks:,} chunks "
                f"({format_duration(elapsed)} elapsed, ETA {eta})"
            ),
        )

    if "rag_pipeline" not in st.session_state:
        try:
            pipeline, index_info = initialize_pipeline(
                DEFAULT_CHUNK_SIZE,
                DEFAULT_OVERLAP,
                progress_callback=report_progress,
                status_callback=lambda message: progress.progress(
                    0,
                    text=message,
                ),
            )
        except (FileNotFoundError, RuntimeError, TypeError, ValueError) as error:
            progress.empty()
            status_text.error(f"Could not prepare the document index: {error}")
            st.stop()
        st.session_state.rag_pipeline = pipeline
        st.session_state.index_info = index_info
    else:
        pipeline = st.session_state.rag_pipeline
        index_info = st.session_state.index_info

    progress.progress(1.0, text="Document index ready.")
    if index_info["cache_hit"]:
        status_text.success(
            f"Loaded cached index with {index_info['chunks']:,} chunks."
        )
    else:
        status_text.success(
            f"Indexed {index_info['chunks']:,} chunks from "
            f"{index_info['documents']:,} documents."
        )

    with st.sidebar:
        st.header("Loaded data")
        st.write(f"Documents: **{index_info['documents']:,}**")
        st.write(f"PDF files: **{index_info['pdfs']:,}**")
        st.write(f"CSV rows: **{index_info['csv_rows']:,}**")
        st.write(f"Text files: **{index_info['text_files']:,}**")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            render_sources(message.get("sources", []))

    question = st.chat_input("Ask a question about your documents")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.status("Searching documents and generating an answer...") as status:
                results = pipeline.query(question, top_k=top_k)
                status.update(label="Building a grounded answer...")
                system_prompt, prompt = pipeline.prompt_builder.build(question, results)
                status.update(label="Waiting for LM Studio...")
                answer = pipeline.llm_client.generate(prompt, system_prompt)
                status.update(label="Answer ready.", state="complete")
            st.markdown(answer)
            render_sources(results)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": results,
                }
            )
        except (RuntimeError, TypeError, ValueError) as error:
            st.error(f"Could not answer the question: {error}")


if __name__ == "__main__":
    main()
