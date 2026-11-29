"""Streamlit interface for the AI-Based Student Helpdesk."""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path

import streamlit as st

from src.agents import AutoGenCoordinator
from src.config import DATA_DIR, STORAGE_DIR
from src.document_index import DocumentIndex, SUPPORTED_EXTENSIONS, describe_sources
from src.qa_pipeline import ConfigurationError, QuestionAnsweringPipeline

PROJECT_TITLE = "AI-Based Student Helpdesk"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@st.cache_resource
def get_document_index() -> DocumentIndex:
    index = DocumentIndex(DATA_DIR, STORAGE_DIR)
    index.load_or_build()
    return index


def _safe_exception_message(error: Exception) -> str:
    message = str(error)
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        message = message.replace(api_key, "[redacted]")
    return f"{type(error).__name__}: {message}"


def _save_upload(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("Only PDF, TXT, and MD documents can be added.")
    content = uploaded_file.getvalue()
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Each uploaded document must be 20 MB or smaller.")
    safe_name = re.sub(r"[^A-Za-z0-9._ -]", "_", Path(uploaded_file.name).name)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    destination = DATA_DIR / safe_name
    if destination.exists():
        stem, extension = destination.stem, destination.suffix
        number = 2
        while destination.exists():
            destination = DATA_DIR / f"{stem}_{number}{extension}"
            number += 1
    destination.write_bytes(content)
    return destination


def main() -> None:
    st.set_page_config(page_title=PROJECT_TITLE, page_icon="🎓", layout="wide")
    st.title(PROJECT_TITLE)
    st.caption(
        "Ask questions about college documents. Answers are grounded in the files "
        "currently indexed in the local data folder."
    )

    st.info(
        "The included documents are **DEMO ONLY** examples, not actual college rules. "
        "Remove them and add official documents before relying on answers."
    )

    try:
        document_index = get_document_index()
    except Exception as error:
        st.error(f"Could not load the document index. {_safe_exception_message(error)}")
        document_index = None

    with st.sidebar:
        st.header("Documents")
        if document_index is not None:
            documents = document_index.available_source_names()
            if documents:
                st.write("Available source documents:")
                for filename in documents:
                    st.write(f"- {filename}")
            else:
                st.warning("No supported documents are available.")
        else:
            st.warning("The index is unavailable until the error above is resolved.")

        uploaded_files = st.file_uploader(
            "Add PDF, TXT, or MD documents",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        if st.button("Add documents and rebuild index", disabled=not uploaded_files):
            try:
                saved = [_save_upload(file) for file in uploaded_files]
                get_document_index.clear()
                rebuilt_index = DocumentIndex(DATA_DIR, STORAGE_DIR)
                count = rebuilt_index.rebuild()
                get_document_index()
                st.success(f"Added {len(saved)} file(s); indexed {count} document page(s).")
                st.rerun()
            except Exception as error:
                st.error(f"Could not add or index the documents. {_safe_exception_message(error)}")

        if st.button("Rebuild index from data folder"):
            try:
                get_document_index.clear()
                rebuilt_index = DocumentIndex(DATA_DIR, STORAGE_DIR)
                count = rebuilt_index.rebuild()
                get_document_index()
                st.success(f"Index rebuilt from {count} document page(s).")
                st.rerun()
            except Exception as error:
                st.error(f"Could not rebuild the index. {_safe_exception_message(error)}")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                st.caption("Sources: " + "; ".join(message["sources"]))

    question = st.chat_input("Ask a question about college documents...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            if document_index is None:
                st.error("The document index is not available. See the error above.")
            else:
                with st.spinner("Searching documents and preparing an answer..."):
                    try:
                        pipeline = QuestionAnsweringPipeline(document_index)
                        coordinator = AutoGenCoordinator(pipeline.answer)
                        result = asyncio.run(coordinator.answer(question))
                        source_labels = describe_sources(result.sources)
                        st.markdown(result.answer)
                        if source_labels:
                            st.caption("Sources: " + "; ".join(source_labels))
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": result.answer,
                                "sources": source_labels,
                            }
                        )
                    except ConfigurationError as error:
                        st.error(
                            f"{error} See the README section 'API configuration' for setup."
                        )
                    except Exception as error:
                        st.error(
                            "The answer could not be generated. Check the document files, "
                            "Gemini configuration, and network connection. "
                            + _safe_exception_message(error)
                        )


if __name__ == "__main__":
    main()
