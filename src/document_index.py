"""Local document loading, indexing, retrieval, and source metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from llama_index.core import SimpleKeywordTableIndex, SimpleDirectoryReader, StorageContext, load_index_from_storage
from llama_index.core.data_structs.data_structs import KeywordTable
from llama_index.core.llms.mock import MockLLM
from llama_index.core.schema import NodeWithScore

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
STOP_WORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "can", "do", "does",
    "for", "from", "give", "how", "i", "in", "is", "it", "me", "of", "on",
    "or", "please", "should", "tell", "the", "there", "to", "what", "when",
    "where", "which", "who", "with", "would", "you",
}
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
QUERY_ALIASES = {
    "exam": ("examination", "examinations"),
    "exams": ("examination", "examinations"),
    "examinations": ("examination",),
    "register": ("registration",),
    "registered": ("registration",),
    "receipt": ("receipts",),
    "receipts": ("receipt",),
}
CANONICAL_TOKENS = {
    "exam": "examination",
    "exams": "examination",
    "examinations": "examination",
    "register": "registration",
    "registered": "registration",
    "receipts": "receipt",
}


@dataclass(frozen=True)
class RetrievedSource:
    filename: str
    page: str | None
    text: str


class DocumentIndex:
    """A persisted LlamaIndex keyword index for local PDF and text documents."""

    def __init__(self, data_dir: Path, storage_dir: Path) -> None:
        self.data_dir = data_dir
        self.storage_dir = storage_dir
        self._index: SimpleKeywordTableIndex | None = None

    def list_documents(self) -> list[Path]:
        if not self.data_dir.exists():
            return []
        return sorted(
            path
            for path in self.data_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )

    def load_or_build(self) -> None:
        if self.storage_dir.exists() and any(self.storage_dir.glob("*.json")):
            storage_context = StorageContext.from_defaults(persist_dir=str(self.storage_dir))
            loaded_index = load_index_from_storage(storage_context, llm=MockLLM())
            if not isinstance(loaded_index.index_struct, KeywordTable):
                raise TypeError("Stored index is not a LlamaIndex keyword table index.")
            self._index = SimpleKeywordTableIndex(
                index_struct=loaded_index.index_struct,
                storage_context=storage_context,
                llm=MockLLM(),
            )
            return
        self.rebuild()

    def rebuild(self) -> int:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if not self.list_documents():
            self._index = None
            raise FileNotFoundError(
                f"No supported documents were found in {self.data_dir}. Add PDF, TXT, or MD files."
            )
        reader = SimpleDirectoryReader(
            input_dir=str(self.data_dir),
            recursive=True,
            required_exts=sorted(SUPPORTED_EXTENSIONS),
            filename_as_id=True,
        )
        documents = reader.load_data()
        if not documents:
            self._index = None
            raise ValueError("Supported document files were found, but none contained readable text.")
        index = SimpleKeywordTableIndex.from_documents(
            documents,
            show_progress=False,
            max_keywords_per_chunk=100,
            llm=MockLLM(),
        )
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        index.storage_context.persist(persist_dir=str(self.storage_dir))
        self._index = index
        return len(documents)

    def retrieve(self, question: str, top_k: int = 6) -> list[RetrievedSource]:
        if not question.strip():
            return []
        if self._index is None:
            raise RuntimeError("The document index is not loaded. Build or load it before retrieval.")

        retriever = self._index.as_retriever(similarity_top_k=top_k)
        query_terms = [
            alias
            for token in TOKEN_PATTERN.findall(question.lower())
            for alias in QUERY_ALIASES.get(token, ())
        ]
        expanded_question = " ".join((question, *query_terms))
        retrieved_nodes = retriever.retrieve(expanded_question)
        scored_nodes = [
            (self._overlap_score(question, item), item)
            for item in retrieved_nodes
        ]
        relevant_nodes = [(score, item) for score, item in scored_nodes if score > 0]
        relevant_nodes.sort(key=lambda pair: pair[0], reverse=True)

        sources: list[RetrievedSource] = []
        seen: set[tuple[str, str | None, str]] = set()
        for _, item in relevant_nodes[:top_k]:
            source = self._source_from_node(item)
            identity = (source.filename, source.page, source.text)
            if identity not in seen:
                seen.add(identity)
                sources.append(source)
        return sources

    def available_source_names(self) -> list[str]:
        return [path.name for path in self.list_documents()]

    @staticmethod
    def _tokens(value: str) -> set[str]:
        return {
            CANONICAL_TOKENS.get(token, token)
            for token in TOKEN_PATTERN.findall(value.lower())
            if token not in STOP_WORDS and len(token) > 1
        }

    @classmethod
    def _overlap_score(cls, question: str, item: NodeWithScore) -> int:
        question_tokens = cls._tokens(question)
        text_tokens = cls._tokens(item.node.get_content())
        return len(question_tokens & text_tokens)

    @staticmethod
    def _source_from_node(item: NodeWithScore) -> RetrievedSource:
        metadata = item.node.metadata
        filename = str(metadata.get("file_name") or metadata.get("filename") or "Unknown source")
        page = metadata.get("page_label")
        if page is None:
            page = metadata.get("page_number")
        return RetrievedSource(
            filename=Path(filename).name,
            page=str(page) if page is not None else None,
            text=item.node.get_content().strip(),
        )


def describe_sources(sources: Iterable[RetrievedSource]) -> list[str]:
    """Format distinct filenames and page labels for display."""
    descriptions: list[str] = []
    for source in sources:
        label = source.filename
        if source.page:
            label = f"{label}, page {source.page}"
        if label not in descriptions:
            descriptions.append(label)
    return descriptions
