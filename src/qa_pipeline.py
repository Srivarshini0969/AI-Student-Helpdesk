"""LangChain question answering grounded in retrieved college documents."""

from __future__ import annotations

import os
from dataclasses import dataclass

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.document_index import DocumentIndex, RetrievedSource

UNKNOWN_ANSWER = (
    "I couldn't find this information in the available college documents. "
    "Please check with the relevant college office."
)

SYSTEM_PROMPT = """You are a careful student helpdesk assistant.
Answer the student's question using only the supplied college-document excerpts.
Do not infer or invent policies, dates, amounts, deadlines, or procedures.
If the excerpts do not explicitly answer the question, say that the documents
do not contain the answer and advise the student to confirm with the college.
Keep the response concise. The source list is shown separately."""


@dataclass(frozen=True)
class HelpdeskAnswer:
    answer: str
    sources: list[RetrievedSource]


class ConfigurationError(RuntimeError):
    """Raised when a live Gemini response is requested without credentials."""


class QuestionAnsweringPipeline:
    def __init__(self, document_index: DocumentIndex, llm=None) -> None:
        self.document_index = document_index
        self._injected_llm = llm

    def answer(self, question: str) -> HelpdeskAnswer:
        sources = self.document_index.retrieve(question)
        if not sources:
            return HelpdeskAnswer(answer=UNKNOWN_ANSWER, sources=[])

        source_context = "\n\n".join(
            f"[{source.filename}{f', page {source.page}' if source.page else ''}]\n{source.text}"
            for source in sources
        )
        chain = self._build_chain()
        answer = chain.invoke({"question": question, "context": source_context}).strip()
        if not answer:
            raise RuntimeError("The language model returned an empty answer.")
        if any(source.filename.upper().startswith("DEMO_ONLY") for source in sources):
            answer = f"DEMO ONLY — not official college policy.\n\n{answer}"
        return HelpdeskAnswer(answer=answer, sources=sources)

    def _build_chain(self):
        llm = self._injected_llm or self._create_gemini_model()
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", "Student question:\n{question}\n\nDocument excerpts:\n{context}"),
            ]
        )
        return prompt | llm | StrOutputParser()

    @staticmethod
    def _create_gemini_model():
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ConfigurationError(
                "GEMINI_API_KEY is not set. Add it to a local .env file to enable live answers."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            google_api_key=api_key,
            temperature=0,
        )
