"""Offline tests for retrieval, source metadata, grounding, and missing credentials."""

import csv
import asyncio
import json
from pathlib import Path

import pytest
from autogen_core import FunctionCall
from autogen_core.models import CreateResult, RequestUsage
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from src.agents import AutoGenCoordinator
from src.document_index import DocumentIndex
from src.qa_pipeline import (
    ConfigurationError,
    QuestionAnsweringPipeline,
    UNKNOWN_ANSWER,
)

PROJECT_ROOT = Path(__file__).resolve().parent


@pytest.fixture
def document_index(tmp_path: Path) -> DocumentIndex:
    index = DocumentIndex(PROJECT_ROOT / "data", tmp_path / "storage")
    index.rebuild()
    return index


def test_retrieval_returns_relevant_demo_source(document_index: DocumentIndex) -> None:
    sources = document_index.retrieve("How do I apply for a bonafide certificate?")

    assert sources
    assert any(source.filename == "DEMO_ONLY_certificates_and_services.txt" for source in sources)
    assert any("student services" in source.text.lower() for source in sources)


def test_unknown_question_returns_abstention_without_calling_llm(
    document_index: DocumentIndex,
) -> None:
    pipeline = QuestionAnsweringPipeline(document_index)

    result = pipeline.answer("What is the hostel deposit refund policy?")

    assert result.answer == UNKNOWN_ANSWER
    assert result.sources == []


def test_answer_uses_mocked_langchain_model_and_marks_demo_content(
    document_index: DocumentIndex,
) -> None:
    llm = FakeListChatModel(responses=["Submit a request to student services with your student ID."])
    pipeline = QuestionAnsweringPipeline(document_index, llm=llm)

    result = pipeline.answer("How do I apply for a bonafide certificate?")

    assert result.answer.startswith("DEMO ONLY — not official college policy.")
    assert "student services" in result.answer
    assert result.sources


def test_langchain_prompt_contains_retrieved_document_context(
    document_index: DocumentIndex,
) -> None:
    captured_prompts: list[str] = []

    def respond_to_grounded_prompt(prompt) -> str:
        rendered = prompt.to_string()
        captured_prompts.append(rendered)
        assert "bonafide certificate" in rendered.lower()
        assert "student services" in rendered.lower()
        return "Ask student services."

    pipeline = QuestionAnsweringPipeline(
        document_index,
        llm=RunnableLambda(respond_to_grounded_prompt),
    )

    result = pipeline.answer("How do I apply for a bonafide certificate?")

    assert len(captured_prompts) == 1
    assert "DEMO_ONLY_certificates_and_services.txt" in captured_prompts[0]
    assert "Ask student services." in result.answer


def test_missing_api_key_is_reported_without_network_call(
    document_index: DocumentIndex,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    pipeline = QuestionAnsweringPipeline(document_index)

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY is not set"):
        pipeline.answer("How do I apply for a bonafide certificate?")


def test_autogen_coordinator_reports_missing_key_without_network_call(
    document_index: DocumentIndex,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    coordinator = AutoGenCoordinator(QuestionAnsweringPipeline(document_index).answer)

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY is not set"):
        asyncio.run(coordinator.answer("Where can I get a fee receipt?"))


def test_autogen_agent_invokes_document_qa_tool(
    document_index: DocumentIndex,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autogen_ext.models import openai as autogen_openai

    question = "How do I apply for a bonafide certificate?"
    calls: list[tuple[str, str]] = []
    pipeline = QuestionAnsweringPipeline(
        document_index,
        llm=FakeListChatModel(
            responses=["Submit a request to student services with your student ID."]
        ),
    )

    class FakeModelClient:
        model_info = {"function_calling": True, "vision": False}

        def __init__(self, **kwargs) -> None:
            self.call_count = 0

        async def create(self, messages, *, tools=(), **kwargs):
            self.call_count += 1
            if self.call_count == 1:
                assert tools
                return CreateResult(
                    finish_reason="function_calls",
                    content=[
                        FunctionCall(
                            id="call-document-qa",
                            name="answer_from_college_documents",
                            arguments=json.dumps({"student_question": question}),
                        )
                    ],
                    usage=RequestUsage(prompt_tokens=0, completion_tokens=0),
                    cached=False,
                )
            return CreateResult(
                finish_reason="stop",
                content="I used the document-answering tool.",
                usage=RequestUsage(prompt_tokens=0, completion_tokens=0),
                cached=False,
            )

        async def close(self) -> None:
            return None

    def record_answer(student_question: str):
        calls.append(("document_qa", student_question))
        return pipeline.answer(student_question)

    monkeypatch.setenv("GEMINI_API_KEY", "test-placeholder")
    monkeypatch.setattr(autogen_openai, "OpenAIChatCompletionClient", FakeModelClient)
    coordinator = AutoGenCoordinator(record_answer)

    result = asyncio.run(coordinator.answer(question))

    assert calls == [("document_qa", question)]
    assert result.answer.startswith("DEMO ONLY — not official college policy.")
    assert result.sources
    assert result.sources[0].filename == "DEMO_ONLY_certificates_and_services.txt"


def test_rebuild_persists_and_reloads_index(tmp_path: Path) -> None:
    storage_dir = tmp_path / "storage"
    first = DocumentIndex(PROJECT_ROOT / "data", storage_dir)
    indexed_count = first.rebuild()
    second = DocumentIndex(PROJECT_ROOT / "data", storage_dir)

    second.load_or_build()

    assert indexed_count > 0
    assert second.retrieve("What are the library timings?")


def test_all_evaluation_questions_match_expected_retrieval(
    document_index: DocumentIndex,
) -> None:
    with (PROJECT_ROOT / "evaluation.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            expected_retrieval = row["answerable_from_demo_documents"] == "yes"
            assert bool(document_index.retrieve(row["question"])) is expected_retrieval, row["id"]
