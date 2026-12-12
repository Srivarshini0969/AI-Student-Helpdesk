"""AutoGen AgentChat coordinator for the retrieval and QA tool."""

from __future__ import annotations

import os
from typing import Callable

from src.qa_pipeline import ConfigurationError, HelpdeskAnswer

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class AutoGenCoordinator:
    """Use an AutoGen AssistantAgent to call the document-grounded QA tool."""

    def __init__(self, answer_question: Callable[[str], HelpdeskAnswer]) -> None:
        self.answer_question = answer_question

    async def answer(self, question: str) -> HelpdeskAnswer:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ConfigurationError(
                "GEMINI_API_KEY is not set. Add it to a local .env file to enable live answers."
            )

        from autogen_agentchat.agents import AssistantAgent
        from autogen_agentchat.messages import ToolCallExecutionEvent
        from autogen_ext.models.openai import OpenAIChatCompletionClient

        tool_results: list[HelpdeskAnswer] = []

        def answer_from_college_documents(student_question: str) -> str:
            """Retrieve college-document evidence and draft a grounded answer."""
            result = self.answer_question(student_question)
            tool_results.append(result)
            return result.answer

        model_client = OpenAIChatCompletionClient(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            api_key=api_key,
            base_url=GEMINI_OPENAI_BASE_URL,
            model_info={
                "vision": False,
                "function_calling": True,
                "json_output": False,
                "family": "unknown",
                "structured_output": False,
            },
        )
        agent = AssistantAgent(
            name="student_helpdesk_coordinator",
            model_client=model_client,
            tools=[answer_from_college_documents],
            reflect_on_tool_use=True,
            system_message=(
                "You coordinate student helpdesk questions. Always call "
                "answer_from_college_documents with the student's question. "
                "Return the tool's answer without adding facts or changing its meaning."
            ),
        )
        try:
            run_result = await agent.run(task=question)
        finally:
            await model_client.close()

        if not tool_results:
            for message in run_result.messages:
                if isinstance(message, ToolCallExecutionEvent):
                    for execution in message.content:
                        if execution.is_error:
                            raise RuntimeError(
                                f"AutoGen document-answering tool failed: {execution.content}"
                            )
            raise RuntimeError(
                "The AutoGen coordinator did not invoke the document-answering tool."
            )
        return tool_results[-1]
