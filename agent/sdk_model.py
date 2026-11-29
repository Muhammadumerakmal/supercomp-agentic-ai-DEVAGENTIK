"""Official OpenAI Agents SDK model adapter for the supplied competition model.

The competition gateway is represented by the ``model`` argument passed to
``run(case, tools, model)``.  This adapter implements the Agents SDK's official
``Model`` interface and delegates every model request to that supplied object,
so the SDK manages orchestration while the competition gateway keeps ownership
of authentication, usage accounting and its per-case call limit.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from agents.items import ModelResponse, TResponseInputItem, TResponseStreamEvent
from agents.model_settings import ModelSettings
from agents.models.chatcmpl_converter import Converter
from agents.models.interface import (
    Handoff,
    Model,
    ModelTracing,
)
from agents.agent_output import AgentOutputSchemaBase
from agents.tool import Tool
from agents.usage import Usage
from openai import Omit, omit

from .model import MAX_CALLS_PER_CASE, ModelLimitError

MAX_OUTPUT_TOKENS = 150
MODEL_TIME_RESERVE_SECONDS = 8.0
# Each call is bounded so several tool turns still fit inside the 60-second
# per-message limit, including a rate-limited provider's internal retries.
MODEL_CALL_TIMEOUT_SECONDS = 12.0


class CompetitionModelAdapter(Model):
    """Adapt ``agent.model.Model`` to the official Agents SDK ``Model`` API."""

    def __init__(self, supplied_model: Any, case_context: Any | None = None) -> None:
        self._supplied = supplied_model
        if supplied_model is None:
            raise ValueError("the competition model is required")

        self._case_context = case_context
        client = getattr(supplied_model, "client", None)
        self._base_url = str(getattr(client, "base_url", "") or "")
        name = getattr(supplied_model, "name", None)
        self.model = str(name) if name else "competition-model"

    @property
    def base_url(self) -> str:
        return self._base_url

    def _non_omit(self, value: Any) -> Any:
        return None if isinstance(value, Omit) or value is omit else value

    async def get_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        *,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: Any | None = None,
    ) -> ModelResponse:
        if prompt is not None or previous_response_id or conversation_id:
            raise ValueError(
                "competition model supports stateless Chat Completions only"
            )

        before = self._usage_snapshot()
        if before[0] >= MAX_CALLS_PER_CASE:
            raise ModelLimitError("the per-case model call limit has been reached")
        if self._case_context is not None:
            remaining = float(self._case_context.remaining_seconds())
            if remaining < MODEL_TIME_RESERVE_SECONDS:
                raise TimeoutError("not enough time remains for a model call")

        messages = Converter.items_to_messages(
            input,
            model=self.model,
            base_url=self.base_url,
        )
        if system_instructions:
            messages.insert(0, {"content": system_instructions, "role": "system"})

        converted_tools = [Converter.tool_to_openai(tool) for tool in tools]
        create_kwargs: dict[str, Any] = {}
        tool_choice = self._non_omit(Converter.convert_tool_choice(model_settings.tool_choice))
        response_format = self._non_omit(Converter.convert_response_format(output_schema))
        parallel = self._non_omit(model_settings.parallel_tool_calls)
        if tool_choice is not None:
            create_kwargs["tool_choice"] = tool_choice
        if response_format is not None:
            create_kwargs["response_format"] = response_format
        if converted_tools and parallel is not None:
            create_kwargs["parallel_tool_calls"] = parallel

        max_tokens = min(model_settings.max_tokens or MAX_OUTPUT_TOKENS, MAX_OUTPUT_TOKENS)
        message = await asyncio.to_thread(
            self._supplied.chat,
            messages,
            tools=converted_tools,
            max_tokens=max_tokens,
            timeout=MODEL_CALL_TIMEOUT_SECONDS,
            **create_kwargs,
        )
        after = self._usage_snapshot()

        usage = Usage(
            requests=1,
            input_tokens=max(0, after[1] - before[1]),
            output_tokens=max(0, after[2] - before[2]),
            total_tokens=max(
                0, (after[1] - before[1]) + (after[2] - before[2])
            ),
        )
        items = Converter.message_to_output_items(
            message,
            provider_data={"model": self.model},
        )
        return ModelResponse(output=items, usage=usage, response_id=None)

    async def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        *,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: Any | None = None,
    ) -> AsyncIterator[TResponseStreamEvent]:
        raise NotImplementedError("competition runs use non-streaming model calls")
        yield  # pragma: no cover - keeps this an async generator

    def _usage_snapshot(self) -> tuple[int, int, int, int]:
        usage = getattr(self._supplied, "case", None)
        return (
            int(getattr(usage, "calls", 0) or 0),
            int(getattr(usage, "input_tokens", 0) or 0),
            int(getattr(usage, "output_tokens", 0) or 0),
            int(getattr(usage, "cached_tokens", 0) or 0),
        )
