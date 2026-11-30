"""Bounded retries and a per-attempt timeout using MockGateway; no control plane required."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from identark import LLMResponse, Message, Role, TokenUsage
from identark.exceptions import NetworkError, RateLimitError
from identark.testing import MockGateway


class FlakyMockGateway(MockGateway):
    """Fail once with a transient network error, then use queued responses."""

    def __init__(self, response: LLMResponse) -> None:
        super().__init__(responses=[response])
        self._failures_remaining = 1

    async def invoke_llm(self, *args, **kwargs) -> LLMResponse:
        if self._failures_remaining:
            self._failures_remaining -= 1
            raise NetworkError("simulated connection reset", attempts=1)
        return await super().invoke_llm(*args, **kwargs)


async def with_retry(
    operation: Callable[[], Awaitable[LLMResponse]],
    *,
    attempts: int = 3,
    timeout_seconds: float = 1.0,
    base_delay_seconds: float = 0.05,
) -> LLMResponse:
    """Retry transient gateway errors with exponential backoff and a hard bound."""
    for attempt in range(1, attempts + 1):
        try:
            async with asyncio.timeout(timeout_seconds):
                return await operation()
        except (NetworkError, RateLimitError):
            if attempt == attempts:
                raise
            await asyncio.sleep(base_delay_seconds * 2 ** (attempt - 1))
    raise AssertionError("unreachable")


async def main() -> None:
    response = LLMResponse(
        message=Message(role=Role.ASSISTANT, content="Retry succeeded."),
        cost_usd=0.0,
        model="mock",
        finish_reason="stop",
        usage=TokenUsage(input_tokens=3, output_tokens=2, total_tokens=5),
    )
    gateway = FlakyMockGateway(response)
    messages = [Message(role=Role.USER, content="Demonstrate a bounded retry.")]

    result = await with_retry(lambda: gateway.invoke_llm(new_messages=messages))

    print(result.message.content)
    print("Attempts: 2 (one simulated failure, one success)")


if __name__ == "__main__":
    asyncio.run(main())
