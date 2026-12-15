#!/usr/bin/env python3
"""Override bundled model pricing and observe the cost on an LLM call."""

import asyncio

from identark import LLMResponse, Message, Role, TokenUsage
from identark.pricing import estimate_cost, get_pricing, set_pricing_table
from identark.testing import MockGateway

INPUT_TOKENS = 1_000
OUTPUT_TOKENS = 500


def response_for(model: str) -> LLMResponse:
    """Build a deterministic response priced with the active pricing table."""
    return LLMResponse(
        message=Message(role=Role.ASSISTANT, content="Example response"),
        cost_usd=estimate_cost(model, INPUT_TOKENS, OUTPUT_TOKENS),
        model=model,
        finish_reason="stop",
        usage=TokenUsage(
            input_tokens=INPUT_TOKENS,
            output_tokens=OUTPUT_TOKENS,
            total_tokens=INPUT_TOKENS + OUTPUT_TOKENS,
        ),
    )


async def run_call(model: str) -> LLMResponse:
    """Run a network-free call whose response uses the current model rate."""
    gateway = MockGateway(responses=[response_for(model)])
    return await gateway.invoke_llm(
        [Message(role=Role.USER, content="Show me the active rate")]
    )


async def main() -> None:
    model = "gpt-4o-mini"

    bundled_rate = get_pricing(model)
    bundled_call = await run_call(model)
    print(f"Bundled {model} rate: {bundled_rate}")
    print(f"Bundled call cost: ${bundled_call.cost_usd:.6f}")

    # Override an existing model when your provider has negotiated rates.
    set_pricing_table({model: {"input": 1.00, "output": 2.00}})
    overridden_call = await run_call(model)
    print(f"Overridden {model} rate: {get_pricing(model)}")
    print(f"Overridden call cost: ${overridden_call.cost_usd:.6f}")

    custom_model = "acme-self-hosted"
    fallback_call = await run_call(custom_model)
    print(f"Unknown model rate: {get_pricing(custom_model)}")
    print(f"Fallback call cost: ${fallback_call.cost_usd:.6f}")

    # Register models from private deployments or providers not bundled yet.
    set_pricing_table({custom_model: {"input": 0.05, "output": 0.10}})
    custom_call = await run_call(custom_model)
    print(f"Custom {custom_model} rate: {get_pricing(custom_model)}")
    print(f"Custom call cost: ${custom_call.cost_usd:.6f}")


if __name__ == "__main__":
    asyncio.run(main())
