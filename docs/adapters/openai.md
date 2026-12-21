# OpenAI Integration

OpenAI integration for IdentArk through the official `openai` Python SDK.

## Installation

```bash
pip install identark[openai]
```

## Quick Start

```python
import asyncio
import os

from openai import AsyncOpenAI

from identark import DirectGateway, Message, Role


async def main() -> None:
    gateway = DirectGateway(
        llm_client=AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"]),
        model="gpt-4o-mini",
    )
    response = await gateway.invoke_llm(
        [Message(role=Role.USER, content="Explain capability-based security briefly.")]
    )
    print(response.message.content)
    print(f"Cost: ${response.cost_usd:.6f}")


asyncio.run(main())
```

## Supported Models

IdentArk can call any chat-completions model accepted by the configured OpenAI client. The bundled
cost estimator includes these model identifiers:

| Model | Input / 1M tokens | Output / 1M tokens |
|---|---:|---:|
| `gpt-4o` | $2.50 | $10.00 |
| `gpt-4o-mini` | $0.15 | $0.60 |
| `gpt-4-turbo` | $10.00 | $30.00 |
| `gpt-3.5-turbo` | $0.50 | $1.50 |
| `o1` | $15.00 | $60.00 |
| `o1-mini` | $3.00 | $12.00 |

Prices were checked on 2026-11-28 against the [official OpenAI pricing page](https://developers.openai.com/api/docs/pricing). The table documents the SDK's bundled defaults; use a [pricing override](../../identark/pricing.py) when your deployed model or contracted rate differs.

## Configuration Options

```python
gateway = DirectGateway(
    llm_client=AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"]),
    model="gpt-4o",
    system_prompt="You are a concise security assistant.",
    cost_cap_usd=1.00,
    workspace_dir="/workspace",
    provider="openai",
)
```

## Tool Calling (Function Calling)

```python
tools = [{
    "type": "function",
    "function": {
        "name": "lookup_cve",
        "description": "Look up a CVE identifier",
        "parameters": {
            "type": "object",
            "properties": {"cve": {"type": "string"}},
            "required": ["cve"],
        },
    },
}]

response = await gateway.invoke_llm(
    [Message(role=Role.USER, content="Look up CVE-2024-3094")],
    tools=tools,
)
for call in response.tool_calls:
    print(call.function.name, call.function.arguments)
```

## Streaming

```python
async for chunk in gateway.invoke_llm_stream(
    [Message(role=Role.USER, content="Write a two-line summary.")]
):
    if chunk.content:
        print(chunk.content, end="", flush=True)
```

## Multi-Turn Conversations

`DirectGateway` retains history in memory between calls:

```python
await gateway.invoke_llm([Message(role=Role.USER, content="My name is Alex.")])
response = await gateway.invoke_llm([Message(role=Role.USER, content="What is my name?")])
print(response.message.content)
gateway.reset()
```

## Cost Tracking

```python
print(f"Session cost: ${await gateway.get_session_cost():.6f}")
```

Set `cost_cap_usd` on `DirectGateway` to raise `CostCapExceededError` before a later request would
continue an already over-budget session.

## Error Handling

IdentArk normalizes provider failures, so application code does not need to depend on OpenAI SDK
exception classes:

```python
from identark.exceptions import (
    ConfigurationError,
    ContentPolicyError,
    CostCapExceededError,
    ProviderError,
    RateLimitError,
)

try:
    response = await gateway.invoke_llm(
        [Message(role=Role.USER, content="Hello")]
    )
except RateLimitError as exc:
    print(f"Retry in {exc.retry_after_seconds} seconds")
except ContentPolicyError:
    print("OpenAI rejected the content")
except CostCapExceededError:
    print("The configured IdentArk cost cap was reached")
except (ConfigurationError, ProviderError) as exc:
    print(f"OpenAI request failed: {exc}")
```

The adapter maps OpenAI-style rate-limit responses to `RateLimitError`, policy refusals to
`ContentPolicyError`, and other provider failures to `ProviderError`.

## Production: Control Plane Gateway

Move the same agent behind IdentArk's control plane without placing an OpenAI key in the agent:

```python
from identark import ControlPlaneGateway

gateway = ControlPlaneGateway()
response = await gateway.invoke_llm(
    [Message(role=Role.USER, content="Hello from the control plane")]
)
```

Configure `IDENTARK_API_KEY`, `IDENTARK_CONTROL_PLANE_URL`, and optionally
`IDENTARK_SESSION_ID`; the control plane selects and credentials the provider.
