"""Minimal ControlPlaneGateway quickstart.

The agent needs an IdentArk ``csk_`` key and session metadata, but never a provider API key.
"""

from __future__ import annotations

import asyncio

from identark import ControlPlaneGateway, Message, Role
from identark.exceptions import ControlPlaneError


async def main() -> None:
    # Read automatically from IDENTARK_API_KEY (a csk_ key),
    # IDENTARK_CONTROL_PLANE_URL, and optionally IDENTARK_SESSION_ID.
    async with ControlPlaneGateway() as gateway:
        try:
            response = await gateway.invoke_llm(
                [Message(role=Role.USER, content="Give me one practical least-privilege tip.")]
            )
            print(response.message.content)
            print(f"Request cost: ${response.cost_usd:.6f}")
            print(f"Session cost: ${await gateway.get_session_cost():.6f}")
        except ControlPlaneError as exc:
            print(f"Control-plane request refused: {exc.message} (reason: {exc.error_code})")


if __name__ == "__main__":
    asyncio.run(main())
