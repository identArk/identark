"""
identark
~~~~~~~~~~~~~~
The AgentGateway Protocol — secure, scalable agent execution infrastructure.

Quick start::

    # Local development
    from openai import AsyncOpenAI
    from identark import DirectGateway, Message, Role

    gateway = DirectGateway(
        llm_client=AsyncOpenAI(),
        model="gpt-4o",
    )
    response = await gateway.invoke_llm(
        new_messages=[Message(role=Role.USER, content="Hello!")]
    )

    # Production — two line change, agent code identical
    from identark import ControlPlaneGateway
    gateway = ControlPlaneGateway()  # auto-detects env vars in sandbox

Full documentation: https://github.com/identark/identark#readme
GitHub: https://github.com/identark/identark
"""

from identark._version import __version__
from identark.exceptions import (
    CredentialExportError,
    CredentialNotExportableError,
    CredentialResolveScopeError,
)
from identark.gateway import AgentGateway
from identark.gateways.control_plane import CapabilityProvider, ControlPlaneGateway
from identark.gateways.direct import DirectGateway
from identark.managed_tools import ManagedExecution, ManagedToolsClient, ManagedToolsError
from identark.models import (
    CredentialSession,
    Function,
    LLMResponse,
    Message,
    PresignedURL,
    Role,
    StreamChunk,
    TokenUsage,
    ToolCall,
)
from identark.pricing import estimate_cost, get_pricing, reset_pricing_table, set_pricing_table

__author__ = "Gold Okpa"
__license__ = "MIT"

__all__ = [
    # Protocol
    "AgentGateway",
    # Implementations
    "DirectGateway",
    "CapabilityProvider",
    "ControlPlaneGateway",
    "ManagedToolsClient",
    "ManagedToolsError",
    # Errors
    "CredentialExportError",
    "CredentialNotExportableError",
    "CredentialResolveScopeError",
    # Models
    "Message",
    "Role",
    "LLMResponse",
    "StreamChunk",
    "PresignedURL",
    "TokenUsage",
    "ToolCall",
    "Function",
    "CredentialSession",
    "ManagedExecution",
    # Utilities
    "estimate_cost",
    "get_pricing",
    "set_pricing_table",
    "reset_pricing_table",
    # Meta
    "__version__",
]
