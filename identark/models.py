"""
identark.models
~~~~~~~~~~~~~~~~~
Core data types used throughout the SDK.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:
    from enum import Enum

    class StrEnum(str, Enum):
        pass


class Role(StrEnum):
    """Message role in a conversation."""

    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"
    SYSTEM = "system"


@dataclass
class Message:
    """
    A single message in a conversation.

    Args:
        role:        Who authored this message.
        content:     Text content, or a list of content blocks for
                     multimodal / structured tool-call messages.
        tool_call_id: Required when role is Role.TOOL. Must match the
                      ``id`` of the tool call in the preceding assistant message.
        name:        Optional display name. Useful in multi-agent systems.
        tokens:      Token count. Populated automatically by the gateway
                     after ``invoke_llm`` calls.
        tool_calls:  Tool calls requested by the assistant. Populated by the
                     gateway on assistant messages so they survive into
                     conversation history (a ``tool`` message must follow an
                     assistant message carrying the matching ``tool_call_id``).
    """

    role: Role
    content: str | list[dict[str, Any]]
    tool_call_id: str | None = None
    name: str | None = None
    tokens: int = 0
    tool_calls: list[ToolCall] | None = None

    def to_openai_dict(self) -> dict[str, Any]:
        """Serialise to the OpenAI messages API format."""
        d: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_call_id is not None:
            d["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            d["name"] = self.name
        if self.tool_calls:
            d["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in self.tool_calls
            ]
        return d


@dataclass
class Function:
    """The function portion of a tool call."""

    name: str
    arguments: str  # JSON-encoded string


@dataclass
class ToolCall:
    """A tool/function call requested by the assistant."""

    id: str
    function: Function
    type: str = "function"


@dataclass
class TokenUsage:
    """Token consumption for a single LLM call."""

    input_tokens: int
    output_tokens: int
    total_tokens: int
    cached_tokens: int = 0


@dataclass
class LLMResponse:
    """
    The result of an ``invoke_llm`` call.

    Attributes:
        message:       The assistant's response message.
        cost_usd:      Cost of this specific call in USD.
        model:         The model that generated the response.
        finish_reason: ``'stop'``, ``'tool_calls'``, ``'length'``,
                       or ``'content_filter'``.
        tool_calls:    Populated when ``finish_reason == 'tool_calls'``.
        usage:         Token usage breakdown.
    """

    message: Message
    cost_usd: float
    model: str
    finish_reason: str
    tool_calls: list[ToolCall] | None = None
    usage: TokenUsage = field(
        default_factory=lambda: TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0)
    )


@dataclass
class StreamChunk:
    """
    A single chunk from a streaming ``invoke_llm_stream`` call.

    Attributes:
        content:       The text delta for this chunk. Empty string on the final chunk.
        finish_reason: ``None`` for mid-stream chunks. ``'stop'``, ``'tool_calls'``,
                       or ``'length'`` on the final chunk.
        model:         The model that generated the chunk.
        input_tokens:  Populated only on the final chunk (when finish_reason is set).
        output_tokens: Populated only on the final chunk (when finish_reason is set).
    """

    content: str
    finish_reason: str | None
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class PresignedURL:
    """
    A time-limited, scoped URL for reading or writing a workspace file.

    Attributes:
        url:        The presigned URL. Use immediately — it is short-lived.
        expires_at: ISO 8601 expiry timestamp.
        method:     ``'PUT'`` for upload, ``'GET'`` for download.
        file_path:  The ``/workspace/`` path this URL corresponds to.
    """

    url: str
    expires_at: str
    method: str
    file_path: str


@dataclass
class CredentialSession:
    """A credential resolved for the current scoped SDK session.

    ``fields`` is populated for structured credential kinds such as
    ``database`` and ``basic_auth``.  It is ``None`` for single-value kinds,
    where ``value`` remains the backwards-compatible opaque credential string.
    The control plane only returns this object to an identity with
    ``credentials:read``; callers should avoid logging either ``value`` or
    ``fields``.
    """

    name: str
    path: str
    value: str
    type: str
    rotated_at: str | None = None
    kind: str = "api_key"
    category: str = "llm"
    fields: dict[str, Any] | None = None
