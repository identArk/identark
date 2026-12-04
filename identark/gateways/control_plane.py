"""
identark.gateways.control_plane
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
ControlPlaneGateway — production implementation of AgentGateway.

Routes all requests through the IdentArk control plane. The agent
holds zero API keys or credentials. All credentialed operations are
executed by the control plane on the agent's behalf.
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from collections.abc import AsyncGenerator
from types import TracebackType
from typing import Any, Literal, NoReturn
from urllib.parse import quote

import httpx

from identark.exceptions import (
    AuthenticationError,
    ConfigurationError,
    ContentPolicyError,
    ControlPlaneError,
    CostCapExceededError,
    CredentialExportError,
    CredentialNotExportableError,
    CredentialResolveScopeError,
    NetworkError,
    PathNotAllowedError,
    SessionNotFoundError,
)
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
from identark.validation import validate_tool_definitions

logger = logging.getLogger("identark.control_plane")

# Providers the control plane can run a governed action on. Paystack is the
# payment rail for Nigerian merchants; Stripe serves Nigeria only through it.
CapabilityProvider = Literal["stripe", "paystack", "github", "aws"]

_ERROR_CODE_MAP: dict[str, type[ControlPlaneError]] = {
    "authentication_failed": AuthenticationError,
    "cost_cap_exceeded": CostCapExceededError,
    "session_not_found": SessionNotFoundError,
}


class ControlPlaneGateway:
    """
    Production implementation of :class:`~identark.gateway.AgentGateway`.

    Routes all requests through the IdentArk control plane. When running
    inside a IdentArk sandbox, all parameters are auto-detected from
    environment variables — no arguments required.

    Args:
        api_key:     IdentArk API key. Auto-detected from
                     ``IDENTARK_API_KEY`` or ``IDENTARK_SESSION_TOKEN`` env vars.
        url:         Control plane base URL. Auto-detected from
                     ``IDENTARK_CONTROL_PLANE_URL``.
        session_id:  Session identifier. Auto-detected from ``IDENTARK_SESSION_ID``.
                     If neither is set, the gateway keeps the session the
                     control plane assigns on the first call and reuses it for
                     every later call, so costs add up in one session. Set it
                     yourself if several calls may start before the first one
                     returns.
        timeout:    Per-request timeout in seconds. Default: 30.
        max_retries: Retry attempts on transient failures. Default: 3.
        history:     Where conversation history lives. ``"server"`` (default):
                     the control plane keeps it, encrypted and deleted after
                     the organisation's retention period, and you send only
                     the new turn. ``"client"``: zero retention — this gateway
                     keeps the history in memory, sends the full conversation
                     each call, and the control plane stores none of it.
                     Auto-detected from ``IDENTARK_HISTORY_MODE``.

    Examples::

        # Inside a sandbox — auto-detection
        gateway = ControlPlaneGateway()

        # Outside a sandbox — explicit config
        gateway = ControlPlaneGateway(
            api_key=os.environ["IDENTARK_API_KEY"],
            url=os.environ["IDENTARK_CONTROL_PLANE_URL"],
        )

        # As an async context manager
        async with ControlPlaneGateway() as gateway:
            response = await gateway.invoke_llm(...)

        # Zero retention: prompts and responses are never stored server-side
        gateway = ControlPlaneGateway(history="client")
    """

    def __init__(
        self,
        api_key: str | None = None,
        url: str | None = None,
        session_id: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        history: Literal["server", "client"] | None = None,
    ) -> None:
        # Resolve credentials — constructor args take precedence over env vars
        self._api_key = (
            api_key
            or os.environ.get("IDENTARK_SESSION_TOKEN")
            or os.environ.get("IDENTARK_API_KEY")
        )
        self._url = url or os.environ.get("IDENTARK_CONTROL_PLANE_URL")
        self._session_id = session_id or os.environ.get("IDENTARK_SESSION_ID")

        if not self._api_key:
            raise ConfigurationError(
                "No API key found. Provide api_key= or set IDENTARK_API_KEY "
                "(outside sandbox) / IDENTARK_SESSION_TOKEN (inside sandbox)."
            )
        if not self._url:
            raise ConfigurationError(
                "No control plane URL found. Provide url= or set IDENTARK_CONTROL_PLANE_URL."
            )

        mode = history or os.environ.get("IDENTARK_HISTORY_MODE") or "server"
        if mode not in ("server", "client"):
            raise ConfigurationError(f"history must be 'server' or 'client', got {mode!r}.")
        self._history_mode: Literal["server", "client"] = mode  # type: ignore[assignment]
        # Client-held conversation (OpenAI-shaped dicts, so assistant tool
        # calls survive replay). Used only when history="client".
        self._client_history: list[dict[str, Any]] = []

        self._timeout = timeout
        self._max_retries = max_retries
        self._client = httpx.AsyncClient(
            base_url=self._url.rstrip("/"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "X-IdentArk-SDK": "1.0.0",
            },
            timeout=timeout,
        )

        logger.debug(
            "ControlPlaneGateway initialised url=%s session_id=%s",
            self._url,
            self._session_id or "auto",
        )

    # ── Context manager ───────────────────────────────────────────────────────

    async def __aenter__(self) -> ControlPlaneGateway:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def close(self) -> None:
        """Close the underlying HTTP client. Call when done with the gateway."""
        await self._client.aclose()
        logger.debug("ControlPlaneGateway connection closed")

    # ── Public API ───────────────────────────────────────────────────────────

    async def invoke_llm(
        self,
        new_messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
    ) -> LLMResponse:
        """Send new messages to the LLM via the control plane."""
        validate_tool_definitions(tools)
        new_dicts = [m.to_openai_dict() for m in new_messages]
        payload = self._llm_payload(new_dicts, tools, tool_choice)

        logger.debug(
            "invoke_llm new_messages=%d tools=%s history=%s",
            len(new_messages),
            bool(tools),
            self._history_mode,
        )

        data = await self._post("/llm/invoke", payload)
        self._adopt_session(data.get("session_id"))
        response = self._parse_llm_response(data)
        if self._history_mode == "client":
            assistant: dict[str, Any] = {"role": "assistant", "content": response.message.content}
            if response.tool_calls:
                assistant["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in response.tool_calls
                ]
            self._client_history.extend([*new_dicts, assistant])
        return response

    async def persist_messages(self, messages: list[Message]) -> None:
        """Persist messages to conversation history.

        With ``history="client"`` they are kept in this gateway only.
        """
        if self._history_mode == "client":
            self._client_history.extend(m.to_openai_dict() for m in messages)
            return
        payload: dict[str, Any] = {
            "messages": [m.to_openai_dict() for m in messages],
        }
        if self._session_id:
            payload["session_id"] = self._session_id

        data = await self._post("/messages/persist", payload)
        self._adopt_session(data.get("session_id"))
        logger.debug("persist_messages count=%d", len(messages))

    async def request_file_url(
        self,
        file_path: str,
        method: str = "PUT",
    ) -> PresignedURL:
        """Request a presigned URL for workspace file access."""
        if not file_path.startswith("/workspace/"):
            raise PathNotAllowedError(file_path)

        payload: dict[str, Any] = {"file_path": file_path, "method": method}
        if self._session_id:
            payload["session_id"] = self._session_id

        data = await self._post("/files/presigned-urls", payload)
        return PresignedURL(
            url=data["url"],
            expires_at=data["expires_at"],
            method=data["method"],
            file_path=data["file_path"],
        )

    async def invoke_llm_stream(
        self,
        new_messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
    ) -> AsyncGenerator[StreamChunk, None]:
        """Stream the LLM response via SSE from the control plane.

        Handles standard SSE format with `data:` prefix and `[DONE]` sentinel.
        Also supports `event:` and `id:` fields (ignored).
        """
        validate_tool_definitions(tools)
        new_dicts = [m.to_openai_dict() for m in new_messages]
        payload = self._llm_payload(new_dicts, tools, tool_choice)
        streamed: list[str] = []

        async with self._client.stream("POST", "/llm/stream", json=payload) as response:
            if response.status_code >= 400:
                await response.aread()
                self._raise_4xx(response)
            self._adopt_session(response.headers.get("X-Session-ID"))

            async for line in response.aiter_lines():
                # Skip empty lines, comments, and non-data fields
                line = line.strip()
                if (
                    not line
                    or line.startswith(":")
                    or line.startswith("event:")
                    or line.startswith("id:")
                ):
                    continue
                if not line.startswith("data:"):
                    continue

                data = line.removeprefix("data:").strip()
                if data == "[DONE]":
                    break
                if not data:
                    continue

                try:
                    event = json.loads(data)
                except json.JSONDecodeError as exc:
                    logger.warning("Invalid JSON in SSE stream: %s", exc)
                    continue

                # Validate expected structure
                if not isinstance(event, dict):
                    logger.warning("SSE event is not a dict: %s", type(event))
                    continue

                if "error" in event and event["error"]:
                    raise ControlPlaneError(str(event["error"]))
                # The control plane streams ``delta``; ``content`` is accepted
                # for older servers.
                raw_usage = event.get("usage")
                usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
                content = event.get("content", event.get("delta", "")) or ""
                streamed.append(content)
                in_tokens = int(usage.get("input_tokens", event.get("input_tokens", 0)) or 0)
                out_tokens = int(usage.get("output_tokens", event.get("output_tokens", 0)) or 0)
                yield StreamChunk(
                    content=content,
                    finish_reason=event.get("finish_reason"),
                    model=event.get("model", "unknown"),
                    input_tokens=in_tokens,
                    output_tokens=out_tokens,
                )

        if self._history_mode == "client":
            self._client_history.extend(
                [*new_dicts, {"role": "assistant", "content": "".join(streamed)}]
            )

    @property
    def session_id(self) -> str | None:
        """The session this gateway uses, or ``None`` before the first call assigns one."""
        return self._session_id

    def _adopt_session(self, session_id: object) -> None:
        """Keep the session the control plane assigned, unless one is already set."""
        if not self._session_id and isinstance(session_id, str) and session_id:
            self._session_id = session_id
            logger.debug("ControlPlaneGateway adopted session_id=%s", session_id)

    @property
    def history_mode(self) -> Literal["server", "client"]:
        """``"server"`` or ``"client"`` (zero retention)."""
        return self._history_mode

    @property
    def history(self) -> list[dict[str, Any]]:
        """The client-held conversation (``history="client"`` only)."""
        return list(self._client_history)

    def clear_history(self) -> None:
        """Forget the client-held conversation (``history="client"`` only)."""
        self._client_history.clear()

    def _llm_payload(
        self,
        new_dicts: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any],
    ) -> dict[str, Any]:
        if self._history_mode == "client":
            payload: dict[str, Any] = {
                "new_messages": [*self._client_history, *new_dicts],
                "store_history": False,
            }
        else:
            payload = {"new_messages": new_dicts}
        if self._session_id:
            payload["session_id"] = self._session_id
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice
        return payload

    async def get_session_cost(self) -> float:
        """Return the authoritative total session cost from the control plane."""
        params = {}
        if self._session_id:
            params["session_id"] = self._session_id

        data = await self._get("/sessions/cost", params)
        return float(data.get("cost_usd", 0.0))

    async def resolve_credential(self, path: str) -> CredentialSession:
        """Export a credential's plaintext from the control plane.

        .. deprecated:: 1.4.0
            Agents should not hold credentials: let the gateway use them
            server-side (``invoke_llm``, ``request_capability``, managed tools).
            The control plane now refuses this call unless the API key holds the
            ``credentials:resolve`` scope *and* an org owner has marked the
            credential exportable, so it is only useful for local development
            tooling. The method keeps its signature and will be removed in a
            future major release.

        Structured credentials retain their complete field map in
        :attr:`CredentialSession.fields`; single-value credentials continue to
        use :attr:`CredentialSession.value`.

        Treat the returned object as sensitive: do not log it or retain it
        beyond the operation that needs it.

        Raises:
            CredentialNotExportableError: the credential is not exportable.
            CredentialResolveScopeError: the key lacks ``credentials:resolve``
                or is bound to an agent.
        """
        warnings.warn(
            "ControlPlaneGateway.resolve_credential() is deprecated: it exports credential "
            "plaintext, which the control plane now allows only for keys holding "
            "credentials:resolve and credentials an org owner marked exportable. Let the "
            "gateway use credentials server-side instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if not path.strip():
            raise ValueError("path must not be empty")
        try:
            data = await self._get("/credentials/resolve", {"path": path})
        except ControlPlaneError as exc:
            if exc.status_code == 403:
                raise _credential_export_error(exc, path) from exc
            raise
        raw_fields = data.get("fields")
        fields = raw_fields if isinstance(raw_fields, dict) else None
        return CredentialSession(
            name=str(data.get("name", "")),
            path=str(data.get("path", path)),
            value=str(data.get("value", "")),
            type=str(data.get("type", "")),
            rotated_at=str(data["rotated_at"]) if data.get("rotated_at") is not None else None,
            kind=str(data.get("kind", "api_key")),
            category=str(data.get("category", "llm")),
            fields=fields,
        )

    async def request_capability(
        self,
        capability: str,
        provider: CapabilityProvider,
        payload: dict[str, Any],
        idempotency_key: str,
    ) -> dict[str, Any]:
        """Request a governed external action, such as a payment, a payment link
        or a refund. Credentials never enter agent code.

        The control plane checks the grant, reserves any budget, waits for
        human approval when the grant requires it, and executes with a
        credential the agent never sees. Reusing an idempotency key returns the
        recorded outcome instead of acting twice.
        """
        return await self._post(
            "/gateway/requests",
            {
                "capability_id": capability,
                "provider": provider,
                "payload": payload,
                "idempotency_key": idempotency_key,
            },
        )

    async def get_capability_execution(self, execution_id: str) -> dict[str, Any]:
        """Read the durable status of a governed action, and its result where the
        action returns one (for example a Paystack checkout link)."""
        return await self._get(f"/gateway/executions/{quote(execution_id, safe='')}")

    # ── HTTP internals ────────────────────────────────────────────────────────

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._request("POST", path, json=payload)

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return await self._request("GET", path, params=params)

    async def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        """Execute an HTTP request with retry and error handling."""
        last_exc: Exception | None = None

        for attempt in range(1, self._max_retries + 1):
            try:
                response = await self._client.request(method, path, **kwargs)
            except (httpx.ConnectError, httpx.TimeoutException, httpx.RemoteProtocolError) as exc:
                last_exc = exc
                logger.warning(
                    "Network error attempt=%d/%d path=%s error=%s",
                    attempt,
                    self._max_retries,
                    path,
                    exc,
                )
                if attempt < self._max_retries:
                    import asyncio

                    await asyncio.sleep(2 ** (attempt - 1))  # Exponential backoff
                continue

            if response.status_code < 400:
                result: dict[str, Any] = response.json()
                return result

            # 4xx — permanent errors, no retry
            if 400 <= response.status_code < 500:
                self._raise_4xx(response)

            # 5xx — transient, retry
            last_exc = ControlPlaneError(
                f"Control plane error {response.status_code}",
                status_code=response.status_code,
            )
            logger.warning(
                "Server error attempt=%d/%d path=%s status=%d",
                attempt,
                self._max_retries,
                path,
                response.status_code,
            )
            if attempt < self._max_retries:
                import asyncio

                await asyncio.sleep(2 ** (attempt - 1))

        raise NetworkError(
            f"All {self._max_retries} attempts to control plane failed for {path}.",
            attempts=self._max_retries,
            last_status_code=getattr(last_exc, "status_code", None),
        ) from last_exc

    def _raise_4xx(self, response: httpx.Response) -> NoReturn:
        """Parse a 4xx response and raise the appropriate exception."""
        try:
            raw_body = response.json()
        except Exception:
            raw_body = {}

        # FastAPI wraps HTTPException(detail={...}) inside {"detail": {...}}.
        if isinstance(raw_body, dict) and isinstance(raw_body.get("detail"), dict):
            body = raw_body["detail"]
        elif isinstance(raw_body, dict):
            body = raw_body
        else:
            body = {}

        # FastAPI wraps structured errors as {"detail": {...}}; read through it
        # when the top level carries no error_code of its own.
        detail = body.get("detail") if isinstance(body, dict) else None
        if isinstance(detail, dict) and "error_code" not in body:
            body = {**detail, **{k: v for k, v in body.items() if k != "detail"}}
        error_code = body.get("error_code", "unknown")
        raw_detail = (
            raw_body.get("detail")
            if isinstance(raw_body, dict) and isinstance(raw_body.get("detail"), str)
            else None
        )
        message = body.get("message") or raw_detail or response.text
        status = response.status_code

        if status == 401 or error_code == "authentication_failed":
            raise AuthenticationError(
                message,
                session_id=body.get("session_id", ""),
                reason=body.get("reason", ""),
            )
        if status == 402 or error_code == "cost_cap_exceeded":
            raise CostCapExceededError(
                message,
                cap_usd=float(body.get("cap_usd", 0)),
                consumed_usd=float(body.get("consumed_usd", 0)),
                session_id=body.get("session_id", ""),
            )
        if status == 404 or error_code == "session_not_found":
            raise SessionNotFoundError(body.get("session_id", "unknown"))
        if error_code == "content_policy":
            raise ContentPolicyError(message)

        raise ControlPlaneError(
            message,
            status_code=status,
            error_code=error_code,
            required_scope=body.get("required_scope"),
        )

    def _parse_llm_response(self, data: dict[str, Any]) -> LLMResponse:
        """Parse the control plane's LLM invoke response into an LLMResponse."""
        msg_data = data.get("message", {})
        usage_data = data.get("usage", {})

        # Parse tool calls if present
        tool_calls = None
        if raw_tcs := data.get("tool_calls"):
            tool_calls = [
                ToolCall(
                    id=tc["id"],
                    function=Function(
                        name=tc["function"]["name"],
                        arguments=tc["function"]["arguments"],
                    ),
                )
                for tc in raw_tcs
            ]

        return LLMResponse(
            message=Message(
                role=Role(msg_data.get("role", "assistant")),
                content=msg_data.get("content", ""),
                tokens=usage_data.get("output_tokens", 0),
            ),
            cost_usd=float(data.get("cost_usd", 0.0)),
            model=data.get("model", "unknown"),
            finish_reason=data.get("finish_reason", "stop"),
            tool_calls=tool_calls,
            usage=TokenUsage(
                input_tokens=usage_data.get("input_tokens", 0),
                output_tokens=usage_data.get("output_tokens", 0),
                total_tokens=usage_data.get("total_tokens", 0),
                cached_tokens=usage_data.get("cached_tokens", 0),
            ),
        )


_RESOLVE_SCOPE = "credentials:resolve"


def _credential_export_error(exc: ControlPlaneError, path: str) -> CredentialExportError:
    """Map a 403 from /credentials/resolve to a typed, actionable error."""
    required_scope = exc.required_scope
    if exc.error_code == "credential_not_exportable":
        return CredentialNotExportableError(
            f"Credential '{path}' is not exportable. The gateway can use it server-side, but its "
            "plaintext cannot be read back. An org owner can mark it exportable for local "
            "development.",
            error_code=exc.error_code,
            path=path,
        )
    if exc.error_code == "agent_key_cannot_export":
        return CredentialResolveScopeError(
            "This API key is bound to an agent and can never export credentials. Use a "
            f"separate, unbound developer key holding {_RESOLVE_SCOPE}, or sign in with "
            "`identark auth login`.",
            error_code=exc.error_code,
            path=path,
            required_scope=required_scope or _RESOLVE_SCOPE,
        )
    if exc.error_code == "insufficient_scope" and (required_scope in (None, _RESOLVE_SCOPE)):
        return CredentialResolveScopeError(
            f"This API key lacks the {_RESOLVE_SCOPE} scope. It is never implied by org:admin or a "
            "preset; grant it explicitly to a developer key (agent keys cannot hold it).",
            error_code=exc.error_code,
            path=path,
            required_scope=_RESOLVE_SCOPE,
        )
    return CredentialExportError(
        exc.message, error_code=exc.error_code, path=path, required_scope=required_scope
    )
