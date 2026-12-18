"""Access checks shared by the HTTP API and the MCP server's HTTP transport.

Both surfaces read the same knobs:

- `DS_API_KEY`: when set, every request needs `Authorization: Bearer <key>`.
- `DS_ALLOWED_HOSTS`: extra `Host` names to answer to, besides localhost and the
  bind address. `*` turns the check off.
- `DS_ALLOW_UNAUTHENTICATED`: allow binding beyond localhost without a key.

Starlette is imported lazily: `McpSettings` uses this module, and it must import
without the `api`/`mcp` extras.
"""

from __future__ import annotations

import re
import secrets
from collections.abc import Collection, Mapping
from ipaddress import ip_address
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from starlette.responses import JSONResponse
    from starlette.types import ASGIApp, Receive, Scope, Send

LOCAL_HOSTS: tuple[str, ...] = ("localhost", "127.0.0.1", "[::1]")

# A name/IPv4 or a bracketed IPv6 literal, and an optional port.
_HOST = re.compile(r"(\[[0-9a-f:.]+\]|[a-z0-9._-]+)(:\d+)?", re.IGNORECASE)
_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"", "0", "false", "no", "off"})


def env_flag(env: Mapping[str, str], name: str) -> bool:
    """Parse an on/off variable; a typo raises instead of picking a side."""

    raw = env.get(name, "").strip().lower()
    if raw not in _TRUE | _FALSE:
        raise ValueError(f"{name} must be true or false, got {raw!r}")
    return raw in _TRUE


def is_loopback(host: str) -> bool:
    """True if binding to `host` only accepts connections from this machine."""

    if host.lower() == "localhost":
        return True
    try:
        return ip_address(host.strip("[]")).is_loopback
    except ValueError:  # another name, or "" (every interface)
        return False


def parse_allowed_hosts(raw_hosts: str) -> tuple[str, ...]:
    """Localhost plus the comma-separated names in `DS_ALLOWED_HOSTS`."""

    hosts = [*LOCAL_HOSTS]
    for raw in raw_hosts.split(","):
        item = raw.strip()
        if not item:
            continue
        match = _HOST.fullmatch(item)
        if item != "*" and (match is None or match[2]):
            raise ValueError(
                "DS_ALLOWED_HOSTS takes host names without a scheme or port "
                f"(IPv6 in brackets), or '*'; got {item!r}"
            )
        hosts.append(item.lower())
    return tuple(dict.fromkeys(hosts))


def with_bind_host(allowed_hosts: tuple[str, ...], bind_host: str) -> tuple[str, ...]:
    """Also answer to the bind address itself, unless it's a wildcard."""

    if bind_host in ("", "0.0.0.0", "::"):
        return allowed_hosts
    name = bind_host.lower()
    if ":" in name and not name.startswith("["):
        name = f"[{name}]"
    return (*allowed_hosts, name)


def require_safe_bind(
    host: str, *, api_key: str | None, allow_unauthenticated: bool
) -> None:
    """Refuse to serve beyond this machine without a key, unless told to."""

    if is_loopback(host) or api_key or allow_unauthenticated:
        return
    raise ValueError(
        f"refusing to listen on {host!r} without authentication: set DS_API_KEY, "
        "bind to 127.0.0.1, or set DS_ALLOW_UNAUTHENTICATED=true if something in "
        "front of this server already authenticates callers"
    )


class HttpGuard:
    """ASGI middleware: check `Host`, then the bearer key, before any route runs.

    It wraps the whole app, so a new route is covered without opting in.
    `open_paths` skip both checks.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        allowed_hosts: Collection[str],
        api_key: str | None,
        open_paths: Collection[str] = (),
    ) -> None:
        self.app = app
        self.allowed_hosts = frozenset(allowed_hosts)
        self.expected = f"Bearer {api_key}".encode() if api_key else None
        self.open_paths = frozenset(open_paths)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in self.open_paths:
            await self.app(scope, receive, send)
            return
        sent = dict(reversed(scope["headers"]))  # the first of a repeated header wins
        if not self._host_allowed(sent.get(b"host", b"").decode("latin-1")):
            await _refusal(
                421,
                "HostNotAllowed",
                "This server does not answer to that Host (see DS_ALLOWED_HOSTS)",
            )(scope, receive, send)
            return
        # Compare bytes: compare_digest rejects non-ASCII str.
        if self.expected and not secrets.compare_digest(
            sent.get(b"authorization", b""), self.expected
        ):
            await _refusal(
                401,
                "Unauthorized",
                "Missing or invalid bearer token",
                {"WWW-Authenticate": "Bearer"},
            )(scope, receive, send)
            return
        await self.app(scope, receive, send)

    def _host_allowed(self, host: str) -> bool:
        if "*" in self.allowed_hosts:
            return True
        match = _HOST.fullmatch(host)
        return match is not None and match[1].lower() in self.allowed_hosts


def _refusal(
    status: int, kind: str, message: str, headers: Mapping[str, str] | None = None
) -> JSONResponse:
    from starlette.responses import JSONResponse

    return JSONResponse(
        {"error": {"type": kind, "message": message, "detail": None}},
        status_code=status,
        headers=headers,
    )
