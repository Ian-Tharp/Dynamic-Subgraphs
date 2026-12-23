"""Host-registered tools: plain functions, LangChain tools, and MCP servers.

The host hands these to the engine; the planner can only name them. A plain
function becomes a LangChain ``StructuredTool``, which takes its name,
description and argument schema from the signature and docstring. The schema goes
to the planner prompt and to the validator, so a call with wrong argument names
is rejected before anything runs.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Coroutine, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool

from app.registry.allowlists import DEFAULT_TOOLS
from app.registry.registry import ToolSpec, unfilled_args
from app.runtime.runners import ToolCallable

HostTool = Callable[..., Any] | BaseTool


def _run_async(make: Callable[[], Coroutine[Any, Any, Any]]) -> Any:
    """Run a coroutine to completion, also when this thread already has a loop."""
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(make())).result()
    except BaseExceptionGroup as group:
        # The MCP client's task group wraps errors; surface the real one.
        exc: BaseException = group
        while isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
            exc = exc.exceptions[0]
        raise exc from None


def resolve_host_tools(tools: Iterable[HostTool]) -> dict[str, BaseTool]:
    """Normalize to ``{name: tool}``; refuses duplicate and built-in names."""
    out: dict[str, BaseTool] = {}
    for item in tools:
        if isinstance(item, BaseTool):
            tool = item
        elif inspect.iscoroutinefunction(item):
            tool = StructuredTool.from_function(coroutine=item)
        else:
            tool = StructuredTool.from_function(item)
        if tool.name in out or tool.name in DEFAULT_TOOLS:
            raise ValueError(
                f"tool name {tool.name!r} is already taken "
                f"(built-in tools: {', '.join(sorted(DEFAULT_TOOLS))})"
            )
        out[tool.name] = tool
    return out


def tool_spec(tool: BaseTool) -> ToolSpec:
    schema = tool.args_schema
    parameters = schema if isinstance(schema, dict) else tool.get_input_jsonschema()
    return ToolSpec(description=tool.description, parameters=parameters)


def as_tool_callable(tool: BaseTool) -> ToolCallable:
    """Adapt a LangChain tool to the ``tool_call`` runner's calling convention."""
    parameters = tool_spec(tool).parameters
    async_only = isinstance(tool, StructuredTool) and tool.func is None

    def call(args: Mapping[str, Any]) -> Any:
        bound = _bind_item(dict(args), parameters)
        if async_only:
            return _run_async(lambda: tool.ainvoke(bound))
        return tool.invoke(bound)

    return call


def _bind_item(args: dict[str, Any], parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Give a ``parallel_map`` item to the one required argument still unset.

    ``parallel_map`` always passes the item as ``item``. The validator has
    already checked that a tool without an ``item`` parameter has one gap.
    """
    properties = parameters.get("properties") or {}
    if "item" in args and properties and "item" not in properties:
        item = args.pop("item")
        missing = unfilled_args(parameters, args)
        if len(missing) != 1:
            raise ValueError(
                "a parallel_map item needs exactly one required argument left "
                f"unset to go to; unset: {missing or 'none'}"
            )
        args[missing[0]] = item
    return args


def load_mcp_tools(
    server: Any,
    *,
    only: Iterable[str] | None = None,
    timeout_seconds: float = 30.0,
) -> list[BaseTool]:
    """Load an MCP server's tools, ready for ``EngineConfig(tools=...)``.

    Needs the ``mcp`` extra. ``server`` is anything ``mcp.Client`` accepts: a
    Streamable HTTP URL, a ``StdioServerParameters``, or a transport.

    ``only`` limits which tools are loaded, and an unknown name raises. Use it:
    tool names and descriptions go into the planner's prompt, so load only
    servers you trust. Loading a tool does not mark it as state-changing; do that
    with ``ExecutionPolicy(tool_classes=..., state_changing_classes=...)``.
    """
    try:
        from mcp import Client
    except ImportError as exc:  # pragma: no cover - depends on installed extras
        raise ImportError(
            'load_mcp_tools needs the `mcp` extra: pip install "dynamic-subgraphs[mcp]"'
        ) from exc

    def connect() -> Any:
        return Client(server, read_timeout_seconds=timeout_seconds)

    async def list_all() -> list[Any]:
        async with connect() as client:
            page = await client.list_tools()
            found = list(page.tools)
            while page.next_cursor:
                page = await client.list_tools(cursor=page.next_cursor)
                found.extend(page.tools)
            return found

    def wrap(name: str, description: str, schema: dict[str, Any]) -> BaseTool:
        # ponytail: one connection per call, so a stdio server restarts each time.
        # Share a session if that latency matters or the server keeps state.
        async def call(**kwargs: Any) -> Any:
            async with connect() as client:
                return _mcp_value(name, await client.call_tool(name, kwargs))

        return StructuredTool(
            name=name, description=description, args_schema=schema, coroutine=call
        )

    listed = {tool.name: tool for tool in _run_async(list_all)}
    names = list(listed) if only is None else list(only)
    unknown = sorted(set(names) - listed.keys())
    if unknown:
        raise ValueError(f"MCP server has no tools {unknown}; it has {sorted(listed)}")
    return [
        wrap(name, listed[name].description or name, dict(listed[name].input_schema))
        for name in names
    ]


def _mcp_value(name: str, result: Any) -> Any:
    """The JSON-safe value of a tool result; raises if the tool reported an error."""
    text = "\n".join(b.text for b in result.content if getattr(b, "text", None))
    if result.is_error:
        raise RuntimeError(f"MCP tool {name!r} failed: {text or 'no message'}")
    data = result.structured_content
    if data is not None:
        # Servers wrap a non-object return value as {"result": value}.
        return (
            data["result"]
            if isinstance(data, dict) and set(data) == {"result"}
            else data
        )
    if all(getattr(b, "text", None) is not None for b in result.content):
        return text
    return [b.model_dump(mode="json") for b in result.content]
