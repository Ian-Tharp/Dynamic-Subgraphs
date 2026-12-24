"""MCP protocol round-trip tests (in-memory client ↔ server)."""

from __future__ import annotations

import json

import anyio
import pytest

pytest.importorskip("mcp")

from mcp.client.client import Client
from mcp.types import ElicitResult
from test_mcp_service import _fixed_spec_factory, _wait_spec

from app.mcp import GovernedRunService, McpSettings
from app.mcp.server import build_server


def _server(tmp_path):
    return build_server(GovernedRunService(McpSettings(runs_dir=str(tmp_path))))


def _run(coro_fn):
    return anyio.run(coro_fn)


def test_tools_are_listed_with_annotations(tmp_path) -> None:
    async def main():
        async with Client(_server(tmp_path)) as client:
            return (await client.list_tools()).tools

    tools = {t.name: t for t in _run(main)}
    assert set(tools) == {
        "run_subgraph",
        "resume_run",
        "replay_run",
        "server_info",
        "describe_registry",
        "list_runs",
        "get_run",
        "get_run_file",
        "get_artifact",
    }
    assert tools["get_run"].annotations.read_only_hint is True
    assert tools["run_subgraph"].annotations.read_only_hint is False
    assert "prompt" in tools["run_subgraph"].input_schema["required"]


def test_run_subgraph_round_trip(tmp_path) -> None:
    async def main():
        async with Client(_server(tmp_path)) as client:
            ran = await client.call_tool(
                "run_subgraph", {"prompt": "compare A and B", "run_id": "mcp-rt"}
            )
            spec = await client.call_tool(
                "get_run_file", {"run_id": "mcp-rt", "name": "spec"}
            )
            resource = await client.read_resource("ds://runs/mcp-rt/graph")
            return ran, spec, resource

    ran, spec, resource = _run(main)
    assert not ran.is_error
    assert ran.structured_content["status"] == "ok"
    assert ran.structured_content["run_id"] == "mcp-rt"
    assert not spec.is_error
    assert json.loads(spec.content[0].text)["graph_id"]
    assert "graph TD" in resource.contents[0].text


def test_governance_refusal_is_a_tool_error(tmp_path) -> None:
    async def main():
        async with Client(_server(tmp_path)) as client:
            llm = await client.call_tool(
                "run_subgraph", {"prompt": "x", "planner": "llm"}
            )
            missing = await client.call_tool("get_run", {"run_id": "ghost"})
            return llm, missing

    llm, missing = _run(main)
    assert llm.is_error and "disabled" in llm.content[0].text
    assert missing.is_error and "ghost" in missing.content[0].text


def test_registry_resource(tmp_path) -> None:
    async def main():
        async with Client(_server(tmp_path)) as client:
            return await client.read_resource("ds://registry")

    body = json.loads(_run(main).contents[0].text)
    assert any(k["kind"] == "llm_call" for k in body["node_kinds"])


# ------------------------------------------------------- approving paused runs


def _approval_server(tmp_path, **settings):
    service = GovernedRunService(
        McpSettings(runs_dir=str(tmp_path), **settings),
        supervisor_factory=_fixed_spec_factory(_wait_spec()),
    )
    return build_server(service)


async def _pause_then_resume(client, event="yes"):
    paused = await client.call_tool("run_subgraph", {"prompt": "x", "run_id": "w"})
    assert paused.structured_content["status"] == "paused"
    return await client.call_tool("resume_run", {"run_id": "w", "event": event})


@pytest.mark.parametrize("mode", ["auto", "legacy"])
@pytest.mark.parametrize(
    ("answer", "resumed"),
    [
        (ElicitResult(action="accept", content={"approve": True}), True),
        (ElicitResult(action="accept", content={"approve": False}), False),
        (ElicitResult(action="decline"), False),
        (ElicitResult(action="cancel"), False),
    ],
)
def test_resume_is_up_to_the_human(tmp_path, mode, answer, resumed) -> None:
    asked = []

    async def human(context, params):
        asked.append(params.message)
        return answer

    async def main():
        server = _approval_server(tmp_path)
        async with Client(server, mode=mode, elicitation_callback=human) as client:
            out = await _pause_then_resume(client, event={"ok": "by-agent"})
            return out, await client.call_tool("get_run", {"run_id": "w"})

    out, run = _run(main)

    assert len(asked) == 1
    assert "'w'" in asked[0] and '{"ok": "by-agent"}' in asked[0]
    assert "Run paused waiting for" in asked[0]
    assert out.is_error is not resumed
    assert ("final" in run.structured_content["values"]) is resumed


@pytest.mark.parametrize("mode", ["auto", "legacy"])
def test_resume_without_a_human_to_ask_is_refused(tmp_path, mode) -> None:
    async def main():
        async with Client(_approval_server(tmp_path), mode=mode) as client:
            return await _pause_then_resume(client)

    out = _run(main)

    assert out.is_error
    assert "DS_MCP_ALLOW_SELF_APPROVAL" in out.content[0].text


def test_operator_can_allow_self_approval(tmp_path) -> None:
    async def main():
        server = _approval_server(tmp_path, allow_self_approval=True)
        async with Client(server) as client:
            return await _pause_then_resume(client)

    assert _run(main).structured_content["status"] == "ok"


def test_resume_over_http_is_refused_even_if_the_client_says_yes(tmp_path) -> None:
    import httpx
    from mcp.client.streamable_http import streamable_http_client

    async def yes(context, params):
        return ElicitResult(action="accept", content={"approve": True})

    async def main():
        app = _approval_server(tmp_path).streamable_http_app()
        transport = httpx.ASGITransport(app=app)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=transport) as http,
            Client(
                streamable_http_client("http://127.0.0.1:1/mcp", http_client=http),
                elicitation_callback=yes,
            ) as client,
        ):
            return await _pause_then_resume(client)

    out = _run(main)

    assert out.is_error
    assert "over HTTP" in out.content[0].text


def test_the_model_never_sees_an_approval_argument(tmp_path) -> None:
    async def main():
        async with Client(_server(tmp_path)) as client:
            return (await client.list_tools()).tools

    tools = {t.name: t for t in _run(main)}

    assert set(tools["resume_run"].input_schema["properties"]) == {
        "run_id",
        "event",
        "step",
    }
