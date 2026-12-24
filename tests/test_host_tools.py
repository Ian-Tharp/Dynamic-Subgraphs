"""Host-registered tools: functions, LangChain tools and MCP servers in plans."""

from __future__ import annotations

import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from langchain_core.tools import tool as lc_tool
from langgraph.checkpoint.memory import MemorySaver

from app.governance import check_plan_policy
from app.models import GraphSpec, NodeKind
from app.registry import DEFAULT_TOOLS, Registry
from app.runtime.host_tools import resolve_host_tools, tool_spec
from app.runtime.model_providers import ProviderRegistry
from app.supervisor.llm_planner import LLMPlanner
from dynamic_subgraphs import (
    DeterministicEvalGate,
    DynamicSubgraphs,
    EngineConfig,
    ExecutionPolicy,
    Model,
    Recording,
    SubgraphCatalog,
    load_mcp_tools,
)


class _Provider:
    """Lets planner="llm" (real tool runners) be built without a model."""

    name = "fake"

    def build_chat(self, ref: Any) -> Any:
        return object()

    def build_structured_output(self, ref: Any, schema: type) -> Any:
        return object()


def find_customer(email: str) -> dict:
    """Look up a customer by email."""
    return {"id": 7, "email": email}


def list_orders(customer: dict, limit: int = 10) -> list:
    """List a customer's order ids."""
    return [f"{customer['id']}-{n}" for n in range(min(limit, 3))]


async def order_total(order_id: str) -> int:
    """Total of one order in cents."""
    return int(order_id.split("-")[1]) * 100


def _engine(*tools: Any, **kw: Any) -> DynamicSubgraphs:
    providers = ProviderRegistry()
    providers.register(_Provider())
    return DynamicSubgraphs(
        EngineConfig(model=Model("fake", "m"), providers=providers, tools=tools, **kw)
    )


def _call(node_id: str, tool: str, **kw: Any) -> dict[str, Any]:
    params = {"tool_name": tool, "args": kw.get("args", {})}
    if "args_from" in kw:
        params["args_from"] = kw["args_from"]
    return {
        "id": node_id,
        "kind": "tool_call",
        "inputs": kw.get("inputs", []),
        "outputs": [f"{node_id}_out"],
        "params": params,
    }


def _chain(*nodes: dict[str, Any]) -> GraphSpec:
    ids = ["START", *(n["id"] for n in nodes), "END"]
    return GraphSpec.model_validate(
        {
            "graph_id": "g",
            "goal": "g",
            "nodes": list(nodes),
            "edges": [{"from": a, "to": b} for a, b in pairwise(ids)],
        }
    )


CUSTOMER = _call("customer", "find_customer", args={"email": "a@b.c"})
ORDERS = _call(
    "orders",
    "list_orders",
    inputs=["customer_out"],
    args={"limit": 2},
    args_from={"customer": "customer_out"},
)
TOTALS = {
    "id": "totals",
    "kind": "parallel_map",
    "inputs": ["orders_out"],
    "outputs": ["totals_out"],
    "params": {
        "over": "orders_out",
        "child_kind": "tool_call",
        "child_params": {"tool_name": "order_total"},
    },
}


# ---------- running ----------


def test_tools_chain_through_args_from_and_parallel_map() -> None:
    engine = _engine(find_customer, list_orders, order_total)

    result = engine.run("p", fixed_spec=_chain(CUSTOMER, ORDERS, TOTALS))

    assert result.ok, result.errors
    assert result.values["orders_out"] == ["7-0", "7-1"]
    # An async tool, whose one unset argument receives the item.
    assert result.values["totals_out"] == [0, 100]


def test_langchain_tools_work() -> None:
    @lc_tool
    def shout(text: str) -> str:
        """Upper-case the text."""
        return text.upper()

    spec = _chain(_call("a", "shout", args={"text": "hi"}))

    assert _engine(shout).run("p", fixed_spec=spec).values == {"a_out": "HI"}


def test_mock_runs_never_call_host_tools() -> None:
    def explode(x: int) -> int:
        """Must not run."""
        raise AssertionError("called for real")

    engine = DynamicSubgraphs(EngineConfig(planner="mock", tools=[explode]))
    result = engine.run("p", fixed_spec=_chain(_call("a", "explode", args={"x": 1})))

    assert result.ok, result.errors
    assert result.values["a_out"]["tool_name"] == "explode"


def test_a_raising_tool_fails_the_run_with_its_message() -> None:
    def broken(x: int) -> int:
        """Always fails."""
        raise RuntimeError("CRM is down")

    result = _engine(broken).run(
        "p", fixed_spec=_chain(_call("a", "broken", args={"x": 1}))
    )

    assert result.status == "execution_failed"
    assert "CRM is down" in str(result.errors)


# ---------- validation ----------


@pytest.mark.parametrize(
    ("node", "code", "text"),
    [
        (_call("a", "find_customer"), "invalid_tool_args", "missing argument(s) email"),
        (
            _call("a", "find_customer", args={"email": "x", "mail": "y"}),
            "invalid_tool_args",
            "unknown argument(s) mail",
        ),
        (
            _call("a", "find_customer", args_from={"email": "nowhere"}),
            "args_from_key_not_in_inputs",
            "'nowhere'",
        ),
        (_call("a", "not_registered"), "tool_not_allowlisted", "not_registered"),
    ],
)
def test_bad_tool_calls_are_rejected_before_running(node, code, text) -> None:
    result = _engine(find_customer, max_plan_attempts=1).run(
        "p", fixed_spec=_chain(node)
    )

    assert result.status == "validation_failed"
    issues = result.errors[0]["issues"]
    assert [i["code"] for i in issues] == [code]
    assert text in issues[0]["message"]


def test_parallel_map_needs_one_argument_left_for_the_item() -> None:
    node = {**TOTALS, "inputs": [], "params": {**TOTALS["params"]}}
    node["params"]["child_params"] = {
        "tool_name": "order_total",
        "args": {"order_id": "7-0"},
    }

    result = _engine(order_total, max_plan_attempts=1).run("p", fixed_spec=_chain(node))

    assert "exactly one required argument" in result.errors[0]["issues"][0]["message"]


def test_name_clashes_and_undocumented_functions_are_refused() -> None:
    def web_search(query: str) -> str:
        """Shadow the built-in."""
        return query

    with pytest.raises(ValueError, match="already taken"):
        _engine(web_search)
    with pytest.raises(ValueError, match="already taken"):
        _engine(find_customer, find_customer)
    with pytest.raises(ValueError, match="docstring"):
        _engine(lambda x: x)


# ---------- governance ----------


def test_host_policy_still_narrows_host_tools() -> None:
    engine = _engine(
        find_customer,
        policy=ExecutionPolicy(allowed_tools=frozenset({"web_search"})),
        max_plan_attempts=1,
    )

    assert engine.run("p", fixed_spec=_chain(CUSTOMER)).status == "validation_failed"


def test_a_protected_host_tool_waits_for_approval(tmp_path) -> None:
    refunded: list[str] = []

    def issue_refund(order: str) -> str:
        """Refund an order."""
        refunded.append(order)
        return "done"

    payments = frozenset({"payments"})
    engine = _engine(
        issue_refund,
        checkpointer=MemorySaver(),
        recording=Recording.replayable(),
        runs_dir=tmp_path,
        max_plan_attempts=1,
        policy=ExecutionPolicy(
            tool_classes={"payments": frozenset({"issue_refund"})},
            state_changing_classes=payments,
            gate_required_classes=payments,
        ),
    )
    refund = _call("refund", "issue_refund", args={"order": "7"})
    wait = {
        "id": "approval",
        "kind": "wait_for_event",
        "outputs": ["approval"],
        "params": {"event_type": "refund_approved"},
    }

    assert engine.run("p", fixed_spec=_chain(refund)).status == "policy_denied"
    paused = engine.run("p", fixed_spec=_chain(wait, refund))
    assert paused.status == "paused"
    assert refunded == []
    done = engine.resume(paused.run_id, {"approved": True})
    assert done.ok, done.errors
    assert done.values["approval"] == {"approved": True}
    assert refunded == ["7"]
    # A second approval doesn't refund twice.
    assert engine.resume(paused.run_id, {"approved": True}).status == "resume_failed"
    assert refunded == ["7"]


def test_resume_without_a_recorded_plan_says_what_to_record() -> None:
    result = _engine(checkpointer=MemorySaver()).resume("run-x", {})

    assert result.status == "resume_failed"
    assert "spec" in str(result.errors)


@pytest.mark.parametrize("event", [{}, None, 0, "ok"])
def test_resume_accepts_any_event_and_stays_in_mock_mode(tmp_path, event) -> None:
    calls: list[int] = []

    def act(x: int) -> str:
        """Has a real effect."""
        calls.append(x)
        return "done"

    engine = _engine(act, checkpointer=MemorySaver(), runs_dir=tmp_path)
    wait = {"id": "w", "kind": "wait_for_event", "params": {"event_type": "go"}}
    spec = _chain(wait, _call("a", "act", args={"x": 1}))

    paused = engine.run("p", planner="mock", record=True, fixed_spec=spec)
    assert paused.status == "paused", paused.errors
    done = engine.resume(paused.run_id, event)
    assert done.ok, done.errors
    assert done.values["w_event"] == event
    assert calls == []


def test_args_from_counts_as_a_read_for_the_data_flow_gate() -> None:
    policy = ExecutionPolicy(
        tool_classes={"writes": frozenset({"list_orders"})},
        state_changing_classes=frozenset({"writes"}),
    )
    # Parallel branches: `orders` runs a step later than `customer` and reads its
    # output with no edge between them. `inputs` is left empty on purpose.
    spec = _chain(CUSTOMER, {**ORDERS, "inputs": []})
    wait = {**_call("idle", "policy_lookup"), "outputs": []}
    data = spec.model_dump(mode="json", by_alias=True)
    data["nodes"].append(wait)
    data["edges"] = [
        {"from": "START", "to": "customer"},
        {"from": "customer", "to": "END"},
        {"from": "START", "to": "idle"},
        {"from": "idle", "to": "orders"},
        {"from": "orders", "to": "END"},
    ]

    report = check_plan_policy(GraphSpec.model_validate(data), policy)

    assert "output of tool node 'customer'" in " ".join(
        v.message for v in report.violations
    )


def test_catalog_entries_can_use_host_tools() -> None:
    catalog = SubgraphCatalog.from_specs(
        {"lookup": _chain(_call("a", "find_customer", args={"email": "{prompt}"}))},
        fallback="lookup",
    )
    result = _engine(
        find_customer, policy=ExecutionPolicy(approved_catalog=catalog)
    ).run("a@b.c")

    assert result.ok, result.errors
    assert result.values["a_out"]["email"] == "a@b.c"
    assert result.receipt.catalog_entry_id == "lookup"


def test_eval_gate_accepts_plans_with_host_tools() -> None:
    engine = _engine(find_customer, eval_gate=DeterministicEvalGate())

    result = engine.run("p", fixed_spec=_chain(CUSTOMER))

    validity = next(c for c in result.eval.components if c.dimension == "plan_validity")
    assert validity.score == 1.0


# ---------- planner ----------


def test_planner_prompt_describes_host_tools() -> None:
    tools = resolve_host_tools([list_orders])
    registry = Registry(
        tools=DEFAULT_TOOLS | tools.keys(),
        tool_specs={name: tool_spec(t) for name, t in tools.items()},
    )
    prompt = LLMPlanner(object(), registry=registry)._system_prompt  # type: ignore[arg-type]

    assert (
        "- list_orders(customer: object, limit: integer (optional)): "
        "List a customer's order ids." in prompt
    )
    assert '"args_from"' in prompt


# ---------- MCP ----------

MCP_SERVER = '''
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

server = MCPServer("crm")

@server.tool()
def order_ids(customer: str) -> list[str]:
    """Order ids of a customer."""
    return [customer + "-1", customer + "-2"]

@server.tool()
def refund(order_id: str) -> dict:
    """Refund an order."""
    if order_id.endswith("2"):
        raise ToolError("already refunded")
    return {"refunded": order_id}

server.run("stdio")
'''


@pytest.fixture
def mcp_server(tmp_path: Path) -> Any:
    pytest.importorskip("mcp")
    from mcp import StdioServerParameters

    script = tmp_path / "server.py"
    script.write_text(MCP_SERVER, encoding="utf-8")
    return StdioServerParameters(command=sys.executable, args=[str(script)])


def test_mcp_tools_run_as_governed_tool_calls(mcp_server) -> None:
    engine = _engine(*load_mcp_tools(mcp_server))
    ids = _call("ids", "order_ids", args={"customer": "acme"})

    ok = engine.run("p", fixed_spec=_chain(ids))
    assert ok.ok, ok.errors
    assert ok.values["ids_out"] == ["acme-1", "acme-2"]

    refund = {
        "id": "refund",
        "kind": NodeKind.PARALLEL_MAP.value,
        "inputs": ["ids_out"],
        "outputs": ["refunds"],
        "params": {
            "over": "ids_out",
            "child_kind": "tool_call",
            "child_params": {"tool_name": "refund"},
        },
    }
    failed = engine.run("p", fixed_spec=_chain(ids, refund))
    assert failed.status == "execution_failed"
    assert "already refunded" in str(failed.errors)


def test_mcp_tools_can_be_limited_by_name(mcp_server) -> None:
    assert [t.name for t in load_mcp_tools(mcp_server, only=["refund"])] == ["refund"]
    with pytest.raises(ValueError, match="no tools"):
        load_mcp_tools(mcp_server, only=["delete_everything"])
