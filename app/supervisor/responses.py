"""Shared rendering for run-outcome response strings (run / resume / replay).

The supervisor's static graph and its resume/replay paths each turn a finished
`ExecutionResult` into a human-readable response. The per-path framing is
deliberately different (resume says "again", replay names the new run id), but the
two mechanical pieces — the paused-interrupt label and the produced-values summary
— were copied verbatim across three sites, so a change to either had to be made
three times. They live here so each is defined once.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from app.governance.plan_gate import _adjacency, _reachable, node_tools
from app.models import GraphSpec, NodeKind, NodeSpec
from app.runtime import ExecutionResult

# How many value keys to name in an ok-response preview before truncating.
_PREVIEW_LIMIT = 6
# Longest argument value shown to an approver before it is cut, visibly.
_ARG_LIMIT = 200
# Steps besides tool calls that an approver should know about.
_NOTABLE_KINDS = frozenset(
    {NodeKind.SPAWN_SUBAGENT, NodeKind.SPAWN_SUBGRAPH, NodeKind.EMIT_ARTIFACT}
)


def render_interrupt_label(payloads: list[Any]) -> str:
    """Human label for what a paused run is waiting on (its interrupt payloads)."""
    event_types = [
        str(p.get("event_type")) if isinstance(p, dict) else str(p) for p in payloads
    ]
    return ", ".join(event_types) if event_types else "an unspecified event"


def _render_action(node: NodeSpec, values: Mapping[str, Any]) -> str:
    """`issue_refund(order='7')`, with values from the run state filled in."""
    tools = node_tools(node)
    if not tools:
        return f"{node.kind.value} '{node.id}'"
    params = node.params
    each = ""
    if node.kind == NodeKind.PARALLEL_MAP:
        each = f" for each item of '{params.get('over')}'"
        params = params.get("child_params") or {}

    def shown(value: Any) -> str:
        text = repr(value)
        return text if len(text) <= _ARG_LIMIT else f"{text[:_ARG_LIMIT]}... (cut)"

    args = {k: shown(v) for k, v in (params.get("args") or {}).items()}
    for name, key in (params.get("args_from") or {}).items():
        args[name] = shown(values[key]) if key in values else f"<{key}, not known yet>"
    return f"{tools[0]}({', '.join(f'{k}={v}' for k, v in args.items())}){each}"


def render_pause(spec: GraphSpec, result: ExecutionResult) -> str:
    """What a paused run waits for, what a yes would run, and how to answer."""
    waits = {n.id for n in spec.nodes if n.kind == NodeKind.WAIT_FOR_EVENT}
    adj = _adjacency(spec, {n.id for n in spec.nodes})
    allowed: set[str] = set()
    for payload in result.interrupt_payloads:
        if isinstance(payload, dict) and payload.get("node_id") in waits:
            allowed |= _reachable(adj, payload["node_id"], blocked=waits)
    values = result.state.get("values", {})
    actions = [
        _render_action(n, values)
        for n in spec.nodes
        if n.id in allowed and (node_tools(n) or n.kind in _NOTABLE_KINDS)
    ]
    then = f"Continuing can run: {'; '.join(actions)}. " if actions else ""
    open_steps = [
        repr(p["node_id"])
        for p in result.interrupt_payloads
        if isinstance(p, dict) and p.get("node_id") in waits
    ]
    if len(waits) > 1 and open_steps:
        then += f"Name the step you answer: step={' or '.join(open_steps)}. "
    return (
        f"waiting for {render_interrupt_label(result.interrupt_payloads)}. {then}"
        'Resume it with {"approved": true}, or the event it waits for, to continue. '
        'Resume it with {"approved": false} to stop it.'
    )


def render_value_summary(values: Mapping[str, Any]) -> str:
    """`"N output value(s): k1, k2, ..."` — the shared tail of an ok response."""
    preview_keys = sorted(values.keys())[:_PREVIEW_LIMIT]
    listed = ", ".join(preview_keys) if preview_keys else "(none)"
    return f"{len(values)} output value(s): {listed}"
