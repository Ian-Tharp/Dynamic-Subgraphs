"""Node wrappers — the executable seam between a NodeSpec and a runner.

A wrapper is the function LangGraph actually calls per node. Its job:

- emit `NODE_START` before invoking the runner;
- time the runner with `perf_counter`;
- catch any exception, normalize it into an `errors` entry plus a `NODE_ERROR`
  trace event, and short-circuit the graph to `END`;
- on success, map the runner's raw outputs into the node's declared output keys
  and emit `NODE_FINISH` with the elapsed duration.

Runners stay ignorant of state shape, tracing, and error handling — this
wrapper is the one place that knows about all three.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from time import monotonic, perf_counter
from typing import TYPE_CHECKING, Any

from langgraph.errors import GraphBubbleUp
from langgraph.graph import END
from langgraph.types import Command

from app.models import (
    DynamicRunState,
    NodeSpec,
    TraceEvent,
    TraceEventKind,
)
from app.models.run_state import add_counters
from app.runtime.runners import NodeRunner

if TYPE_CHECKING:
    from app.runtime.budget_ledger import BudgetLedger


def run_halted(state: Mapping[str, Any]) -> bool:
    """True once any node has recorded an error — the run is failing.

    A failing node returns ``Command(goto=END)``, but LangGraph still fires that
    node's *static* downstream edges, so without this check later nodes would run
    (and spend LLM calls, hit tools, pause on ``wait_for_event``) after the run
    already failed. Every node entry point calls this first and no-ops, so a
    failure halts the run at the next superstep instead of draining the plan.
    Nodes scheduled in the *same* superstep as the failing one still complete —
    that is concurrency, not a leak.
    """
    return bool(state.get("errors"))


def past_deadline_error(
    state: Mapping[str, Any], node_id: str
) -> dict[str, Any] | None:
    """An error entry if the run is out of time, else None.

    The caller stopped waiting at the deadline, but the abandoned thread is still
    here. Without this it would go on to start more steps, such as a payment, after
    the run was reported as failed.
    """
    deadline = (state.get("metadata", {}) or {}).get("wall_deadline_monotonic")
    if deadline is None or monotonic() < float(deadline):
        return None
    return {
        "node_id": node_id,
        "message": f"node '{node_id}' not started: the run is out of time",
        "type": "WallClockExceeded",
    }


_MAX_RESERVATION_WAIT_SECONDS = 600.0


def reservation_wait(state: Mapping[str, Any]) -> float:
    """How long a plain LLM node may wait for a sibling spawn/gauntlet to refund."""
    deadline = (state.get("metadata", {}) or {}).get("wall_deadline_monotonic")
    if deadline is None:
        return _MAX_RESERVATION_WAIT_SECONDS
    return max(0.0, min(float(deadline) - monotonic(), _MAX_RESERVATION_WAIT_SECONDS))


def make_node_wrapper(
    node: NodeSpec,
    runner: NodeRunner,
    *,
    counts_as_llm_call: bool = False,
    ledger_registry: Mapping[str, BudgetLedger] | None = None,
) -> Callable[[DynamicRunState], DynamicRunState | Command]:
    """Build the LangGraph-callable wrapper for one NodeSpec + runner pair.

    `counts_as_llm_call` is the registry's per-node notion of whether running
    this node spends an LLM call (see `Registry.counts_as_llm_call_for_node`).
    It feeds the additive spend ledger in `state["counters"]`.

    `ledger_registry` (run_id -> BudgetLedger, the executor's live map) makes the
    runtime LLM-budget gate atomic: sibling nodes in one superstep all read the
    same pre-merge `counters` snapshot, so a snapshot-only check lets them (and a
    concurrent `spawn_subgraph` reservation) jointly overshoot `max_llm_calls`.
    Charging the shared per-run ledger closes that TOCTOU. Absent a ledger (a
    bare-wrapper unit test) the snapshot check still applies.
    """

    def _run(state: DynamicRunState) -> DynamicRunState | Command:
        if run_halted(state):
            return {}  # type: ignore[typeddict-item]
        if (late := past_deadline_error(state, node.id)) is not None:
            return Command(update={"errors": [late]}, goto=END)
        started_at = datetime.now(UTC)
        started_perf = perf_counter()
        started = TraceEvent(
            kind=TraceEventKind.NODE_START,
            timestamp=started_at,
            node_id=node.id,
        )

        # Runtime spend gate: the static validator caps the *plan*, but child
        # roll-ups and fan-outs land in `counters` mid-run, so the cumulative
        # spend can reach the granted ceiling with plan nodes still pending.
        # Refuse to start an LLM-consuming node once the budget is exhausted —
        # fail-closed, before the call fires — so `max_llm_calls` bounds actual
        # spend, not just plan shape. The budget rides in metadata (seeded by
        # the executor); absent it (a bare-runner unit test) the gate is
        # skipped, mirroring the parallel_map dispatcher's fallback.
        if counts_as_llm_call:
            budget_raw = (state.get("metadata", {}) or {}).get("budget_max_llm_calls")
            if budget_raw is not None:
                consumed = int(
                    (state.get("counters", {}) or {}).get("llm_calls_consumed", 0)
                )
                run_id = str((state.get("metadata", {}) or {}).get("run_id", ""))
                ledger = (
                    ledger_registry.get(run_id) if ledger_registry is not None else None
                )
                if ledger is not None:
                    # Atomic against same-superstep siblings and spawn reservations.
                    over = not ledger.try_charge(
                        key="llm_calls",
                        amount=1,
                        budget=int(budget_raw),
                        consumed=consumed,
                        wait_seconds=reservation_wait(state),
                    )
                else:
                    over = consumed + 1 > int(budget_raw)
                if over:
                    message = (
                        f"node '{node.id}' would spend LLM call "
                        f"{consumed + 1}, exceeding the host max_llm_calls "
                        f"{int(budget_raw)}"
                    )
                    halted = TraceEvent(
                        kind=TraceEventKind.NODE_ERROR,
                        node_id=node.id,
                        message=message,
                        data={"duration_ms": 0.0},
                    )
                    return Command(
                        update={
                            "errors": [
                                {
                                    "node_id": node.id,
                                    "message": message,
                                    "type": "LlmCallBudgetExceeded",
                                }
                            ],
                            "events": [
                                started.model_dump(mode="json"),
                                halted.model_dump(mode="json"),
                            ],
                        },
                        goto=END,
                    )

        try:
            raw_outputs = runner(state, node.params)
            value_updates = map_outputs(node, raw_outputs)
        except GraphBubbleUp:
            # LangGraph control-flow signals (interrupt/bubble-up) are not
            # errors — let them propagate so a pause is honored, never
            # mislabeled as a NODE_ERROR by the generic handler below.
            raise
        except Exception as exc:
            duration_ms = round((perf_counter() - started_perf) * 1000, 3)
            failed = TraceEvent(
                kind=TraceEventKind.NODE_ERROR,
                node_id=node.id,
                message=str(exc),
                data={"duration_ms": duration_ms},
            )
            return Command(
                update={
                    "errors": [
                        {
                            "node_id": node.id,
                            "message": str(exc),
                            "type": type(exc).__name__,
                        }
                    ],
                    "events": [
                        started.model_dump(mode="json"),
                        failed.model_dump(mode="json"),
                    ],
                    "counters": add_counters(
                        node_counter_delta(counts_as_llm_call),
                        {
                            "llm_calls_consumed": int(
                                getattr(exc, "llm_calls_spent", 0)
                            ),
                            "nodes_executed": int(getattr(exc, "nodes_spent", 0)),
                        },
                    ),
                },
                goto=END,
            )

        duration_ms = round((perf_counter() - started_perf) * 1000, 3)
        finished = TraceEvent(
            kind=TraceEventKind.NODE_FINISH,
            node_id=node.id,
            data={"duration_ms": duration_ms},
        )
        # A runner may report spend it incurred internally (e.g. spawn_subgraph
        # running a whole child graph) via the reserved `__spend__` key; fold it
        # into this node's ledger delta so nested cost rolls up to the parent.
        counters = node_counter_delta(counts_as_llm_call)
        extra_spend = (
            raw_outputs.get("__spend__") if isinstance(raw_outputs, Mapping) else None
        )
        if extra_spend:
            counters = add_counters(counters, dict(extra_spend))
        return {
            "values": value_updates,
            "events": [
                started.model_dump(mode="json"),
                finished.model_dump(mode="json"),
            ],
            "counters": counters,
        }

    return _run


def node_counter_delta(counts_as_llm_call: bool) -> dict[str, int]:
    """One node's contribution to the additive spend ledger.

    Always counts the node execution; counts an LLM call only when the node's
    kind consumes one. Returned deltas are summed across concurrent branches by
    the `add_counters` reducer on `DynamicRunState["counters"]`.
    """
    delta = {"nodes_executed": 1}
    if counts_as_llm_call:
        delta["llm_calls_consumed"] = 1
    return delta


def map_outputs(node: NodeSpec, raw_outputs: Mapping[str, Any]) -> dict[str, Any]:
    """Map a runner's return dict into the node's declared output keys.

    - If the runner returned every declared output by name, use them directly.
    - If exactly one output is declared and the runner returned a generic
      `"result"` key, route that to the declared output.
    - Otherwise, raise — the runner did not satisfy its contract.
    """

    if not isinstance(raw_outputs, Mapping):
        raise TypeError(f"Node '{node.id}' runner must return a mapping")

    if not node.outputs:
        return {}

    direct = {
        output_key: raw_outputs[output_key]
        for output_key in node.outputs
        if output_key in raw_outputs
    }
    if len(direct) == len(node.outputs):
        return direct

    if len(node.outputs) == 1 and "result" in raw_outputs:
        return {node.outputs[0]: raw_outputs["result"]}

    missing = ", ".join(key for key in node.outputs if key not in direct)
    raise ValueError(
        f"Node '{node.id}' runner did not produce declared output(s): {missing}"
    )
