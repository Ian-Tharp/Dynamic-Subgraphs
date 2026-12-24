"""An approval covers exactly the paused action, once. A refusal stops it.

These use a tool with a real effect (a list it appends to). Mock runs echo tools,
so they can't show a payment that happens twice, or after a refusal.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver
from test_host_tools import _call, _engine

from app.models import GraphSpec
from dynamic_subgraphs import ExecutionPolicy

PAY = frozenset({"payments"})
WAIT = {
    "id": "ok",
    "kind": "wait_for_event",
    "outputs": ["ok"],
    "params": {"event_type": "refund_approval"},
}
REFUND = _call("refund", "issue_refund", args={"order": "7"})


class Till:
    def __init__(self, delay: float = 0.0) -> None:
        self.paid: list[str] = []
        self.delay = delay

    def tool(self):
        def issue_refund(order: str) -> str:
            """Refund an order."""
            time.sleep(self.delay)
            self.paid.append(order)
            return "done"

        return issue_refund


def _spec(*edges: tuple[str, str], nodes=(WAIT, REFUND)) -> GraphSpec:
    return GraphSpec.model_validate(
        {
            "graph_id": "g",
            "goal": "g",
            "nodes": list(nodes),
            "edges": [{"from": a, "to": b} for a, b in edges],
        }
    )


GATED = _spec(("START", "ok"), ("ok", "refund"), ("refund", "END"))


def _shop(till: Till, tmp_path: Path, **policy):
    return _engine(
        till.tool(),
        checkpointer=MemorySaver(),
        recording=True,
        runs_dir=tmp_path,
        max_plan_attempts=1,
        policy=ExecutionPolicy(
            tool_classes={"payments": frozenset({"issue_refund"})},
            state_changing_classes=PAY,
            gate_required_classes=PAY,
            **policy,
        ),
    )


@pytest.mark.parametrize("event", [False, {"approved": False, "reason": "fraud"}])
def test_a_refusal_runs_nothing_and_is_final(tmp_path, event) -> None:
    till = Till()
    engine = _shop(till, tmp_path)
    run_id = engine.run("p", fixed_spec=GATED).run_id

    result = engine.resume(run_id, event)

    assert (result.status, till.paid) == ("rejected", [])
    assert result.receipt.status == "rejected"
    assert engine.resume(run_id, {"approved": True}).status == "resume_failed"
    assert till.paid == []


@pytest.mark.parametrize(
    "event",
    ["no", "yes", None, {}, 1, {"approved": "true"}, {"decision": "rejected"}],
)
def test_only_a_clear_yes_runs_a_protected_step(tmp_path, event) -> None:
    till = Till()
    engine = _shop(till, tmp_path)
    run_id = engine.run("p", fixed_spec=GATED).run_id

    unclear = engine.resume(run_id, event)

    assert (unclear.status, till.paid) == ("resume_failed", [])
    assert "still paused" in unclear.response
    assert engine.resume(run_id, {"approved": True, "by": "dana"}).ok
    assert till.paid == ["7"]


@pytest.mark.parametrize(("answer", "paid"), [("refund", ["7"]), ("stop", [])])
def test_naming_a_route_is_a_clear_answer(tmp_path, answer, paid) -> None:
    def reduce(nid: str) -> dict:
        params = {"strategy": "concat", "input_keys": ["ok"], "output_key": nid}
        return {
            "id": nid,
            "kind": "reduce",
            "inputs": ["ok"],
            "outputs": [nid],
            "params": params,
        }

    pick = {
        "id": "pick",
        "kind": "branch",
        "inputs": ["ok"],
        "params": {"decision_key": "ok", "branches": ["refund", "stop"]},
    }
    spec = _spec(
        ("START", "ok"),
        ("ok", "pick"),
        ("pick", "refund"),
        ("pick", "stop"),
        ("refund", "END"),
        ("stop", "END"),
        nodes=(WAIT, pick, REFUND, reduce("stop")),
    )
    till = Till()
    engine = _shop(till, tmp_path)
    run_id = engine.run("p", fixed_spec=spec).run_id

    for unclear in (True, "maybe", {}):
        result = engine.resume(run_id, unclear)
        assert (result.status, till.paid) == ("resume_failed", [])
        assert "'refund', 'stop'" in result.response
    assert engine.resume(run_id, answer).ok
    assert till.paid == paid


def test_a_wait_before_nothing_protected_takes_any_event(tmp_path) -> None:
    hook = {**WAIT, "id": "hook", "outputs": ["hook"]}
    spec = _spec(
        ("START", "hook"),
        ("hook", "ok"),
        ("ok", "refund"),
        ("refund", "END"),
        nodes=(hook, WAIT, REFUND),
    )
    till = Till()
    engine = _shop(till, tmp_path)
    run_id = engine.run("p", fixed_spec=spec).run_id

    assert engine.resume(run_id, "webhook data").status == "paused"
    assert engine.resume(run_id, "webhook data", step="ok").status == "resume_failed"
    assert engine.resume(run_id, True, step="ok").ok
    assert till.paid == ["7"]


def _two_waits(*edges: tuple[str, str]) -> GraphSpec:
    manager = {**WAIT, "id": "manager", "outputs": ["manager"]}
    cfo = {**WAIT, "id": "cfo", "outputs": ["cfo"]}
    big = _call("big", "issue_refund", args={"order": "999"})
    used = {name for edge in edges for name in edge}
    nodes = [n for n in (manager, REFUND, cfo, big) if n["id"] in used]
    return _spec(*edges, nodes=nodes)


def test_one_yes_sent_twice_answers_one_question(tmp_path) -> None:
    till = Till()
    engine = _shop(till, tmp_path)
    spec = _two_waits(
        ("START", "manager"),
        ("manager", "refund"),
        ("refund", "cfo"),
        ("cfo", "big"),
        ("big", "END"),
    )
    yes = {"approved": True}
    run_id = engine.run("p", fixed_spec=spec).run_id

    assert "step='manager'" in engine.resume(run_id, yes).response
    assert till.paid == []
    paused = engine.resume(run_id, yes, step="manager")
    assert (paused.status, till.paid) == ("paused", ["7"])
    assert "step='cfo'" in paused.response
    # The same yes again, with and without the name.
    assert engine.resume(run_id, yes, step="manager").status == "resume_failed"
    assert engine.resume(run_id, yes).status == "resume_failed"
    assert till.paid == ["7"]
    assert engine.resume(run_id, yes, step="cfo").ok
    assert till.paid == ["7", "999"]


@pytest.mark.parametrize("first", ["manager", "cfo"])
def test_two_open_approvals_both_have_to_say_yes(tmp_path, first) -> None:
    till = Till()
    engine = _shop(till, tmp_path)
    spec = _two_waits(
        ("START", "manager"),
        ("START", "cfo"),
        ("manager", "big"),
        ("cfo", "big"),
        ("big", "END"),
    )
    second = {"manager": "cfo", "cfo": "manager"}[first]
    run_id = engine.run("p", fixed_spec=spec).run_id

    assert engine.resume(run_id, True).status == "resume_failed"
    assert engine.resume(run_id, True, step=first).status == "paused"
    assert engine.resume(run_id, True, step=first).status == "resume_failed"
    assert till.paid == []
    assert engine.resume(run_id, True, step=second).ok
    assert till.paid == ["999"]

    refused = engine.run("p", fixed_spec=spec).run_id
    assert engine.reject(refused, "no").status == "rejected"
    half = engine.run("p", fixed_spec=spec).run_id
    engine.resume(half, True, step=first)
    assert engine.reject(half, "no").status == "rejected"
    assert till.paid == ["999"]


def test_a_late_yes_is_refused_but_a_late_no_works(tmp_path) -> None:
    wait = {**WAIT, "params": {**WAIT["params"], "timeout_seconds": 1}}
    spec = _spec(
        ("START", "ok"), ("ok", "refund"), ("refund", "END"), nodes=(wait, REFUND)
    )
    till = Till()
    engine = _shop(till, tmp_path)
    in_time = engine.run("p", fixed_spec=spec).run_id
    assert engine.resume(in_time, True).ok

    late = engine.run("p", fixed_spec=spec).run_id
    time.sleep(1.1)
    assert "waited longer" in engine.resume(late, True).response
    assert engine.reject(late).status == "rejected"
    assert till.paid == ["7"]


def test_the_pause_says_what_a_yes_would_run(tmp_path) -> None:
    later_gate = {**WAIT, "id": "ok2", "outputs": ["ok2"]}
    later = _call("again", "issue_refund", args={"order": "8"})
    spec = _spec(
        ("START", "ok"),
        ("ok", "refund"),
        ("refund", "ok2"),
        ("ok2", "again"),
        ("again", "END"),
        nodes=(WAIT, REFUND, later_gate, later),
    )

    paused = _shop(Till(), tmp_path).run("p", fixed_spec=spec)

    assert "waiting for refund_approval" in paused.response
    assert "Continuing can run: issue_refund(order='7')." in paused.response
    assert "'8'" not in paused.response  # behind the next approval


def test_reject_records_the_reason(tmp_path) -> None:
    till = Till()
    engine = _shop(till, tmp_path)
    run_id = engine.run("p", fixed_spec=GATED).run_id

    result = engine.reject(run_id, "wrong order")

    assert (result.status, till.paid) == ("rejected", [])
    assert "wrong order" in result.response
    assert "wrong order" in (tmp_path / run_id / "output.json").read_text("utf-8")


def test_a_plan_edited_while_paused_does_not_run(tmp_path) -> None:
    till = Till()
    engine = _shop(till, tmp_path)
    run_id = engine.run("p", fixed_spec=GATED).run_id
    spec = tmp_path / run_id / "spec.json"
    original = spec.read_text("utf-8")
    spec.write_text(original.replace('"7"', '"8"'), "utf-8")

    result = engine.resume(run_id, {"approved": True})

    assert (result.status, till.paid) == ("resume_failed", [])
    assert "changed while it was paused" in str(result.errors)
    # The pause isn't used up: with the real plan back, it can still be approved.
    spec.write_text(original, "utf-8")
    assert engine.resume(run_id, {"approved": True}).ok
    assert till.paid == ["7"]


def test_two_approvals_at_once_pay_once(tmp_path) -> None:
    till = Till(delay=0.3)
    engine = _shop(till, tmp_path)
    run_id = engine.run("p", fixed_spec=GATED).run_id
    start = threading.Barrier(4)
    statuses: list[str] = []

    def approve() -> None:
        start.wait()
        statuses.append(str(engine.resume(run_id, {"approved": True}).status))

    threads = [threading.Thread(target=approve) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(statuses) == ["ok", *["resume_failed"] * 3]
    assert till.paid == ["7"]


def test_no_new_step_starts_after_the_deadline(tmp_path) -> None:
    till = Till(delay=1.5)
    engine = _shop(till, tmp_path, max_wall_seconds=1)
    second = _call("again", "issue_refund", args={"order": "8"})
    gate = {**WAIT, "id": "ok2", "outputs": ["ok2"]}
    # `again` is gated on every path, so the policy allows the plan.
    spec = _spec(
        ("START", "ok"),
        ("ok", "refund"),
        ("refund", "ok2"),
        ("ok2", "again"),
        ("again", "END"),
        nodes=(WAIT, REFUND, gate, second),
    )
    run_id = engine.run("p", fixed_spec=spec).run_id

    timed_out = engine.resume(run_id, {"approved": True}, step="ok")
    assert timed_out.status == "execution_failed"
    assert "may still finish" in str(timed_out.errors) + str(timed_out.response)
    # The step is still running, so a retry can't start it a second time.
    assert engine.resume(run_id, {"approved": True}).status == "resume_failed"
    time.sleep(1.2)
    assert till.paid == ["7"]


def test_a_later_step_does_not_start_once_time_is_up() -> None:
    till = Till(delay=1.5)
    engine = _engine(till.tool(), policy=ExecutionPolicy(max_wall_seconds=1))
    second = _call("again", "issue_refund", args={"order": "8"})
    spec = _spec(
        ("START", "refund"),
        ("refund", "again"),
        ("again", "END"),
        nodes=(REFUND, second),
    )

    assert engine.run("p", fixed_spec=spec).status == "execution_failed"
    time.sleep(2.5)
    assert till.paid == ["7"]


def _join(*edges: tuple[str, str]) -> GraphSpec:
    mid = {
        "id": "note",
        "kind": "reduce",
        "inputs": ["ok"],
        "outputs": ["note"],
        "params": {"strategy": "concat", "input_keys": ["ok"], "output_key": "note"},
    }
    return _spec(*edges, nodes=(WAIT, mid, REFUND))


def test_a_payment_reached_by_uneven_paths_is_refused(tmp_path) -> None:
    till = Till()
    spec = _join(
        ("START", "ok"),
        ("ok", "note"),
        ("ok", "refund"),
        ("note", "refund"),
        ("refund", "END"),
    )

    result = _shop(till, tmp_path).run("p", fixed_spec=spec)

    assert result.status == "policy_denied"
    assert "protected_node_may_run_twice" in str(result.errors)


def test_a_payment_with_one_path_length_still_runs_once(tmp_path) -> None:
    till = Till()
    engine = _shop(till, tmp_path)
    spec = _join(("START", "ok"), ("ok", "note"), ("note", "refund"), ("refund", "END"))

    run_id = engine.run("p", fixed_spec=spec).run_id

    assert engine.resume(run_id, {"approved": True}).ok
    assert till.paid == ["7"]


def test_a_misspelled_tool_in_the_policy_is_refused() -> None:
    policy = ExecutionPolicy(tool_classes={"payments": frozenset({"issue_refnd"})})

    with pytest.raises(ValueError, match="issue_refnd"):
        _engine(Till().tool(), policy=policy)
