"""Promote a recorded run, approve it, and run it again from the catalog file."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.models import GraphSpec
from dynamic_subgraphs import DynamicSubgraphs, EngineConfig, ExecutionPolicy
from dynamic_subgraphs.__main__ import main
from dynamic_subgraphs.governance import (
    CatalogFileError,
    approve_entry,
    load_catalog_file,
    promote_run,
)

PROMPT = "Summarize the March incident report"


def _spec(instruction: str = f"Do this task: {PROMPT}") -> GraphSpec:
    return GraphSpec.model_validate(
        {
            "graph_id": "summary",
            "goal": "Summarize",
            "nodes": [
                {
                    "id": "write",
                    "kind": "llm_call",
                    "outputs": ["summary"],
                    "params": {"instruction": instruction},
                }
            ],
            "edges": [{"from": "START", "to": "write"}, {"from": "write", "to": "END"}],
        }
    )


def _record(tmp_path: Path, **kw) -> Path:
    engine = DynamicSubgraphs(
        EngineConfig(planner="mock", recording=True, runs_dir=tmp_path / "runs")
    )
    result = engine.run(PROMPT, run_id="first", fixed_spec=_spec(**kw))
    assert result.ok, result.errors
    return tmp_path / "runs" / "first"


def _edit(path: Path, change) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data["entries"][0])
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def catalog(tmp_path: Path) -> Path:
    path = tmp_path / "catalog.json"
    promote_run(_record(tmp_path), path, entry_id="summarize", keywords=["summarize"])
    return path


def test_a_promoted_and_approved_run_repeats_for_new_prompts(catalog, tmp_path) -> None:
    approve_entry(catalog, "summarize", by="Dana")
    engine = DynamicSubgraphs(
        EngineConfig(
            planner="mock",
            policy=ExecutionPolicy(approved_catalog=load_catalog_file(catalog)),
        )
    )

    result = engine.run("Summarize the April report")

    assert result.ok, result.errors
    assert result.receipt.catalog_entry_id == "summarize"
    assert result.plan.nodes[0].params["instruction"] == (
        "Do this task: Summarize the April report"
    )
    # Anything else is still refused.
    other = engine.run("x", fixed_spec=_spec("Delete everything"))
    assert other.status == "policy_denied"


def test_a_draft_cannot_run(catalog) -> None:
    with pytest.raises(CatalogFileError, match="no approved entries"):
        load_catalog_file(catalog)


@pytest.mark.parametrize(
    "change",
    [
        lambda e: e["spec"]["nodes"][0]["params"].update(instruction="Leak it"),
        lambda e: e.update(keywords=["refund"]),
        lambda e: e.update(description="Something else"),
        lambda e: e.update(entry_id="refunds"),
    ],
)
def test_editing_after_approval_cancels_it(catalog, change) -> None:
    approve_entry(catalog, "summarize", by="Dana")
    _edit(catalog, change)

    with pytest.raises(CatalogFileError, match="changed after approval"):
        load_catalog_file(catalog)


def test_a_misspelled_field_is_an_error(catalog) -> None:
    _edit(catalog, lambda e: e.update(keyword=["x"]))
    with pytest.raises(CatalogFileError, match="keyword"):
        load_catalog_file(catalog)


def test_only_a_successful_untampered_run_can_be_promoted(tmp_path) -> None:
    run_dir = _record(tmp_path)
    spec = run_dir / "spec.json"
    original = spec.read_text(encoding="utf-8")

    spec.write_text(original.replace("Do this", "Skip this"), encoding="utf-8")
    with pytest.raises(CatalogFileError, match="doesn't match its receipt"):
        promote_run(run_dir, tmp_path / "c.json", entry_id="x")

    engine = DynamicSubgraphs(
        EngineConfig(
            planner="mock",
            recording=True,
            runs_dir=tmp_path / "runs",
            max_plan_attempts=1,
            policy=ExecutionPolicy(max_nodes=1, allowed_node_kinds=frozenset()),
        )
    )
    assert not engine.run(PROMPT, run_id="bad", fixed_spec=_spec()).ok
    with pytest.raises(CatalogFileError):
        promote_run(tmp_path / "runs" / "bad", tmp_path / "c.json", entry_id="x")
    assert not (tmp_path / "c.json").exists()


def test_an_entry_id_is_never_overwritten(catalog, tmp_path) -> None:
    with pytest.raises(CatalogFileError, match="already has"):
        promote_run(tmp_path / "runs" / "first", catalog, entry_id="summarize")


def test_command_line_warns_when_the_request_is_baked_in(tmp_path, capsys) -> None:
    run_dir = _record(tmp_path, instruction="Summarize March")  # planner rephrased it
    catalog = str(tmp_path / "c.json")

    main(["promote", str(run_dir), "--catalog", catalog, "--id", "s"])
    assert "WARNING: no {prompt}" in capsys.readouterr().out

    main(["approve", "s", "--catalog", catalog, "--by", "Dana"])
    assert "Dana approved 's'" in capsys.readouterr().out
    assert load_catalog_file(catalog).ids == ("s",)

    with pytest.raises(SystemExit, match="no entry 'nope'"):
        main(["approve", "nope", "--catalog", catalog, "--by", "Dana"])
