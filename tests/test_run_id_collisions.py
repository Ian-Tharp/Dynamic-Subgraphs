"""A caller-chosen id must never make the engine write over another recording."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.api.settings import ApiSettings
from app.mcp import GovernanceError, GovernedRunService, McpSettings
from app.runtime import ModelRef

DERIVED = ["c_iter_1", "C_ITER_12", "p__sg_child", "p__gl_loop_r1"]


@pytest.fixture
def client(tmp_path) -> TestClient:
    settings = ApiSettings(runs_dir=str(tmp_path))
    return TestClient(create_app(settings), base_url="http://localhost")


@pytest.fixture
def service(tmp_path) -> GovernedRunService:
    return GovernedRunService(McpSettings(runs_dir=str(tmp_path)))


def _record(tmp_path, run_id: str):
    """Stand in for a recording made by the SDK, which may use any id."""
    directory = tmp_path / run_id
    directory.mkdir()
    (directory / "prompt.md").write_text("ORIGINAL", encoding="utf-8")
    return directory / "prompt.md"


@pytest.mark.parametrize("run_id", DERIVED)
def test_api_refuses_ids_reserved_for_children(client, tmp_path, run_id) -> None:
    client.post("/runs", json={"prompt": "x", "run_id": "r", "mode": "sync"})

    for path, body in (
        ("/runs", {"prompt": "x", "run_id": run_id, "mode": "sync"}),
        ("/chains", {"prompt": "x", "run_id": run_id, "mode": "sync"}),
        ("/runs/r/replay", {"new_run_id": run_id}),
    ):
        assert client.post(path, json=body).status_code == 400, path
    assert not (tmp_path / run_id).exists()


def test_chain_does_not_write_over_an_existing_run(client, tmp_path) -> None:
    prompt = _record(tmp_path, "c_iter_1")

    resp = client.post("/chains", json={"prompt": "x", "run_id": "c", "mode": "sync"})

    assert resp.status_code == 409
    assert prompt.read_text(encoding="utf-8") == "ORIGINAL"


@pytest.mark.parametrize("existing", ["p__sg_child", "p__gl_loop_r1"])
def test_run_does_not_write_over_existing_child_recordings(
    client, service, tmp_path, existing
) -> None:
    _record(tmp_path, existing)

    resp = client.post("/runs", json={"prompt": "x", "run_id": "p", "mode": "sync"})

    assert resp.status_code == 409
    with pytest.raises(GovernanceError, match="already exists"):
        service.run("x", run_id="p")


def test_similar_ids_are_not_taken(client, tmp_path) -> None:
    for other in ("c_iteration", "c_iter_x", "cc_iter_1", "c-1"):
        _record(tmp_path, other)

    resp = client.post("/chains", json={"prompt": "x", "run_id": "c", "mode": "sync"})

    assert resp.status_code == 200


@pytest.mark.parametrize("run_id", DERIVED)
def test_mcp_refuses_ids_reserved_for_children(service, run_id) -> None:
    service.run("x", run_id="r")

    with pytest.raises(GovernanceError, match="reserved"):
        service.run("x", run_id=run_id)
    with pytest.raises(GovernanceError, match="reserved"):
        service.replay("r", new_run_id=run_id)


def test_a_recorded_child_can_still_be_replayed(client, service, tmp_path) -> None:
    client.post("/runs", json={"prompt": "x", "run_id": "r", "mode": "sync"})
    (tmp_path / "r").rename(tmp_path / "r__sg_child")

    assert client.post("/runs/r__sg_child/replay", json={}).status_code == 200
    assert service.replay("r__sg_child")["status"] == "ok"


def test_mcp_serves_the_recorded_prompt(service) -> None:
    service.run("compare A and B", run_id="r")

    assert service.get_run_file("r", "prompt") == "compare A and B"
    assert "prompt" in service.get_run("r")["files"]


def test_model_ref_repr_hides_secrets() -> None:
    ref = ModelRef(
        "openai",
        "m",
        api_key="sk-one",
        extra_kwargs={"default_headers": {"Authorization": "Bearer sk-two"}},
    )

    assert "sk-" not in repr(ref)
    assert ref == ModelRef(
        "openai", "m", api_key="sk-one", extra_kwargs=ref.extra_kwargs
    )
