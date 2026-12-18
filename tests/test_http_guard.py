"""Access checks on both HTTP surfaces: bearer key, Host names, exposure."""

from __future__ import annotations

import threading

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.api.settings import ApiSettings
from app.http_guard import parse_allowed_hosts, require_safe_bind
from app.mcp import GovernedRunService, McpSettings

KEY = "s3cret-é"
BEARER = {"Authorization": f"Bearer {KEY}".encode()}


def _api(tmp_path, base_url: str = "http://localhost", **env) -> TestClient:
    settings = ApiSettings.from_env({"DS_RUNS_DIR": str(tmp_path), **env})
    return TestClient(
        create_app(settings), base_url=base_url, raise_server_exceptions=False
    )


# ---------------------------------------------------------------- bearer key


def test_every_route_but_healthz_needs_the_key_when_set(tmp_path) -> None:
    client = _api(tmp_path, DS_API_KEY=KEY)
    paths = client.app.openapi()["paths"]
    assert "/runs/{run_id}/artifacts/{name}" in paths

    for path, methods in {**paths, "/openapi.json": ["get"]}.items():
        url = path.format(run_id="r", chain_id="c", name="a")
        for method in methods:
            status = client.request(method, url, json={}).status_code
            assert (status == 401) == (path != "/healthz"), (method, path, status)


def test_reads_work_with_the_key(tmp_path) -> None:
    client = _api(tmp_path, DS_API_KEY=KEY)

    assert client.get("/runs", headers=BEARER).status_code == 200
    assert client.get("/runs", headers={"Authorization": "Bearer x"}).status_code == 401
    assert client.get("/runs", headers={"Authorization": b"\xff"}).status_code == 401


def test_key_is_not_in_the_settings_repr() -> None:
    env = {"DS_API_KEY": KEY}

    assert KEY not in repr(ApiSettings.from_env(env))
    assert KEY not in repr(McpSettings.from_env(env))


# ---------------------------------------------------------------- Host names


@pytest.mark.parametrize(
    ("host", "allowed"),
    [
        ("localhost", True),
        ("LOCALHOST:8000", True),
        ("127.0.0.1:8000", True),
        ("[::1]:8000", True),
        ("evil.example", False),
        ("localhost.evil.example", False),
        ("localhost@evil.example", False),
        ("", False),
    ],
)
def test_api_answers_only_to_local_hosts_by_default(tmp_path, host, allowed) -> None:
    client = _api(tmp_path)

    status = client.get("/runs", headers={"Host": host}).status_code

    assert status == (200 if allowed else 421)


def test_allowed_hosts_extend_the_defaults(tmp_path) -> None:
    client = _api(tmp_path, DS_ALLOWED_HOSTS="api.example", DS_HOST="192.0.2.7")

    for host in ("api.example:443", "192.0.2.7:8000", "localhost"):
        assert client.get("/runs", headers={"Host": host}).status_code == 200
    assert client.get("/runs", headers={"Host": "other.example"}).status_code == 421


def test_star_turns_the_host_check_off(tmp_path) -> None:
    client = _api(tmp_path, DS_ALLOWED_HOSTS="*")

    assert client.get("/runs", headers={"Host": "any.example"}).status_code == 200


@pytest.mark.parametrize("bad", ["https://api.example", "api.example:8000", "*.x"])
def test_malformed_allowed_hosts_fail_at_startup(bad) -> None:
    with pytest.raises(ValueError, match="DS_ALLOWED_HOSTS"):
        parse_allowed_hosts(bad)


# ------------------------------------------------------------------ exposure


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_localhost_needs_no_key(host) -> None:
    require_safe_bind(host, api_key=None, allow_unauthenticated=False)


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "", "192.0.2.7", "my-host"])
def test_wider_bind_needs_a_key_or_an_explicit_opt_in(host) -> None:
    with pytest.raises(ValueError, match="DS_API_KEY"):
        require_safe_bind(host, api_key=None, allow_unauthenticated=False)
    require_safe_bind(host, api_key=KEY, allow_unauthenticated=False)
    require_safe_bind(host, api_key=None, allow_unauthenticated=True)


@pytest.fixture
def started(monkeypatch) -> list[dict]:
    """Record server starts; no code path under test may open a real socket."""

    import uvicorn

    async def refuse(self, *args, **kwargs):
        raise AssertionError("a real server would have started")

    calls: list[dict] = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: calls.append(kw))
    monkeypatch.setattr(uvicorn.Server, "serve", refuse)
    for name in ("DS_API_KEY", "DS_ALLOW_UNAUTHENTICATED", "DS_ALLOWED_HOSTS"):
        monkeypatch.setenv(name, "")  # set, so a developer's .env can't fill it
    return calls


def test_api_entry_point_refuses_an_open_wildcard_bind(monkeypatch, started) -> None:
    from app.api.__main__ import main

    monkeypatch.setenv("DS_HOST", "0.0.0.0")

    with pytest.raises(SystemExit, match="DS_API_KEY"):
        main()
    assert not started
    monkeypatch.setenv("DS_API_KEY", KEY)
    main()
    assert started[0]["host"] == "0.0.0.0"


def test_mcp_entry_point_refuses_an_open_wildcard_bind(
    monkeypatch, started, tmp_path
) -> None:
    pytest.importorskip("mcp")
    from app.mcp.__main__ import main

    monkeypatch.setenv("DS_RUNS_DIR", str(tmp_path))
    argv = ["--transport", "streamable-http", "--host", "0.0.0.0"]

    with pytest.raises(SystemExit, match="DS_API_KEY"):
        main(argv)
    assert not started
    monkeypatch.setenv("DS_API_KEY", KEY)
    main(argv)
    assert started[0]["host"] == "0.0.0.0"


# ----------------------------------------------------------------------- MCP


def _mcp_status(tmp_path, headers: dict, **settings) -> int:
    pytest.importorskip("mcp")
    from app.mcp.server import build_http_app

    service = GovernedRunService(McpSettings(runs_dir=str(tmp_path), **settings))
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "t", "version": "0"},
        },
    }
    accept = {"Accept": "application/json, text/event-stream"}
    with TestClient(build_http_app(service), base_url="http://localhost:1") as client:
        return client.post("/mcp", json=body, headers=accept | headers).status_code


def test_mcp_http_needs_the_key_when_set(tmp_path) -> None:
    assert _mcp_status(tmp_path, {}) == 200
    assert _mcp_status(tmp_path, {}, api_key=KEY) == 401
    assert _mcp_status(tmp_path, BEARER, api_key=KEY) == 200


def test_mcp_http_checks_host_and_origin_on_a_wildcard_bind(tmp_path) -> None:
    for header in ({"Host": "evil.example"}, {"Origin": "http://evil.example"}):
        assert _mcp_status(tmp_path, header, host="0.0.0.0") in (403, 421)
        named = ("localhost", "evil.example")
        ok = _mcp_status(tmp_path, header, host="0.0.0.0", allowed_hosts=named)
        assert ok == 200


# ------------------------------------------------------------- request bodies


@pytest.mark.parametrize("content_type", ["text/plain", None])
@pytest.mark.parametrize("body", [b'{"prompt": "x"}', b"\xff\xfe"])
def test_non_json_post_is_a_client_error(tmp_path, content_type, body) -> None:
    client = _api(tmp_path)
    headers = {"Content-Type": content_type} if content_type else {}

    resp = client.post("/runs", content=body, headers=headers)

    assert resp.status_code == 422
    assert resp.json()["error"]["type"] == "ValidationError"
    assert client.get("/runs").json()["count"] == 0


def test_unrenderable_json_value_is_a_client_error(tmp_path) -> None:
    resp = _api(tmp_path).post(
        "/runs",
        content=b'{"prompt": NaN}',
        headers={"Content-Type": "application/json"},
    )

    assert resp.status_code == 422


# ------------------------------------------------------------ resume / replay


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("resume", "/runs/r/resume", {"event": 1}),
        ("replay", "/runs/r/replay", {"new_run_id": "r2"}),
    ],
)
def test_a_second_resume_or_replay_conflicts_while_one_runs(
    tmp_path, method, path, body
) -> None:
    client = _api(tmp_path)
    client.post("/runs", json={"prompt": "x", "run_id": "r", "mode": "sync"})
    ctx = client.app.state.context
    real = ctx.supervisor_for
    entered, release, calls = threading.Event(), threading.Event(), []

    def slow_supervisor(config):
        supervisor = real(config)
        original = getattr(supervisor, method)

        def slow(*args, **kwargs):
            calls.append(args)
            entered.set()
            release.wait(10)
            return original(*args, **kwargs)

        setattr(supervisor, method, slow)
        return supervisor

    ctx.supervisor_for = slow_supervisor
    first = threading.Thread(target=client.post, args=(path,), kwargs={"json": body})
    first.start()
    assert entered.wait(10)
    release_soon = threading.Timer(2, release.set)  # so old code can't hang
    release_soon.start()

    second = client.post(path, json=body)

    release.set()
    first.join(10)
    assert second.status_code == 409
    assert len(calls) == 1
