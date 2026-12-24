# app/api/routers/runs.py
from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from contextlib import nullcontext
from queue import Empty
from typing import Any

from fastapi import APIRouter, Request, Response
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    StreamingResponse,
)

from app.api.deps import (
    AppContext,
    get_context,
    require_valid_run_id,
    resolve_run_config,
)
from app.api.errors import BadRequest, Conflict, NotFound
from app.api.jobs import Job, JobState
from app.api.run_config_store import load_run_config, save_run_config
from app.api.schemas import ReplayRequest, ResumeRequest, RunRequest
from app.api.serialize import run_links, run_result_payload, run_status_payload
from app.run_id import refuse_derived_run_id

router = APIRouter(tags=["runs"])


def _new_run_id() -> str:
    return f"run-{uuid.uuid4().hex[:12]}"


def _ensure_unique(ctx: AppContext, run_id: str) -> None:
    try:
        refuse_derived_run_id(run_id)
    except ValueError as exc:
        raise BadRequest(str(exc)) from exc
    if ctx.jobs.get(run_id) is not None or ctx.recorder.is_taken(run_id):
        raise Conflict(f"run_id already exists: {run_id!r}")


def _make_run_worker(ctx: AppContext, config, prompt: str, run_id: str):
    supervisor = ctx.supervisor_for(config)

    def work(job: Job) -> None:
        job.set_state(JobState.RUNNING)
        result = supervisor.run(prompt, run_id=run_id)
        # Persist the config this run was created with BEFORE completing the job,
        # so resume/replay (and a sync caller reading the dir) never race the write.
        if ctx.recorder.exists(run_id):
            save_run_config(
                ctx.recorder.run_dir(run_id),
                planner=config.planner,
                provider=config.provider,
                model=config.model,
            )
        spec = result.validated_spec
        if spec is not None and spec.budget is not None:
            job.budget_wall_seconds = getattr(spec.budget, "max_wall_seconds", None)
        if result.status == "ok":
            job.complete(result=result, state=JobState.OK)
        elif result.status == "paused":
            job.complete(result=result, state=JobState.PAUSED)
        else:
            job.complete(result=result, state=JobState.FAILED)

    return work


@router.post("/runs")
def create_run(
    request: Request,
    body: RunRequest,
) -> Response:
    ctx = get_context(request)
    config = resolve_run_config(
        ctx,
        planner=body.planner,
        provider=body.provider,
        model=body.model,
    )

    run_id = body.run_id or _new_run_id()
    require_valid_run_id(run_id)
    _ensure_unique(ctx, run_id)

    job = ctx.jobs.create(run_id, kind="run")
    ctx.jobs.submit(job, _make_run_worker(ctx, config, body.prompt, run_id))

    if body.mode == "async":
        return JSONResponse(status_code=202, content=_ack(job))

    timeout = (
        ctx.settings.max_sync_seconds
        if body.mode == "sync"
        else ctx.settings.auto_sync_seconds
    )
    finished = job.wait(timeout=timeout)
    if finished and job.result is not None:
        return JSONResponse(status_code=200, content=run_result_payload(job.result))
    if finished:
        # The worker crashed before producing a result. Per the API contract,
        # run-level failures return 200 with a failed status in the body — the
        # crash message must be reachable, not a 202 whose links all 404.
        return JSONResponse(status_code=200, content=_crashed_payload(job))
    return JSONResponse(status_code=202, content=_ack(job))


def _ack(job: Job) -> dict[str, Any]:
    return {
        "run_id": job.run_id,
        "status": job.state.value,
        "state": job.state.value,
        "links": run_links(job.run_id),
    }


def _crashed_payload(job: Job) -> dict[str, Any]:
    """Status body for a job whose worker raised before producing a result."""
    return {
        "run_id": job.run_id,
        "state": "failed",
        "status": "failed",
        "response": None,
        "error": job.error,
        "budget_wall_seconds": job.budget_wall_seconds,
        "on_disk": False,
        "links": run_links(job.run_id),
    }


@router.get("/runs")
def list_runs(request: Request) -> dict[str, Any]:
    ctx = get_context(request)
    runs = ctx.recorder.list_runs()
    return {"runs": runs, "count": len(runs)}


@router.get("/runs/{run_id}")
def get_run(request: Request, run_id: str) -> dict[str, Any]:
    ctx = get_context(request)
    require_valid_run_id(run_id)
    job = ctx.jobs.get(run_id)
    if job is not None and job.result is not None:
        return run_status_payload(job.result)
    if job is not None and job.is_terminal():
        # Terminal without a result: the worker crashed. Report the failure
        # (with its message) instead of falling through to a 404 that makes the
        # error text unreachable.
        return _crashed_payload(job)
    if job is not None and not job.is_terminal():
        return {
            "run_id": run_id,
            "state": job.state.value,
            "status": None,
            "response": None,
            "budget_wall_seconds": job.budget_wall_seconds,
            "on_disk": ctx.recorder.exists(run_id),
            "links": run_links(run_id),
        }
    if ctx.recorder.exists(run_id):
        output = ctx.recorder.load_output(run_id)
        state = "ok" if output.get("ok") else "failed"
        return {
            "run_id": run_id,
            "state": state,
            "status": state,
            "response": None,
            "budget_wall_seconds": None,
            "on_disk": True,
            "links": run_links(run_id),
        }
    raise NotFound(f"No run {run_id!r}")


def _run_file(ctx: AppContext, run_id: str, name: str):
    require_valid_run_id(run_id)
    if not ctx.recorder.exists(run_id):
        raise NotFound(f"No run {run_id!r}")
    path = ctx.recorder.run_dir(run_id) / name
    if not path.exists():
        raise NotFound(f"No {name} for run {run_id!r}")
    return path


@router.get("/runs/{run_id}/spec")
def get_spec(request: Request, run_id: str) -> Response:
    path = _run_file(get_context(request), run_id, "spec.json")
    return JSONResponse(content=json.loads(path.read_text(encoding="utf-8")))


@router.get("/runs/{run_id}/output")
def get_output(request: Request, run_id: str) -> Response:
    path = _run_file(get_context(request), run_id, "output.json")
    return JSONResponse(content=json.loads(path.read_text(encoding="utf-8")))


@router.get("/runs/{run_id}/trace")
def get_trace(request: Request, run_id: str) -> Response:
    path = _run_file(get_context(request), run_id, "trace.jsonl")
    return PlainTextResponse(
        content=path.read_text(encoding="utf-8"),
        media_type="application/x-ndjson",
    )


@router.get("/runs/{run_id}/graph")
def get_graph(request: Request, run_id: str) -> Response:
    path = _run_file(get_context(request), run_id, "graph.mmd")
    return PlainTextResponse(content=path.read_text(encoding="utf-8"))


@router.get("/runs/{run_id}/summary")
def get_summary(request: Request, run_id: str) -> Response:
    path = _run_file(get_context(request), run_id, "summary.md")
    return PlainTextResponse(
        content=path.read_text(encoding="utf-8"), media_type="text/markdown"
    )


@router.get("/runs/{run_id}/artifacts")
def list_artifacts(request: Request, run_id: str) -> dict[str, Any]:
    ctx = get_context(request)
    require_valid_run_id(run_id)
    if not ctx.recorder.exists(run_id):
        raise NotFound(f"No run {run_id!r}")
    art_dir = ctx.recorder.run_dir(run_id) / "artifacts"
    names = sorted(p.name for p in art_dir.iterdir()) if art_dir.is_dir() else []
    return {"run_id": run_id, "artifacts": names}


@router.get("/runs/{run_id}/artifacts/{name}")
def get_artifact(request: Request, run_id: str, name: str) -> Response:
    ctx = get_context(request)
    require_valid_run_id(run_id)
    if not ctx.recorder.exists(run_id):
        raise NotFound(f"No run {run_id!r}")
    try:
        path = ctx.recorder.artifact_path(run_id, name)  # validates the name
    except ValueError as exc:
        raise BadRequest(str(exc)) from exc
    if not path.exists():
        raise NotFound(f"No artifact {name!r} for run {run_id!r}")
    return FileResponse(path)


@router.post("/runs/{run_id}/resume")
def resume_run(
    request: Request,
    run_id: str,
    body: ResumeRequest,
) -> Response:
    ctx = get_context(request)
    require_valid_run_id(run_id)
    if not ctx.recorder.exists(run_id):
        raise NotFound(f"No run {run_id!r} to resume")
    persisted = load_run_config(ctx.recorder.run_dir(run_id))
    config = resolve_run_config(
        ctx,
        planner=persisted["planner"] if persisted else None,
        provider=persisted["provider"] if persisted else None,
        model=persisted["model"] if persisted else None,
    )
    supervisor = ctx.supervisor_for(config)
    with ctx.exclusive(run_id):
        job = ctx.jobs.get(run_id)
        if job is not None and not job.is_terminal():
            raise Conflict(f"run {run_id!r} is still running")
        result = supervisor.resume(run_id, event=body.event, step=body.step)
        # Keep the job store's view current: the original job completed with a
        # terminal PAUSED result, and without this update GET /runs/{id} would
        # keep reporting "paused" forever after a successful resume — driving
        # pollers to re-post the event.
        done = {
            "ok": JobState.OK,
            "paused": JobState.PAUSED,
            "rejected": JobState.FAILED,
        }
        if job is not None and result.status in done:
            job.complete(result=result, state=done[result.status])
    status_code = 200 if result.status in done else 409
    return JSONResponse(status_code=status_code, content=run_result_payload(result))


@router.post("/runs/{run_id}/replay")
def replay_run(
    request: Request,
    run_id: str,
    body: ReplayRequest,
) -> Response:
    ctx = get_context(request)
    require_valid_run_id(run_id)
    if not ctx.recorder.exists(run_id):
        raise NotFound(f"No run {run_id!r} to replay")
    if body.new_run_id is not None:
        require_valid_run_id(body.new_run_id)
    persisted = load_run_config(ctx.recorder.run_dir(run_id))
    config = resolve_run_config(
        ctx,
        planner=persisted["planner"] if persisted else None,
        provider=persisted["provider"] if persisted else None,
        model=persisted["model"] if persisted else None,
    )
    supervisor = ctx.supervisor_for(config)
    # Hold the target id: a replay must never clobber an existing run's recording
    # (that would let one endpoint destroy another run's audit trail).
    # A generated id is new by construction.
    target = body.new_run_id
    with ctx.exclusive(target) if target is not None else nullcontext():
        if target is not None:
            _ensure_unique(ctx, target)
        result = supervisor.replay(run_id, new_run_id=target)
    status_code = 200 if result.status in {"ok", "paused"} else 409
    return JSONResponse(status_code=status_code, content=run_result_payload(result))


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.get("/runs/{run_id}/trace/stream")
def stream_run(request: Request, run_id: str) -> StreamingResponse:
    ctx = get_context(request)
    require_valid_run_id(run_id)
    job = ctx.jobs.get(run_id)
    if job is None and not ctx.recorder.exists(run_id):
        raise NotFound(f"No run {run_id!r}")

    def gen() -> Iterator[str]:
        if job is not None:
            queue = job.subscribe()
            try:
                while True:
                    try:
                        msg = queue.get(timeout=ctx.settings.max_sync_seconds)
                    except Empty:
                        # A quiet job must not crash the stream: emit an SSE comment
                        # keepalive and keep waiting for the terminal __end__.
                        yield ": keepalive\n\n"
                        continue
                    if msg["type"] == "__end__":
                        break
                    yield _sse("status", {"state": msg["state"]})
            finally:
                # On normal end or client disconnect (GeneratorExit), drop our queue
                # so _publish doesn't keep filling a queue no one reads.
                job.unsubscribe(queue)
        # final recorded trace, if present
        trace_path = ctx.recorder.run_dir(run_id) / "trace.jsonl"
        if trace_path.exists():
            events = [
                json.loads(line)
                for line in trace_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            yield _sse("trace", {"events": events})
        final_state = job.state.value if job is not None else "ok"
        yield _sse("done", {"status": final_state, "run_id": run_id})

    return StreamingResponse(gen(), media_type="text/event-stream")
