# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While
pre-1.0 (`0.x`), the public API may change between minor versions.

## [Unreleased]

### Added
- **Turn a good run into an approved workflow.** `python -m dynamic_subgraphs promote`
  copies a recorded run's plan into a catalog file as a draft, and `approve` records
  who approved that exact version. `load_catalog_file(path)` loads approved entries
  only and raises if one was edited after its approval.
- **Your own tools: `EngineConfig(tools=[...])`.** Pass plain functions (type hints
  and a docstring required) or LangChain tools, sync or async. The planner sees each
  tool's description and arguments, and the validator rejects a call with unknown
  or missing arguments before anything runs. Host policy still narrows them, and
  mock runs echo them instead of calling them.
- **MCP servers as tools: `load_mcp_tools(server, only=[...])`** (needs the `mcp`
  extra) loads a server's tools for `EngineConfig(tools=...)`.
- **`DynamicSubgraphs.resume(run_id, event)` and `reject(run_id, reason)`.** The SDK
  could pause a run for approval but not continue it; only the HTTP API and MCP server
  could.
- **`tool_call` can use earlier results.** The new `args_from` param maps an argument
  to a run-state key. Before, a plan could only pass values fixed at planning time.
  Each key must be in the node's `inputs`, so the data-flow gate sees the read.
- **MCP server (`python -m app.mcp`, new `mcp` extra).** Exposes governed
  subgraph runs to MCP hosts over stdio or streamable HTTP. Tools:
  `run_subgraph`, `resume_run`, `replay_run`, `server_info`,
  `describe_registry`, `list_runs`, `get_run`, `get_run_file`, `get_artifact`;
  resources `ds://server`, `ds://registry`, `ds://runs/{run_id}/{name}`. The
  host `ExecutionPolicy` comes from `DS_MCP_*` variables and a caller can only
  narrow it per run; the LLM planner is refused unless the server runs with
  `DS_PLANNER=llm`; models must be allowlisted; every run is recorded; client
  run ids can't overwrite existing runs; bad config fails at startup. The rules
  live in `GovernedRunService` (no MCP import), so they're tested without the
  SDK. Run/resume/replay results carry the run's provenance `receipt`, and
  `get_run_file` can read `receipt`. See `docs/mcp.md`.
- The run-config sidecar helpers moved to `app.recording.run_config` so the MCP
  server can share them without importing FastAPI. `app.api.run_config_store`
  re-exports them.
- **Plan-level policy gate** (`app.governance`, re-exported as
  `dynamic_subgraphs.governance`). `check_plan_policy(spec, policy)` is a pure
  check of a whole `GraphSpec` against the host `ExecutionPolicy` before it
  compiles. It covers node count, longest START→END chain, nesting depth,
  allowed node kinds/tools/subagents/models, and forbidden data flow (tool
  output reaching a state-changing tool or node without a gate node; tools in
  gate-required classes without a gate on every path from START). It fails
  closed and returns structured `PolicyViolation`s. The supervisor runs it
  after registry validation on root runs, replays, and nested
  `spawn_subgraph`/`gauntlet` child plans. A refused plan ends with the new
  **`policy_denied`** status, or goes back to the planner when a re-plan could
  fix it. Gate decisions are written to the trace as `policy_decision` events.
- **Pre-flight cost bound.** `estimate_plan_cost` computes worst-case tokens and
  USD for a plan from a static `CostModel` (per-model `ModelPrice` table +
  per-call `TokenCap`s; no network calls). The gate refuses plans whose bound
  exceeds `ExecutionPolicy.max_cost_usd` / `max_tokens` before any node runs. A
  dollar ceiling with no cost model, or an unpriced model, fails closed.
  `EngineConfig.pricing` is used as the price table when the policy has none.
- **Approved-subgraph catalog mode.** `ExecutionPolicy(approved_catalog=
  SubgraphCatalog(...))` limits execution to reviewed GraphSpec templates
  (`{prompt}` slots, content-hashed). The SDK then plans with `CatalogPlanner`,
  which selects an entry and never writes a new plan. The selector is a
  token-free keyword selector by default, or `build_llm_catalog_selector`. The
  gate refuses any plan that does not match an entry, including fixed specs,
  replays and child plans. A request that matches no entry, or several equally well,
  is refused unless you name a `fallback` entry.
- **Provenance receipts.** Every `Supervisor.run`/`replay`/`resume` and SDK `run()` —
  including refused, failed and `engine_failed` runs — returns a sealed
  `ProvenanceReceipt` (`RunResult.receipt`, `SupervisorResult.receipt`). It
  holds the policy hash, plan hash, catalog entry, gate decisions, cost bound vs
  actual (`within_bound`), model ids, timestamps, recorder run id and trace
  digest. It is written to `receipt.json` (new `Artifact.RECEIPT`).
  `verify_receipt` detects edits to the receipt, `spec.json`, `trace.jsonl`,
  logged gate decisions, `output.json` status, or the stored `receipt.json`,
  and can check the receipt against a given policy.
- New optional `ExecutionPolicy` fields (all off by default): `allowed_models`,
  `max_plan_length`, `tool_classes`, `state_changing_classes`,
  `gate_required_classes`, `state_changing_node_kinds`, `gate_node_kinds`,
  `max_cost_usd`, `max_tokens`, `cost_model`, `approved_catalog`; plus
  `ExecutionPolicy.as_dict()`.
- The HTTP run-result payload carries the receipt as an optional `receipt`
  field.
- `docs/governance.md`.

### Fixed
- **An approval now covers exactly what was paused, once.** These also apply to the
  HTTP API and MCP server.
  - Resuming with `{"approved": false}` or `false` used to continue the run. It now ends
    as `rejected`, and no later node runs.
  - When a step the policy protects comes next, only `true` or `{"approved": true}`
    continues. Any other answer, such as `"no"` or `{}`, leaves the run paused. If a
    `branch` picks its route from the answer, name the route instead.
  - In a plan with several waits, an approval must name its step (`step=`). A yes sent
    twice used to answer the next approval as well.
  - A run that waits at two approvals at once can now be resumed, one step at a time.
  - A wait's `timeout_seconds` is enforced: after it, the run can only be refused.
  - A run whose recorded plan was edited while it was paused won't resume.
  - Two resumes at the same time, in one process, no longer both run the next step.
  - After the wall-clock limit, no new step starts. A step already running may finish.
  - The policy gate refuses a protected tool that paths of different lengths can reach,
    because it could run twice (`protected_node_may_run_twice`).
  - A tool name in `tool_classes` that the SDK engine doesn't have raises `ValueError`.
    A typo used to leave the real tool unprotected.
- **Resuming with an empty event no longer leaves the run paused.** `{}` and `None`
  were dropped before they reached the waiting node.
- **Receipts now cover the answer.** `verify_receipt` compared only the status in
  `output.json`, so an edited answer still verified. The receipt now lists a
  sha256 for every recorded file and emitted artifact (`file_digests`), and any
  edited, removed or planted file is reported. Older receipts still verify, and
  `checked` says that their file contents aren't covered.
- **Cost bound: a pinned `params.model` can no longer lower the bound.** The
  bound priced each LLM node at its planner-written `params.model`, but the
  runners ignore it and call the run's role model. A plan pinned to a cheap
  model was bounded at the cheap price and passed `max_cost_usd` while the real
  worst case was far higher. Calls are now priced at the routed role model; a
  dearer pin raises the price, an unpriced pin fails closed.
- **The data-flow gate follows reads of the shared run state.** Nodes can read
  what another branch wrote without an edge from it, and the gate only followed
  edges. It now also counts those reads as a path from a tool to a
  state-changing node. Only policies with `state_changing_classes` or
  `state_changing_node_kinds` are affected. *Upgrade:* a plan that is now refused
  with `ungated_tool_to_state_change` needs its gate node before the step that
  reads the tool's output (see `docs/governance.md`).
- **Receipts across resume.** `Supervisor.resume` now re-runs the plan gate
  under the current policy (refusing with `policy_denied` if it no longer
  passes), writes the gate's `policy_decision` events back into the resumed
  trace, and returns and persists a fresh receipt that verifies against the
  rewritten run directory. Before, it returned no receipt and left a stale
  `receipt.json` whose `trace_digest` and gate decisions no longer matched.
- **`ExecutionPolicy.allowed_node_kinds` now covers `parallel_map` children.**
  A `parallel_map` plan needs its `child_kind` (`tool_call` or `llm_call`) in the
  allow-set as well as `parallel_map` itself.
- **HTTP API and MCP: a new run or chain can't write over another recording
  through a derived id.** Child runs and chain iterations are recorded as
  `<id>__sg_<name>`, `<id>__gl_<name>_r<n>` and `<id>_iter_<n>`. Caller-chosen ids
  of that form are now refused, and an id counts as taken when such a directory
  already exists. *Upgrade:* pick another `run_id` if yours contain `__sg_` or
  `__gl_`, or end in `_iter_<n>`. The SDK still replaces a recording when you
  reuse an id.
- **MCP: `get_run_file(name="prompt")` works.** It looked for the wrong file name,
  so recorded prompts were reported as missing.
- `Model` / `ModelRef` no longer show `api_key` and `extra_kwargs` in their `repr`.

### Changed
- Every run's trace now starts with one `policy_decision` event per plan gate
  (five on a root run), so `trace.jsonl` has extra leading rows.
- **MCP: `resume_run` needs a human's confirmation.** The server asks the client's
  user through MCP elicitation, so the agent that started a run can't approve it.
  Clients without elicitation, and all clients over HTTP, are refused. *Upgrade:*
  for a single-user setup, set `DS_MCP_ALLOW_SELF_APPROVAL=true` to keep the old
  behavior (see "Approvals" in `docs/mcp.md`). `server_info` reports the setting.
- `dynamic_subgraphs.bench.fill_spec` now delegates to the shared
  `app.governance.fill_spec` (same behavior).
- `app.governance` is type-checked under `mypy --strict`.

OpenTelemetry GenAI attributes were not added: the recorder has no span concept
yet (it writes a flat event list).

### Security
- **BREAKING (HTTP API): `DS_API_KEY` now covers reads too.** With a key set,
  every request except `GET /healthz` needs `Authorization: Bearer <key>`;
  before, only `POST` did. *Upgrade:* send the header on `GET` requests as well.
- **BREAKING (HTTP API, MCP over HTTP): the `Host` header is checked.** Only
  localhost names and a specific bind address are answered; others get `421`.
  *Upgrade:* behind a proxy or on a LAN name, list the name in
  `DS_ALLOWED_HOSTS` (`*` restores the old behavior).
- **BREAKING: no unauthenticated bind beyond localhost.** `python -m app.api` and
  `python -m app.mcp --transport streamable-http` refuse to start on a
  non-loopback address without `DS_API_KEY`. *Upgrade:* set the key, or
  `DS_ALLOW_UNAUTHENTICATED=true` if a gateway in front authenticates callers.
- **MCP over HTTP supports a bearer key.** It honors `DS_API_KEY`, on localhost
  too. *Upgrade:* if that variable is already set for the HTTP API, configure
  the MCP client to send the header.
- `python -m app.api` now reads `DS_HOST` and `DS_PORT` from `.env` like every
  other `DS_*` setting.
- The key is compared in constant time and left out of the settings' `repr`.
- A `POST` whose body isn't JSON gets a `422` instead of a `500`. Validation
  errors no longer echo the rejected `input`.
- Two concurrent `POST /runs/{id}/resume` calls can't both continue one run, and
  two replays can't write into one `new_run_id`: the second gets a `409`.

## [0.6.0] — 2026-11-03

### Changed
- **BREAKING:** `DynamicSubgraphs.run()` now returns a failed `RunResult` with
  `status == "engine_failed"` when provider or model construction fails instead
  of raising the construction exception. Callers that caught those exceptions
  should inspect the result's status and errors instead.

### Added
- **`gauntlet` node kind.** A builder/critic loop against a concrete reference,
  run inside one node so the outer graph stays a DAG (`app/runtime/gauntlet.py`).
  Each round plans and runs a builder child through the same `ChildLauncher`
  as `spawn_subgraph` (depth-capped, budget-clamped, recorded as
  `<parent>__gl_<name>_r<round>`), then a fresh-context critic compares the
  artifact with `state.values[reference_key]` under a sealed, replay-stable A/B
  mapping and returns the winner plus the single largest gap, which briefs the
  next round. Stops on `won`, `max_rounds` (1–5), `budget` (a round is never
  launched without one builder call plus one critic call left), `deadline`,
  `builder_failed`/`critic_failed` (keep the latest artifact), or `repeated_gap` (the
  same gap three times; the second occurrence tells the builder to measure
  before complying). The validator requires `reference_key` in the node's
  `inputs`; spend rolls up via `__spend__` like `spawn_subgraph`. Assembly wires
  the judge-role model as the critic on the LLM path and a token-free length
  critic on the mock path.

Governance and contract fixes from a code review: the budget, resume, and
error-reporting behaviors the docs promise are now actually enforced.

### Fixed
- A failed node now halts the run: later nodes (incl. `branch`, `parallel_map`,
  `wait_for_event`) no-op instead of spending LLM calls or pausing after a failure.
- `max_llm_calls` gate in the node wrapper charges the shared per-run ledger, so
  same-superstep siblings and `spawn_subgraph` reservations can't jointly overshoot.
  A plain LLM node blocked only by a sibling's open reservation waits for its
  refund (bounded by the wall deadline) rather than failing on thread timing; the
  `parallel_map` fan-out charge waits the same way.
- `FileArtifactSink` rejects traversal/unsafe `run_id`s and sanitizes names
  (leading dots, Windows device names, length); any lossy rename (including replaced
  characters like `a b` -> `a_b`) gets a hash suffix so distinct names can't
  overwrite each other.
- One shared `run_id` rule (`app/run_id.py`) now backs both the recorder and the
  artifact sink: Windows-reserved names (`CON`, `NUL`, ...) and trailing-dot ids
  are rejected by both, so a run that records can also emit artifacts.
- `spawn_subgraph`/`gauntlet` `name` limited to the safe run-id charset (max 32);
  child `inputs_from` values are seeded into the child's `values` and not echoed back.
- `gauntlet` returns the latest artifact (not a "best") and stops with
  `builder_failed`/`critic_failed` instead of discarding it when a builder or
  critic raises after a round has produced one; a billed planner call from a
  failed builder launch is now counted in the gauntlet's spend.
- `spawn_subgraph` (and the node wrapper) keep real spend when a child fails or its
  launcher raises after a billed planner call: the unspent part of the reservation
  is refunded and the spend (LLM calls and nodes) rolls up to the parent's
  `counters` instead of vanishing; `gauntlet` does the same when it ends with no
  artifact.
- **Runtime LLM-call budget enforcement.** `max_llm_calls` is now a hard
  ceiling on actual spend, not just plan shape: the node wrapper refuses to
  start an LLM-consuming node once the cumulative count reaches the granted
  budget (`LlmCallBudgetExceeded`, fail-closed before the call fires), so a
  nested child's rolled-up spend can no longer let the parent overspend the
  root budget. Concurrent `parallel_map` dispatchers in one superstep now
  charge the shared per-run `BudgetLedger` atomically (`try_charge`) instead
  of checking a stale counters snapshot, closing the same-superstep TOCTOU.
  The runtime planning call a `spawn_subgraph` makes with an LLM planner is
  now charged against the parent's remaining allowance (reserved before
  planning, reported in the child's counters) instead of being invisible to
  the budget.
- **Resume has a wall-clock deadline again.** `LangGraphExecutor.resume()`
  mints a fresh deadline from the spec's `max_wall_seconds` (the checkpointed
  monotonic deadline is stale after any real pause), enforces it with the same
  hard timeout as `execute()`, refreshes it in the resumed state's metadata,
  and re-registers a `BudgetLedger` so post-resume spawn siblings keep the
  concurrent-reservation protection. A hung post-resume runner can no longer
  block forever.
- **A completed run can no longer be "resumed" again.** `Supervisor.resume`
  verifies a pending pause via the executor's new `has_pending_interrupt`
  probe; a run that completed (or whose checkpointed state is gone) returns
  `resume_failed` — the API surfaces it as 409 — instead of re-applying the
  event, re-executing the post-wait graph, and overwriting the recording.
  `POST /runs/{id}/replay` now rejects a `new_run_id` that already exists
  (409) instead of silently clobbering that run's audit trail, and a
  successful resume updates the job store so `GET /runs/{id}` stops reporting
  `paused` forever.
- **Errors actually surface.** Node-level failures are copied onto
  `SupervisorResult.errors` (stage `execute`, with `node_id`), so the SDK's
  documented `result.errors` contract holds for execution failures; unexpected
  executor exceptions are contained as `execution_failed` instead of
  propagating. `DynamicSubgraphs.run()` no longer raises when provider/model
  construction fails (missing credentials, unknown provider) — it returns a
  failed `RunResult` with the new `engine_failed` status. The HTTP API
  surfaces a crashed worker's error message on the sync response and
  `GET /runs/{id}` / `GET /chains/{id}` (previously a 202 whose links all
  404'd, with the message unreachable).
- **Failed attempts are recorded too.** Runs that die at plan / validate /
  compile now route through the record stage and persist a failure record
  (`output.json` with `ok: false` + status + errors, `prompt.md`,
  `summary.md`, and — for rejected plans — `rejected_spec.json`; never
  `spec.json`, which only a validated spec may occupy), honoring the
  recorder's "every attempt produces a directory" contract. A recording
  failure no longer masks the run's own outcome: only an `ok` run downgrades
  to `record_failed`; failed and paused runs keep their status with the record
  error appended.

### Added
- `BudgetLedger.try_charge(...)` — atomic fixed-amount reservation.
- `LangGraphExecutor.has_pending_interrupt(...)` — resumability probe.
- `FileRecorder.record_failure(...)` / `NullRecorder.record_failure(...)` —
  pre-execution failure records (selection-aware).
- SDK `RunStatus` gains `"engine_failed"`.
- **Benchmark main-run readiness** (frozen rule in
  `docs/evals/bench-dynamic-vs-fixed-2026-06.md` §4, unchanged):
  `BenchArm` (public) + `run_benchmark(arms=...)` run several invented
  sub-arms (A1 nano planner / A2 stronger planner) in one paired run;
  `repeats` accepts a `task_type -> int` mapping; `ArmRunRow.planner_model`;
  `bench.jsonl` rows are appended as produced (crash-safe). New 24-task
  stratified pack `docs/evals/bench-tasks-main-v1.jsonl` (incl. the
  topology-eliciting `synthesize` stratum), pinned config
  `docs/evals/bench-main-v1.config.json`, and the internal one-command runner
  `python -m dynamic_subgraphs._bench_main` (`--estimate` / `--dry-run` /
  `--live`). Runbook: `docs/evals/bench-main-run-v1.md`.

## [0.5.0] — 2026-06-11

This release completes the **eval/value layer** (Slice 7) and ships the **3-arm
benchmark harness** that measures the dynamic-topology thesis: scored, persisted,
comparable runs — and the machinery to test LLM-invented topologies against
hand-authored baselines under a pre-registered decision rule. Everything is
**off by default**: nothing scores a run until an `EvalGate` is configured.

### Upgrade notes (behavior changes since 0.4.0)
- **`Recording.all()` (and `record=True`) now selects the new `eval.json`
  artifact.** Harmless without a gate (nothing is written); with
  `EngineConfig(eval_gate=...)` set, scored runs persist `runs/<id>/eval.json`.
- **`capabilities()`** now reports `eval_gates` and the new `"evaluated"`
  recording preset.

### Added
- **Eval persistence:** `Artifact.EVAL` + `Recording.evaluated()` preset;
  `FileRecorder.record_eval()` / `load_eval()`; `list_runs()` summaries carry
  `quality` / `value_per_ktok` / `origin` / `deterministic` /
  `quality_floor_met` when a run was scored.
- **Engine wiring:** `EngineConfig(eval_gate=..., eval_tags=...)`;
  `run(..., task_id=, origin=, reference=)` benchmark tags;
  `RunResult.eval` (and in `to_dict()`). A failing gate never fails the run
  (breadcrumb-logged, mirrors best-effort recording).
- **Corpus reader:** `EvalCorpus` (load / group by task / group by topology)
  and `OriginComparison` — per-run paired Pareto comparison with quality-floor
  gating; refuses mismatched `rubric_id` / `applicable_dimensions` pairs.
- **Benchmark fixed-arm seam:** `RunConfig.fixed_spec` and
  `run(..., fixed_spec=...)` — run a hand-authored, registry-validated
  `GraphSpec` on the real LLM-worker path (validation/governance still
  enforced; an invalid fixed spec is rejected).
- **Benchmark harness:** `dynamic_subgraphs.bench` — `BenchTask`,
  `RouterLibrary`, `fill_spec` (literal `{prompt}` substitution into authored
  specs' instructions and tool args), `run_benchmark` (task × arm × repeat,
  one pinned worker model), `ArmRunRow` / `BenchReport`, pilot CV statistics,
  and `BenchIntegrityError` — a successful run that yields no `EvalResult`
  aborts the benchmark rather than booking corrupt quality-0 evidence;
  bench ids are single-use.
- **Paired-mode scoring:** `DeterministicEvalGate(grounding_applicability=
  "reference_only")` — grounding applicability becomes a task property so
  `applicable_dimensions` are identical across benchmark arms.
- **Plans-as-data baselines:** reviewed router library
  (`docs/evals/router-library-v1/`) + single-fixed sanity graph, all
  registry-validated and offline-executable; pilot task pack
  (`docs/evals/bench-tasks-pilot-v1.jsonl`) with de-echoed, reference-anchored
  checklists.
- **Pilot results + pre-registered rule:**
  `docs/evals/bench-dynamic-vs-fixed-2026-06.md` — completed 90-run pilot and
  the frozen main-run decision rule (registered before main-run spend).

### Fixed
- `DeterministicEvalGate` web-search detection now recognizes the contract
  `tool_name` param key (legacy `tool` / `name` keys remain as fallbacks).

## [0.4.0] — 2026-06-05

This release closes the concurrent-sibling `spawn_subgraph` budget TOCTOU and lands a
broad **maintainability & professionalism pass**: documentation reconciliation, a single
source of truth for the run-status vocabulary, a common error root, governance test
hardening, and HTTP-edge hardening. The deterministic eval scorer is now reachable from
the top-level facade.

### Upgrade notes (behavior changes since 0.3.0)
- **`DeterministicEvalGate` is now importable from the top level** —
  `from dynamic_subgraphs import DeterministicEvalGate, build_deterministic_eval_gate`
  (previously only via `dynamic_subgraphs.eval`). Still off by default.
- **The optional HTTP API (`api` extra) is stricter.** A request `prompt` is now bounded
  (`max_length`; a `422` over the limit); a malformed `run_id` returns **400** (was an
  unhandled `500`); run ids that are bare dot segments (`.` / `..`) are rejected; and the
  served OpenAPI `version` tracks the installed package version (was hardcoded `1.0.0`).
  Typical clients are unaffected.

### Added
- `DeterministicEvalGate` and `build_deterministic_eval_gate` are re-exported from the
  package facade (`dynamic_subgraphs.__all__`), so the whole eval surface is reachable
  from one import.

### Fixed
- Closed the concurrent-sibling `spawn_subgraph` budget TOCTOU (the deferred 0.2.0
  known limitation): two spawns scheduled in one superstep no longer each read the
  same pre-merge counters and over-allocate their children. A shared per-graph
  `BudgetLedger` reserves the remaining node/LLM allowance under a lock (refunding
  the unused portion), so concurrent siblings' grants always sum to within the host
  budget — fail-closed, never overspending. Allocation is first-come-greedy under
  contention (the loser fails closed); sequential spawns share the budget across
  supersteps.
- API: a malformed `run_id` returns `400` instead of an unhandled `500`; the run-id
  guard refuses path-traversal dot segments; the SSE trace stream no longer crashes on a
  quiet job (`queue.Empty`) or leaks a subscriber queue when a client disconnects.
- The release workflow import-smokes the built wheel in a clean venv before publishing.
- Governance test coverage: the wall-clock timeout and the concurrent-spawn budget guard
  now have behavioral tests that pin the real contract (the prior assertions were too
  weak to catch their own regression).

### Changed
- The API derives its OpenAPI `version` from package metadata and uses a `lifespan`
  handler instead of the deprecated `on_event` shutdown hook.
- Internal hardening (no public-API change): the run-status vocabulary is a single
  `RunStatus` enum; the engine's errors share a `DynamicSubgraphsError` root (stdlib
  bases preserved); `app.policy` is type-checked strictly via one pyproject-owned mypy
  scope; the shared response rendering, `parallel_map` output key, and recorder decision
  serializer are de-duplicated; best-effort recorder swallows now log a breadcrumb.

### Documentation
- Reconciled `ARCHITECTURE.md` (now documents the governance + eval layers), the docs
  index (lists only shipped docs), `CONTRIBUTING.md` (branch off `develop`), and several
  stale module headers and docstrings that predated their current implementations.

## [0.3.0] — 2026-06-05

The headline of this release is the **start of the eval/value layer**: a
deterministic, token-free run scorer (`DeterministicEvalGate`) that turns a
completed run into a comparable, queryable `EvalResult`. It also adds **safe
planner steering** (`EngineConfig.planner_guidance`) and tightens **fan-out
budget enforcement** so a `parallel_map` can no longer overspend the host's
LLM-call budget.

### Upgrade notes (behavior changes since 0.2.0)
- **`parallel_map` fan-out now respects `max_llm_calls`.** A fan-out of `llm_call`
  workers that would push the run past its granted LLM-call budget now halts
  fail-closed (`LlmCallBudgetExceeded`) at dispatch — previously only the fan-out
  *width* (`max_fanout`) was bounded, so a wide fan-out could overspend. Typical
  plans are unaffected; raise `EngineConfig(policy=ExecutionPolicy(max_llm_calls=...))`
  if you intend large `llm_call` fan-outs.

### Added
- `DeterministicEvalGate` — the structural eval scorer (Slice 7). Grades a
  completed run into a typed `EvalResult` across four deterministic, token-free
  dimensions: plan validity (registry re-validation + budget adherence),
  grounding (did a `web_search` actually produce results when the task called
  for it; inapplicable runs drop out rather than dilute the score),
  reference-anchored goal completion (checklist coverage, with a labelled
  low-confidence keyword heuristic when no `EvalReference` is supplied), and a
  token-parsimony cost proxy. Emits a shape-aware `topology_signature` (a branch
  DAG never collides with a linear chain of the same kinds) plus a separate
  `instruction_sha256`. Scoring is byte-stable across re-runs. Off by default and
  not yet wired into the engine — recorder persistence (`eval.json`) and
  `EngineConfig.eval_gate` land in the following slices.
- `EngineConfig(planner_guidance=...)` — optional domain steering appended to the
  planner's system prompt, with the GraphSpec contract preserved. A safe way to
  bias planning (e.g. "prefer `parallel_map` over deep recursion") without owning
  the whole prompt. Full-prompt replacement remains on the internal
  `LLMPlanner(system_prompt=...)` hook; a unified `PromptOverrides` surface (incl.
  the eval rubric) is a planned follow-up.

### Fixed
- `parallel_map` fan-out is now debited against the host `max_llm_calls` budget at
  dispatch and halts fail-closed (`LlmCallBudgetExceeded`) when a within-width-cap
  fan-out would overrun the granted LLM-call budget. Previously the fan-out *width*
  was capped (`max_fanout`) but per-worker LLM spend was only counted after the
  fact, so a wide fan-out of `llm_call` workers could exceed `max_llm_calls`.
  `tool_call` fan-outs are unaffected (they spend no LLM calls).

## [0.2.0] — 2026-06-04

The headline of this release is **governance that's actually enforced**: the
host owns the limits, and a planner can no longer grant itself more than the
host allows. It also adds a plan-repair loop, exact token usage + auto cost, the
model-agnostic SDK facade, opt-in recording, and the typed foundation of an
eval/value layer.

### Upgrade notes (behavior changes since 0.1.0)
- **Host budgets are enforced by default.** A plan that self-grants beyond the
  default ceilings (`max_nodes=12`, `max_llm_calls=8`, `max_depth=2`) — or names
  a disallowed tool/subagent/node kind under a restrictive `ExecutionPolicy` —
  is now capped or rejected. Typical plans are unaffected; set a stricter (or
  looser) `EngineConfig(policy=ExecutionPolicy(...))` to tune the envelope.
- **Plan-repair is on by default** (`max_plan_attempts=2`): a recoverable
  validation failure triggers one re-plan with the issues + host limits fed
  back (an extra planner call). Set `max_plan_attempts=1` for the old
  strict block-and-report behavior.
- **Validation is stricter:** a node input must be produced by an actual
  *ancestor* (a sibling-branch value is no longer accepted by ordering luck),
  and reserved/collision-prone node ids (`START`/`END`, the `__pm_` marker,
  non-identifier strings) are rejected. Previously-accepted-but-invalid specs
  now fail with a clear issue.

### Added
- **Host-owned governance** — `EngineConfig(policy=ExecutionPolicy(...))`,
  enforced end-to-end (root run and every nested `spawn_subgraph` child):
  budgets capped at `min(host, planner request)`; tool/subagent/node-kind
  allow-sets as the host ∩ registry intersection; a `parallel_map` fan-out cap
  (`GraphBudget.max_fanout`, default 64); nested budgets composed against the
  parent's *remaining* allowance; and a wall-clock bound (`max_wall_seconds`)
  that abandons a run/hung runner. `RunResult.effective_budget` surfaces the
  granted-vs-requested budget. `ExecutionPolicy` is exported from the facade.
- **Plan-repair loop** — `EngineConfig(max_plan_attempts=...)`;
  `RunResult.plan_attempts` reports how many planner attempts a run took.
- **Eval/value layer foundation** (types only, off until an `EvalGate` is
  configured) — `dynamic_subgraphs.eval` with `EvalGate`, the persisted
  `EvalResult` (+ `ScoreComponent`, `RunFingerprint`, `EvalReference`,
  `EvalTags`, `EvalContext`) and the `value_per_ktok`/`value_per_usd` axes.
- **Exact token usage + automatic cost** — `RunResult.usage` (provider-reported
  counts, always populated) and `RunResult.cost` (auto-computed with the `cost`
  extra via LiteLLM's maintained price map; `EngineConfig(pricing=...)`
  overrides). Both surfaced in `to_dict()`.
- **Model-agnostic SDK facade** — `DynamicSubgraphs`, `EngineConfig`, `Model`,
  `RunResult`, `Recording`/`Artifact`, `capabilities()`; OpenAI, Anthropic, and
  local Ollama / LM Studio (any OpenAI-compatible endpoint) with per-role model
  selection.
- **Granular, opt-in run recording** (`Recording` presets + per-artifact
  selection); the default writes no files.
- `DynamicSubgraphs.capabilities()` lists `node_kinds`; `NODE_KINDS` is a runtime
  tuple sourced from the `NodeKind` enum, with guard tests so the agent-facing
  surface can't drift from the compiler.
- `py.typed` (PEP 561) and optional extras (`api`, `openai`, `anthropic`,
  `ollama`, `cost`, `all`).

### Changed
- Removed `mock_document_extract` from the default tool allowlist (it echoed
  empty content and dead-ended retrieval/compare plans); retrieval routes to
  `web_search`.
- `replay()` re-validates the recorded spec against the **current** policy
  before re-executing — a spec recorded under looser limits no longer replays
  under a tightened policy.

### Fixed
- Validator input-provenance now follows real ancestry; reserved/malformed node
  ids are rejected (see *Upgrade notes*).
- `app/policy.py` is type-checked in CI (mypy) alongside the public package.

### Documentation
- README reframed around the value proposition (governed, auditable runtime),
  with the full node-kind vocabulary, a "When (not) to reach for it" section,
  and a governance + plan-repair guide; recipes for policy and repair.
- `docs/api-stability.md` — the project's opinionated API-stability & change
  policy (public-API definition, SemVer / 0.x rule, deprecation, CI guards).
- `docs/recipes.md` (tested-model + latency tables), `docs/evals/` (a
  gpt-5.4-nano vs claude-haiku-4-5 comparison), and a project wiki.

### Known limitations
- Concurrent sibling `spawn_subgraph` nodes can momentarily read the same
  pre-merge budget counter (a TOCTOU bounded by the depth ceiling); a
  reserve-and-refund fix is planned.
- The eval layer ships types only — no scorer is wired yet.

## [0.1.0]

- Initial governed dynamic-graph runtime: Supervisor, registry, compiler,
  runtime, recording, and a thin FastAPI surface.
