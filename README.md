# Dynamic Subgraphs

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/Ian-Tharp/Dynamic-Subgraphs/actions/workflows/ci.yml/badge.svg)](https://github.com/Ian-Tharp/Dynamic-Subgraphs/actions/workflows/ci.yml)
[![Typed](https://img.shields.io/badge/typed-py.typed-blue.svg)](https://peps.python.org/pep-0561/)

**AI drafts a workflow, a human approves it, then it runs repeatedly within limits.**

1. **Draft.** A model turns a request into a plan. The plan is data, never code, and
   can only use the step types and tools you allow.
2. **Approve.** Take a run that worked, edit it, and put your name on it. The
   approval covers that exact version; any edit cancels it.
3. **Repeat.** From then on the engine only runs approved workflows, and refuses a
   request that doesn't match one. Every run stays inside your budget and tool rules, can stop for a
   person before a risky step, and returns a receipt you can check its files against.

```python
result = engine.run("Summarize the March incident report")          # 1. draft
```

```bash
# 2. approve (needs recording=True on the engine)
python -m dynamic_subgraphs promote runs/<run_id> --catalog catalog.json --id summary \
    --keyword summarize
# edit catalog.json: put {prompt} where each new request belongs
python -m dynamic_subgraphs approve summary --catalog catalog.json --by "Dana Lee"
```

```python
# from dynamic_subgraphs.governance import load_catalog_file
policy = ExecutionPolicy(approved_catalog=load_catalog_file("catalog.json"))
engine = DynamicSubgraphs(EngineConfig(model=model, policy=policy))
engine.run("Summarize the April incident report")                   # 3. repeat
```

Step 2 is optional: without a catalog, the engine plans each request from scratch
under the same limits. Under the hood, each plan compiles to a temporary LangGraph
workflow. Recording is opt-in, and the SDK writes no files by default. Optional
layers expose the engine over HTTP (FastAPI) and the Model Context Protocol.

## What can it build?

From one prompt, the planner assembles a **transient** graph out of a small set
of governed node kinds — `llm_call`, `tool_call`, `branch`, `reduce`,
`parallel_map`, `spawn_subagent`, `spawn_subgraph`, `gauntlet`, `wait_for_event`,
`emit_artifact`. A few of the shapes it produces (these render in the same Mermaid
the engine writes to `graph.mmd` for every run):

**Parallel research → recommend** — fan out to independent workers, then reduce:

```mermaid
graph TD
    START([START])
    END([END])
    extract_a["extract_a<br/>tool_call"]
    extract_b["extract_b<br/>tool_call"]
    summarize_a["summarize_a<br/>llm_call"]
    summarize_b["summarize_b<br/>llm_call"]
    compare["compare_and_recommend<br/>reduce"]
    START --> extract_a
    START --> extract_b
    extract_a --> summarize_a
    extract_b --> summarize_b
    summarize_a --> compare
    summarize_b --> compare
    compare --> END
```

**Tool-grounded answer** — search the web, answer from it, write a report:

```mermaid
graph TD
    START([START])
    END([END])
    search["web_search<br/>tool_call"]
    answer["answer<br/>llm_call"]
    report["report<br/>emit_artifact"]
    START --> search
    search --> answer
    answer --> report
    report --> END
```

**Dynamic routing** — classify the request, then take only the path it warrants:

```mermaid
graph TD
    START([START])
    END([END])
    classify["classify_intent<br/>llm_call"]
    route{"route<br/>branch"}
    answer["answer<br/>llm_call"]
    search["web_search<br/>tool_call"]
    investigate["investigate<br/>spawn_subgraph"]
    START --> classify
    classify --> route
    route -->|simple| answer
    route -->|needs data| search
    route -->|complex| investigate
    search --> answer
    investigate --> answer
    answer --> END
```

**Human-in-the-loop** — pause for an external event, then resume:

```mermaid
graph TD
    START([START])
    END([END])
    draft["draft_proposal<br/>llm_call"]
    review["await_approval<br/>wait_for_event"]
    finalize["finalize<br/>llm_call"]
    START --> draft
    draft --> review
    review --> finalize
    finalize --> END
```

**Gauntlet loop** — build against a concrete reference, judged blind, until
ours wins or a boundary fires (rounds, budget, a gap repeated three times):

```mermaid
graph TD
    START([START])
    END([END])
    fetch["fetch_reference<br/>tool_call"]
    loop["beat_reference<br/>gauntlet"]
    report["report<br/>emit_artifact"]
    START --> fetch
    fetch --> loop
    loop --> report
    report --> END
```

The `gauntlet` node runs Matt Shumer's builder/critic loop inside one node:
each round plans a builder child graph (depth- and budget-clamped like
`spawn_subgraph`), then a fresh-context critic compares the artifact with the
reference under a sealed A/B mapping and returns one gap that briefs the next
round. The outer graph stays a DAG; the round log, verdicts, and stop reason
land in the run's `output.json`. Losing to a strong reference is normal — the
best artifact so far is still returned, never relabeled as a win.

**Nested composition** — a node plans and runs a child graph on a fresh, isolated
state envelope under enforced **depth and spend ceilings** (recursion that can't run
away):

```mermaid
graph TD
    START([START])
    END([END])
    plan["plan<br/>llm_call"]
    investigate["investigate<br/>spawn_subgraph"]
    synthesize["synthesize<br/>reduce"]
    START --> plan
    plan --> investigate
    investigate --> synthesize
    synthesize --> END
```

### How it works

Those graphs are *transient* — planned, validated, run, and recorded per
request. The only thing that stays fixed is the **Supervisor**, a stable host
graph that governs every run:

```mermaid
graph LR
    START([prompt]) --> plan
    plan["plan<br/>(GraphSpec)"] --> validate
    validate["validate<br/>(registry + budgets)"] --> run
    run["compile & run<br/>(transient graph)"] --> record
    record["record<br/>(spec·trace·mermaid·cost)"] --> replay
    replay["replay / diff / audit"] --> respond
    respond([result]) --> END([END])
```

The planner emits a **plan, never code**; the compiler only instantiates
registry-approved node kinds; and every run — success or failure — is recorded as a
replayable, diffable, cost-attributed artifact. That audit trail is the point: it's
what a free-form agent loop can't give you.

### When (not) to reach for it

Dynamic Subgraphs earns its keep when **you need the run governed and auditable**,
and either the shape of the work varies per input or you'd rather review a drafted
workflow than write one. Use it when:

- You repeat a task and want a person to sign off on exactly how it's done.
- The workflow can't be enumerated ahead of time — the right nodes/edges depend on
  the request (heterogeneous intake, branching investigations, data-dependent
  recursion whose depth isn't known until runtime).
- You need an audit trail: a validated plan, a per-node trace, deterministic replay,
  and cost attribution — for compliance, debugging, or reproducibility.
- The model should *propose* the workflow but must not execute arbitrary code, and
  its tool/capability surface must stay allowlisted and budget-capped.

**Reach for something simpler when:**

- **The shape is known.** If you can draw the DAG ahead of time, hand-author a fixed
  [LangGraph](https://github.com/langchain-ai/langgraph) graph — it's cheaper and more
  predictable. (If you can write the orchestration as a script, you don't need a
  planner generating it.)
- **The task is small.** A frontier model in a plain tool loop already decomposes a
  one-to-three-step task in-context; a planning round-trip is pure overhead there.
- **Your hard problem is global consistency, not orchestration.** Isolated child
  envelopes are great for blast-radius but work *against* shared canonical state —
  pair DS with a retrieval/consistency layer rather than expecting it to enforce one.

## Install

With [uv](https://docs.astral.sh/uv/) (recommended):

```bash
uv add dynamic-subgraphs                 # slim core (engine only)
uv add "dynamic-subgraphs[openai]"       # + OpenAI provider
uv add "dynamic-subgraphs[anthropic]"    # + Anthropic provider
uv add "dynamic-subgraphs[ollama]"       # + local Ollama provider
uv add "dynamic-subgraphs[api]"          # + FastAPI HTTP surface
uv add "dynamic-subgraphs[mcp]"          # + MCP server for agent hosts
uv add "dynamic-subgraphs[cost]"         # + automatic result.cost (LiteLLM prices)
uv add "dynamic-subgraphs[all]"          # everything
```

Or with pip:

```bash
pip install dynamic-subgraphs
pip install "dynamic-subgraphs[openai]"  # same extras: anthropic, ollama, api, mcp, cost, all
```

The core install is intentionally light (`langgraph`, `langchain-core`,
`pydantic`, `python-dotenv`); provider SDKs and the API server are optional
extras so you only pull what you use.

## Quickstart (development)

```bash
# Set up the dev environment (all extras + dev tooling)
uv sync --all-extras

# Run the offline mock demo (free, no tokens)
uv run python -m app.main "compare A and B"

# Run the HTTP API (boots in mock mode by default; needs the `api` extra)
uv run python -m app.api

# Run the MCP server over stdio (mock mode by default; needs the `mcp` extra)
uv run python -m app.mcp
```

By default everything runs in **mock** mode — free and offline. Set
`DS_PLANNER=llm` and `DS_PROVIDER=<provider>` to use the real planner and
grounded tools. The legacy `DS_PLANNER=openai` value still maps to
`planner=llm` with `provider=openai`.

Built-in providers (`default_model_providers()`):

| `DS_PROVIDER` | Package | Credentials |
|---------------|---------|-------------|
| `openai` | `langchain-openai` | `OPENAI_API_KEY` |
| `anthropic` | `langchain-anthropic` | `ANTHROPIC_API_KEY` |
| `ollama` | `langchain-ollama` | none (local server; `OLLAMA_BASE_URL` optional) |

Each role (planner, worker, reducer, subagent, judge) can target a different
provider/model through `RunConfig`'s role-specific `ModelRef` fields; unset
roles fall back to the worker model, then to the base `provider`+`model`.

## SDK usage

The `dynamic_subgraphs` package is the importable facade — build an
`EngineConfig`, hand it to the engine, then call `run()`:

```python
from dynamic_subgraphs import DynamicSubgraphs, EngineConfig, Model

# Cloud (key from env)
engine = DynamicSubgraphs(EngineConfig(model=Model("openai", "gpt-5.4-nano")))

# ...or a local LM Studio / Ollama server (bring your own URL/key/model)
engine = DynamicSubgraphs(EngineConfig(model=Model.lmstudio("google/gemma-3-27b")))
engine = DynamicSubgraphs(EngineConfig(model=Model.ollama("llama3.1")))

result = engine.run("Compare two sources on X and recommend one.")
result.response      # one line on how the run went, or what it waits for
result.values        # the answer: {output_key: value, ...}
result.plan          # the generated GraphSpec
result.artifacts     # {filename: Path} (populated only when recording is on)
result.usage         # exact TokenUsage: input/output/total + per-model breakdown
result.cost          # USD (None unless a pricing book is configured — see below)
result.effective_budget  # the host-granted budget (planner request capped by policy)
result.plan_attempts     # planner attempts (>1 if a rejected plan was repaired)
```

### Token usage & cost

`result.usage` is **always** populated with the providers' own reported token
counts (via LangChain's usage callback — exact, all providers, no estimation).

**Cost** works automatically with the `cost` extra (it uses
[LiteLLM](https://github.com/BerriAI/litellm)'s maintained price map — you don't
specify prices, and we don't ship a table that goes stale):

```bash
pip install "dynamic-subgraphs[openai,cost]"
```

```python
engine = DynamicSubgraphs(EngineConfig(model=Model("openai", "gpt-5.4-nano")))
r = engine.run("...")
r.usage.total_tokens   # e.g. 3233   (exact, free, always)
r.cost                 # e.g. 0.0021 (USD — auto-computed)
```

Without the extra, `result.cost` is `None` (tokens are still exact). You can
also pass a manual `pricing` book on `EngineConfig` to **override** prices or to
cover local / custom-endpoint models LiteLLM doesn't know:

```python
EngineConfig(model=..., pricing={"my-model": {"input_per_1m": 0.5, "output_per_1m": 1.0}})
```

(If you use LangSmith, it computes cost server-side as well.)

All engine configuration lives on `EngineConfig`: the per-role models
(`model`, `planner_model`, `worker_model`, `reducer_model`, `subagent_model`,
`judge_model`), the `recording` policy, `planner` mode, `runs_dir`,
`providers`, `checkpointer`, the host-owned `policy` (`ExecutionPolicy`), and
`max_plan_attempts` (the plan-repair loop).

### Governance: host-owned limits & plan repair

The planner proposes a workflow; the **host** owns the limits. An
`ExecutionPolicy` is the contract — and it's **enforced**, not advisory:

```python
from dynamic_subgraphs import DynamicSubgraphs, EngineConfig, ExecutionPolicy, Model

engine = DynamicSubgraphs(EngineConfig(
    model=Model("openai", "gpt-5.4-nano"),
    policy=ExecutionPolicy(
        max_nodes=6, max_llm_calls=4, max_depth=2, max_fanout=16,
        allowed_tools=frozenset({"web_search"}),   # host ∩ registry
    ),
))
r = engine.run("...")
r.effective_budget   # the granted budget = min(host, planner request)
```

Enforced at validation (root **and** every nested `spawn_subgraph` child):

- **Budgets** — node/LLM-call counts capped at `min(host, planner request)`; a
  plan can't grant itself a larger budget.
- **Allow-sets** — tool / subagent / node-kind use is the host ∩ registry
  intersection; a plan naming a disallowed capability is rejected.
- **Fan-out** — a `parallel_map` over more items than `max_fanout` halts before
  any work fires.
- **Nesting** — a child's budget is the parent's *remaining* allowance, so a nest
  can't outspend the root; depth is capped at the tighter of the host and the rail.
- **Wall-clock** — a run that outruns `max_wall_seconds` is abandoned (a hung
  runner can't block forever).

When a plan is rejected for a *recoverable* reason, the supervisor feeds the
issues + host limits back into a re-plan, up to `max_plan_attempts` (**default
2** — repair once; set `1` for strict block-and-report). So a too-ambitious plan
is re-planned *within* the limits instead of just failing. Defaults are
permissive-but-bounded, so a typical plan is unaffected.

> ⚠️ **Use a capable model for the planner.** The planner must emit a valid
> `GraphSpec`; small local models (7B-class, and in practice anything below
> ~20–30B) frequently produce invalid plans and fail. Run small/local models
> as the `worker_model` with a stronger `planner_model`.

### Plan-level governance: gate, cost bound, catalog, receipt

On top of the budgets above, the host can check the **whole plan** before it
compiles, cap its **worst-case dollar cost** before any node runs, restrict
runs to **pre-approved subgraphs**, and get a **verifiable receipt** for every
run:

```python
from dynamic_subgraphs import CostModel, ExecutionPolicy, ModelPrice, verify_receipt

policy = ExecutionPolicy(
    allowed_models=frozenset({"gpt-5.4-nano"}),
    tool_classes={"state_changing": frozenset({"create_follow_up_task"})},
    state_changing_classes=frozenset({"state_changing"}),  # needs a gate node upstream
    max_cost_usd=0.05,
    cost_model=CostModel(prices={"gpt-5.4-nano": ModelPrice(0.20, 1.25)}),
    # approved_catalog=load_catalog_file("catalog.json"),  # only run approved workflows
)
r = engine.run("...")
r.status                # "policy_denied" if the plan breaks a rule or the budget
r.receipt.cost_bound    # worst case, next to r.receipt.cost_actual
verify_receipt(r.receipt, f"runs/{r.receipt.recorder_run_id}", policy=policy).ok
```

See [`docs/governance.md`](./docs/governance.md).

### Your own tools, including MCP servers

A plan can only call the built-in tools and ones you register. Pass functions, LangChain tools, or the
tools of an MCP server:

```python
from langgraph.checkpoint.memory import MemorySaver
from dynamic_subgraphs import (
    DynamicSubgraphs, EngineConfig, ExecutionPolicy, Model, load_mcp_tools,
)

def find_customer(email: str) -> dict:
    """Look up a customer by email."""
    return crm.get(email)

engine = DynamicSubgraphs(EngineConfig(
    model=Model("openai", "gpt-5.4-nano"),
    tools=[find_customer, *load_mcp_tools("https://billing.example/mcp", only=["issue_refund"])],
    checkpointer=MemorySaver(), recording=True,      # needed to pause and resume
    policy=ExecutionPolicy(
        tool_classes={"payments": frozenset({"issue_refund"})},
        state_changing_classes=frozenset({"payments"}),
        gate_required_classes=frozenset({"payments"}),   # a human approves first
    ),
))
r = engine.run("Refund order 7 for a@b.c")
if r.status == "paused":                             # nothing refunded yet
    r = engine.resume(r.run_id, {"approved": True, "by": "dana"})
    # or: engine.reject(r.run_id, "wrong order")     # ends as "rejected"
```

The planner sees each tool's docstring and arguments, and a call with wrong
argument names is rejected before the run starts. Nothing is assumed about side
effects: **put tools that change things in a class the policy protects**, as above.
See [`docs/recipes.md`](./docs/recipes.md).

### Recording (opt-in)

By default the engine writes **no files** — embedding it never clutters your
working tree. **Suggestion:** set a `recording` policy while developing or
debugging to capture the trace under `runs/<run_id>/`, then leave it at the
default in production / library use:

```python
from dynamic_subgraphs import Recording, Artifact

engine = DynamicSubgraphs(EngineConfig(
    model=Model("openai", "gpt-5.4-nano"),
    recording=Recording.debug(),      # capture everything
    runs_dir="runs",
))
```

Recording is **granular** — choose exactly which artifacts to write with the
`Artifact` enum (its values are the filenames) and the `Recording` policy:

```python
recording=Recording.visual_only()           # just graph.mmd (the diagram)
recording=Recording.all() - {Artifact.SPEC}  # everything except spec.json
recording={Artifact.MERMAID, Artifact.TRACE}  # a raw set works too
```

| Preset | Writes | Use for |
|--------|--------|---------|
| `Recording.none()` (default) | nothing | embedding / production |
| `Recording.all()` | every artifact | full capture |
| `Recording.debug()` | every artifact | debugging a run |
| `Recording.visual_only()` | `graph.mmd` | a picture of the graph |
| `Recording.replayable()` | `spec.json` + `output.json` | enabling `resume`/`replay` |

Coding agents can enumerate every valid option via
`DynamicSubgraphs.capabilities()`. See [`docs/recipes.md`](./docs/recipes.md)
for copy-pasteable patterns.

Engine model defaults can be overridden per `run()` call, so each run picks the
models for its own node calls (e.g. a cheap cloud planner with local workers):

```python
result = engine.run(
    "Investigate this task.",
    planner_model=Model("openai", "gpt-5.4-nano"),
    worker_model=Model.lmstudio("openai/gpt-oss-20b"),
)
```

## Documentation

- [`examples/`](./examples/) — runnable, standalone SDK integration examples (one file per pattern).
- [`docs/recipes.md`](./docs/recipes.md) — copy-pasteable SDK patterns (local models, hybrid, recording presets, debugging) + tested-model and latency tables.
- [`docs/api-stability.md`](./docs/api-stability.md) — API stability & change policy: what counts as public, SemVer, deprecation, and how we keep changes non-breaking.
- [`docs/evals/`](./docs/evals/) — eval reports (e.g. the gpt-5.4-nano vs claude-haiku-4-5 e2e comparison: latency / tokens / cost / quality, traced via LangSmith).
- [`docs/governance.md`](./docs/governance.md) — plan policy gate, pre-flight cost bound, approved-subgraph catalog, provenance receipts.
- [`docs/api.md`](./docs/api.md) — the HTTP surface over the supervisor (endpoints, modes, auth, examples).
- [`docs/mcp.md`](./docs/mcp.md) — the MCP server: hand tasks from Claude, IDEs, or other agents to governed, recorded runs.
- [`docs/dynamic-graphs-canonical-design-v1.md`](./docs/dynamic-graphs-canonical-design-v1.md) — canonical project design and source of truth.
- [`docs/index.md`](./docs/index.md) — full documentation index.
- [`AGENTS.md`](./AGENTS.md) — agent-facing package map and MVP sequence.

## Contributing & support

Contributions are welcome — see [`CONTRIBUTING.md`](./CONTRIBUTING.md) for the
dev setup, test, and formatting workflow, and
[`CODE_OF_CONDUCT.md`](./CODE_OF_CONDUCT.md). Found a bug or have a request?
[Open an issue](https://github.com/Ian-Tharp/Dynamic-Subgraphs/issues). For
security reports, see [`SECURITY.md`](./SECURITY.md).

## Status

Pre-1.0 (`0.x`) — the public SDK surface is usable and tested, but the API may
change between minor versions until 1.0. See [`CHANGELOG.md`](./CHANGELOG.md).

## License

Licensed under the [Apache License 2.0](./LICENSE). See [`NOTICE`](./NOTICE) for
attribution.
