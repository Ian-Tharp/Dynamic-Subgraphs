"""Public SDK facade over the governed dynamic-graph Supervisor.

`DynamicSubgraphs` turns the multi-step `RunConfig` + recorder + supervisor
wiring into a configured object plus a one-line `run()`. Models are bring
-your-own: each `Model` (a `ModelRef`) carries its own provider, name,
`base_url`, `api_key`, and structured-output method, so a caller can target
OpenAI, Anthropic, a local LM Studio / Ollama server, or a proxy without any
global env setup.

Model selection is layered: the engine holds defaults, and every `run()` may
override any role for that single call — so each graph run can determine the
models used for its subsequent node calls.

    from dynamic_subgraphs import DynamicSubgraphs, EngineConfig, Model

    engine = DynamicSubgraphs(EngineConfig(model=Model("openai", "gpt-5.4-nano")))
    result = engine.run("Compare two sources on X and recommend one.")
    print(result.values)        # the answer, by output key
    print(result.values)        # {output_key: value}
    print(result.plan.graph_id) # the GraphSpec that was generated
    print(result.artifacts)     # {filename: Path} under runs/<run_id>/

Recording is opt-in and granular. By default the engine writes **no files** —
nothing is persisted to `runs/`, so embedding it in another app never clutters
that app's working tree. Suggestion: set a `recording` policy while developing
or debugging to capture artifacts under ``runs/<run_id>/`` for inspection and
replay; leave it at the default in production / library use.

    from dynamic_subgraphs import Recording
    engine = DynamicSubgraphs(EngineConfig(model=Model(...),
                                           recording=Recording.debug()))
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.tools import BaseTool

from app.assembly import RunConfig, build_supervisor
from app.governance import CostModel, ProvenanceReceipt, build_receipt, policy_hash
from app.models import GraphSpec
from app.policy import ExecutionPolicy
from app.recording import FileRecorder, NullRecorder
from app.registry import DEFAULT_TOOLS
from app.runtime import (
    CollectingArtifactSink,
    ModelRef,
    ProviderRegistry,
    default_model_providers,
)
from app.runtime.host_tools import resolve_host_tools
from app.supervisor import Supervisor, SupervisorResult
from dynamic_subgraphs.eval.types import (
    EvalContext,
    EvalGate,
    EvalReference,
    EvalResult,
    EvalTags,
    Origin,
)
from dynamic_subgraphs.recording import Artifact, Recording
from dynamic_subgraphs.types import (
    MODEL_ROLES,
    NODE_KINDS,
    PLANNERS,
    RUN_STATUSES,
    STRUCTURED_METHODS,
    Planner,
    RunStatus,
)
from dynamic_subgraphs.usage import TokenUsage

logger = logging.getLogger(__name__)

# `Model` is the public, SDK-facing name for a concrete model choice.
Model = ModelRef

# The `Model` convenience constructors surfaced by `capabilities()`. Kept next to
# the alias and asserted against the real classmethods by a guard test, so the
# capability list can't drift from the constructors it advertises.
MODEL_CONSTRUCTORS: tuple[str, ...] = ("lmstudio", "ollama", "openai_compatible")

# Anything the engine accepts as a recording policy.
RecordingInput = bool | Artifact | Iterable[Artifact] | Recording

# Manual price override: {model_name: {"input_per_1m": float, "output_per_1m": float}}.
# Keyed by the model alias (also matches dated snapshots by prefix). Usually you
# don't need this — install the `cost` extra and cost is computed automatically
# from LiteLLM's maintained price map. Use this to override, or to price local /
# custom-endpoint models LiteLLM doesn't know.
Pricing = Mapping[str, Mapping[str, float]]

__all__ = [
    "Artifact",
    "DynamicSubgraphs",
    "EngineConfig",
    "Model",
    "ModelSelection",
    "Recording",
    "RunResult",
    "TokenUsage",
]


@dataclass(frozen=True)
class ModelSelection:
    """A layered, per-role model choice.

    `model` is the base used for every role; any role left unset falls back to
    the worker model, which falls back to the base — the same precedence the
    underlying `RunConfig` uses.
    """

    model: Model | None = None
    planner_model: Model | None = None
    worker_model: Model | None = None
    reducer_model: Model | None = None
    subagent_model: Model | None = None
    judge_model: Model | None = None

    def merge(self, override: ModelSelection) -> ModelSelection:
        """Return self with any non-None field of `override` applied on top."""

        changed = {
            name: value for name, value in vars(override).items() if value is not None
        }
        return replace(self, **changed) if changed else self

    def _worker(self) -> Model | None:
        return self.worker_model or self.model

    def to_run_config(self, planner: str) -> RunConfig:
        if planner not in PLANNERS:
            raise ValueError(
                f"Unknown planner {planner!r}. Valid planners: {', '.join(PLANNERS)}."
            )
        if planner == "mock":
            base = self.model or self._worker()
            return RunConfig(
                planner="mock",
                provider=base.provider if base else "openai",
                model=base.model if base else "mock-model",
                strict_runners=False,
            )

        worker = self._worker()
        if worker is None:
            raise ValueError(
                "DynamicSubgraphs needs a model for LLM runs — pass model=... "
                "to the engine or to run()."
            )
        planner_ref = self.planner_model or worker
        return RunConfig(
            planner="llm",
            provider=worker.provider,
            model=worker.model,
            strict_runners=True,
            planner_model=planner_ref,
            worker_model=worker,
            reducer_model=self.reducer_model or worker,
            subagent_model=self.subagent_model or worker,
            judge_model=self.judge_model or worker,
        )


def _pricing_cost_model(
    policy: ExecutionPolicy, pricing: Pricing | None
) -> CostModel | None:
    """`EngineConfig.pricing` as the cost gate's price table, used only when the
    policy sets a cost/token ceiling but has no `cost_model` of its own."""
    if policy.cost_model is not None or not pricing:
        return None
    if policy.max_cost_usd is None and policy.max_tokens is None:
        return None
    return CostModel(prices=dict(pricing))


def _price_for(name: str, pricing: Pricing) -> Mapping[str, float] | None:
    """Look up a model's price, tolerating dated snapshots.

    Providers report the resolved model name (e.g. `gpt-5.4-nano-2026-03-17`)
    in usage, but devs price by the alias they passed (`gpt-5.4-nano`). Match
    exactly first, then the longest alias that is a prefix of the reported name.
    """
    if name in pricing:
        return pricing[name]
    prefixes = [k for k in pricing if name.startswith(k)]
    return pricing[max(prefixes, key=len)] if prefixes else None


def _litellm_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Cost via LiteLLM's maintained price map (the `cost` extra), or None.

    Computed locally from the token counts — no network call. Returns None if
    `litellm` isn't installed, or doesn't recognize the model.
    """
    try:
        import litellm
    except ImportError:
        return None
    litellm.suppress_debug_info = True  # quiet its stderr chatter on a miss
    try:
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model,
            prompt_tokens=int(input_tokens),
            completion_tokens=int(output_tokens),
        )
        return float(prompt_cost) + float(completion_cost)
    except Exception:
        return None


def _compute_cost(usage: TokenUsage, pricing: Pricing | None) -> float | None:
    """Total USD cost, or None if no price source resolved any model.

    Per model, a manual `pricing` entry wins (override / local/custom models);
    otherwise LiteLLM's price map is used when the `cost` extra is installed.
    Models neither source can price are skipped, so a partial price book and a
    mixed-provider run both work.
    """
    total = 0.0
    priced = False
    for name, u in usage.by_model.items():
        inp, out = u["input_tokens"], u["output_tokens"]
        price = _price_for(name, pricing) if pricing else None
        if price is not None:
            total += inp / 1_000_000 * float(price.get("input_per_1m", 0.0))
            total += out / 1_000_000 * float(price.get("output_per_1m", 0.0))
            priced = True
            continue
        auto = _litellm_cost(name, inp, out)
        if auto is not None:
            total += auto
            priced = True
    return round(total, 6) if priced else None


@dataclass
class RunResult:
    """The outcome of one `DynamicSubgraphs.run()` call.

    Attributes:
        run_id: the id this run was recorded under.
        status: one of `RUN_STATUSES` (e.g. "ok", "plan_failed",
            "execution_failed", "paused"). Use `.ok` for the common check.
        response: human-readable summary of the outcome.
        values: `{output_key: value}` produced by the graph's nodes.
        plan: the generated `GraphSpec` (Pydantic; `plan.model_dump()` to
            serialize), or None if planning failed.
        artifacts: `{filename: Path}` written to disk — empty unless recording
            selected that artifact.
        errors: list of `{"stage": str, "type": str, "message": str}` entries
            (node-level failures additionally carry "node_id").
        usage: exact `TokenUsage` for the run (always populated; zero for mock
            runs). Includes a per-model breakdown.
        cost: total USD cost. Auto-computed from LiteLLM's price map when the
            `cost` extra is installed; or from `EngineConfig(pricing=...)`;
            else None. (Tokens are always exact and free — cost needs prices.)
        effective_budget: the host-*granted* budget for this run — the planner's
            request capped by the `ExecutionPolicy` (`min(host, request)` per
            field). None if planning/validation failed. Equals `plan.budget`.
        plan_attempts: how many times the planner ran (1 unless the plan-repair
            loop re-planned after a recoverable validation failure).
        receipt: the tamper-evident `ProvenanceReceipt` — policy and plan
            hashes, plan-gate decisions, cost bound vs actual, model ids,
            timestamps, recorder run id. Present for every run, including
            refused (`policy_denied`) and failed ones. Verify it with
            `verify_receipt(receipt, runs_dir / receipt.recorder_run_id)`.

    Use `to_dict()` for a JSON-safe view (handy for logging or handing to
    another tool/agent).
    """

    run_id: str
    status: RunStatus
    response: str | None
    values: dict[str, Any] = field(default_factory=dict)
    plan: GraphSpec | None = None
    artifacts: dict[str, Path] = field(default_factory=dict)
    errors: list[dict[str, Any]] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    cost: float | None = None
    effective_budget: dict[str, Any] | None = None
    plan_attempts: int = 1
    eval: EvalResult | None = None
    receipt: ProvenanceReceipt | None = None

    @property
    def ok(self) -> bool:
        """True iff the run completed successfully (`status == "ok"`)."""
        return self.status == "ok"

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serializable view of this result (Path -> str, plan -> dict)."""
        return {
            "run_id": self.run_id,
            "status": self.status,
            "ok": self.ok,
            "response": self.response,
            "values": self.values,
            "plan": (
                self.plan.model_dump(mode="json", by_alias=True)
                if self.plan is not None
                else None
            ),
            "artifacts": {name: str(path) for name, path in self.artifacts.items()},
            "errors": self.errors,
            "usage": {
                "input_tokens": self.usage.input_tokens,
                "output_tokens": self.usage.output_tokens,
                "total_tokens": self.usage.total_tokens,
                "by_model": self.usage.by_model,
            },
            "cost": self.cost,
            "effective_budget": self.effective_budget,
            "plan_attempts": self.plan_attempts,
            "eval": self.eval.model_dump(mode="json") if self.eval else None,
            "receipt": (self.receipt.model_dump(mode="json") if self.receipt else None),
        }

    @classmethod
    def _from_supervisor(
        cls,
        result: Any,
        *,
        runs_dir: str | Path,
        run_id: str,
        usage: TokenUsage,
        cost: float | None,
    ) -> RunResult:
        values: dict[str, Any] = {}
        if result.result is not None:
            values = dict(result.result.state.get("values", {}))

        artifacts: dict[str, Path] = {}
        run_dir = Path(runs_dir) / run_id
        if run_dir.is_dir():
            for path in sorted(run_dir.iterdir()):
                if path.is_file():
                    artifacts[path.name] = path

        # The validated spec's budget is the *granted* (host-resolved) budget —
        # the validator stamped it. Surface it so a caller can see what the host
        # actually allowed vs. what the planner requested (plan.budget == this).
        effective_budget: dict[str, Any] | None = None
        if result.validated_spec is not None:
            effective_budget = result.validated_spec.budget.model_dump(mode="json")

        return cls(
            run_id=run_id,
            status=result.status,
            response=result.response,
            values=values,
            plan=result.validated_spec,
            artifacts=artifacts,
            errors=list(result.errors or []),
            usage=usage,
            cost=cost,
            effective_budget=effective_budget,
            plan_attempts=getattr(result, "plan_attempts", 1),
            receipt=getattr(result, "receipt", None),
        )


@dataclass(frozen=True)
class EngineConfig:
    """Immutable configuration for a `DynamicSubgraphs` engine.

    Build one and pass it in: ``DynamicSubgraphs(EngineConfig(...))``. This is
    the single configuration surface — model roles, recording policy, planner
    mode, run directory, provider registry, and checkpointer all live here.

    Model roles layer the same way as elsewhere: an unset role falls back to
    `worker_model`, which falls back to `model` (the base). Per-call overrides
    on `run()` take precedence over this config for that one run.

    Example:
        >>> from dynamic_subgraphs import DynamicSubgraphs, EngineConfig, Model, Recording
        >>> config = EngineConfig(
        ...     model=Model.lmstudio("google/gemma-3-27b"),
        ...     recording=Recording.visual_only(),
        ... )
        >>> engine = DynamicSubgraphs(config)

    Note:
        Use a capable model for the **planner** role. Small local models
        (e.g. 7B-class, and in practice models below ~20-30B) frequently emit
        invalid `GraphSpec`s and fail planning. Run them as `worker_model`
        with a stronger `planner_model` instead. See `docs/recipes.md`.
    """

    model: Model | None = None
    planner_model: Model | None = None
    worker_model: Model | None = None
    reducer_model: Model | None = None
    subagent_model: Model | None = None
    judge_model: Model | None = None
    planner: Planner = "llm"
    recording: RecordingInput = False
    runs_dir: str | Path = "runs"
    providers: ProviderRegistry | None = None
    checkpointer: Any | None = None
    # Host-owned execution governance. The planner may *request* a budget, but
    # the effective limit per field is min(host ceiling, request). Defaults are
    # permissive-but-bounded (they match the historical GraphBudget defaults),
    # so leaving this unset preserves prior behavior for typical plans. Set a
    # stricter `ExecutionPolicy(...)` to cap budgets the planner can never widen.
    policy: ExecutionPolicy = field(default_factory=ExecutionPolicy)
    # Plan-repair loop. When a plan is rejected by the validator for a
    # *recoverable* reason (e.g. a budget overrun or a dangling edge), the
    # issues + host limits are fed back into a re-plan, up to this many planner
    # attempts. Default 2 (repair once) makes plans "just work" more often; set
    # 1 for strict block-and-report on the first validation failure.
    max_plan_attempts: int = 2
    # Optional manual price override for cost, e.g.
    # {"gpt-5.4-nano": {"input_per_1m": 0.2, "output_per_1m": 1.25}}.
    # With the `cost` extra installed, cost is computed automatically (LiteLLM)
    # and you usually don't need this — set it only to override a price or to
    # cover local / custom-endpoint models LiteLLM doesn't know.
    pricing: Pricing | None = None
    # Optional domain steering appended to the planner's system prompt (the
    # GraphSpec contract is preserved). Bias planning — e.g. "prefer parallel_map
    # over deep recursion for worldbuilding" — without owning the whole prompt.
    # None leaves the default planner prompt unchanged.
    planner_guidance: str | None = None
    # Opt-in eval layer (Slice 7). None == OFF: nothing scores a run, no
    # eval.json is written, RunResult.eval stays None.
    eval_gate: EvalGate | None = None
    # Default benchmark tags applied to every run; per-call run() kwargs win.
    eval_tags: EvalTags | None = None
    # Your own tools, added to the built-in ones for `tool_call` nodes. A plain
    # function needs type hints and a docstring: the planner sees both, and the
    # arguments of every planned call are checked before the run starts. LangChain
    # tools work too, including the ones `load_mcp_tools` returns. Real calls
    # happen only with planner="llm"; the mock planner echoes them.
    tools: Sequence[Callable[..., Any] | BaseTool] = ()

    def model_selection(self) -> ModelSelection:
        """The per-role `ModelSelection` this config resolves to."""
        return ModelSelection(
            model=self.model,
            planner_model=self.planner_model,
            worker_model=self.worker_model,
            reducer_model=self.reducer_model,
            subagent_model=self.subagent_model,
            judge_model=self.judge_model,
        )

    def recording_policy(self) -> Recording:
        """The normalized `Recording` this config resolves to."""
        return Recording.coerce(self.recording)


class DynamicSubgraphs:
    """Configured engine for planning + running governed dynamic subgraphs.

    Construct from an `EngineConfig`:

        >>> from dynamic_subgraphs import DynamicSubgraphs, EngineConfig, Model
        >>> engine = DynamicSubgraphs(EngineConfig(model=Model("openai", "gpt-5.4-nano")))
        >>> result = engine.run("Compare two sources and recommend one.")
    """

    @classmethod
    def capabilities(cls, providers: ProviderRegistry | None = None) -> dict[str, Any]:
        """Machine-readable map of every valid option, for agents/tools.

        One call enumerates providers, planners, model roles, node kinds,
        artifact ids, recording presets, run statuses, structured-output
        methods, and the `Model` convenience constructors — so a caller never
        has to guess an option string. JSON-safe (all values are plain lists of
        strings).
        """
        registry = providers or default_model_providers()
        return {
            "providers": list(registry.names()),
            "planners": list(PLANNERS),
            "model_roles": list(MODEL_ROLES),
            "node_kinds": list(NODE_KINDS),
            "artifacts": [a.value for a in Artifact],
            "recording_presets": list(Recording.preset_names()),
            "statuses": list(RUN_STATUSES),
            "structured_methods": list(STRUCTURED_METHODS),
            "model_constructors": list(MODEL_CONSTRUCTORS),
            "eval_gates": ["deterministic"],
        }

    def __init__(self, config: EngineConfig | None = None) -> None:
        """Build an engine from an `EngineConfig` (defaults to an empty one)."""
        config = config or EngineConfig()
        self._config = config
        self._defaults = config.model_selection()
        self._planner = config.planner
        self._recording = config.recording_policy()
        self._runs_dir = str(config.runs_dir)
        self._providers = config.providers or default_model_providers()
        self._checkpointer = config.checkpointer
        self._pricing = config.pricing
        self._policy = config.policy
        self._cost_model = _pricing_cost_model(config.policy, config.pricing)
        self._max_plan_attempts = config.max_plan_attempts
        self._planner_guidance = config.planner_guidance
        self._tools = resolve_host_tools(config.tools)
        classes = (config.policy or ExecutionPolicy()).tool_classes
        unknown = {t for names in classes.values() for t in names} - (
            DEFAULT_TOOLS | self._tools.keys()
        )
        if unknown:
            # A misspelled name would leave the real tool unprotected.
            raise ValueError(
                f"policy.tool_classes names tools this engine doesn't have: "
                f"{', '.join(sorted(unknown))}"
            )
        # Models and recording of runs paused in this process, for `resume`.
        self._paused: dict[str, tuple[RunConfig, Recording]] = {}

    @property
    def config(self) -> EngineConfig:
        """The `EngineConfig` this engine was built from."""
        return self._config

    def run(
        self,
        prompt: str,
        *,
        run_id: str | None = None,
        planner: str | None = None,
        record: RecordingInput | None = None,
        model: Model | None = None,
        planner_model: Model | None = None,
        worker_model: Model | None = None,
        reducer_model: Model | None = None,
        subagent_model: Model | None = None,
        judge_model: Model | None = None,
        task_id: str | None = None,
        origin: Origin | None = None,
        reference: EvalReference | None = None,
        fixed_spec: GraphSpec | None = None,
    ) -> RunResult:
        """Plan, run, and record one dynamic subgraph for `prompt`.

        Args:
            prompt: the task to plan and execute.
            run_id: id to record under; auto-generated if omitted.
            planner: "llm" (default) or "mock" (token-free). Unknown values
                raise ValueError listing the valid planners.
            record: recording policy for this run only — `True`/`False`, an
                `Artifact`, a set of them, or a `Recording`. It *replaces* the
                engine default (does not merge); `None` inherits the engine's.
            model / planner_model / worker_model / reducer_model /
            subagent_model / judge_model: per-run model overrides. An unset
                role falls back to the worker model, then to the base `model`.
            task_id: benchmark task identifier threaded into the eval gate;
                overrides `EngineConfig.eval_tags.task_id` for this call.
            origin: which arm produced this run ("invented", "authored",
                "routed"); overrides `EngineConfig.eval_tags.origin`.
            reference: per-task gold/checklist for reference-anchored scoring;
                overrides `EngineConfig.eval_tags.reference`.
            fixed_spec: run this hand-authored, registry-validated `GraphSpec`
                instead of planning — the benchmark's authored/routed arms;
                combine with the default planner="llm" for real LLM workers.

        Returns:
            A `RunResult` — check `.ok`, read `.response`/`.values`, inspect
            the generated `.plan` (a `GraphSpec`), and `.artifacts` (only
            populated for recorded artifacts). `.to_dict()` for JSON.

        Example:
            >>> engine = DynamicSubgraphs(EngineConfig(model=Model("openai", "gpt-5.4-nano")))
            >>> r = engine.run("Compare A and B.", record=Recording.visual_only())
            >>> r.ok, "graph.mmd" in r.artifacts
            (True, True)

        Tips:
            - Mix providers per run: planner_model on a cloud model, worker_model
              on `Model.lmstudio(...)`.
            - Failures don't raise — branch on `result.status` / `result.ok`
              and read `result.errors`.
        """

        selection = self._defaults.merge(
            ModelSelection(
                model=model,
                planner_model=planner_model,
                worker_model=worker_model,
                reducer_model=reducer_model,
                subagent_model=subagent_model,
                judge_model=judge_model,
            )
        )
        config = selection.to_run_config(planner or self._planner)
        if fixed_spec is not None:
            config = replace(config, fixed_spec=fixed_spec)
        run_id = run_id or f"run-{uuid.uuid4().hex[:12]}"
        recording = self._recording if record is None else Recording.coerce(record)
        run_result, result, recorder = self._execute(
            run_id, config, recording, lambda s: s.run(prompt, run_id=run_id)
        )
        if result is None:
            return run_result
        return replace(
            run_result,
            eval=self._score(
                run_result=run_result,
                supervisor_result=result,
                config=config,
                recorder=recorder,
                prompt=prompt,
                task_id=task_id,
                origin=origin,
                reference=reference,
            ),
        )

    def resume(self, run_id: str, event: Any, *, step: str | None = None) -> RunResult:
        """Continue a run that paused at a `wait_for_event` node, e.g. an approval.

        `event` becomes that node's output, so later nodes can read it. `False` or
        `{"approved": False}` refuses: the run ends as `rejected` and no later node
        runs (see `reject`). If a step the policy protects comes next, only `True` or
        `{"approved": True}` continues; any other event gets `resume_failed` and the
        run stays paused. The recorded plan is checked against the current policy
        again, and must not have changed.

        `step` is the id of the `wait_for_event` node you are answering. In a plan
        with several, an approval must name it, so that a yes sent twice can't also
        answer the next question. The pause message says which step is waiting.

        Only one resume of a run goes ahead at a time in this process; a second one
        gets `resume_failed`. Across processes, that is up to you.

        Needs `EngineConfig.checkpointer` and a recording that includes the spec
        (e.g. `Recording.replayable()`). A run paused by another process resumes
        with this engine's models and recording, not that run's overrides. `usage`
        and `cost` cover the resumed part only, and it is not scored. Failures
        don't raise: check `.status` (`resume_failed`, `policy_denied`).
        """
        config, recording = self._paused.get(
            run_id, (self._defaults.to_run_config(self._planner), self._recording)
        )
        run_result, _, _ = self._execute(
            run_id,
            config,
            recording,
            lambda s: s.resume(run_id, event=event, step=step),
        )
        return run_result

    def reject(self, run_id: str, reason: str = "") -> RunResult:
        """Refuse a paused run: it ends as `rejected` and no later node runs."""
        return self.resume(run_id, {"approved": False, "reason": reason})

    def _execute(
        self,
        run_id: str,
        config: RunConfig,
        policy: Recording,
        call: Callable[[Supervisor], SupervisorResult],
    ) -> tuple[RunResult, SupervisorResult | None, Any]:
        """Build a supervisor, make one `call` on it, and account for the usage.

        The supervisor result is None when the call raised.
        """
        started_at = datetime.now(UTC)

        # Recording is opt-in and granular. By default (none) the engine
        # writes no files; a policy selects exactly which artifacts persist.
        # `records_anything()` decides FileRecorder (with a filename filter)
        # vs NullRecorder; `emits()` decides whether emit_artifact node
        # outputs hit disk (FileArtifactSink) or stay in memory.
        if policy.records_anything():
            recorder: Any = FileRecorder(
                root_dir=Path(self._runs_dir),
                overwrite=True,
                selection=policy.recorder_filenames(),
            )
        else:
            recorder = NullRecorder(root_dir=Path(self._runs_dir))
        artifact_sink: Any = None if policy.emits() else CollectingArtifactSink()

        # Exact token usage comes straight from the providers via LangChain's
        # usage callback, attached to every chat model this run builds (it
        # fires inside the executor's worker thread, where a context-manager
        # callback wouldn't reach).
        usage_handler = UsageMetadataCallbackHandler()

        # The documented contract is "failures don't raise": chat models are
        # built eagerly inside build_supervisor, so a missing credential or an
        # unknown model raises *before* the supervisor's own exception-catching
        # nodes exist. Contain anything from build/run here and return a failed
        # RunResult instead of leaking a provider SDK exception to the caller.
        try:
            supervisor = build_supervisor(
                config,
                recorder=recorder,
                checkpointer=self._checkpointer,
                model_providers=self._providers,
                artifact_sink=artifact_sink,
                chat_callbacks=[usage_handler],
                policy=self._policy,
                max_plan_attempts=self._max_plan_attempts,
                planner_guidance=self._planner_guidance,
                cost_model=self._cost_model,
                tools=self._tools,
            )
            result = call(supervisor)
        except Exception as exc:
            receipt = None
            try:
                receipt = build_receipt(
                    run_id=run_id,
                    status="engine_failed",
                    policy_hash=policy_hash(self._policy),
                    started_at=started_at,
                    finished_at=datetime.now(UTC),
                )
            except Exception:  # a receipt problem never masks the real failure
                logger.warning("failed to build receipt for %r", run_id, exc_info=True)
            failed = RunResult(
                run_id=run_id,
                receipt=receipt,
                status="engine_failed",
                response=(f"Run halted before execution: {type(exc).__name__}: {exc}"),
                errors=[
                    {
                        "stage": "engine",
                        "type": type(exc).__name__,
                        "message": str(exc),
                    }
                ],
                usage=TokenUsage.from_handler(usage_handler),
                cost=None,
            )
            return failed, None, recorder

        usage = TokenUsage.from_handler(usage_handler)
        cost = _compute_cost(usage, self._pricing)
        if result.receipt is not None:
            # The supervisor can't see provider usage; fill in observed tokens,
            # dollars and model names, reseal, and rewrite receipt.json.
            receipt = result.receipt.with_actual(
                tokens=usage.total_tokens,
                usd=cost,
                models=usage.by_model.keys(),
            )
            supervisor.persist_receipt(receipt)
            result = replace(result, receipt=receipt)
        run_result = RunResult._from_supervisor(
            result,
            runs_dir=self._runs_dir,
            run_id=run_id,
            usage=usage,
            cost=cost,
        )
        if run_result.status == "paused":
            self._paused[run_id] = (config, policy)
        elif run_result.status != "resume_failed":
            self._paused.pop(run_id, None)
        return run_result, result, recorder

    def _score(
        self,
        *,
        run_result: RunResult,
        supervisor_result: Any,
        config: RunConfig,
        recorder: Any,
        prompt: str,
        task_id: str | None,
        origin: Origin | None,
        reference: EvalReference | None,
    ) -> EvalResult | None:
        """Score a completed run; never raises (mirrors _make_record_node).

        Skips scoring when planning/validation failed (no spec to score) — the
        benchmark harness synthesizes quality=0 rows for those itself.
        """
        gate = self._config.eval_gate
        if gate is None:
            return None
        spec = supervisor_result.validated_spec
        exec_result = supervisor_result.result
        if spec is None or exec_result is None:
            return None
        defaults = self._config.eval_tags or EvalTags()
        planner_name = config.planner_ref.model if config.planner == "llm" else None
        try:
            ctx = EvalContext(
                run_id=run_result.run_id,
                spec=spec,
                result=exec_result,
                prompt=prompt,
                status=run_result.status,
                usage=run_result.usage,
                cost=run_result.cost,
                origin=origin if origin is not None else defaults.origin,
                task_id=task_id if task_id is not None else defaults.task_id,
                reference=reference if reference is not None else defaults.reference,
                planner_model_name=planner_name,
            )
            eval_result = gate.evaluate(ctx)
            if isinstance(recorder, FileRecorder):
                recorder.record_eval(
                    run_result.run_id, eval_result.model_dump(mode="json")
                )
            return eval_result
        except Exception:  # a broken gate must never fail the run
            logger.warning(
                "eval gate %r failed for run %r — scoring skipped",
                getattr(gate, "name", type(gate).__name__),
                run_result.run_id,
                exc_info=True,
            )
            return None
