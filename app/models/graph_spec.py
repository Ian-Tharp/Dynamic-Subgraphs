from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.models.node_kinds import NodeKind

GRAPH_SPEC_SCHEMA_VERSION: Literal[1] = 1
SPECIAL_NODE_START = "START"
SPECIAL_NODE_END = "END"


class GraphBudget(BaseModel):
    max_nodes: int = Field(default=12, ge=1)
    max_depth: int = Field(default=2, ge=1)
    max_wall_seconds: int = Field(default=90, ge=1)
    max_llm_calls: int = Field(default=8, ge=0)
    # Max items a single parallel_map node may fan out to. Enforced at dispatch
    # against the host ExecutionPolicy (effective = min(host, request)).
    max_fanout: int = Field(default=64, ge=1)


class NodeSpec(BaseModel):
    id: str
    kind: NodeKind
    inputs: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)

    @property
    def executed_kinds(self) -> tuple[NodeKind, ...]:
        """Every kind running this node executes: its own, plus a `parallel_map`
        node's child kind. Node-kind policy must hold for all of them."""
        if self.kind != NodeKind.PARALLEL_MAP:
            return (self.kind,)
        # Compare instead of calling NodeKind(child): the plan gate must not raise
        # on a malformed plan. The registry rejects an unknown child kind.
        child = self.params.get("child_kind")
        return (self.kind, *(k for k in NodeKind if child == k.value))


class EdgeSpec(BaseModel):
    from_: str = Field(alias="from")
    to: str

    model_config = {"populate_by_name": True}


class GraphSpecMetadata(BaseModel):
    planner_model: str | None = None
    purpose: str | None = None
    created_at: datetime | None = None


class GraphSpec(BaseModel):
    schema_version: Literal[1] = GRAPH_SPEC_SCHEMA_VERSION
    graph_id: str
    goal: str
    rationale: str = ""
    budget: GraphBudget = Field(default_factory=GraphBudget)
    nodes: list[NodeSpec]
    edges: list[EdgeSpec]
    metadata: GraphSpecMetadata = Field(default_factory=GraphSpecMetadata)
