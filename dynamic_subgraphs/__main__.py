"""Turn a recorded run into an approved workflow.

    python -m dynamic_subgraphs promote runs/<run_id> --catalog catalog.json --id refunds
    python -m dynamic_subgraphs approve refunds --catalog catalog.json --by "Dana Lee"

Then run it with ``ExecutionPolicy(approved_catalog=load_catalog_file("catalog.json"))``.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections.abc import Sequence

from app.errors import DynamicSubgraphsError
from app.governance.catalog_file import (
    FileEntry,
    approve_entry,
    promote_run,
    read_entry,
)
from app.governance.plan_gate import (
    _adjacency,
    _may_run_twice,
    _reachable,
    _steps,
    node_tools,
)
from app.models import SPECIAL_NODE_START, NodeKind


def _describe(entry: FileEntry) -> str:
    """The steps in order, what each one follows, and what no approval guards."""
    spec = entry.spec
    ids = {n.id for n in spec.nodes}
    steps = _steps(spec, ids)
    lines = [f"Picked by keywords: {', '.join(entry.keywords) or '(none)'}"]
    for node in sorted(spec.nodes, key=lambda n: steps.get(n.id, (0, 0))):
        after = ", ".join(e.from_ for e in spec.edges if e.to == node.id)
        params = json.dumps(node.params, ensure_ascii=False)
        lines.append(f"  {node.id} (after {after}): {node.kind.value} {params}")
    waits = {n.id for n in spec.nodes if n.kind == NodeKind.WAIT_FOR_EVENT}
    unguarded = _reachable(_adjacency(spec, ids), SPECIAL_NODE_START, blocked=waits)
    twice = _may_run_twice(spec)
    for what, found in (
        ("Runs without waiting for approval", unguarded),
        ("WARNING: can run more than once per request", twice),
    ):
        tools = [
            f"{n.id} ({t})" for n in spec.nodes if n.id in found for t in node_tools(n)
        ]
        if tools:
            lines.append(f"{what}: {', '.join(tools)}")
    if not entry.keywords:
        lines.append(
            "WARNING: no keywords, so the default selector never picks this workflow."
        )
    if not entry.uses_prompt:
        lines.append(
            "WARNING: no {prompt} in this workflow, so it does the same thing for "
            "every request. Put {prompt} where the request belongs."
        )
    return "\n".join(lines)


def _confirm(question: str) -> bool:
    try:
        return input(f"{question} [y/N] ").strip().lower() in {"y", "yes"}
    except EOFError:  # not a terminal
        raise SystemExit(
            "Not approved: pass --yes to approve without asking."
        ) from None


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m dynamic_subgraphs",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    promote = commands.add_parser("promote", help="add a run's plan as a draft")
    promote.add_argument("run_dir", help="the run's folder, e.g. runs/run-1a2b")
    promote.add_argument("--catalog", required=True, help="the catalog JSON file")
    promote.add_argument("--id", required=True, help="name for the new entry")
    promote.add_argument("--description", default="", help="what the workflow does")
    promote.add_argument(
        "--keyword", action="append", default=[], help="picks this entry; repeatable"
    )

    approve = commands.add_parser("approve", help="approve an entry as it is now")
    approve.add_argument("id")
    approve.add_argument("--catalog", required=True, help="the catalog JSON file")
    approve.add_argument("--by", required=True, help="who is approving")
    approve.add_argument("--yes", action="store_true", help="don't ask to confirm")

    args = parser.parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):
        # A console that can't show a character must not stop the command halfway.
        sys.stdout.reconfigure(errors="backslashreplace")
    try:
        if args.command == "promote":
            entry = promote_run(
                args.run_dir,
                args.catalog,
                entry_id=args.id,
                description=args.description,
                keywords=args.keyword,
            )
            print(f"Draft {entry.entry_id!r} added to {args.catalog}:")
            print(_describe(entry))
            print("It can't run yet. Review and edit it, then approve it.")
        else:
            entry = read_entry(args.catalog, args.id)
            print(_describe(entry))
            if not args.yes and not _confirm(f"Approve {args.id!r} as {args.by}?"):
                raise SystemExit("Not approved.")
            approve_entry(
                args.catalog, args.id, by=args.by, reviewed_hash=entry.content_hash()
            )
            print(f"{args.by} approved {args.id!r}. Editing it cancels this approval.")
    except (DynamicSubgraphsError, OSError) as exc:
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    main()
