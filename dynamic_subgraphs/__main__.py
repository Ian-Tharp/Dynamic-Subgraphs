"""Turn a recorded run into an approved workflow.

    python -m dynamic_subgraphs promote runs/<run_id> --catalog catalog.json --id refunds
    python -m dynamic_subgraphs approve refunds --catalog catalog.json --by "Dana Lee"

Then run it with ``ExecutionPolicy(approved_catalog=load_catalog_file("catalog.json"))``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from app.errors import DynamicSubgraphsError
from app.governance.catalog_file import FileEntry, approve_entry, promote_run


def _describe(entry: FileEntry) -> str:
    lines = [
        f"  {node.id}: {node.kind.value} {json.dumps(node.params, ensure_ascii=False)}"
        for node in entry.spec.nodes
    ]
    if not entry.uses_prompt:
        lines.append(
            "WARNING: no {prompt} in this workflow, so it does the same thing for "
            "every request. Put {prompt} where the request belongs."
        )
    return "\n".join(lines)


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

    args = parser.parse_args(argv)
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
            entry = approve_entry(args.catalog, args.id, by=args.by)
            print(f"{args.by} approved {entry.entry_id!r}:")
            print(_describe(entry))
            print("Editing the entry cancels this approval.")
    except (DynamicSubgraphsError, OSError) as exc:
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    main()
