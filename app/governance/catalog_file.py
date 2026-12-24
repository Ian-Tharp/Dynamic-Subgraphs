"""A reviewed catalog on disk: promote a recorded run, approve it, load it.

``promote_run`` copies a successful run's plan into the file as a draft. A person
edits it, then ``approve_entry`` stamps it with their name and a hash of exactly
what they approved. ``load_catalog_file`` loads approved entries only, and raises
if one changed after it was approved.

An approval is a record, not a signature: anyone who can write the file can
approve an entry. Keep the file in version control and require review there.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from app.errors import DynamicSubgraphsError
from app.governance.catalog import (
    PROMPT_PLACEHOLDER,
    CatalogEntry,
    CatalogSelectionError,
    Selector,
    SubgraphCatalog,
)
from app.governance.hashing import sha256_hex, spec_payload
from app.governance.plan_gate import node_tools
from app.governance.receipt import RECEIPT_FILENAME, ProvenanceReceipt, verify_receipt
from app.models.graph_spec import GraphSpec
from app.registry import DEFAULT_TOOLS, Registry, validate_graph_spec

# A shorter prompt could match unrelated text in the plan by accident.
_MIN_PROMPT_CHARS = 12


class CatalogFileError(DynamicSubgraphsError, ValueError):
    """The catalog file, or the run being promoted, can't be used as it is."""


class Approval(BaseModel):
    model_config = ConfigDict(extra="forbid")

    by: str
    at: datetime
    hash: str


class FileEntry(BaseModel):
    # A misspelled field must not be ignored in a reviewed file.
    model_config = ConfigDict(extra="forbid")

    entry_id: str
    description: str = ""
    keywords: list[str] = []
    source_run_id: str | None = None
    spec: GraphSpec
    approval: Approval | None = None

    def content_hash(self) -> str:
        """Hash of everything that affects which plan runs and when it is picked."""
        return sha256_hex(
            {
                "entry_id": self.entry_id,
                "description": self.description,
                "keywords": self.keywords,
                "spec": spec_payload(self.spec),
            }
        )

    @property
    def uses_prompt(self) -> bool:
        return PROMPT_PLACEHOLDER in json.dumps([n.params for n in self.spec.nodes])


class _CatalogFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = 1
    entries: list[FileEntry] = []

    def find(self, entry_id: str) -> FileEntry | None:
        return next((e for e in self.entries if e.entry_id == entry_id), None)


def _ignored(raw: Any, parsed: Any, where: str = "") -> list[str]:
    """Fields in the file that parsing dropped, such as a misspelled ``bugdet``."""
    if isinstance(raw, dict) and isinstance(parsed, dict):
        return [
            path
            for key, value in raw.items()
            for path in (
                _ignored(value, parsed[key], f"{where}.{key}")
                if key in parsed
                else [f"{where}.{key}".lstrip(".")]
            )
        ]
    if isinstance(raw, list) and isinstance(parsed, list):
        return [
            path
            for i, (r, p) in enumerate(zip(raw, parsed, strict=False))
            for path in _ignored(r, p, f"{where}[{i}]")
        ]
    return []


def _read(path: Path) -> _CatalogFile:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        data = _CatalogFile.model_validate(raw)
    except (ValidationError, json.JSONDecodeError) as exc:
        raise CatalogFileError(f"{path} is not a valid catalog file: {exc}") from exc
    if data.version != 1:
        raise CatalogFileError(f"{path} has unsupported version {data.version}")
    if ignored := _ignored(raw, data.model_dump(mode="json", by_alias=True)):
        raise CatalogFileError(f"{path} has unknown fields: {', '.join(ignored)}")
    return data


def _write(path: Path, data: _CatalogFile) -> None:
    dumped = data.model_dump(mode="json", by_alias=True)
    text = json.dumps(dumped, indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def _to_template(value: Any, prompt: str) -> Any:
    if isinstance(value, str):
        return value.replace(prompt, PROMPT_PLACEHOLDER)
    if isinstance(value, dict):
        return {k: _to_template(v, prompt) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_template(item, prompt) for item in value]
    return value


def promote_run(
    run_dir: Path | str,
    catalog_path: Path | str,
    *,
    entry_id: str,
    description: str = "",
    keywords: Iterable[str] = (),
) -> FileEntry:
    """Add a recorded run's plan to the catalog file as an unapproved draft.

    The run must have succeeded and its receipt must match its files. Wherever the
    plan repeats the run's prompt word for word, the text becomes ``{prompt}``. A
    planner often rephrases the prompt instead, so check ``uses_prompt`` and edit
    the draft: without the placeholder, the entry does the same thing every time.
    """
    run_dir, catalog_path = Path(run_dir), Path(catalog_path)
    try:
        raw = json.loads((run_dir / RECEIPT_FILENAME).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CatalogFileError(
            f"{run_dir} has no {RECEIPT_FILENAME}; record the run with "
            "recording=True to promote it"
        ) from exc
    receipt = ProvenanceReceipt.model_validate(raw)
    if receipt.status != "ok":
        raise CatalogFileError(
            f"only a successful run can be promoted; this one is {receipt.status!r}"
        )
    check = verify_receipt(receipt, run_dir)
    if not check.ok:
        raise CatalogFileError(
            f"the run doesn't match its receipt: {'; '.join(check.problems)}"
        )

    spec = GraphSpec.model_validate_json(
        (run_dir / "spec.json").read_text(encoding="utf-8")
    )
    prompt_file = run_dir / "prompt.md"
    prompt = prompt_file.read_text(encoding="utf-8") if prompt_file.exists() else ""
    if len(prompt.strip()) >= _MIN_PROMPT_CHARS:
        for node in spec.nodes:
            node.params = _to_template(node.params, prompt.strip())

    data = _read(catalog_path) if catalog_path.exists() else _CatalogFile()
    if data.find(entry_id) is not None:
        raise CatalogFileError(f"{catalog_path} already has an entry {entry_id!r}")
    entry = FileEntry(
        entry_id=entry_id,
        description=description,
        keywords=list(keywords),
        source_run_id=receipt.run_id,
        spec=spec,
    )
    data.entries.append(entry)
    _write(catalog_path, data)
    return entry


def _find_valid(data: _CatalogFile, path: Path, entry_id: str) -> FileEntry:
    entry = data.find(entry_id)
    if entry is None:
        raise CatalogFileError(f"{path} has no entry {entry_id!r}")
    # Catch a broken edit now, not at the first run. The host's own tools aren't
    # known here; the engine checks those.
    tools = {tool for node in entry.spec.nodes for tool in node_tools(node)}
    validate_graph_spec(entry.spec, Registry(tools=DEFAULT_TOOLS | tools))
    try:
        SubgraphCatalog(entries=(CatalogEntry(entry_id, entry.spec),))
    except ValueError as exc:
        raise CatalogFileError(str(exc)) from exc
    return entry


def read_entry(catalog_path: Path | str, entry_id: str) -> FileEntry:
    """One entry, checked and ready to review; approved or not."""
    path = Path(catalog_path)
    return _find_valid(_read(path), path, entry_id)


def approve_entry(
    catalog_path: Path | str,
    entry_id: str,
    *,
    by: str,
    reviewed_hash: str | None = None,
) -> FileEntry:
    """Record that ``by`` approved an entry exactly as it is in the file now.

    Pass the reviewed entry's ``content_hash()`` as ``reviewed_hash`` to refuse if
    the file changed since the approver looked at it.
    """
    catalog_path = Path(catalog_path)
    if not by.strip():
        raise CatalogFileError("an approval needs the approver's name")
    data = _read(catalog_path)
    entry = _find_valid(data, catalog_path, entry_id)
    if reviewed_hash not in (None, entry.content_hash()):
        raise CatalogFileError(f"{entry_id!r} changed while you were reviewing it")
    entry.approval = Approval(
        by=by.strip(), at=datetime.now(UTC), hash=entry.content_hash()
    )
    _write(catalog_path, data)
    return entry


def load_catalog_file(
    path: Path | str,
    *,
    selector: Selector | None = None,
    fallback: str | None = None,
) -> SubgraphCatalog:
    """The approved entries of a catalog file, for ``approved_catalog``.

    Drafts are left out. An entry edited after its approval raises, rather than
    quietly dropping out of (or into) what is allowed to run.
    """
    path = Path(path)
    approved = [e for e in _read(path).entries if e.approval is not None]
    changed = [
        e.entry_id
        for e in approved
        if e.approval is not None and e.approval.hash != e.content_hash()
    ]
    if changed:
        raise CatalogFileError(
            f"changed after approval, approve again: {', '.join(changed)} ({path})"
        )
    if not approved:
        raise CatalogFileError(f"{path} has no approved entries")
    try:
        return SubgraphCatalog(
            entries=tuple(
                CatalogEntry(e.entry_id, e.spec, e.description, tuple(e.keywords))
                for e in approved
            ),
            selector=selector,
            fallback=fallback,
        )
    except CatalogSelectionError:
        raise  # a fallback that isn't in the file
    except ValueError as exc:
        raise CatalogFileError(f"{path}: {exc}") from exc
