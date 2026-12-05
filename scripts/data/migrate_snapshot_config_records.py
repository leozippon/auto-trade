#!/usr/bin/env python
"""Remove the nine retired keys from stored ``snapshot_config`` records.

One-off, for the two hosts that hold records written while ``SnapshotConfig``
still carried them; delete this script once both are migrated.

    python scripts/data/migrate_snapshot_config_records.py [--dry-run] PATH [PATH ...]

A PATH is a record file, or a directory searched for them: the ``provider.json``
of a view cache (a prebuilt one, an experiment's ``pit_views``, a Paper
account's), the ``contract.json`` of an as-of stash and a Paper account's
``book.json``. The code compares or reads each whole, so one that still holds
the keys is refused as another configuration.

The keys said nothing the rest of a record does not say: ``news_sources``
(every source), ``news_window_months`` (the text window), ``include_industry``
(always), ``text_body_chars`` (4000) and the five ``replay.include_*`` (the
domain's dataset list is not empty; for minutes, ``include_intraday``). A
record that holds anything else under them was built otherwise and is refused.
Nothing is written unless every record found either has no such key or loses
all nine cleanly, so a second run changes nothing.

Run it while nothing writes these trees: no Paper run, no worker on the cache.
Each file is replaced atomically with its mode and JSON layout kept;
``--dry-run`` prints the change instead. A seed's ``contract.json`` is hard
linked into the experiments seeded from it and replacing one leaves the other
as it was, so an experiment's ``pit_views`` is migrated by naming it too.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import stat
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[1]
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from _bootstrap import add_repo_src

add_repo_src(__file__)

from autotrade.environment.data.snapshot_config import SnapshotConfig

RECORD_NAMES = ("provider.json", "contract.json", "book.json")
# The replay flag of each domain and the dataset list that decides it.
_REPLAY_DATASETS = {
    "include_events": "events",
    "include_text": "text",
    "include_macro": "macro",
    "include_fundamentals": "fundamentals",
}


def retired_keys(config: dict[str, object]) -> dict[str, object]:
    """The nine keys with the value each must hold in ``config``."""

    datasets = config["datasets"]
    return {
        "news_sources": [],
        "news_window_months": None,
        "include_industry": True,
        "text_body_chars": 4000,
        "replay": {
            **{flag: bool(datasets[domain]) for flag, domain in _REPLAY_DATASETS.items()},  # type: ignore[index]
            "include_minutes": config["include_intraday"],
        },
    }


def migrated_config(config: dict[str, object]) -> dict[str, object] | None:
    """``config`` without the nine keys; None when it holds none of them."""

    expected = retired_keys(config)
    if not any(key in config for key in expected):
        return None
    # Compared as JSON, so ``1`` is not ``true`` and a missing key is a difference.
    differences = [
        f"{key} holds {json.dumps(config.get(key, '<absent>'), sort_keys=True)}, not {json.dumps(value, sort_keys=True)}"
        for key, value in expected.items()
        if key not in config or json.dumps(config[key], sort_keys=True) != json.dumps(value, sort_keys=True)
    ]
    if differences:
        raise ValueError("; ".join(differences))
    migrated = {key: value for key, value in config.items() if key not in expected}
    if SnapshotConfig.from_record(migrated).to_record() != migrated:
        raise ValueError("the record without the nine keys is not one this code writes")
    return migrated


def _layout(record: object, *, sort_keys: bool) -> str:
    return json.dumps(record, ensure_ascii=False, indent=2, sort_keys=sort_keys) + "\n"


def migrated_text(path: Path) -> tuple[str, str] | None:
    """The text of ``path`` as it is and as it becomes; None when its record
    holds none of the nine keys."""

    text = path.read_text(encoding="utf-8")
    record = json.loads(text)
    config = record.get("snapshot_config") if isinstance(record, dict) else None
    if not isinstance(config, dict):
        raise ValueError("holds no snapshot_config record")
    migrated = migrated_config(config)
    if migrated is None:
        return None
    # The two layouts write_json_atomic gives these files (book.json keeps its key order).
    for sort_keys in (True, False):
        if _layout(record, sort_keys=sort_keys) == text:
            return text, _layout({**record, "snapshot_config": migrated}, sort_keys=sort_keys)
    raise ValueError("is not laid out as this code writes it, so it cannot be rewritten without other changes")


def record_files(path: Path) -> list[Path]:
    """``path`` itself, or the record files below it that hold a ``snapshot_config``."""

    if not path.is_dir():
        return [path]
    found = []
    for directory, _subdirectories, names in os.walk(path):
        for name in sorted(set(names) & set(RECORD_NAMES)):
            candidate = Path(directory) / name
            if candidate.is_symlink():
                continue
            try:
                record = json.loads(candidate.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if isinstance(record, dict) and "snapshot_config" in record:
                found.append(candidate)
    return sorted(found)


def _replace(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.chmod(stat.S_IMODE(path.stat().st_mode))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", type=Path, metavar="PATH")
    parser.add_argument("--dry-run", action="store_true", help="print the change to each file and write nothing")
    args = parser.parse_args(argv)

    changes: list[tuple[Path, str, str]] = []
    refused = 0
    for path in dict.fromkeys(file for root in args.paths for file in record_files(root)):
        try:
            texts = migrated_text(path)
            if texts is not None and not os.access(path.parent, os.W_OK):
                raise PermissionError("its directory is not writable, so the file cannot be replaced")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            refused += 1
            print(f"refused {path}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        if texts is None:
            print(f"unchanged {path}: holds none of the nine keys")
        else:
            changes.append((path, *texts))
    if refused:
        print(f"{refused} file(s) refused; nothing was written", file=sys.stderr)
        return 1
    for path, before, after in changes:
        if args.dry_run:
            sys.stdout.writelines(
                difflib.unified_diff(
                    before.splitlines(keepends=True), after.splitlines(keepends=True), f"{path} (stored)", f"{path} (migrated)"
                )
            )
        else:
            _replace(path, after)
            print(f"migrated {path}")
    if args.dry_run:
        print(f"dry run: {len(changes)} file(s) would be rewritten, nothing was written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
