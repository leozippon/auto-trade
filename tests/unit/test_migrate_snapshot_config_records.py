"""The one-off rewrite of stored ``snapshot_config`` records
(``scripts/data/migrate_snapshot_config_records.py``); leaves with the script."""

import json
import stat
from pathlib import Path

from autotrade.common.records import write_json_atomic
from autotrade.environment.data.snapshot_config import SnapshotConfig
from scripts.data import migrate_snapshot_config_records as migrate

CONFIG = SnapshotConfig(events_datasets=(), include_intraday=True)
# What the code that still had the nine keys stored beside CONFIG's record.
RETIRED = {
    "news_sources": [],
    "news_window_months": None,
    "include_industry": True,
    "text_body_chars": 4000,
    "replay": {
        "include_events": False,
        "include_text": True,
        "include_minutes": True,
        "include_macro": True,
        "include_fundamentals": True,
    },
}


def _stored(**other: object) -> dict[str, object]:
    return {**CONFIG.to_record(), **RETIRED, **other}


def test_stored_records_lose_exactly_the_nine_keys_and_a_second_run_changes_nothing(tmp_path: Path, capsys):
    seed = tmp_path / "seed"
    provider = seed / "provider.json"
    contract = seed / "asof_stash" / "slot" / "contract.json"
    book = tmp_path / "paper" / "book.json"
    write_json_atomic(provider, {"schema_version": 17, "snapshot_config": _stored()})
    write_json_atomic(contract, {"replay_slot": "slot", "snapshot_config": _stored()})
    contract.chmod(0o444)
    write_json_atomic(book, {"snapshot_config": _stored(), "note": "账户"}, private=True, sort_keys=False)
    # A file of a record's name that is not one is left alone.
    write_json_atomic(seed / "decision" / "contract.json", {"other": 1})
    stored = provider.read_text(encoding="utf-8")

    assert migrate.main(["--dry-run", str(seed), str(book)]) == 0
    printed = capsys.readouterr().out
    assert provider.read_text(encoding="utf-8") == stored
    assert '-    "text_body_chars": 4000,' in printed
    assert "dry run: 3 file(s) would be rewritten, nothing was written" in printed

    assert migrate.main([str(seed), str(book)]) == 0
    for path in (provider, contract, book):
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["snapshot_config"] == CONFIG.to_record()
    assert stat.S_IMODE(contract.stat().st_mode) == 0o444
    assert stat.S_IMODE(book.stat().st_mode) == 0o600
    assert book.read_text(encoding="utf-8").endswith('"note": "账户"\n}\n')  # key order and layout kept
    migrated = provider.read_text(encoding="utf-8")

    assert migrate.main([str(seed), str(book)]) == 0
    assert provider.read_text(encoding="utf-8") == migrated
    assert f"unchanged {provider}: holds none of the nine keys" in capsys.readouterr().out


def test_a_record_built_otherwise_is_refused_and_nothing_is_written(tmp_path: Path, capsys):
    good = tmp_path / "good" / "provider.json"
    news = tmp_path / "news" / "provider.json"
    replay = tmp_path / "replay" / "provider.json"
    write_json_atomic(good, {"snapshot_config": _stored()})
    write_json_atomic(news, {"snapshot_config": _stored(news_window_months=3)})
    write_json_atomic(replay, {"snapshot_config": _stored(replay={**RETIRED["replay"], "include_text": False})})
    locked = tmp_path / "locked" / "provider.json"
    write_json_atomic(locked, {"snapshot_config": _stored()})
    locked.parent.chmod(0o555)
    stored = [path.read_text(encoding="utf-8") for path in (good, news, replay, locked)]

    try:
        assert migrate.main([str(tmp_path)]) == 1
    finally:
        locked.parent.chmod(0o755)
    assert [path.read_text(encoding="utf-8") for path in (good, news, replay, locked)] == stored
    errors = capsys.readouterr().err
    assert f"refused {news}: ValueError: news_window_months holds 3, not null" in errors
    assert f"refused {replay}: ValueError: replay holds" in errors
    assert f"refused {locked}: PermissionError: its directory is not writable" in errors
    assert "3 file(s) refused; nothing was written" in errors
