"""The home page's view of the ZGCA instance: what the last sync pass learned there.

The console lists the experiments under this host's ``experiments/``. One run
on the ZGCA instance arrives there only after it has ended, when the sync cron
(``ops/cron/zgca_sync.cron``) copies it back. Every pass of that cron asks the
instance about each experiment of its rounds not yet back and leaves what it
learned in one file (ops/zgca/README.md, sync-rounds), which the home page
shows as a read-only strip. The console reads only that file: it opens no
connection to the instance, and the strip is as current as the last pass,
which it states.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from autotrade.common.records import as_mapping, read_json_object

from .public_identity import omit_private_paths

# Written by ops/zgca/zgca.py (STATE_DIR, REMOTE_STATUS_NAME).
REMOTE_STATUS = Path(".runtime") / "zgca" / "remote_status.json"
# Two periods of the sync cron (every 30 minutes): a file older than that
# means passes are stuck, held behind a long copy or no longer run.
STALE_AFTER = timedelta(hours=1)
# The pass's states the strip shows (ops/zgca/zgca.py, sync_rounds), `ended`
# for one being copied back. `synced` and `untagged` name an experiment whose
# copy is here already, listed with every other; any other value is not the
# pass's and is left out (compared by equality, so no value can raise).
_SHOWN = ("running", "ended", "interrupted", "pending", "failed")


def _public(value: object) -> object:
    return omit_private_paths(value) if isinstance(value, str) else value


def remote_status(repo_root: Path, *, now: datetime | None = None) -> dict[str, object] | None:
    """The strip: each experiment the last pass that asked the instance found
    not here (running, ended and on its way, interrupted, pending, or failed by
    the pass), with what the instance showed of it, as of when it asked.

    ``stale`` says why that may no longer hold: ``failed`` when the latest pass
    did not reach the instance (its ``error``), ``old`` when the snapshot is
    older than :data:`STALE_AFTER`, else None. None when no pass has left the
    file, it cannot be read, or it names no experiment that is not here: a
    malformed file costs the strip, never the listing it rides on.
    """

    try:
        record = read_json_object(Path(repo_root) / REMOTE_STATUS, missing_ok=True)
        rows = [
            {
                "experiment_id": str(row["experiment_id"]),
                "state": str(row["state"]),
                "error": _public(row.get("error")),
                "remote": {str(key): _public(value) for key, value in as_mapping(row.get("remote")).items()},
            }
            for row in record.get("experiments") or []
            if row.get("state") in _SHOWN
        ]
        checked = record.get("checked_at")
        age = (now or datetime.now(UTC)) - datetime.fromisoformat(str(checked)) if checked else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if not rows:
        return None
    error = record.get("error")
    return {
        "checked_at": checked,
        "pass_at": record.get("pass_at"),
        "error": _public(str(error)) if error else None,
        "stale": "failed" if error else "old" if age is None or age > STALE_AFTER else None,
        "experiments": rows,
    }
