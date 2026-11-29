"""A Paper account's frozen identity: which artifact it trades, in what environment.

A book is created once from an experiment's Paper candidate and never changes
afterwards. Creation copies the registered artifact into the book and resolves the
experiment's own parameters with the pipeline's resolver, so the book trades
the snapshot configuration, Broker profile, schedule and strategy sandbox the
research replays used, but for the decision clock: every Paper decision runs
under ``PAPER_DECISION_TIMEOUT_SECONDS``. Everything is then read from
``book.json``, never from the experiment again, and the experiment may be
archived. Creation also copies the artifact's out-of-sample curve (the forward
and Held-out replay its verdict named) into ``source_history.json``, so the
book keeps the history its own days continue. A different capital, artifact or
environment is a new book in a new state root.

A book trades the registered strategy of an experiment with its forward record (the
experiment's Paper candidate) that the console marks Passed (``ledger.pass_reading``),
and is opened by the operator from the console, on the experiment page's 读出 view
or the best-experiment panel; at most ``BOOK_CAP`` books are open at once. The mark
is read once, here: a book already open is never judged by it again. The
experiment may come from another host (the ZGCA instance, synced back): the book
is resolved from the experiment's directory on this host, its registered bytes
must be those its ledger recorded, its pinned sandbox image must be on this
host, baking the strategy runtime this checkout enforces, and this host's
pretrained store must hold the generation the experiment pinned. Creation pins the rules its Paper verdict is read by (``paper/verdict.py``),
so a later change cannot move a book already trading, and the boards its account
may buy on, in its Broker profile: those of the experiment's stamp (every board
when it has none) that the book's own initial cash qualifies for
(``broker.default_permitted_boards``), so a Paper account opened with less capital
than its experiment does not keep the STAR Market or the Beijing exchange. The
book's Broker and its verdict's random baseline both read that one field. Every
book is opened with the exchange's delisting rules (``BrokerProfile.delisting_rules``)
whatever its experiment was created with, as a real account is subject to them;
a book opened before they existed keeps its recorded profile without them.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, replace
from datetime import datetime, time
from pathlib import Path

from autotrade.common.records import as_mapping, read_json_object, write_json_atomic
from autotrade.common.time import CN_TZ, cn_today
from autotrade.environment.artifacts import artifact_fingerprint
from autotrade.environment.broker import BrokerProfile, default_permitted_boards
from autotrade.environment.broker_core import BOARDS
from autotrade.environment.data.snapshot import SnapshotConfig
from autotrade.environment.executor import StrategyExecutionError, require_local_image
from autotrade.environment.pretrained import (
    PretrainedStoreError,
    require_pretrained_store,
)
from autotrade.environment.replay.curve import result_curve
from autotrade.environment.sandbox import SandboxConfig
from autotrade.environment.strategy import StrategySchedule
from autotrade.environment.strategy_loader import validate_strategy_package
from autotrade.pipelines.ledger import (
    ExperimentLedger,
    forward_record,
    paper_candidate,
    pass_reading,
    recorded_path,
    registered_fingerprint,
)
from autotrade.pipelines.replay_backend import null_control_seed
from autotrade.pipelines.worker import (
    resolve_worker_options,
    strategy_boundary,
    strategy_sandbox_from_spec,
)

from .pit import require_audited_fundamentals
from .storage import read_jsonl

BOOK_NAME = "book.json"
# A book's id names its directory under the Paper state root: one path segment.
# Experiment ids already satisfy it, so a book created from an experiment is
# named after it by default.
BOOK_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
# 5: the strategy sandbox carries the state directory's disk quota
# (``SandboxConfig.state_disk``); 4 dropped the candidate source, since every
# book trades its experiment's registered strategy; 3 added the pinned verdict
# rules, and the snapshot configuration and the strategy sandbox as their own
# records (``SnapshotConfig.to_record``, ``SandboxConfig.to_record``). A book of
# another schema is refused.
BOOK_SCHEMA_VERSION = 5
STRATEGY_COPY_NAME = "strategy"
# Books open at once; a killed book does not count.
BOOK_CAP = 4
# The capital, in CNY, a new book starts with unless its creator names another,
# whatever the experiment's own initial_cash (the owner's decision of 2026-11-06); a
# book keeps the capital it was created with.
PAPER_INITIAL_CASH = 200_000.0
# When every book's order sheet is due, Beijing time: five minutes before the
# 09:15 opening call auction, whatever the book's decision time (the owner's
# decision of 2026-11-06). ops/cron/paper.cron starts its last retry at least
# the container-start clock plus PAPER_DECISION_TIMEOUT_SECONDS before it.
PAPER_SHEET_DUE = time(9, 10)
# The wall clock of one decision call in every Paper run -- the day's decision
# and the replay of each earlier one -- in place of the experiment's
# strategy_inference_timeout_seconds, which an experiment may set to anything
# while every book has to fit the schedule above: an hour, the research
# default (the owner's decision of 2026-11-09). A strategy whose decisions take
# longer than this passes its research replays and fails here.
PAPER_DECISION_TIMEOUT_SECONDS = 3600.0
# The Paper verdict's rules, pinned into every new book. A statistical check
# runs only every CHECKPOINT_DAYS settled Paper sessions (half a year): kill
# when the KILL_CONFIDENCE upper bound of the plain active mean is below zero
# (t < -1), confirm when its CONFIRM_CONFIDENCE lower bound is above zero
# (t > 2).
CHECKPOINT_DAYS = 126
KILL_CONFIDENCE = 0.841
CONFIRM_CONFIDENCE = 0.977
# The book's terminal verdict transitions, appended by ``paper/verdict.py``.
VERDICT_LOG_NAME = "verdict.jsonl"
# The out-of-sample history the book continues: the forward and Held-out
# replay of the very artifact it trades, copied out of the experiment at
# creation so the book keeps it after the experiment is archived.
SOURCE_HISTORY_NAME = "source_history.json"
SOURCE_HISTORY_SCHEMA_VERSION = 1
# The experiment parameters naming where the host that ran it kept its
# experiments and its sandboxes. No book reads either, and an experiment synced
# from the ZGCA instance names that host's, which the research worker's checks
# refuse here; a book is resolved without them.
HOST_PATH_PARAMS = ("experiments_root", "work_root")
# The experiment parameters only its research sessions read: the prebuilt view
# cache its views were linked from, with the research release it binds, and the
# reference workspace its sessions were handed. A book runs no session and
# builds its own views on the newest release, while either may be gone by the
# time its strategy passes (a pruned cache, a Pack that left with its round); a
# book is resolved with each set to "", the value that names none (left out,
# pit_views_seed would take the console's default cache).
SESSION_ONLY_PARAMS = ("pit_views_seed", "workspace_reference")


@dataclass(frozen=True)
class Book:
    root: Path
    experiment_id: str
    artifact_id: str
    note: str
    strategy_path: Path
    models_dir: Path | None
    schedule: StrategySchedule
    profile: BrokerProfile
    sandbox: SandboxConfig
    snapshot_config: SnapshotConfig
    max_intraday_row_group_rows: int
    raw_dir: Path
    fundamental_events_root: Path
    fundamental_events_status: Path
    benchmark_index: str
    # Pinned at creation: checkpoint_days, kill_confidence,
    # confirm_confidence, max_drawdown, active_max_drawdown, baseline_seed.
    verdict_rules: dict[str, object]
    artifact_fingerprint: str = ""


def create_book(
    state_root: str | Path,
    *,
    experiment_dir: str | Path,
    artifact_id: str,
    repo_root: str | Path,
    initial_cash: float = PAPER_INITIAL_CASH,
    note: str = "",
) -> Book:
    """Create the book at ``state_root`` (``<Paper state root>/<book id>``).

    The book trades the experiment's Paper candidate, copies the replay its forward
    record names and buys on the experiment's stamped boards (every board when the
    experiment has none). It starts with ``initial_cash``, not the experiment's own,
    and keeps only the boards that capital qualifies for. Before anything is
    written, a book is refused when the strategy is not marked Passed, while
    ``BOOK_CAP`` other books beside it are not killed, when the registered bytes
    are not those the ledger recorded for the step they were registered from, when
    the experiment reads fundamentals and the PIT fundamental events audit does not
    cover the book's first decision view (``pit.require_audited_fundamentals``),
    when its pinned sandbox image is not on this host or bakes another strategy
    runtime than this process enforces (``executor.require_local_image``), and
    when this host's pretrained store does not hold the generation the experiment
    pinned (``pretrained.require_pretrained_store``). The experiment's
    ``HOST_PATH_PARAMS`` and ``SESSION_ONLY_PARAMS`` are not read.
    """

    root = Path(state_root).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Paper state root is not empty; a new book needs a new state root: {root}")
    experiment = Path(experiment_dir).resolve(strict=True)
    records = ExperimentLedger(experiment / "ledgers" / "experiment_ledger.jsonl").read()
    candidate = paper_candidate(records)
    if candidate is None:
        raise ValueError(f"{experiment.name} has no Paper candidate: no registered strategy with a forward record")
    if artifact_id != candidate["artifact_id"]:
        raise ValueError(
            f"{artifact_id} is not the Paper candidate of {experiment.name}; "
            f"choose {candidate['artifact_id']}"
        )
    reading = pass_reading(forward_record(records) or {})
    if reading["passed"] is not True:
        failed = [
            f"{period} {condition}"
            for period, block in as_mapping(reading["periods"]).items()
            for condition, held in as_mapping(as_mapping(block).get("conditions")).items()
            if not held
        ]
        raise ValueError(
            f"{experiment.name} is not marked Passed ({', '.join(failed)} failed): a Paper account follows only "
            "a strategy that, in both the Forward and the Held-out period, made money after costs, beat its "
            "benchmark index and stayed within its drawdown limits"
        )
    require_book_place(root.parent, root.name)
    source = experiment / "artifacts" / "strategy" / "registered" / artifact_id
    if not (source / "output" / "main.py").is_file():
        raise FileNotFoundError(f"registered artifact has no output/main.py: {source}")
    recorded = registered_fingerprint(records)
    held = artifact_fingerprint(source / "output", source / "models" if (source / "models").is_dir() else None)
    if held != recorded:
        raise ValueError(
            f"registered artifact {artifact_id} of {experiment.name} holds other bytes than the ledger recorded for "
            f"the step it was registered from (fingerprint {held}, recorded {recorded or 'none'}); refusing to follow it"
        )

    params = read_json_object(experiment / "hitl" / "params.json", missing_ok=True)
    if not params:
        raise ValueError(f"missing experiment params: {experiment / 'hitl' / 'params.json'}")
    params = {key: value for key, value in params.items() if key not in HOST_PATH_PARAMS}
    params.update(dict.fromkeys(SESSION_ONLY_PARAMS, ""))
    params["initial_cash"] = initial_cash
    options = resolve_worker_options(params, experiment_dir=experiment, repo_root=repo_root, preflight=True)
    if options.data_backend != "pit":
        raise ValueError("Paper accounts trade on the PIT research release only")
    require_audited_fundamentals(
        options.snapshot_config,
        raw_dir=options.raw_dir,
        fundamental_events_root=options.fundamental_events_root,
        fundamental_events_status=options.fundamental_events_status,
        today=cn_today(),
    )
    profile = options.experiment.broker_profile
    permitted_boards = profile.permitted_boards or BOARDS
    eligible = default_permitted_boards(profile.initial_cash)
    profile = replace(
        profile,
        permitted_boards=tuple(board for board in permitted_boards if board in eligible),
        delisting_rules=True,
    )
    sandbox = strategy_sandbox_from_spec(
        options.agent_sandbox, **strategy_boundary(options.experiment)
    )
    image = read_json_object(experiment / "hitl" / "sandbox_image.json", missing_ok=True).get("image_ref")
    if image:
        # The image the experiment's formal replays actually ran.
        sandbox = replace(sandbox, spec=replace(sandbox.spec, image=str(image)))
    try:
        # Every run of the book starts its container on this check; a book that
        # would fail every run is not opened.
        require_local_image(sandbox)
    except StrategyExecutionError as exc:
        raise ValueError(
            f"{experiment.name} cannot run its strategy on this host: {exc}. An experiment synced from the "
            f"ZGCA instance gets its image tag from `python ops/zgca/zgca.py sync {experiment.name}`"
        ) from exc
    if sandbox.spec.pretrained_manifest_sha256:
        try:
            # The store generation the experiment pinned, which every run mounts.
            require_pretrained_store(sandbox.spec.pretrained_manifest_sha256)
        except PretrainedStoreError as exc:
            raise ValueError(f"{experiment.name} cannot run its strategy on this host: {exc}") from exc

    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    copy = root / STRATEGY_COPY_NAME
    shutil.copytree(source / "output", copy / "output")
    models = None
    if (source / "models").is_dir():
        shutil.copytree(source / "models", copy / "models")
        models = copy / "models"
    fingerprint = artifact_fingerprint(copy / "output", models)
    validate_strategy_package(copy / "output" / "main.py")
    record = {
        "schema_version": BOOK_SCHEMA_VERSION,
        "created_at": datetime.now(CN_TZ).isoformat(),
        "experiment_id": experiment.name,
        "artifact_id": artifact_id,
        "artifact_fingerprint": fingerprint,
        "note": note,
        "strategy_path": str((copy / "output" / "main.py").relative_to(root)),
        "models_dir": str(models.relative_to(root)) if models is not None else None,
        "schedule": options.experiment.schedule.to_record(),
        # The index the source experiment was graded against, so the book's own page
        # continues the copied out-of-sample curve against the same benchmark
        # instead of splicing two different indexes into one line.
        "benchmark_index": options.experiment.benchmark_index,
        "profile": profile.to_record(),
        # Without a decision clock: every Paper decision runs under
        # PAPER_DECISION_TIMEOUT_SECONDS (load_book).
        "sandbox": {key: value for key, value in sandbox.to_record().items() if key != "timeout_seconds"},
        "snapshot_config": options.snapshot_config.to_record(),
        "max_intraday_row_group_rows": options.max_intraday_row_group_rows,
        "raw_dir": str(options.raw_dir),
        "fundamental_events_root": str(options.fundamental_events_root),
        "fundamental_events_status": str(options.fundamental_events_status),
        "verdict_rules": {
            "checkpoint_days": CHECKPOINT_DAYS,
            "kill_confidence": KILL_CONFIDENCE,
            "confirm_confidence": CONFIRM_CONFIDENCE,
            # The experiment's own drawdown limits, which its verdict and gate used.
            "max_drawdown": options.experiment.acceptance.max_drawdown,
            "active_max_drawdown": options.experiment.acceptance.active_max_drawdown,
            "baseline_seed": null_control_seed(artifact_id, "paper"),
        },
    }
    write_json_atomic(root / BOOK_NAME, record, private=True, sort_keys=False)
    copy_source_history(root, experiment)
    return load_book(root)


def copy_source_history(state_root: str | Path, experiment_dir: str | Path) -> Path:
    """Copy the book's source experiment's out-of-sample curve into the book.

    The forward record names the one replay carrying the experiment's forward and
    Held-out slices — the curve the console draws beside its readout — so an
    experiment without one has no history to copy and says so. The recorded path is
    read under the experiment's current directory (``ledger.recorded_path``), so an
    experiment moved since its replay copies too. The curve is projected exactly as
    the console projects a result of that experiment, so the book's copy and the
    console's read the same numbers. Copying frees the book from ``experiments/``:
    its page keeps drawing the artifact's history after the experiment is archived.
    """

    root = Path(state_root).resolve(strict=True)
    experiment = Path(experiment_dir).resolve(strict=True)
    record = forward_record(ExperimentLedger(experiment / "ledgers" / "experiment_ledger.jsonl").read())
    if record is None:
        raise ValueError(
            f"{experiment.name} has no forward verdict record: there is no out-of-sample history to copy"
        )
    reference = record.get("result_ref")
    if not isinstance(reference, str) or not reference:
        raise ValueError(f"{experiment.name}'s forward record names no replay result")
    path = recorded_path(experiment, reference).resolve(strict=True)
    if path.is_dir():
        path = path / "result.json"
    if not path.is_file():
        raise FileNotFoundError(f"replay result is missing: {path}")
    curve = result_curve(path)
    if not curve["series"]:
        raise ValueError(f"replay result has no daily returns: {path}")
    replay = record.get("replay") if isinstance(record.get("replay"), dict) else {}
    heldout_start = replay.get("heldout_start")
    target = root / SOURCE_HISTORY_NAME
    write_json_atomic(
        target,
        {
            "schema_version": SOURCE_HISTORY_SCHEMA_VERSION,
            "copied_at": datetime.now(CN_TZ).isoformat(),
            "experiment_id": experiment.name,
            "result": path.parent.name,
            # The session the Held-out slice opens on, drawn as a divider; a
            # replay that is Held-out end to end has none.
            "heldout_start": str(heldout_start) if heldout_start else None,
            "series": curve["series"],
            "benchmark": curve["benchmark"],
        },
        private=True,
        sort_keys=False,
    )
    return target


def load_book(state_root: str | Path) -> Book:
    root = Path(state_root).resolve()
    record = read_json_object(root / BOOK_NAME, missing_ok=True)
    if not record:
        raise FileNotFoundError(f"no Paper account at {root}; create one with `run_paper.py init`")
    if record.get("schema_version") != BOOK_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported Paper account schema {record.get('schema_version')!r} in {root / BOOK_NAME} "
            f"(this code reads {BOOK_SCHEMA_VERSION}); delete it and create it again"
        )
    return Book(
        root=root,
        experiment_id=str(record["experiment_id"]),
        artifact_id=str(record["artifact_id"]),
        note=str(record.get("note") or ""),
        strategy_path=root / str(record["strategy_path"]),
        models_dir=root / str(record["models_dir"]) if record.get("models_dir") else None,
        schedule=StrategySchedule(**record["schedule"]),
        profile=BrokerProfile.from_record(record["profile"]),
        # Every Paper decision runs under PAPER_DECISION_TIMEOUT_SECONDS.
        sandbox=SandboxConfig.from_record(
            {**record["sandbox"], "timeout_seconds": PAPER_DECISION_TIMEOUT_SECONDS}
        ),
        snapshot_config=SnapshotConfig.from_record(record["snapshot_config"]),
        max_intraday_row_group_rows=int(record["max_intraday_row_group_rows"]),
        raw_dir=Path(record["raw_dir"]),
        fundamental_events_root=Path(record["fundamental_events_root"]),
        fundamental_events_status=Path(record["fundamental_events_status"]),
        benchmark_index=str(record["benchmark_index"]),
        verdict_rules=dict(record["verdict_rules"]),
        artifact_fingerprint=str(record.get("artifact_fingerprint") or ""),
    )


def verify_book_artifact(book: Book) -> None:
    """Verify the complete pinned package before execution, under writer_lock.

    Never refresh the pin: differing bytes are a failed run, not a revision.
    """
    actual = artifact_fingerprint(book.strategy_path.parent, book.models_dir)
    if not book.artifact_fingerprint or actual != book.artifact_fingerprint:
        raise ValueError("Paper artifact fingerprint mismatch; refusing to execute the strategy or models")


def terminal_transition(state_root: str | Path) -> dict[str, object] | None:
    """The book's one terminal verdict transition (``paper/verdict.py``), or
    None while it is observing."""

    path = Path(state_root) / VERDICT_LOG_NAME
    rows, skipped = read_jsonl(path)
    if skipped or len(rows) > 1:
        raise ValueError(f"{path} must hold at most one whole transition")
    return rows[0] if rows else None


def book_status(state_root: str | Path) -> str:
    """``observing`` until the book's one terminal transition, then its status
    (``confirmed`` or ``killed``) for good."""

    transition = terminal_transition(state_root)
    return str(transition["status"]) if transition is not None else "observing"


def validate_book_id(book_id: str) -> str:
    if not BOOK_ID_PATTERN.fullmatch(book_id) or ".." in book_id:
        raise ValueError(f"invalid Paper account id {book_id!r}: letters, digits, '_', '.', '-'")
    return book_id


def list_books(paper_root: str | Path) -> list[str]:
    """The ids of the books under ``paper_root``, sorted. A hidden directory is
    a book being deleted (``books.delete_book``)."""

    root = Path(paper_root)
    if not root.is_dir():
        return []
    return sorted(
        entry.name
        for entry in root.iterdir()
        if entry.is_dir() and BOOK_ID_PATTERN.fullmatch(entry.name) and (entry / BOOK_NAME).is_file()
    )


def open_capped_books(paper_root: str | Path) -> list[str]:
    """The ids of the books under ``paper_root`` that are not killed: the ones
    that count against ``BOOK_CAP`` and still run."""

    root = Path(paper_root)
    return [book for book in list_books(root) if book_status(root / book) != "killed"]


def require_book_place(paper_root: str | Path, book_id: str) -> None:
    """Refuse a new book ``book_id`` while ``BOOK_CAP`` other books under
    ``paper_root`` are not killed; the book's own id never counts against itself."""

    others = [book for book in open_capped_books(paper_root) if book != book_id]
    if len(others) >= BOOK_CAP:
        raise ValueError(
            f"{len(others)} Paper accounts are open ({', '.join(others)}), "
            f"the cap is {BOOK_CAP}; a book frees its place when it is killed"
        )


__all__ = [
    "BOOK_CAP",
    "BOOK_ID_PATTERN",
    "BOOK_NAME",
    "PAPER_DECISION_TIMEOUT_SECONDS",
    "PAPER_INITIAL_CASH",
    "PAPER_SHEET_DUE",
    "SOURCE_HISTORY_NAME",
    "VERDICT_LOG_NAME",
    "Book",
    "book_status",
    "copy_source_history",
    "create_book",
    "list_books",
    "load_book",
    "open_capped_books",
    "require_book_place",
    "terminal_transition",
    "validate_book_id",
    "verify_book_artifact",
]
