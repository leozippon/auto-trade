"""Persistent daily Paper account for the JSON ``generate_orders`` ABI.

A Paper account is one research replay stretched over the real calendar. Each run
names one target session ``D`` and does two things in order:

1. It settles every earlier session of the book whose daily bars have landed:
   the day opens (T+1 release, ex-date settlement), the orders decided for it
   fill as a replay fills them (their session's or ``execute_at``'s price),
   and the account is marked at the close.
2. It makes the pre-open decision for ``D`` at the scheduled inference time,
   from the account as of the previous close and the PIT view as of that
   inference time, so the orders exist before the market opens. They stay
   pending until the next run settles ``D``.

What a research replay keeps across days, the book keeps too. The strategy's
state directory persists from decision to decision, and the strategy refits
only when its ``REFIT_PERIOD`` rolls over, exactly as a replay refits. A replay
also keeps one strategy worker alive for the whole window, so module-level
state (a rebalance counter, say) carries from call to call; a Paper run cannot
keep a process alive between mornings, so it re-establishes that state by
re-issuing every earlier decision call of the book to a fresh worker, in order,
with that day's PIT view and journaled account, and discards their outputs
before the real call. The journals, not those re-issued calls, are the record
of what the book decided.

Every decision runs on a staged copy of the published strategy state and
publishes it once the decision succeeds, so a run holds two copies of the state
on disk, up to twice the experiment's state quota, which the executor holds the
staged copy to. A superseded state the run cannot remove does not fail a decision already
journaled: it is recorded as a warning, which the order sheet and the console
print, and every later decision retries every superseded entry until it is gone.

A book its owner switched to real fills settles every later session from the
owner's recorded outcomes instead of the simulator's, so each decision sees the
account the owner actually holds (``paper.fills``).

Each decision and each settled session records the code it ran on
(``code_revision``), so a later comparison can tell a code change from a
data or decision-path difference (``paper.consistency``).
"""

from __future__ import annotations

import fcntl
import math
import os
import shutil
import subprocess
import uuid
from collections.abc import Callable, Iterable
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from datetime import date, datetime, time
from pathlib import Path
from typing import Protocol

from autotrade.common.records import read_json_object, write_json_atomic
from autotrade.common.time import CN_TZ
from autotrade.environment.broker import BrokerProfile, DailyBroker, Position
from autotrade.environment.executor import (
    DockerStrategyExecutor,
    FittableStrategyExecutor,
    StrategyExecutor,
    discard_strategy_state,
)
from autotrade.environment.pretrained import require_pretrained_store
from autotrade.environment.replay.engine import (
    StrategyDataView,
    resolve_execution_price,
)
from autotrade.environment.replay.market import DailyMarketData
from autotrade.environment.sandbox import SandboxConfig
from autotrade.environment.strategy import (
    AccountSnapshot,
    StrategyContext,
    StrategyOrder,
    StrategySchedule,
    validate_order_payload,
)
from autotrade.environment.strategy_loader import validate_strategy_package

from .fills import (
    CORRECTIONS_NAME,
    SIMULATED_EXECUTIONS_PREFIX,
    RealFills,
    adopt,
    mode,
    pending_orders,
    read_records,
    simulate,
    unresolved,
)
from .storage import (
    CORPORATE_ACTIONS_PREFIX,
    EQUITY_JOURNAL_NAME,
    EXECUTIONS_PREFIX,
    ORDERS_PREFIX,
    append_jsonl_once,
    journal_name,
    read_jsonl,
)

PAPER_SOURCE = "paper_engine"
PAPER_STATE_SCHEMA_VERSION = 4
PAPER_STATE_NAME = ".paper_state.json"
PAPER_LOCK_NAME = ".paper_engine.lock"
# Persisted strategy state: one directory per decision, named by its session;
# only the one ``fit_state`` names is current.
STRATEGY_STATE_NAME = ".strategy_state"
# Clean post-fit strategy state snapshots, one directory per session where
# ``fit(context)`` ran, so morning historical ``generate_orders`` re-issues
# start from the unmutated post-fit state instead of day t-1's mutated state.
FIT_STATE_NAME = ".fit_state"
SNAPSHOT_NAME = "account_snapshot.json"
# Run health is separate from the account: even startup failures can report
# without inventing or modifying an account checkpoint.
RUN_STATUS_NAME = "run_status.json"
# Journal-row key for the host-side reference quote of an order (last close and
# name). Namespaced so it cannot collide with a strategy's own order metadata.
REFERENCE_KEY = "paper_reference"
# The checkout this code runs from, and the mark ``code_revision`` appends to
# its commit when a tracked file differs from it.
REPO_ROOT = Path(__file__).resolve().parents[3]
DIRTY = "-dirty"


def code_revision() -> str | None:
    """The commit of the checkout this code runs from, with ``DIRTY`` appended
    when a tracked file differs from it (such a tree is no commit's code), or
    None when it runs from no git checkout."""

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "--no-optional-locks", "-C", str(REPO_ROOT), *args],
            capture_output=True, text=True, timeout=10, check=False,
        )

    try:
        head, status = git("rev-parse", "HEAD"), git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.TimeoutExpired):
        return None
    if head.returncode or status.returncode or not head.stdout.strip():
        return None
    return head.stdout.strip() + (DIRTY if status.stdout.strip() else "")


def write_run_status(root: Path, trade_date: str, error: BaseException | None = None) -> None:
    write_json_atomic(Path(root) / RUN_STATUS_NAME, {
        "generated_at": datetime.now(CN_TZ).isoformat(),
        "trade_date": trade_date,
        "ok": error is None,
        "error": f"{type(error).__name__}: {error}" if error is not None else None,
    }, private=True, sort_keys=False)


@contextmanager
def run_reporting(root: Path, trade_date: str):
    """Caller holds the writer lock; busy writers must never report here."""
    try:
        yield
    except Exception as exc:
        write_run_status(root, trade_date, exc)
        raise
    else:
        write_run_status(root, trade_date)


class PaperEngineError(RuntimeError):
    pass


class PaperDataNotReady(PaperEngineError):
    """The committed data does not yet reach the sessions a run needs."""


class PaperTitlesNotLanded(PaperDataNotReady):
    """The title-job run a decision's view relies on has not succeeded
    (``paper.titles``); ``action`` tells the operator what to do."""

    def __init__(self, message: str, action: str) -> None:
        super().__init__(message)
        self.action = action


class PaperWriterBusy(PaperEngineError):
    """Another process holds this book's writer lock."""


class PaperAwaitingFills(PaperEngineError):
    """A real-fill book has a session whose orders have no recorded outcome."""


@contextmanager
def writer_lock(state_root: Path):
    """Hold the book's single-writer lock, or raise ``PaperWriterBusy``.

    A run and a delete of one book take the same lock, so neither starts
    while the other holds it.
    """

    with (Path(state_root) / PAPER_LOCK_NAME).open("a+b") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise PaperWriterBusy("another Paper writer owns this account") from exc
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class PaperData(Protocol):
    """One run's market and PIT inputs for the book window ``[start, D]``."""

    market: DailyMarketData
    # Exchange sessions, sorted; they cover the book window and the session
    # before it.
    sessions: tuple[str, ...]
    # Last session whose daily bars the committed data contains.
    release_end: str
    generation_id: str
    # The vintage id of each dataset the book mounts (empty for a release
    # without per-dataset state).
    vintages: dict[str, str]

    def context_data(self, inference_at: datetime) -> StrategyDataView: ...

    def execution_price(self, symbol: str, when: datetime) -> object | None: ...

    def references(self, symbols: Iterable[str], before: str) -> dict[str, dict[str, object]]: ...

    def close(self) -> None: ...


# (book start, target session) -> that run's data. Called only when a run has
# work to do, because building the PIT view is the expensive part.
PaperDataFactory = Callable[[str, str], PaperData]
# (strategy_path, sandbox, first data view, state directory, revision models
# directory or None) -> executor.
ExecutorFactory = Callable[
    [Path, SandboxConfig, StrategyDataView, Path, Path | None], StrategyExecutor
]
# A due decision's inference time -> None, or raises to refuse that decision.
DecisionCheck = Callable[[datetime], None]


def docker_executor(
    strategy_path: Path,
    sandbox: SandboxConfig,
    view: StrategyDataView,
    state_dir: Path,
    models_dir: Path | None,
) -> StrategyExecutor:
    """The default ``ExecutorFactory``: the strategy container a replay starts."""

    return DockerStrategyExecutor(
        strategy_path,
        sandbox,
        snapshot_dir=view.snapshot_dir or None,
        asof_dir=view.asof_dir or None,
        models_dir=models_dir,
        state_dir=state_dir,
    )


class DailyPaperEngine:
    def __init__(
        self,
        *,
        strategy_path: str | Path,
        strategy_revision: str,
        state_root: str | Path,
        data_factory: PaperDataFactory,
        models_dir: str | Path | None = None,
        schedule: StrategySchedule | None = None,
        profile: BrokerProfile | None = None,
        sandbox: SandboxConfig | None = None,
        executor_factory: ExecutorFactory | None = None,
        decision_check: DecisionCheck | None = None,
        after_settlement: Callable[[], bool] | None = None,
    ) -> None:
        self.strategy_path = Path(strategy_path).resolve()
        if not self.strategy_path.is_file():
            raise ValueError(f"strategy file does not exist: {self.strategy_path}")
        self.fit_schedule = validate_strategy_package(self.strategy_path)
        self.strategy_revision = str(strategy_revision or "").strip()
        if not self.strategy_revision:
            raise ValueError("strategy_revision must be non-empty")
        self.state_root = Path(state_root).resolve()
        self.data_factory = data_factory
        # The activated revision's frozen models/ tree, mounted read-only for
        # both fit and generate_orders exactly as a replay mounts it.
        self.models_dir = Path(models_dir).resolve() if models_dir is not None else None
        if self.models_dir is not None and not self.models_dir.is_dir():
            raise ValueError(f"models directory does not exist: {self.models_dir}")
        self.schedule = schedule or StrategySchedule()
        self.profile = profile or BrokerProfile()
        self.sandbox = sandbox or SandboxConfig()
        # A book that pinned a generation of the pretrained store refuses the run
        # here, before any data is built, when the store does not hold it; every
        # strategy container checks it again as it starts.
        if self.sandbox.spec.pretrained_manifest_sha256:
            require_pretrained_store(self.sandbox.spec.pretrained_manifest_sha256)
        self.executor_factory = executor_factory or docker_executor
        self.code_revision = code_revision()
        self.decision_check = decision_check
        # Reads the reconciled settlement journals under the writer lock.
        # False is a terminal stop, not a failed strategy decision.
        self.after_settlement = after_settlement

    # ------------------------------------------------------------------ run

    def run_day(self, trade_date: str, *, lock_held: bool = False) -> dict[str, object]:
        """Settle every landed session before ``trade_date`` and decide it.

        Idempotent: a session the book already decided returns its summary
        without touching data or the strategy. ``lock_held`` is only for a
        caller holding ``writer_lock`` through startup and sheet publication.
        """

        if len(trade_date) != 8 or not trade_date.isdigit():
            raise ValueError("trade_date must be YYYYMMDD")
        self.state_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.state_root.chmod(0o700)
        with (nullcontext() if lock_held else writer_lock(self.state_root)), (
            nullcontext() if lock_held else run_reporting(self.state_root, trade_date)
        ):
            try:
                state = self._load_state()
                broker = self._restore_broker(state)
                pending = pending_orders(state)
                records = read_records(self.state_root)
                self._reconcile_emissions(state)
            except PaperEngineError:
                raise
            except (OSError, TypeError, ValueError) as exc:
                raise PaperEngineError(f"cannot restore Paper account: {exc}") from exc
            # The owner switched the book to real fills since its last run.
            if adopt(state, records):
                write_json_atomic(self.state_root / PAPER_STATE_NAME, state, private=True, sort_keys=False)
            real = RealFills(self.state_root, state, records) if mode(state) is not None else None
            decided = [str(row["trade_date"]) for row in state["decisions"]]
            if decided and trade_date == decided[-1]:
                if self.after_settlement is not None:
                    self.after_settlement()
                return self._summary(state)
            if decided and trade_date < decided[-1]:
                raise PaperEngineError(
                    f"the book has already decided {decided[-1]}; cannot decide the earlier session {trade_date}"
                )
            if self.schedule.at(trade_date).date() > datetime.now(CN_TZ).date():
                # A decision taken the evening before would miss whatever the
                # nightly chain lands for its inference time.
                raise PaperEngineError(f"session {trade_date} has not begun; decide it on its own calendar day")
            data: PaperData | None = None
            try:
                # Checked before the data build: nothing settles a session
                # whose outcome the owner has not recorded.
                missing = unresolved(state, records, pending, before=trade_date) if real is not None else {}
                if missing:
                    raise PaperAwaitingFills(
                        "fills not recorded: " + ", ".join(
                            f"{day} has {count} order(s) without a recorded outcome" for day, count in sorted(missing.items())
                        ) + "; record them on the book page, then run again"
                    )
                data = self.data_factory(str(state["start_date"] or trade_date), trade_date)
                self._advance(state, data, broker, pending, trade_date, real)
                self._write_snapshot(state, broker, ok=True, error=None)
                return self._summary(state)
            except Exception as exc:
                # The in-memory state may hold a half-settled day; only the
                # last checkpoint on disk is the account, so record the error
                # there.
                path = self.state_root / PAPER_STATE_NAME
                if path.exists():
                    persisted = read_json_object(path, missing_ok=True)
                    persisted["last_error"] = f"{type(exc).__name__}: {exc}"
                    write_json_atomic(path, persisted, private=True, sort_keys=False)
                    self._write_snapshot(persisted, self._restore_broker(persisted), ok=False, error=str(exc))
                if isinstance(exc, PaperEngineError):
                    raise
                raise PaperEngineError(f"paper session {trade_date} failed: {exc}") from exc
            finally:
                if data is not None:
                    data.close()

    def _advance(
        self,
        state: dict[str, object],
        data: PaperData,
        broker: DailyBroker,
        pending: list[StrategyOrder],
        trade_date: str,
        real: RealFills | None = None,
    ) -> None:
        sessions = tuple(data.sessions)
        if trade_date not in sessions:
            raise PaperEngineError(f"{trade_date} is not an exchange session")
        earlier = [day for day in sessions if day < trade_date]
        prior = earlier[-1] if earlier else None
        if prior is None or data.release_end < prior:
            raise PaperDataNotReady(
                f"committed data ends at {data.release_end} (generation {data.generation_id}); "
                f"the decision for {trade_date} needs sessions through {prior}"
            )
        start = str(state["start_date"] or trade_date)
        floor = str(state["settled_through"] or "")
        to_settle = [day for day in sessions if start <= day < trade_date and day > floor]
        missing = [day for day in to_settle if day not in set(data.market.trade_dates)]
        if missing:
            raise PaperDataNotReady(
                f"committed data (generation {data.generation_id}) has no daily bars for session {missing[0]}"
            )
        decided = {str(row["trade_date"]) for row in state["decisions"]}
        for day in to_settle:
            before = [value for value in sessions if value < day]
            due = self.schedule.is_due(day, before[-1] if before else None)
            if due and day not in decided:
                raise PaperEngineError(
                    f"session {day} was never decided; run the book for {day} before {trade_date}"
                )
        for day in to_settle:
            self._settle(state, data, broker, pending, day, real)
        # Settlement checkpoints have emitted the persistent evidence the
        # verdict reads. A newly killed book must not execute even a replayed
        # strategy call, let alone publish new orders.
        if self.after_settlement is not None and not self.after_settlement():
            return
        # The book's first decision is always due, as a replay's first day is.
        first = not state["decisions"]
        if self.schedule.is_due(trade_date, None if first else prior):
            if self.decision_check is not None:
                # After settling: a refused decision still books the sessions
                # before it, and the next run decides it as a late one.
                self.decision_check(self.schedule.at(trade_date))
            self._decide(state, data, broker, pending, trade_date, prior)

    # --------------------------------------------------------------- settle

    def _settle(
        self,
        state: dict[str, object],
        data: PaperData,
        broker: DailyBroker,
        pending: list[StrategyOrder],
        day: str,
        real: RealFills | None = None,
    ) -> None:
        market = data.market
        bars = market.bars_for_day(day)
        settled_actions = len(broker.corporate_actions)
        settled_executions = len(broker.executions)
        broker.open_day(
            day, bars, distributions=market.distributions_for_day(day), delistings=market.delistings
        )
        # Opening the day is the only step that changes the account without a
        # strategy order, so its ex-date settlements are journaled like
        # executions, and its delisting settlements as the executions they are.
        for action in broker.corporate_actions[settled_actions:]:
            self._queue_emission(
                state, journal_name(CORPORATE_ACTIONS_PREFIX, day), {"kind": "corporate_action", **action.to_record()}
            )
        for execution in broker.executions[settled_executions:]:
            self._queue_emission(
                state, journal_name(EXECUTIONS_PREFIX, day), {"kind": "execution", **execution.to_record()}
            )
        day_end = datetime.combine(date.fromisoformat(day), time.max, tzinfo=CN_TZ)
        due = [order for order in pending if order.execute_at <= day_end]
        pending[:] = [order for order in pending if order.execute_at > day_end]
        simulated_equity: dict[str, float] = {}
        if real is not None and real.covers(day):
            # The simulator fills a copy of the morning account; the account
            # itself takes what the owner recorded (paper/fills.py).
            simulator = simulate(broker)
            simulated = []
            for order in due:
                bar, raw_price = resolve_execution_price(market, order, execution_price=data.execution_price)
                execution = simulator.execute(order, bar, matched_at=order.execute_at, raw_price=raw_price)
                simulated.append((order, execution))
                self._queue_emission(
                    state, journal_name(SIMULATED_EXECUTIONS_PREFIX, day), {"kind": "execution", **execution.to_record()}
                )
            simulator.mark(bars)
            try:
                rows, corrections = real.settle(broker, day, simulated)
            except ValueError as exc:
                raise PaperEngineError(f"cannot settle {day} from the recorded fills: {exc}") from exc
            for row in corrections:
                self._queue_emission(state, CORRECTIONS_NAME, row)
            for row in rows:
                self._queue_emission(state, journal_name(EXECUTIONS_PREFIX, day), row)
            simulated_equity = {"simulated_equity": simulator.equity()}
        else:
            for order in due:
                bar, raw_price = resolve_execution_price(market, order, execution_price=data.execution_price)
                execution = broker.execute(order, bar, matched_at=order.execute_at, raw_price=raw_price)
                self._queue_emission(
                    state, journal_name(EXECUTIONS_PREFIX, day), {"kind": "execution", **execution.to_record()}
                )
        broker.mark(bars)
        self._queue_emission(state, EQUITY_JOURNAL_NAME, {
            "kind": "equity", "trade_date": day, "equity": broker.equity(),
            "cash": broker.cash, "position_count": len(broker.positions), **simulated_equity,
            "code_revision": self.code_revision,
        })
        state["settled_through"] = day
        self._checkpoint(state, broker, pending)
        self._reconcile_emissions(state)

    # --------------------------------------------------------------- decide

    def _decide(
        self,
        state: dict[str, object],
        data: PaperData,
        broker: DailyBroker,
        pending: list[StrategyOrder],
        trade_date: str,
        prior: str,
    ) -> None:
        inference_at = self.schedule.at(trade_date)
        cash, positions = broker.account_snapshot()
        fit_due = self.fit_schedule is not None and self.fit_schedule.is_due(
            trade_date, state["last_fit_date"] or None
        )
        history = list(state["decisions"])
        state_dir, saved_prev_dir = self._decision_state_dir(
            state, fit_due=fit_due, trade_date=trade_date, has_history=bool(history)
        )
        staged_fit_dir: Path | None = None
        executor: StrategyExecutor | None = None
        matched = 0
        try:
            for row in history:
                row_date = str(row["trade_date"])
                if row.get("fitted"):
                    self._restore_fit_snapshot_into(state_dir, state, row_date)
                at = datetime.fromisoformat(str(row["inference_at"]))
                view = data.context_data(at)
                executor = executor or self._executor(view, state_dir)
                account = AccountSnapshot(cash=float(row["cash"]), positions=dict(row["positions"]))
                replayed = validate_order_payload(
                    executor.execute(self._context(executor, data, at, account, view)), inference_at=at
                )
                matched += [order.to_record() for order in replayed] == self._journaled_orders(row_date)
            if saved_prev_dir is not None:
                self._replace_tree_contents(state_dir, saved_prev_dir)
                discard_strategy_state(saved_prev_dir)
                saved_prev_dir = None
            view = data.context_data(inference_at)
            executor = executor or self._executor(view, state_dir)
            context = self._context(executor, data, inference_at, AccountSnapshot(cash=cash, positions=positions), view)
            if fit_due:
                if not isinstance(executor, FittableStrategyExecutor):
                    raise PaperEngineError("the strategy declares fit but its executor cannot run it")
                try:
                    executor.fit(context)
                except Exception as exc:
                    raise PaperEngineError(f"fit failed at {inference_at.isoformat()}: {exc}") from exc
                staged_fit_dir = self._stage_fit_snapshot(state_dir, trade_date)
            try:
                orders = validate_order_payload(executor.execute(context), inference_at=inference_at)
            except Exception as exc:
                raise PaperEngineError(f"generate_orders failed at {inference_at.isoformat()}: {exc}") from exc
        except BaseException:
            if executor is not None:
                executor.close()
            if saved_prev_dir is not None and saved_prev_dir.exists():
                discard_strategy_state(saved_prev_dir)
            if staged_fit_dir is not None and staged_fit_dir.exists():
                discard_strategy_state(staged_fit_dir)
            discard_strategy_state(state_dir)
            raise
        executor.close()
        if staged_fit_dir is not None:
            self._publish_fit_snapshot(staged_fit_dir, trade_date)
        self._publish_state(state_dir, trade_date)
        # Display quotes for the order sheet: a held name at the close the
        # account was marked with, anything else at its last close.
        quotes = data.references({order.symbol for order in orders} | set(positions), trade_date)
        for symbol, position in broker.positions.items():
            quotes[symbol] = {**quotes.get(symbol, {}), "close": position.last_price}
        state["decisions"] = [*state["decisions"], {
            "trade_date": trade_date,
            "inference_at": inference_at.isoformat(),
            # When the run actually wrote this decision, as opposed to the
            # scheduled PIT instant above: the console reads it to say whether
            # the session's sheet exists yet. A same-date rerun returns before
            # deciding, so it is written once.
            "decided_at": datetime.now(CN_TZ).isoformat(),
            "data_through": prior,
            "generation_id": data.generation_id,
            "vintages": dict(data.vintages),
            "code_revision": self.code_revision,
            "cash": cash,
            "positions": dict(positions),
            "equity": broker.equity(),
            "quotes": {symbol: quotes.get(symbol, {}) for symbol in sorted(positions)},
            "fitted": fit_due,
            "replayed_calls": len(history),
            "replayed_matching_journal": matched,
        }]
        if fit_due:
            state["last_fit_date"] = trade_date
        state["fit_state"] = trade_date
        if not state["start_date"]:
            state["start_date"] = trade_date
        pending.extend(orders)
        pending.sort(key=lambda item: item.execute_at)
        for order in orders:
            self._queue_emission(state, journal_name(ORDERS_PREFIX, trade_date), {
                "kind": "order", **order.to_record(), REFERENCE_KEY: quotes.get(order.symbol, {}),
            })
        state["last_error"] = ""
        state["warnings"] = []
        self._checkpoint(state, broker, pending)
        self._reconcile_emissions(state)
        warnings = self._prune_states(state)
        if warnings:
            state["warnings"] = warnings
            write_json_atomic(self.state_root / PAPER_STATE_NAME, state, private=True, sort_keys=False)

    def _context(
        self,
        executor: StrategyExecutor,
        data: PaperData,
        inference_at: datetime,
        account: AccountSnapshot,
        view: StrategyDataView,
    ) -> StrategyContext:
        fittable = executor if isinstance(executor, FittableStrategyExecutor) else None
        return StrategyContext(
            inference_at=inference_at,
            bars=data.market.visible_at(inference_at),
            account=account,
            snapshot_dir=view.snapshot_dir,
            asof_dir=view.asof_dir,
            asof_version=view.asof_version,
            state_dir=fittable.context_state_dir if fittable is not None else "",
            models_dir=fittable.context_models_dir if fittable is not None else "",
            pretrained_dir=fittable.context_pretrained_dir if fittable is not None else "",
        )

    def _executor(self, view: StrategyDataView, state_dir: Path) -> StrategyExecutor:
        return self.executor_factory(
            self.strategy_path, self.sandbox, view, state_dir, self.models_dir
        )

    def _journaled_orders(self, trade_date: str) -> list[dict[str, object]]:
        rows, _skipped = read_jsonl(self.state_root / journal_name(ORDERS_PREFIX, trade_date))
        hidden = {"kind", "event_id", REFERENCE_KEY}
        return [{key: value for key, value in row.items() if key not in hidden} for row in rows]

    # ------------------------------------------------------ strategy state

    def _decision_state_dir(
        self,
        state: dict[str, object],
        *,
        fit_due: bool,
        trade_date: str,
        has_history: bool = False,
    ) -> tuple[Path, Path | None]:
        """The staged strategy state directory this decision mounts, and an
        unmutated backup of the prior published ``.strategy_state/<fit_state>``
        to restore after historical ``generate_orders`` re-issues finish."""

        root = self.state_root / STRATEGY_STATE_NAME
        current = root / str(state["fit_state"]) if state["fit_state"] else None
        if current is not None and not current.is_dir():
            raise PaperEngineError(f"persisted strategy state is missing: {current}")
        if current is None and self.fit_schedule is not None and not fit_due:
            raise PaperEngineError("the book has no fitted state and no fit is due")
        root.mkdir(parents=True, exist_ok=True)
        staged = root / f".{trade_date}.{uuid.uuid4().hex}.tmp"
        saved_prev: Path | None = None
        if current is not None and has_history:
            fit_root = self.state_root / FIT_STATE_NAME
            fit_root.mkdir(parents=True, exist_ok=True)
            saved_prev = fit_root / f".prev.{trade_date}.{uuid.uuid4().hex}.tmp"
            shutil.copytree(current, saved_prev)
            _open_tree(saved_prev)
            staged.mkdir()
        elif current is not None:
            shutil.copytree(current, staged)
        else:
            staged.mkdir()
        # The sandbox workers run as a non-root user and overwrite files the
        # host copied.
        _open_tree(staged)
        return staged, saved_prev

    @staticmethod
    def _replace_tree_contents(target_dir: Path, source_dir: Path) -> None:
        """Replace ``target_dir`` children in-place from ``source_dir``,
        preserving ``target_dir``'s inode for an open bind-mounted container."""

        for child in list(target_dir.iterdir()):
            if child.is_dir() and not child.is_symlink():
                discard_strategy_state(child)
            else:
                child.unlink()
        for child in source_dir.iterdir():
            dest = target_dir / child.name
            if child.is_dir():
                shutil.copytree(child, dest)
            else:
                shutil.copy2(child, dest)
        _open_tree(target_dir)

    def _restore_fit_snapshot_into(
        self, state_dir: Path, state: dict[str, object], fit_trade_date: str
    ) -> None:
        """Replace ``state_dir`` contents in-place from the clean post-fit
        snapshot of ``fit_trade_date`` (falling back to the published
        ``.strategy_state/<fit_state>`` only for legacy books predating
        ``.fit_state``)."""

        source = self.state_root / FIT_STATE_NAME / fit_trade_date
        if not source.is_dir():
            fallback = (
                self.state_root / STRATEGY_STATE_NAME / str(state["fit_state"])
                if state.get("fit_state")
                else None
            )
            if fallback is None or not fallback.is_dir():
                return
            source = fallback
        self._replace_tree_contents(state_dir, source)

    def _stage_fit_snapshot(self, state_dir: Path, trade_date: str) -> Path:
        """Capture a clean copy of ``state_dir`` immediately after ``fit``
        completes and before ``generate_orders`` runs."""

        fit_root = self.state_root / FIT_STATE_NAME
        fit_root.mkdir(parents=True, exist_ok=True)
        staged = fit_root / f".{trade_date}.{uuid.uuid4().hex}.tmp"
        shutil.copytree(state_dir, staged)
        _open_tree(staged)
        return staged

    def _publish_fit_snapshot(self, staged_fit: Path, trade_date: str) -> None:
        target = self.state_root / FIT_STATE_NAME / trade_date
        if target.exists():
            discard_strategy_state(target)
        staged_fit.rename(target)

    def _publish_state(self, staged: Path, trade_date: str) -> None:
        target = self.state_root / STRATEGY_STATE_NAME / trade_date
        if target.exists():
            discard_strategy_state(target)  # left by a run that crashed before its checkpoint
        staged.rename(target)

    def _prune_states(self, state: dict[str, object]) -> list[str]:
        """Remove superseded strategy states; a failure is reported, not fatal,
        because the decision it follows is already journaled."""

        root = self.state_root / STRATEGY_STATE_NAME
        if not root.is_dir():
            return []
        warnings = []
        for entry in root.iterdir():
            if entry.name == state["fit_state"]:
                continue
            try:
                discard_strategy_state(entry)
            except OSError as exc:
                warnings.append(f"cannot remove superseded strategy state {entry.name}: {exc}")
        return warnings

    # ------------------------------------------------------------ storage

    def _new_state(self) -> dict[str, object]:
        return {
            "schema_version": PAPER_STATE_SCHEMA_VERSION,
            "strategy_revision": self.strategy_revision,
            "strategy_path": str(self.strategy_path),
            "schedule": self.schedule.to_record(),
            "profile": self.profile.to_record(),
            "start_date": "",
            "settled_through": "",
            "decisions": [],
            "last_fit_date": "",
            "fit_state": "",
            "pending_orders": [],
            "account": None,
            "emissions": [],
            "warnings": [],
            "last_error": "",
        }

    def _load_state(self) -> dict[str, object]:
        path = self.state_root / PAPER_STATE_NAME
        if not path.exists():
            markers = [
                item.name for item in self.state_root.iterdir()
                if item.name == SNAPSHOT_NAME
                or item.name.startswith(
                    (ORDERS_PREFIX, EXECUTIONS_PREFIX, CORPORATE_ACTIONS_PREFIX, SIMULATED_EXECUTIONS_PREFIX)
                )
                or item.name in {EQUITY_JOURNAL_NAME, CORRECTIONS_NAME}
            ]
            if markers:
                raise PaperEngineError(f"Paper journals exist but {PAPER_STATE_NAME} is missing; refusing to fabricate an account")
            return self._new_state()
        try:
            state = read_json_object(path, missing_ok=True)
        except (TypeError, ValueError) as exc:
            raise PaperEngineError(str(exc)) from exc
        if state.get("schema_version") != PAPER_STATE_SCHEMA_VERSION:
            raise PaperEngineError("unsupported Paper state schema")
        if state.get("strategy_revision") != self.strategy_revision:
            raise PaperEngineError("strategy revision changed; activate revisions only between accounts")
        if state.get("strategy_path") != str(self.strategy_path):
            raise PaperEngineError("strategy path differs from the persisted Paper account")
        if state.get("schedule") != self.schedule.to_record():
            raise PaperEngineError("strategy schedule differs from the persisted Paper account")
        # Read strictly, as the book's own book.json is: a profile field added
        # later fails an older account here instead of reading as a default
        # (the delisting rules aside: an older account was kept without them).
        try:
            persisted = BrokerProfile.from_record(state.get("profile"))
        except (TypeError, ValueError) as exc:
            raise PaperEngineError(f"persisted Broker profile is invalid: {exc}") from exc
        if persisted != self.profile:
            raise PaperEngineError("Broker profile differs from the persisted Paper account")
        return state

    def _checkpoint(self, state: dict[str, object], broker: DailyBroker, pending: list[StrategyOrder]) -> None:
        state["account"] = self._account_record(broker)
        state["pending_orders"] = [order.to_record() for order in pending]
        write_json_atomic(self.state_root / PAPER_STATE_NAME, state, private=True, sort_keys=False)

    def _restore_broker(self, state: dict[str, object]) -> DailyBroker:
        broker = DailyBroker(self.profile)
        raw = state.get("account")
        if raw is None:
            return broker
        if not isinstance(raw, dict):
            raise PaperEngineError("persisted account is invalid")
        cash = raw.get("cash")
        if isinstance(cash, bool) or not isinstance(cash, (int, float)) or not math.isfinite(float(cash)):
            raise PaperEngineError("persisted account cash is invalid")
        broker.cash = float(cash)
        positions = raw.get("positions")
        if not isinstance(positions, list):
            raise PaperEngineError("persisted account positions are invalid")
        broker.positions = {}
        for item in positions:
            if not isinstance(item, dict):
                raise PaperEngineError("persisted position is invalid")
            position = Position(**item)
            broker.positions[position.symbol] = position
        # Every checkpoint carries its lot ledger, empty when the profile is
        # untaxed; one written before the ledger existed is refused earlier,
        # by its profile record (``_load_state``).
        lots = raw.get("lots")
        if not isinstance(lots, dict):
            raise PaperEngineError("persisted lot ledger is invalid")
        try:
            broker.restore_lots(lots)
        except (KeyError, TypeError, ValueError) as exc:
            raise PaperEngineError(f"persisted dividend tax ledger cannot be restored: {exc}") from exc
        broker._current_day = str(raw.get("current_day") or "") or None
        return broker

    @staticmethod
    def _account_record(broker: DailyBroker) -> dict[str, object]:
        return {
            "cash": broker.cash,
            "current_day": broker._current_day,
            "positions": [asdict(position) for _, position in sorted(broker.positions.items())],
            # The buys each held share came from, for the dividend tax a later
            # sale owes; empty unless the profile charges it.
            "lots": broker.lot_records(),
        }

    def _queue_emission(self, state: dict[str, object], name: str, payload: dict[str, object]) -> None:
        emissions = list(state.get("emissions") or [])
        emissions.append({"name": name, "payload": {"event_id": f"paper_{uuid.uuid4().hex}", **payload}})
        state["emissions"] = emissions

    def _reconcile_emissions(self, state: dict[str, object]) -> None:
        emissions = state.get("emissions") or []
        if not isinstance(emissions, list):
            raise PaperEngineError("persisted emissions are invalid")
        for emission in emissions:
            if not isinstance(emission, dict):
                raise PaperEngineError("persisted emission is invalid")
            name = str(emission.get("name") or "")
            payload = emission.get("payload")
            if Path(name).name != name or not isinstance(payload, dict):
                raise PaperEngineError("persisted emission target is invalid")
            append_jsonl_once(self.state_root / name, payload)
        if emissions:
            state["emissions"] = []
            write_json_atomic(self.state_root / PAPER_STATE_NAME, state, private=True, sort_keys=False)

    def _write_snapshot(self, state: dict[str, object], broker: DailyBroker, *, ok: bool, error: str | None) -> None:
        decisions = state.get("decisions") or []
        payload: dict[str, object] = {
            # generated_at is the console's staleness clock: a snapshot without
            # it reads as an unusable account state, not as a fresh one.
            "generated_at": datetime.now(CN_TZ).isoformat(),
            "source": PAPER_SOURCE, "ok": ok,
            "trade_date": decisions[-1]["trade_date"] if decisions else None,
            "settled_through": state.get("settled_through") or None,
            "strategy_revision": self.strategy_revision, "cash": broker.cash,
            "equity": broker.equity(), "positions": [asdict(position) for _, position in sorted(broker.positions.items())],
            "pending_order_count": len(state.get("pending_orders") or []),
        }
        if error:
            payload["error"] = error
        write_json_atomic(self.state_root / SNAPSHOT_NAME, payload, private=True, sort_keys=False)

    def _summary(self, state: dict[str, object]) -> dict[str, object]:
        account = state.get("account") if isinstance(state.get("account"), dict) else {}
        positions = account.get("positions") or []
        decisions = state.get("decisions") or []
        return {
            "trade_date": decisions[-1]["trade_date"] if decisions else None,
            "start_date": state.get("start_date") or None,
            "settled_through": state.get("settled_through") or None,
            "strategy_revision": state.get("strategy_revision"),
            "cash": account.get("cash", self.profile.initial_cash),
            "equity": account.get("cash", self.profile.initial_cash)
            + sum(float(row["quantity"]) * float(row["last_price"]) for row in positions),
            "position_count": len(positions),
            "pending_order_count": len(state.get("pending_orders") or []),
            "last_fit_date": state.get("last_fit_date") or None,
            "decision": decisions[-1] if decisions else None,
            "warnings": list(state.get("warnings") or []),
        }


def _open_tree(root: Path) -> None:
    for directory, _dirnames, filenames in os.walk(root):
        Path(directory).chmod(0o777)
        for name in filenames:
            (Path(directory) / name).chmod(0o666)


__all__ = [
    "PAPER_LOCK_NAME",
    "PAPER_STATE_NAME",
    "REFERENCE_KEY",
    "RUN_STATUS_NAME",
    "SNAPSHOT_NAME",
    "DailyPaperEngine",
    "PaperAwaitingFills",
    "PaperData",
    "PaperDataNotReady",
    "PaperEngineError",
    "PaperTitlesNotLanded",
    "PaperWriterBusy",
    "write_run_status",
    "writer_lock",
]
