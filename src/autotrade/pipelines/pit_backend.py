"""Research-release snapshots and scheduled PIT evaluation.

``generate_orders(context)`` runs only at the configured user schedule.
Historical minute rows can enter the read-only PIT research view and can also
serve as trusted, exact-time price observations for submitted orders; neither
use creates strategy ticks or a minute-driven environment loop.
"""

from __future__ import annotations

import ast
import fcntl
import math
import os
import shutil
import stat
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from functools import partial
from pathlib import Path
from time import perf_counter

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from autotrade.common.records import (
    read_json_object,
    write_json_atomic,
)
from autotrade.common.time import CN_TZ, utc_now
from autotrade.environment.broker import BrokerProfile, DailyBroker, Position
from autotrade.environment.data.contracts import (
    benchmark_index_label,
    dataset_vintages,
    domain_visible_cutoff,
    read_committed_raw_generation,
)
from autotrade.environment.data.pit import PITDataStore, to_cn_timestamps, yyyymmdd
from autotrade.environment.data.research_release import (
    ResearchRelease,
    pin_research_release,
)
from autotrade.environment.data.snapshot import SnapshotBuilder, load_snapshot_manifest
from autotrade.environment.data.snapshot_config import SnapshotConfig
from autotrade.environment.delisting import DelistingTable
from autotrade.environment.executor import (
    DockerStrategyExecutor,
    TrustedStrategyExecutor,
    attach_strategy_resources,
    discard_strategy_state,
    strategy_resource_usage,
)
from autotrade.environment.replay.engine import (
    DailyReplayEngine,
    ExecutionPriceProvider,
    StrategyDataView,
)
from autotrade.environment.replay.market import DailyMarketData
from autotrade.environment.replay.null_control import (
    BASELINE_DRAWS,
    NullControlSetupError,
    RandomBaselineError,
    run_null_control,
)
from autotrade.environment.replay.stats import (
    PhaseTimer,
    ReplayResult,
)
from autotrade.environment.replay.style import (
    replay_style_analysis,
    slot_benchmark,
    slot_membership,
    warmup_bars,
    write_style_rollup,
)
from autotrade.environment.replay.timeview import ReplayRows, Timeview
from autotrade.environment.runtime import chmod_tree, new_id, rmtree_keeping_file_modes
from autotrade.environment.sandbox import SandboxConfig
from autotrade.environment.strategy import StrategyOrder, StrategySchedule

from .calendar import replay_window
from .config import (
    FORWARD_PHASE,
    RESEARCH_PHASE,
    SNAPSHOT_CACHE_FORMAT_VERSION,
    EvaluationRequest,
    EvaluationResult,
    SnapshotBundle,
    StrategyExperimentConfig,
)
from .pit_views_seed import (
    PROVIDER_RECORD_ANNOTATIONS,
    contract_identity,
    hardlink_tree,
    pit_cache_provider_record,
    seed_pit_views,
)
from .replay_backend import (
    DailyStrategyPipeline,
    checked_strategy,
    finished_summary,
    null_control_seed,
)

_PHASES = frozenset({RESEARCH_PHASE, FORWARD_PHASE, "paper"})
# Manifest label of the unphased replay store. Never a phase, so a store can
# never be handed to an evaluation as if it were a phase view.
REPLAY_SOURCE_LABEL = "replay_source"
# Host-only companion of a completed ``result.json``. That record names its
# replay slots opaquely, because it is copied verbatim into the Agent-readable
# Step attachment, so WHERE those slots are is written beside it instead. It is
# what keeps a result's null control runnable after the process that evaluated
# it is gone: a restarted worker resumes in place and still ranks the nodes it
# validated before.
REPLAY_SLOTS_SIDECAR = "replay_slots.json"
_CORE_RAW_DATASETS = ("daily", "daily_basic", "adj_factor", "stk_limit", "suspend_d")


def _decision_key(decision: datetime) -> str:
    """The cache path component one decision view is published under."""

    return decision.strftime("%Y%m%dT%H%M%S%z")


def required_release_raw_datasets(config: SnapshotConfig) -> tuple[str, ...]:
    """Raw directories that the exact snapshot configuration can consume."""

    return tuple(
        dict.fromkeys(
            (
                *_CORE_RAW_DATASETS,
                *config.fundamental_datasets,
                *config.events_datasets,
                *config.macro_datasets,
                *config.text_datasets,
                *(("stk_mins_1min_by_date",) if config.include_intraday else ()),
            )
        )
    )


class ResearchPITSnapshotProvider:
    """Pin one committed release and cache immutable phase data views.

    Cache identities are explicit semantic path components over one pinned
    release and one exact ``SnapshotConfig``. A completed
    directory is accepted only when its manifest restates the requested time
    boundary; partial or conflicting directories fail explicitly.
    """

    def __init__(
        self,
        *,
        experiment_dir: str | Path,
        raw_dir: str | Path,
        fundamental_events_root: str | Path,
        fundamental_events_status: str | Path,
        config: SnapshotConfig | None = None,
        cache_root: str | Path | None = None,
        pit_views_seed: str | Path | None = None,
        generation_id: str | None = None,
    ) -> None:
        self.experiment_dir = Path(experiment_dir).resolve()
        self.config = config or SnapshotConfig()
        self.release: ResearchRelease = pin_research_release(
            experiment_dir=self.experiment_dir,
            raw_dir=raw_dir,
            fundamental_events_root=fundamental_events_root,
            fundamental_events_status=fundamental_events_status,
            required_raw_datasets=required_release_raw_datasets(self.config),
            generation_id=generation_id,
        )
        self.cache_root = Path(cache_root).resolve() if cache_root is not None else self.experiment_dir / "pit_views"
        self.cache_root.mkdir(parents=True, exist_ok=True)
        record = self._bind_cache_contract()
        if pit_views_seed is not None:
            seed_pit_views(self.cache_root, Path(pit_views_seed), expected_provider=record)
        self.builder = SnapshotBuilder(
            self.release.raw_dir,
            self.release.fundamental_events_root,
            self.release.fundamental_events_status,
        )
        self.trading_days = PITDataStore(self.release.raw_dir).trade_dates("daily")
        if not self.trading_days:
            raise RuntimeError("pinned research release has no daily trading dates")

    def prepare(
        self,
        *,
        phase: str,
        start: str,
        end: str,
        decision_time: datetime,
    ) -> SnapshotBundle:
        if phase not in _PHASES:
            raise ValueError(f"unsupported PIT snapshot phase: {phase}")
        decision = _cn_datetime(decision_time)
        start_key = yyyymmdd(start)
        end_key = yyyymmdd(end)
        if start_key > end_key:
            raise ValueError("PIT snapshot phase start cannot be after end")
        decision_key = _decision_key(decision)
        decision_dir = self.cache_root / "decision" / decision_key
        replay_dir = (
            self.cache_root
            / "replay"
            / phase
            / f"{start_key}_{end_key}_{decision_key}"
        )
        decision_manifest = self._decision_view(decision_dir, decision)
        replay_dir = self._replay_view(replay_dir, start_key, end_key, decision, phase)
        return SnapshotBundle(
            snapshot_id=str(decision_manifest.get("snapshot_id") or ""),
            decision_ref=str(decision_dir),
            replay_ref=str(replay_dir),
            generation_id=self.release.generation_id,
        )

    def prepare_decision(self, *, decision_time: datetime) -> SnapshotBundle:
        """The decision view at ``decision_time`` alone, with no replay slot.

        A research session reads the view at the end of its research years
        and nothing else: the slot that starts there is the validation years',
        so preparing it beside the view would build data the session never
        reads.
        """

        decision = _cn_datetime(decision_time)
        decision_dir = self.cache_root / "decision" / _decision_key(decision)
        manifest = self._decision_view(decision_dir, decision)
        return SnapshotBundle(
            snapshot_id=str(manifest.get("snapshot_id") or ""),
            decision_ref=str(decision_dir),
            replay_ref="",
            generation_id=self.release.generation_id,
        )

    def _bind_cache_contract(self) -> dict[str, object]:
        path = self.cache_root / "provider.json"
        # The cache-format version is part of the binding contract: a view
        # built under an older on-disk contract is refused, never reused.
        record = pit_cache_provider_record(
            generation_id=self.release.generation_id,
            release_raw_dir=self.release.raw_dir,
            snapshot_config=self.config,
            vintages=dataset_vintages(
                read_committed_raw_generation(self.release.raw_dir), required_release_raw_datasets(self.config)
            ),
        )
        with _exclusive_lock(self.cache_root / ".provider.lock"):
            if path.exists():
                existing = read_json_object(path)
                if existing.get("schema_version") != record["schema_version"]:
                    raise RuntimeError(
                        f"PIT view cache {self.cache_root} was built under cache format "
                        f"{existing.get('schema_version')!r}, this code requires {record['schema_version']}: "
                        "a view built under another format is never reused, so the cache must be rebuilt: "
                        f"remove {self.cache_root} and its views are rebuilt from the pinned release on the "
                        "next start (a prebuilt view cache is rebuilt under a new directory instead)"
                    )
                if contract_identity(existing) != contract_identity(record):
                    raise RuntimeError("PIT view cache is already bound to a different release or configuration")
            else:
                write_json_atomic(path, record)
        return record

    def _decision_view(self, target: Path, decision: datetime) -> dict[str, object]:
        with _exclusive_lock(target.with_suffix(".lock")):
            if target.exists():
                manifest = load_snapshot_manifest(target)
                if manifest.get("kind") != "decision_input" or _cn_datetime(
                    datetime.fromisoformat(str(manifest.get("decision_time")))
                ) != decision:
                    raise RuntimeError(f"conflicting cached decision snapshot: {target}")
                return manifest
            staging = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
            try:
                manifest = self.builder.build_decision_snapshot(
                    decision,
                    staging,
                    self.config,
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staging, target)
                chmod_tree(target, file_mode=0o444, dir_mode=0o555)
                return manifest
            finally:
                if staging.exists():
                    shutil.rmtree(staging)

    def _replay_view(
        self,
        target: Path,
        start: str,
        end: str,
        decision: datetime,
        phase: str,
    ) -> Path:
        with _exclusive_lock(target.with_suffix(".lock")):
            if target.exists():
                manifest = load_snapshot_manifest(target)
                if not _replay_manifest_matches(
                    manifest, start=start, end=end, decision=decision, phase=phase
                ):
                    raise RuntimeError(f"conflicting cached replay slot: {target}")
                return target
            source = self._replay_source(start, end, decision)
            staging = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
            try:
                _materialize_phased_replay(source, staging, phase=phase)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staging, target)
                try:
                    chmod_tree(target, file_mode=0o444, dir_mode=0o555)
                    published = load_snapshot_manifest(target)
                    if not _replay_manifest_matches(
                        published,
                        start=start,
                        end=end,
                        decision=decision,
                        phase=phase,
                    ):
                        raise RuntimeError(
                            f"published replay slot is not phase-safe: {target}"
                        )
                except Exception:
                    if target.exists():
                        rmtree_keeping_file_modes(target)
                    raise
                return target
            finally:
                if staging.exists():
                    rmtree_keeping_file_modes(staging)

    def _replay_source(self, start: str, end: str, decision: datetime) -> Path:
        """The single unphased store behind every phase view of one window.

        The region is built once here, under its own lock, and each phase view
        is a hardlink of it
        carrying its own immutable ``label``/``snapshot_id`` — which is also
        what makes publishing a phase view and hardlinking a seed cheap.
        """

        decision_key = _decision_key(decision)
        target = self.cache_root / "replay" / f"{start}_{end}_{decision_key}"
        if target.is_symlink():
            raise RuntimeError(f"replay source must be a real directory: {target}")
        with _exclusive_lock(target.with_suffix(".lock")):
            if target.exists():
                manifest = load_snapshot_manifest(target)
                if not _replay_source_reusable(
                    manifest,
                    start=start,
                    end=end,
                    decision=decision,
                    generation_id=self.release.generation_id,
                ):
                    raise RuntimeError(f"conflicting cached replay source: {target}")
                return target
            staging = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
            try:
                self.builder.build_replay_slot(
                    start,
                    end,
                    staging,
                    label=REPLAY_SOURCE_LABEL,
                    config=self.config,
                    available_from=decision,
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staging, target)
                chmod_tree(target, file_mode=0o444, dir_mode=0o555)
                return target
            finally:
                if staging.exists():
                    rmtree_keeping_file_modes(staging)


@dataclass(frozen=True)
class _MinuteRowGroup:
    index: int
    first_available: pd.Timestamp
    last_available: pd.Timestamp
    rows: int


class HistoricalMinuteSource:
    """Bounded static minute data for PIT features and exact order prices."""

    def __init__(self, path: str | Path, *, max_row_group_rows: int = 2_000_000) -> None:
        if isinstance(max_row_group_rows, bool) or max_row_group_rows <= 0:
            raise ValueError("max_row_group_rows must be a positive integer")
        self.path = Path(path)
        self.max_row_group_rows = int(max_row_group_rows)
        self.parquet = pq.ParquetFile(self.path)
        names = list(self.parquet.schema_arrow.names)
        if "available_at" not in names:
            raise ValueError(f"historical minute data has no available_at column: {self.path}")
        column_index = names.index("available_at")
        groups: list[_MinuteRowGroup] = []
        previous_first: pd.Timestamp | None = None
        for index in range(self.parquet.metadata.num_row_groups):
            group = self.parquet.metadata.row_group(index)
            rows = int(group.num_rows)
            if rows > self.max_row_group_rows:
                raise ValueError(
                    f"historical minute row group {index} has {rows} rows, above the bounded limit "
                    f"{self.max_row_group_rows}: {self.path}"
                )
            statistics = group.column(column_index).statistics
            if rows and (statistics is None or not statistics.has_min_max):
                raise ValueError(
                    f"historical minute row group {index} lacks available_at statistics; "
                    "refusing an unbounded fallback read"
                )
            if rows:
                first = _cn_timestamp(statistics.min)
                last = _cn_timestamp(statistics.max)
                if last < first or last - first > pd.Timedelta(days=2):
                    raise ValueError(
                        f"historical minute row group {index} is not one bounded date partition: "
                        f"{first}..{last}"
                    )
                if previous_first is not None and first < previous_first:
                    raise ValueError("historical minute row groups are not ordered by available_at")
                previous_first = first
                groups.append(_MinuteRowGroup(index, first, last, rows))
        self.groups = tuple(groups)
        self._loaded: set[int] = set()
        self.loaded_rows = 0
        self.max_loaded_partition_rows = 0
        required = {"trade_time", "close"}
        missing = sorted(required.difference(names))
        if missing:
            raise ValueError(f"historical minute data is missing columns {missing}: {self.path}")
        if "ts_code" in names:
            self._symbol_column = "ts_code"
        elif "symbol" in names:
            self._symbol_column = "symbol"
        else:
            raise ValueError(f"historical minute data has no symbol column: {self.path}")
        self._quote_group_index: int | None = None
        self._quote_group: pd.DataFrame | None = None

    @property
    def loaded_groups(self) -> int:
        return len(self._loaded)

    def append_visible(self, timeview: Timeview, when: datetime) -> None:
        cutoff = domain_visible_cutoff("intraday_1min", when)
        if cutoff is None:
            return
        cutoff_stamp = pd.Timestamp(cutoff)
        for group in self.groups:
            if group.index in self._loaded or group.first_available > cutoff_stamp:
                continue
            frame = self.parquet.read_row_group(group.index).to_pandas()
            if len(frame) != group.rows:
                raise RuntimeError(f"minute row-group size changed while reading {self.path}")
            timeview.append_replay_partition("intraday_1min", frame)
            self._loaded.add(group.index)
            self.loaded_rows += len(frame)
            self.max_loaded_partition_rows = max(self.max_loaded_partition_rows, len(frame))

    def price_at(self, symbol: str, when: datetime) -> float | None:
        """Return the close recorded at one exact historical minute.

        No rounding, forward fill, or next-event fallback is permitted. The
        returned observation stays on the trusted execution side and is never
        added to the strategy context ahead of its PIT availability.
        """

        if when.tzinfo is None or when.utcoffset() is None:
            raise ValueError("execution timestamp must include a timezone")
        local = when.astimezone(CN_TZ)
        if local.second or local.microsecond:
            return None
        stamp = pd.Timestamp(local)
        matches: list[object] = []
        for group in self.groups:
            if stamp < group.first_available or stamp > group.last_available:
                continue
            frame = self._quote_frame(group.index)
            times = to_cn_timestamps(frame["trade_time"])
            available = to_cn_timestamps(frame["available_at"])
            selected = frame[
                frame[self._symbol_column].astype(str).str.strip().eq(str(symbol).strip())
                & times.eq(stamp)
                & available.le(stamp)
            ]
            matches.extend(selected["close"].tolist())
        if not matches:
            return None
        if len(matches) != 1:
            raise RuntimeError(
                f"duplicate historical minute price for {symbol} at {local.isoformat()}: "
                f"rows={len(matches)}"
            )
        try:
            price = float(matches[0])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"invalid historical minute price for {symbol} at {local.isoformat()}"
            ) from exc
        if not math.isfinite(price) or price <= 0:
            raise ValueError(
                f"invalid historical minute price for {symbol} at {local.isoformat()}: {price!r}"
            )
        return price

    def _quote_frame(self, index: int) -> pd.DataFrame:
        if self._quote_group_index != index or self._quote_group is None:
            self._quote_group = self.parquet.read_row_group(
                index,
                columns=[self._symbol_column, "trade_time", "available_at", "close"],
            ).to_pandas()
            self._quote_group_index = index
        return self._quote_group


def slot_minute_source(replay_dir: Path, max_row_group_rows: int) -> HistoricalMinuteSource | None:
    """The exact minute prices of a replay slot, or None when it holds none."""

    path = replay_dir / "intraday_1min.parquet"
    if not path.exists() or not pq.ParquetFile(path).metadata.num_rows:
        return None
    return HistoricalMinuteSource(path, max_row_group_rows=max_row_group_rows)


def minute_price(sources: Sequence[HistoricalMinuteSource]) -> ExecutionPriceProvider | None:
    """The price source of a span's minute files, for an order at a minute
    other than 09:30 and 15:00 (``engine.resolve_execution_price``); None when
    no slot holds minutes. Slots partition minutes by trade date, so at most
    one file holds a minute."""

    if not sources:
        return None

    def price_at(symbol: str, when: datetime) -> float | None:
        for source in sources:
            price = source.price_at(symbol, when)
            if price is not None:
                return price
        return None

    return price_at


@dataclass(frozen=True)
class _SpanSlot:
    """One replay slot of a span: its directory, manifest and bound as-of stash.

    A replay whose part stream is not the span's binds its own stash, keyed by
    the day its window opens on, so the span's stash holds only the span's
    parts. ``universe_file`` is the as-of universe vintage the rolling view
    publishes while this slot runs: the one its own anchor decision view
    carries.
    """

    replay_dir: Path
    manifest: dict[str, object]
    stash_dir: Path
    universe_file: Path


class _ReplaySpanView:
    """The rolling as-of view and exact minute prices of a span of replay slots.

    A span is one book, so one Timeview tree runs across all of its slots. Every
    row of a slot becomes available only after the slot's anchor, so the next
    slot is opened at the first decision later than that anchor -- no earlier
    decision could see any of it -- and only after the view has let go of the
    slots before it that it has published entirely (``Timeview.continue_into``).
    Minute prices come from each slot's own file, row group by row group.
    """

    def __init__(
        self,
        *,
        host_dir: Path,
        snapshot_dir: Path,
        slots: Sequence[_SpanSlot],
        open_slot: Callable[[_SpanSlot], Mapping[str, ReplayRows]],
        max_intraday_row_group_rows: int,
        timer: PhaseTimer,
    ) -> None:
        self._slots = tuple(slots)
        self._open_slot = open_slot
        self._timer = timer
        with timer.phase("replay_frames"):
            replay = open_slot(self._slots[0])
        with timer.phase("timeview_init"):
            self.minute_sources = tuple(
                source
                for slot in self._slots
                if (source := slot_minute_source(slot.replay_dir, max_intraday_row_group_rows)) is not None
            )
            self.execution_price = minute_price(self.minute_sources)
            self.timeview = Timeview(
                host_dir=host_dir,
                snapshot_dir=snapshot_dir,
                replay=replay,
                replay_text_library_dir=self._slots[0].replay_dir / "text_library",
                incremental_domains={"intraday_1min"} if self.minute_sources else None,
                stash_dir=self._slots[0].stash_dir,
            )
        self._next_slot = 1

    def refresh(self, inference_at: datetime) -> tuple[str, str]:
        while self._next_slot < len(self._slots):
            slot = self._slots[self._next_slot]
            if inference_at <= _slot_anchor(slot.manifest):
                break
            with self._timer.phase("replay_frames"):
                self.timeview.continue_into(
                    partial(self._open_slot, slot),
                    universe_file=slot.universe_file,
                    replay_text_library_dir=slot.replay_dir / "text_library",
                    stash_dir=slot.stash_dir,
                )
            self._next_slot += 1
        if self.minute_sources:
            with self._timer.phase("minute_append"):
                for source in self.minute_sources:
                    source.append_visible(self.timeview, inference_at)
        with self._timer.phase("timeview_refresh"):
            return self.timeview.refresh(pd.Timestamp(inference_at))

    def minute_record(self) -> dict[str, int]:
        """What the replay loaded of its minute sources. Only what it loaded:
        a source's size covers every slot of the span, and a replay stopped
        early (a revealed-span validate, whose record the session reads)
        must not report the days past its end."""

        sources = self.minute_sources
        return {
            "minute_row_groups_loaded": sum(source.loaded_groups for source in sources),
            "minute_rows_loaded": sum(source.loaded_rows for source in sources),
            "minute_max_loaded_partition_rows": max(
                (source.max_loaded_partition_rows for source in sources), default=0
            ),
        }


def _slot_anchor(manifest: Mapping[str, object]) -> datetime:
    anchor = _optional_cn_datetime(manifest.get("available_from"))
    if anchor is None:
        raise RuntimeError("replay slot manifest has no available_from anchor")
    return anchor


def _successor(manifest: Mapping[str, object]) -> tuple[str, datetime]:
    """The first day and the anchor of the slot that continues this one."""

    last_day = datetime.strptime(str(manifest.get("period_end")), "%Y%m%d").replace(tzinfo=CN_TZ)
    return (last_day + timedelta(days=1)).strftime("%Y%m%d"), last_day.replace(
        hour=23, minute=59, second=59
    )


def _require_continuous_slots(
    replay_dirs: Sequence[Path], manifests: Sequence[Mapping[str, object]]
) -> None:
    """Refuse a span whose slots do not read what one long slot would.

    A slot holds the daily rows of its calendar days and the rows that became
    available after its anchor and by the end of its last day. Consecutive
    slots partition those rows only when each starts the day after the previous
    one ends and is anchored at 23:59:59 of that day: a gap would drop rows and
    an overlap would publish them twice. A screened universe is fixed at each
    slot's own anchor, so a name the book holds could vanish from a later slot;
    a span refuses it.
    """

    for index in range(1, len(manifests)):
        previous, current = manifests[index - 1], manifests[index]
        start, anchor = _successor(previous)
        if (
            str(current.get("period_start")) != start
            or _optional_cn_datetime(current.get("available_from")) != anchor
        ):
            raise ValueError(
                f"replay slot {replay_dirs[index].name} does not continue "
                f"{replay_dirs[index - 1].name}: it must start on {start} and be "
                f"anchored at {anchor.isoformat()}"
            )
    if len(manifests) > 1 and any(_universe_screened(manifest) for manifest in manifests):
        raise ValueError(
            "a replay span needs an unscreened universe: each slot screens at its own anchor"
        )


def _preceding_bars(first_dir: Path, first: Mapping[str, object]) -> pd.DataFrame | None:
    """The bars of the last trading days before a span (``style.warmup_bars``),
    from the slot its first slot continues, or None where none is held.

    The factor legs sort on values through the previous trading day, the
    turnover leg on a twenty-day mean, so without these days a span's legs
    have no value on its first days. Every phase view is a hardlink of the
    cache's unphased store beside the phase directories
    (``ResearchPITSnapshotProvider._replay_source``), which therefore holds
    every slot the cache has built or been seeded with, whatever phase read
    it: the forward replay's first slot continues the last validation year's.
    The slot taken (the longest, if several) is one the first slot continues
    as ``_require_continuous_slots`` requires of a span's slots, so its rows
    are the ones a longer span reads. A span opening on the first slot the
    cache holds finds none. The bars reach the factor legs alone: the Broker
    and ``context.bars`` read the span's own.
    """

    start, anchor = str(first.get("period_start")), _slot_anchor(first)
    preceding = min(
        (
            path
            # A slot this one continues ends on the day of its anchor.
            for path in first_dir.parent.parent.glob(f"*_{anchor:%Y%m%d}_*")
            if path.is_dir()
            and not path.name.startswith(".")
            and _successor(load_snapshot_manifest(path)) == (start, anchor)
        ),
        default=None,
    )
    if preceding is None:
        return None
    return warmup_bars(pd.read_parquet(preceding / "daily.parquet"))


def _universe_screened(manifest: Mapping[str, object]) -> bool:
    domains = manifest.get("domains")
    screen = domains.get("universe_screen") if isinstance(domains, Mapping) else None
    return isinstance(screen, Mapping) and bool(screen.get("active"))


def _slot_universe(snapshot_dir: Path, replay_manifest: Mapping[str, object]) -> Path:
    """The as-of universe vintage a CONTINUING slot runs on.

    Every slot is prepared beside the decision view of its own anchor
    (``prepare``), and that view's ``universe.parquet`` is the names, ST flags,
    industry membership and listed set in force at the anchor -- the latest
    vintage no decision inside the slot could fail to know. A slot whose
    decision view is missing must fail here: silently keeping the previous
    slot's vintage is how a four-year replay ended up judging 2025 on 2021
    names. The span's first slot is not resolved this way: its vintage is the
    base snapshot the view is built on.
    """

    anchor = _slot_anchor(replay_manifest)
    path = Path(snapshot_dir).resolve().parent / _decision_key(anchor) / "universe.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"replay slot anchored at {anchor.isoformat()} has no decision-view universe: {path}"
        )
    return path


def _bind_span_stashes(
    *,
    snapshot_dir: Path,
    replay_dirs: Sequence[Path],
    replay_manifests: Sequence[dict[str, object]],
    schedule: StrategySchedule,
    phase: str,
    generation_id: str,
    decision_manifest: dict[str, object],
    window_start: str = "",
) -> tuple[_SpanSlot, ...]:
    """Bind every slot's as-of stash; a later slot's parts depend on the slots before it."""

    return tuple(
        _SpanSlot(
            replay_dir,
            manifest,
            _bind_asof_stash_contract(
                snapshot_dir=snapshot_dir,
                replay_dir=replay_dir,
                schedule=schedule,
                phase=phase,
                generation_id=generation_id,
                decision_manifest=decision_manifest,
                replay_manifest=manifest,
                preceding_replay_slots=tuple(path.name for path in replay_dirs[:index]),
                window_start=window_start,
            ),
            snapshot_dir / "universe.parquet"
            if index == 0
            else _slot_universe(snapshot_dir, manifest),
        )
        for index, (replay_dir, manifest) in enumerate(
            zip(replay_dirs, replay_manifests, strict=True)
        )
    )


def span_daily(replay_dirs: Sequence[Path], start: str, end: str) -> pd.DataFrame:
    """The bars of ``start..end`` across a span, read from each slot's ``daily.parquet``.

    The Broker and ``context.bars`` need the whole span's bars from the first
    day; only this file is read for that, so no other slot is decoded early.
    """

    frames: list[pd.DataFrame] = []
    for replay_dir in replay_dirs:
        path = replay_dir / "daily.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"replay slot has no daily.parquet: {replay_dir}")
        frames.append(pd.read_parquet(path))
    daily = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
    days = _trade_date_keys(daily)
    return daily[(days >= yyyymmdd(start)) & (days <= yyyymmdd(end))].copy()


def _span_corporate_actions(
    replay_dirs: Sequence[Path], manifests: Sequence[Mapping[str, object]]
) -> pd.DataFrame:
    tables = [
        load_slot_corporate_actions(replay_dir, manifest)
        for replay_dir, manifest in zip(replay_dirs, manifests, strict=True)
    ]
    filled = [table for table in tables if not table.empty]
    if len(filled) <= 1:
        return filled[0] if filled else tables[0]
    return pd.concat(filled, ignore_index=True)


# The random baseline's seed, one for every replay. The draws a random baseline
# makes are a function of this seed and of what was replayed: the book's own
# trade skeleton (entry, exit and money per round trip), the matching pool (the
# benchmark's membership, what a trip's money can buy) and the slot's bars.
# Nothing naming the experiment, the revision, the session or the span enters,
# so identical trades over one window meet the identical names -- paired
# experiments and lineage follow-ups read the same number -- and neither a
# resubmission nor a byte change that leaves the trades alone can re-roll it.
# This makes a book's random baseline noise reproducible, not smaller. It does
# not make replays of different lengths agree: a round trip still open at a
# replay's end has no exit date, so its pool skips the exit-day filter
# (``null_control._candidate_pool``) and nearly always draws another name than
# the same trip closed in a longer replay, and a lot sold in parts only later
# becomes trips of other sizes. A test step can therefore read another active
# return in a longer replay, on every day from the entry of the earliest such
# trip, not only on the last step (2026-11-21 TabM arm: 0.04-0.14 of a
# quarter's residual IR, 2-4 % of its threshold). Thresholds depend on the
# day count alone and each recorded step is frozen from its own replay, so
# neither moves.
BASELINE_SEED = null_control_seed("replay", "panel")


# The date columns an as-of domain is read by, in the order a range is stated.
_ASOF_DATE_COLUMNS = ("trade_date", "available_at")


def asof_date_ranges(asof_dir: Path) -> dict[str, dict[str, object]]:
    """Per as-of domain: its rows and the first and last value of each date
    column it carries (``trade_date`` and/or ``available_at``), over every
    part the view holds now.

    Read from the parts' row-group statistics, falling back to the column
    itself where a part wrote none; a domain without either column (the
    universe) reports its rows alone.
    """

    ranges: dict[str, dict[str, object]] = {}
    if not asof_dir.is_dir():
        return ranges
    for domain in sorted(item for item in asof_dir.iterdir() if item.is_dir()):
        rows = 0
        bounds: dict[str, list[str]] = {}
        for part in sorted(domain.glob("*.parquet")):
            parquet = pq.ParquetFile(part)
            metadata = parquet.metadata
            rows += metadata.num_rows
            names = parquet.schema_arrow.names
            for column in (name for name in _ASOF_DATE_COLUMNS if name in names):
                index = names.index(column)
                values: list[str] = []
                for group in range(metadata.num_row_groups):
                    if metadata.row_group(group).num_rows == 0:
                        continue
                    statistics = metadata.row_group(group).column(index).statistics
                    if statistics is None or not statistics.has_min_max:
                        values = [
                            str(value)
                            for value in pq.read_table(part, columns=[column])
                            .column(0)
                            .drop_null()
                            .to_pylist()
                        ]
                        break
                    values.extend((str(statistics.min), str(statistics.max)))
                if values:
                    seen = bounds.setdefault(column, [])
                    seen.extend((min(values), max(values)))
        ranges[domain.name] = {
            "rows": rows,
            **{column: [min(seen), max(seen)] for column, seen in bounds.items()},
        }
    return ranges


def _trade_date_keys(frame: pd.DataFrame) -> pd.Series:
    """``YYYYMMDD`` of every row's ``trade_date``, parsed once per distinct value."""

    column = frame["trade_date"]
    return column.map({value: yyyymmdd(value) for value in column.unique()})


@dataclass(frozen=True)
class StepCheckpoint:
    """End-of-step ``(DailyBroker, state_dir)`` checkpoint enabling $O(K)$
    incremental walk-forward replay across consecutive test horizons on an
    unchanged candidate."""

    span_start: str
    span_end: str
    last_trade_date: str
    last_fit_date: str | None
    cash: float
    current_day: str | None
    positions: Mapping[str, Position]
    lots: dict[str, list[dict[str, object]]]
    pending_orders: tuple[StrategyOrder, ...]
    equity_curve: tuple[dict[str, object], ...]
    executions: tuple[dict[str, object], ...]
    corporate_actions: tuple[dict[str, object], ...]
    inference_dates: tuple[str, ...]
    state_snapshot_dir: Path


def _open_writable_tree(root: Path) -> None:
    for directory, _dirnames, filenames in os.walk(root):
        Path(directory).chmod(0o777)
        for name in filenames:
            (Path(directory) / name).chmod(0o666)


def _is_immutable_const_expr(node: ast.AST | None, const_names: set[str]) -> bool:
    """True when ``node`` is provably a side-effect-free immutable constant expression."""

    if node is None or isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Name):
        return node.id in const_names or node.id in {"True", "False", "None"}
    if isinstance(node, ast.Tuple):
        return all(_is_immutable_const_expr(elt, const_names) for elt in node.elts)
    if isinstance(node, ast.UnaryOp):
        return _is_immutable_const_expr(node.operand, const_names)
    if isinstance(node, ast.BinOp):
        return _is_immutable_const_expr(node.left, const_names) and _is_immutable_const_expr(
            node.right, const_names
        )
    return False


def _root_name(node: ast.AST) -> str | None:
    cur = node
    while isinstance(cur, (ast.Attribute, ast.Subscript)):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


def _target_names(node: ast.AST) -> list[str] | None:
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Tuple):
        names: list[str] = []
        for elt in node.elts:
            sub = _target_names(elt)
            if sub is None:
                return None
            names.extend(sub)
        return names
    return None


def _supports_stateless_worker_restart(strategy_path: Path) -> bool:
    """Strict immutable top-level AST whitelist: True iff every module in
    ``strategy_path.parent`` contains only imports, module docstrings,
    immutable top-level constant bindings, and undecorated functions with
    immutable defaults that do not mutate module/function attributes (so
    restarting a worker from a saved ``state_dir`` is provably equivalent to
    one continuous worker)."""

    package_dir = strategy_path.parent
    for py_file in package_dir.rglob("*.py"):
        if any(part.startswith(".") or part == "__pycache__" for part in py_file.relative_to(package_dir).parts):
            continue
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        except (OSError, SyntaxError, UnicodeDecodeError):
            return False
        if any(isinstance(node, ast.Global) for node in ast.walk(tree)):
            return False
        if any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"setattr", "delattr", "globals"}
            for node in ast.walk(tree)
        ):
            return False

        top_names: set[str] = set()
        const_names: set[str] = set()
        functions: list[ast.FunctionDef] = []

        for stmt in tree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for alias in stmt.names:
                    top_names.add(alias.asname or alias.name.split(".", 1)[0])
            elif isinstance(stmt, ast.Pass):
                continue
            elif isinstance(stmt, ast.Expr):
                if not isinstance(stmt.value, ast.Constant):
                    return False
            elif isinstance(stmt, ast.Assign):
                if not _is_immutable_const_expr(stmt.value, const_names):
                    return False
                for target in stmt.targets:
                    bound = _target_names(target)
                    if bound is None:
                        return False
                    const_names.update(bound)
                    top_names.update(bound)
            elif isinstance(stmt, ast.AnnAssign):
                if not isinstance(stmt.target, ast.Name):
                    return False
                if not _is_immutable_const_expr(stmt.value, const_names):
                    return False
                const_names.add(stmt.target.id)
                top_names.add(stmt.target.id)
            elif isinstance(stmt, ast.FunctionDef):
                if stmt.decorator_list:
                    return False
                defaults = [*stmt.args.defaults, *stmt.args.kw_defaults]
                if not all(_is_immutable_const_expr(d, const_names) for d in defaults):
                    return False
                top_names.add(stmt.name)
                functions.append(stmt)
            else:
                return False

        # Reject attribute/subscript mutations targeting top-level modules, constants, or functions.
        for fn in functions:
            local_params = {
                arg.arg
                for arg in (
                    *fn.args.posonlyargs,
                    *fn.args.args,
                    *fn.args.kwonlyargs,
                    *([fn.args.vararg] if fn.args.vararg else []),
                    *([fn.args.kwarg] if fn.args.kwarg else []),
                )
            }
            protected = top_names - local_params
            for node in ast.walk(fn):
                targets: list[ast.AST] = []
                if isinstance(node, ast.Assign):
                    targets.extend(node.targets)
                elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                    targets.append(node.target)
                elif isinstance(node, ast.Delete):
                    targets.extend(node.targets)
                for target in targets:
                    if isinstance(target, (ast.Attribute, ast.Subscript)):
                        root = _root_name(target)
                        if root in protected:
                            return False
    return True


def _run_checkpointable_replay(
    config: StrategyExperimentConfig,
    *,
    daily: pd.DataFrame,
    corporate_actions: pd.DataFrame | None,
    delistings: DelistingTable | None,
    context_data: Callable[[datetime], StrategyDataView],
    execution_price: ExecutionPriceProvider | None,
    executor_factory: Callable[[StrategyExperimentConfig], object],
    state_dir: Path,
    span_start: str,
    span_end: str,
    checkpoint_in: StepCheckpoint | None,
    checkpoint_out_dir: Path | None,
) -> tuple[ReplayResult, StepCheckpoint | None]:
    """Run ``DailyReplayEngine`` from scratch or from ``checkpoint_in``,
    optionally saving an end-of-window ``StepCheckpoint`` into
    ``checkpoint_out_dir`` before ``state_dir`` is discarded."""

    timer = PhaseTimer()
    with timer.phase("market_build"):
        market = DailyMarketData(daily, corporate_actions, delistings)
    trade_dates = market.trade_dates
    use_ckpt = (
        checkpoint_in is not None
        and checkpoint_in.span_start == span_start
        and checkpoint_in.span_end == span_end
        and checkpoint_in.state_snapshot_dir.is_dir()
        and bool(trade_dates)
        and checkpoint_in.last_trade_date in trade_dates
        and _supports_stateless_worker_restart(config.strategy_path)
    )

    if use_ckpt:
        assert checkpoint_in is not None
        cut_idx = trade_dates.index(checkpoint_in.last_trade_date) + 1
        prior_days = trade_dates[:cut_idx]
        remaining_days = trade_dates[cut_idx:]
        for child in checkpoint_in.state_snapshot_dir.iterdir():
            dest = state_dir / child.name
            if child.is_dir():
                shutil.copytree(child, dest)
            else:
                shutil.copy2(child, dest)
        _open_writable_tree(state_dir)

        # Fast-forward Timeview hardlinks across prior decision dates without starting an executor.
        prev_d: str | None = None
        for d in prior_days:
            if config.schedule.is_due(d, prev_d):
                with timer.phase("data_view"):
                    context_data(config.schedule.at(d))
            prev_d = d

        broker = DailyBroker(config.broker_profile)
        broker.cash = float(checkpoint_in.cash)
        broker.positions = {
            sym: replace(pos) for sym, pos in checkpoint_in.positions.items()
        }
        broker.restore_lots(checkpoint_in.lots)
        broker._current_day = checkpoint_in.current_day
    else:
        remaining_days = trade_dates
        broker = DailyBroker(config.broker_profile)

    executor = executor_factory(config)
    engine = DailyReplayEngine(
        schedule=config.schedule,
        strategy=executor,  # type: ignore[arg-type]
        broker=broker,
        context_data=context_data,
        execution_price=execution_price,
        timer=timer,
    )
    if use_ckpt:
        assert checkpoint_in is not None
        engine._last_fit_date = checkpoint_in.last_fit_date
        engine.inbox._orders = list(checkpoint_in.pending_orders)
        equity_curve = list(checkpoint_in.equity_curve)
        inference_dates = list(checkpoint_in.inference_dates)
        previous_trade_date: str | None = checkpoint_in.last_trade_date
    else:
        equity_curve = []
        inference_dates = []
        previous_trade_date = None

    initial_equity = broker.profile.initial_cash
    started = perf_counter()
    try:
        try:
            for trade_date in remaining_days:
                day_end = datetime.combine(
                    date.fromisoformat(trade_date), time.max, tzinfo=CN_TZ
                )
                inference_at = engine.schedule.at(trade_date)
                bars = market.bars_for_day(trade_date)
                due = engine.schedule.is_due(trade_date, previous_trade_date)
                with engine.timer.phase("broker"):
                    engine.broker.open_day(
                        trade_date,
                        bars,
                        distributions=market.distributions_for_day(trade_date),
                        delistings=market.delistings,
                    )
                    engine._match_due(inference_at, market)
                if due:
                    engine._infer(market, trade_date, inference_at)
                    inference_dates.append(inference_at.isoformat())
                with engine.timer.phase("broker"):
                    engine._match_due(day_end, market)
                    engine.broker.mark(bars)
                    cash, positions = engine.broker.account_snapshot()
                    equity = engine.broker.equity()
                equity_curve.append(
                    {
                        "trade_date": trade_date,
                        "initial_equity": initial_equity,
                        "equity": equity,
                        "cash": cash,
                        "positions": dict(positions),
                    }
                )
                previous_trade_date = trade_date
        finally:
            executor.close()  # type: ignore[attr-defined]
    except BaseException as exc:
        attach_strategy_resources(exc, executor)  # type: ignore[arg-type]
        raise

    prior_execs = checkpoint_in.executions if use_ckpt and checkpoint_in is not None else ()
    prior_actions = (
        checkpoint_in.corporate_actions if use_ckpt and checkpoint_in is not None else ()
    )
    replay = ReplayResult(
        equity_curve=tuple(equity_curve),
        executions=(*prior_execs, *(ex.to_record() for ex in broker.executions)),
        corporate_actions=(
            *prior_actions,
            *(act.to_record() for act in broker.corporate_actions),
        ),
        inference_dates=tuple(inference_dates),
        pending_orders=engine.inbox.records(),
        wall_seconds=perf_counter() - started,
        phase_seconds=engine.timer.to_record(),
        resources=strategy_resource_usage(executor),  # type: ignore[arg-type]
    )

    out_ckpt: StepCheckpoint | None = None
    if checkpoint_out_dir is not None and trade_dates:
        try:
            checkpoint_out_dir.parent.mkdir(parents=True, exist_ok=True)
            if checkpoint_out_dir.exists():
                discard_strategy_state(checkpoint_out_dir, config.sandbox.spec)
            shutil.copytree(state_dir, checkpoint_out_dir)
            _open_writable_tree(checkpoint_out_dir)
            out_ckpt = StepCheckpoint(
                span_start=span_start,
                span_end=span_end,
                last_trade_date=trade_dates[-1],
                last_fit_date=engine._last_fit_date,
                cash=float(broker.cash),
                current_day=broker._current_day,
                positions={sym: replace(pos) for sym, pos in broker.positions.items()},
                lots=broker.lot_records(),
                pending_orders=tuple(engine.inbox._orders),
                equity_curve=replay.equity_curve,
                executions=replay.executions,
                corporate_actions=replay.corporate_actions,
                inference_dates=replay.inference_dates,
                state_snapshot_dir=checkpoint_out_dir,
            )
        except OSError:
            if checkpoint_out_dir.exists():
                shutil.rmtree(checkpoint_out_dir, ignore_errors=True)
            out_ckpt = None

    return replay, out_ckpt


class PITDailyEvaluationBackend:
    """Evaluate one daily strategy only against its supplied PIT bundle."""

    supports_step_checkpoints = True

    def __init__(
        self,
        results_root: str | Path,
        *,
        execution_mode: str,
        sandbox: SandboxConfig | None = None,
        max_intraday_row_group_rows: int = 2_000_000,
        benchmark_index: str,
        delistings: DelistingTable | None = None,
    ) -> None:
        """``delistings`` is the pinned release's delisting table, for every
        replay and random baseline of a profile with the delisting rules
        (``broker.BrokerProfile``); None serves only profiles without them."""

        if execution_mode not in {"sandbox", "trusted"}:
            raise ValueError("execution_mode must be sandbox or trusted")
        self.results_root = Path(results_root).resolve()
        self.execution_mode = execution_mode
        # The experiment's benchmark, for every replay this backend runs: the series
        # the attribution and the verdict regress on, and the membership the
        # random baseline draws replacements from. Refused here if the lake
        # does not carry it, so a wrong code cannot reach a replay.
        benchmark_index_label(benchmark_index)
        self.benchmark_index = benchmark_index
        self.sandbox = sandbox or SandboxConfig()
        self.max_intraday_row_group_rows = int(max_intraday_row_group_rows)
        self.delistings = delistings

    def evaluate(
        self,
        request: EvaluationRequest,
        *,
        max_days: int | None = None,
        start_day: str | None = None,
        end_day: str | None = None,
        checkpoint_in: StepCheckpoint | None = None,
        checkpoint_out_dir: Path | None = None,
        checkpoint_out: list[StepCheckpoint] | None = None,
    ) -> EvaluationResult:
        """Replay one revision over its slot, or over a span of slots.

        ``request.continuation`` names the replay slots that follow
        ``request.snapshot.replay_ref``. The whole span is one book: one
        Broker, one strategy process with one ``state_dir`` and fit schedule,
        and one as-of tree run from ``request.start`` (the first slot's start)
        to ``request.end`` (the last slot's end), and a slot is opened only
        once the replay reaches it.

        ``start_day``, ``max_days`` and ``end_day`` truncate the replay to a
        window inside the span (``calendar.replay_window``) AFTER the slot
        identity check. The first two are the unofficial smoke run's: it gets
        the real as-of view, ABI and executor without being able to pass off a
        short window as a full Validation (the caller decides what the result
        is allowed to become; see ``SmokeBacktestTool``), and draws no
        random baseline. ``end_day`` is a test's: the window opens on the
        span's first day, so it writes the span's own as-of parts and is
        graded against its matched random baseline like any Validation, and stops at the
        test horizon. A window that opens late still reads the same rolling as-of
        view the whole span would have built by then: the view rolls every
        slot up to the first decision it is asked for.
        """
        started_at = utc_now("auto")
        timer = PhaseTimer()
        strategy_path = checked_strategy(request, max_days)
        snapshot_dir = Path(request.snapshot.decision_ref).resolve(strict=True)
        replay_dirs = tuple(
            Path(ref).resolve(strict=True)
            for ref in (request.snapshot.replay_ref, *request.continuation)
        )
        decision_manifest, replay_manifests = self._validate_bundle(
            request, snapshot_dir, replay_dirs
        )
        _require_read_only_tree(snapshot_dir)
        slots = _bind_span_stashes(
            snapshot_dir=snapshot_dir,
            replay_dirs=replay_dirs,
            replay_manifests=replay_manifests,
            schedule=request.schedule,
            phase=request.mode,
            generation_id=request.snapshot.generation_id,
            decision_manifest=decision_manifest,
        )

        result_id = f"{request.mode}_{uuid.uuid4().hex}"
        result_dir = self.results_root / result_id
        result_dir.mkdir(parents=True, exist_ok=False)
        asof_dir = result_dir / "asof"
        # The strategy's working store, fresh and empty for every replay: fit
        # and generate_orders rebuild it from PIT data in validation and
        # forward replays alike, and nothing from an earlier run or the
        # revision can reach it. World-writable so the sandbox's non-root
        # workers can create files in it.
        state_dir = result_dir / "state"
        state_dir.mkdir()
        state_dir.chmod(0o777)
        models_dir = _revision_models_dir(request.revision.models_path)
        keep_result_dir = False
        with timer.phase("replay_frames"):
            daily = span_daily(replay_dirs, request.start, request.end)
            # Read by the factor legs alone (style.replay_style_analysis).
            warmup = _preceding_bars(replay_dirs[0], replay_manifests[0])
            # Broker-side ex-date truth only: it is not a Timeview domain and
            # never reaches the strategy.
            corporate_actions = _span_corporate_actions(replay_dirs, replay_manifests)
            replay_start = yyyymmdd(request.start)
            replay_end = yyyymmdd(request.end)
            span_days = sorted(set(_trade_date_keys(daily)))
            trade_days = span_days
            if max_days is not None or start_day is not None or end_day is not None:
                trade_days = replay_window(
                    span_days, start=start_day, max_days=max_days, end=end_day
                )
                keys = _trade_date_keys(daily)
                if trade_days and trade_days[0] != span_days[0]:
                    # A window opening inside the span: the legs' days before
                    # it are the span's own.
                    inside = daily[keys < trade_days[0]]
                    warmup = warmup_bars(
                        inside if warmup is None else pd.concat([warmup, inside], ignore_index=True)
                    )
                daily = daily[keys.isin(set(trade_days))].copy()
                # A truncated replay must not claim it covered the whole span.
                if trade_days:
                    replay_start, replay_end = trade_days[0], trade_days[-1]
                # The stash names a part by its position in the part stream a
                # replay of the whole span writes, so only a replay opening on
                # the span's first day writes that stream. One opening later
                # publishes every row accumulated before it as a single first
                # part, under names the span means for other slices, so it
                # binds a stash of its own, keyed by the day it opens on: the
                # span's stash keeps holding exactly the span's parts, while a
                # probe repeated on that window hardlinks the four years of
                # accumulated rows instead of decoding and encoding them again.
                # A window truncated only at the end still writes the span's
                # own prefix and keeps the span's stash.
                if trade_days and trade_days[0] != span_days[0]:
                    slots = _bind_span_stashes(
                        snapshot_dir=snapshot_dir,
                        replay_dirs=replay_dirs,
                        replay_manifests=replay_manifests,
                        schedule=request.schedule,
                        phase=request.mode,
                        generation_id=request.snapshot.generation_id,
                        decision_manifest=decision_manifest,
                        window_start=trade_days[0],
                    )
        if daily.empty:
            raise ValueError(f"PIT daily replay is empty for {request.start}..{request.end}")

        span = _ReplaySpanView(
            host_dir=asof_dir,
            snapshot_dir=snapshot_dir,
            slots=slots,
            open_slot=lambda slot: _open_replay_rows(slot.replay_dir),
            max_intraday_row_group_rows=self.max_intraday_row_group_rows,
            timer=timer,
        )
        # Only an in-process (trusted) strategy needs the chmod gate between
        # refreshes. The sandbox mounts the view read-only, and the gate's
        # per-day walk of the growing tree cost up to minutes per full-span
        # leg; there the view is locked once, after the replay.
        trusted = self.execution_mode == "trusted"
        lock = _AsOfReadOnlyView(asof_dir)
        if trusted:
            lock.lock()
        refreshed: set[str] = set()

        def context_data(inference_at: datetime) -> StrategyDataView:
            key = inference_at.isoformat()
            if key in refreshed:
                raise RuntimeError(f"Timeview refresh was requested twice for one daily inference: {key}")
            refreshed.add(key)
            if not trusted:
                path, version = span.refresh(inference_at)
                return StrategyDataView(str(snapshot_dir), path, version)
            # Sub-phases of data_view: the as-of build dominated replay wall on
            # real runs, and "which of the three" is the whole diagnosis. A
            # later slot's opening lands in replay_frames, inside data_view.
            with timer.phase("asof_unlock"):
                lock.unlock_directories()
            try:
                path, version = span.refresh(inference_at)
            finally:
                with timer.phase("asof_lock"):
                    lock.lock()
            return StrategyDataView(str(snapshot_dir), path, version)

        config = StrategyExperimentConfig(
            strategy_path=strategy_path,
            schedule=request.schedule,
            broker_profile=request.broker_profile,
            execution_mode=self.execution_mode,  # type: ignore[arg-type]
            sandbox=self.sandbox.on_devices(request.gpu_devices),
        )
        def executor_factory(cfg):
            # Container start is a one-off cost the per-day phases would
            # otherwise hide inside the first strategy call.
            with timer.phase("executor_start"):
                if self.execution_mode == "sandbox":
                    return DockerStrategyExecutor(
                        cfg.strategy_path,
                        cfg.sandbox,
                        snapshot_dir=snapshot_dir,
                        asof_dir=asof_dir,
                        models_dir=models_dir,
                        state_dir=state_dir,
                    )
                return TrustedStrategyExecutor.from_path(
                    cfg.strategy_path, state_dir=state_dir, models_dir=models_dir
                )

        try:
            try:
                if checkpoint_in is not None or checkpoint_out_dir is not None:
                    replay, saved_ckpt = _run_checkpointable_replay(
                        config,
                        daily=daily,
                        corporate_actions=corporate_actions,
                        delistings=self.delistings,
                        context_data=context_data,
                        execution_price=span.execution_price,
                        executor_factory=executor_factory,
                        state_dir=state_dir,
                        span_start=yyyymmdd(request.start),
                        span_end=yyyymmdd(request.end),
                        checkpoint_in=checkpoint_in if start_day is None and max_days is None else None,
                        checkpoint_out_dir=(
                            checkpoint_out_dir if start_day is None and max_days is None else None
                        ),
                    )
                    if saved_ckpt is not None and checkpoint_out is not None:
                        checkpoint_out.append(saved_ckpt)
                else:
                    replay = DailyStrategyPipeline(
                        config,
                        context_data=context_data,
                        execution_price=span.execution_price,
                        executor_factory=executor_factory,
                    ).run(daily, corporate_actions=corporate_actions, delistings=self.delistings)
                record = replay.to_record(
                    start=replay_start,
                    end=replay_end,
                    year_windows=request.year_windows,
                )
            finally:
                lock.lock()
                # The row groups this replay decoded are freed; hand their
                # pages back to the OS instead of keeping them in the pool.
                pa.default_memory_pool().release_unused()
            record["pit"] = {
                "snapshot_id": request.snapshot.snapshot_id,
                "generation_id": request.snapshot.generation_id,
                # Slot NAMES, never host paths: this record is copied verbatim
                # into the Agent-readable Step attachment, and the decision
                # anchor and replay window are already known to the session.
                "decision_slot": snapshot_dir.name,
                "replay_slots": [path.name for path in replay_dirs],
                "refresh_calls": len(refreshed),
                **span.minute_record(),
                # The layout a strategy actually reads: every domain is a
                # DIRECTORY of parquet parts under asof_dir, never a flat
                # <domain>.parquet like the frozen decision snapshot.
                "asof_domains": sorted(
                    item.name for item in asof_dir.iterdir() if item.is_dir()
                )
                if asof_dir.is_dir()
                else [],
                # A smoke run also says how far back each domain reaches by
                # its last day, which a session otherwise learns by trial.
                **(
                    {"asof_date_ranges": asof_date_ranges(asof_dir)}
                    if max_days is not None or start_day is not None
                    else {}
                ),
            }
            # The random baseline the verdict grades this replay against, drawn
            # from its completed executions once it is over: every draw runs
            # through a Broker of its own, so nothing here reaches the record
            # above. A smoke run is not a Validation and gets none; a test's
            # window, cut only at the test horizon, is graded like any other.
            baselines = None
            if max_days is None and start_day is None:
                baseline_failure: Exception | None = None
                with timer.phase("random_baselines"):
                    try:
                        baselines = run_null_control(
                            replay,
                            daily,
                            slot_benchmark(replay_dirs, benchmark_index=self.benchmark_index),
                            request.broker_profile,
                            request.schedule,
                            seed=BASELINE_SEED,
                            corporate_actions=corporate_actions,
                            membership=slot_membership(
                                (snapshot_dir, *replay_dirs),
                                benchmark_index=self.benchmark_index,
                            ),
                            baselines=True,
                            execution_price=span.execution_price,
                            delistings=self.delistings,
                        )
                    except Exception as exc:  # noqa: BLE001 - every random baseline failure is the host's
                        baseline_failure = exc
                if baseline_failure is not None:
                    # Raised outside the handler so it carries no context
                    # either: see RandomBaselineError.
                    raise RandomBaselineError(
                        "the random baseline failed after the candidate's own replay "
                        "finished; the candidate was not measured against it: "
                        f"{type(baseline_failure).__name__}: {baseline_failure}"
                    )
            with timer.phase("style_analysis"):
                style = replay_style_analysis(
                    replay,
                    daily,
                    replay_dir=replay_dirs,
                    # The vintage each slot's view published, from its first day.
                    universes=[
                        (str(slot.manifest["period_start"]), slot.universe_file)
                        for slot in slots
                    ],
                    mode=request.mode,
                    baselines=baselines,
                    benchmark_index=self.benchmark_index,
                    permitted_boards=request.broker_profile.permitted_boards,
                    warmup=warmup,
                    constituent_slots=(snapshot_dir, *replay_dirs),
                )
            summary = finished_summary(
                record, style, request, started_at=started_at, timer=timer
            )
            target = result_dir / "result.json"
            # The host-only slot list goes first: a completed record never
            # exists without it, so a null control of this result can always
            # find what to replay through.
            write_json_atomic(
                result_dir / REPLAY_SLOTS_SIDECAR,
                {
                    "decision_slot": str(snapshot_dir),
                    "replay_slots": [str(path) for path in replay_dirs],
                },
            )
            write_json_atomic(target, record)
            write_style_rollup(result_dir, style)
            keep_result_dir = True
            return EvaluationResult(dict(summary), str(target))
        finally:
            _discard_ephemeral_asof(asof_dir)
            discard_strategy_state(state_dir, self.sandbox.spec)
            if not keep_result_dir:
                shutil.rmtree(result_dir, ignore_errors=True)

    def verify_determinism(
        self,
        request: EvaluationRequest,
        recorded_result_ref: str | Path,
        *,
        max_probe_days: int = 25,
    ) -> tuple[bool, str]:
        """Fast repeat-consistency check against ``recorded_result_ref``.

        Replays enough leading trading days of ``request`` to cover at least
        two decision invocations (up to ``max_probe_days`` trading days, with
        no random-baseline draws) and checks exact bit-for-bit equality of the
        resulting ``equity_curve`` against the recorded prefix."""

        result_json = _result_json(recorded_result_ref)
        recorded = read_json_object(result_json)
        curve = list(recorded.get("equity_curve") or ())
        if not curve:
            return True, ""
        dates = [str(row["trade_date"]) for row in curve]
        inferences = [str(stamp)[:10].replace("-", "") for stamp in (recorded.get("inference_dates") or ())]
        if len(inferences) >= 2 and inferences[1] in dates:
            probe_days = min(len(dates), max(3, dates.index(inferences[1]) + 2), max_probe_days)
        else:
            probe_days = min(len(dates), 3, max_probe_days)
        if probe_days < 1:
            return True, ""
        probe_eval = self.evaluate(request, max_days=probe_days)
        probe_dir = Path(probe_eval.result_ref).parent
        try:
            probe_record = read_json_object(probe_eval.result_ref)
            probe_curve = list(probe_record.get("equity_curve") or ())
            if len(probe_curve) != probe_days:
                return (
                    False,
                    f"repeat probe replayed {len(probe_curve)} day(s), expected {probe_days}",
                )
            for idx, (orig, now) in enumerate(
                zip(curve[:probe_days], probe_curve, strict=True)
            ):
                if (
                    orig.get("trade_date") != now.get("trade_date")
                    or orig.get("equity") != now.get("equity")
                    or orig.get("cash") != now.get("cash")
                    or orig.get("positions") != now.get("positions")
                ):
                    return (
                        False,
                        f"repeat probe diverged on day {idx + 1} ({orig.get('trade_date')})",
                    )
            return True, ""
        finally:
            shutil.rmtree(probe_dir, ignore_errors=True)

    def require_prebuilt_asof_state(self, request: EvaluationRequest) -> None:
        """Refuse a replay whose first slot has no prebuilt as-of state.

        A test replays the validation span from its first day, so the span
        opens on the stash the seed prebuilt for that slot and decision view
        (``pit_views_seed.plan_seed`` plans one per research-years choice,
        ``prebuild_asof_stash`` writes it). A seed without it would encode the
        slot's parts inside the session instead; the missing state is named
        (``RuntimeError``) so the seed can be rebuilt for this experiment's
        ``research_years``.
        """

        snapshot_dir = Path(request.snapshot.decision_ref).resolve(strict=True)
        replay_dir = Path(request.snapshot.replay_ref).resolve(strict=True)
        stash_dir = _asof_stash_dir(snapshot_dir, replay_dir, request.schedule, request.mode)
        if not (stash_dir / _STASH_PREBUILD_RECORD).is_file():
            raise RuntimeError(
                f"the prebuilt view cache carries no prebuilt as-of state for decision view "
                f"{snapshot_dir.name} and replay slot {replay_dir.name} (schedule "
                f"{request.schedule.to_record()}); rebuild the seed with this experiment's "
                "research_years among its prebuilt as-of states (scripts/data/prebuild_pit_views_seed.py)"
            )

    def null_control(
        self,
        result_path: str | Path,
        *,
        start: str,
        end: str,
        profile: BrokerProfile,
        schedule: StrategySchedule,
        seed: int,
        step: tuple[str, str] | None = None,
        k: int = BASELINE_DRAWS,
    ) -> dict[str, object]:
        """Random-portfolio null control for one completed evaluation.

        Replays ``k`` random-name copies of the result's own trade skeleton
        through the same slots, Broker and window, and ranks the observed excess
        inside them (``replay/null_control.py``). Host-side and read-only: the
        slots are the ones the result was evaluated against, named by the
        host-only record beside it rather than by this process's memory, and
        only their bars, minute prices, benchmark, membership and ex-date tables
        are read, so no snapshot is rebuilt or decoded and a draw meets an order
        at any minute as the replay's own draws met it. The percentile is
        informational; the random baseline a verdict grades against is the one
        ``evaluate`` stored with the result.
        """

        result_json = _result_json(result_path)
        try:
            decision_dir, replay_dirs = _result_replay_slots(result_json)
            record = read_json_object(result_json)
            daily = span_daily(replay_dirs, start, end)
            benchmark = slot_benchmark(replay_dirs, benchmark_index=self.benchmark_index)
            membership = slot_membership(
                (decision_dir, *replay_dirs), benchmark_index=self.benchmark_index
            )
            corporate_actions = _span_corporate_actions(
                replay_dirs, [load_snapshot_manifest(path) for path in replay_dirs]
            )
            # The minute prices the result's own replay met its orders at.
            execution_price = minute_price(
                tuple(
                    source
                    for path in replay_dirs
                    if (source := slot_minute_source(path, self.max_intraday_row_group_rows)) is not None
                )
            )
        except Exception as exc:
            # Everything above is setup: not one draw has been replayed, so the
            # caller has been handed no measurement and owes nothing for it.
            raise NullControlSetupError(
                f"null control setup failed for {result_json}: {exc}"
            ) from exc
        return run_null_control(
            ReplayResult(
                equity_curve=tuple(record.get("equity_curve") or ()),
                executions=tuple(record.get("executions") or ()),
                inference_dates=(),
                pending_orders=(),
            ),
            daily,
            benchmark,
            profile,
            schedule,
            k=k,
            seed=seed,
            step=step,
            corporate_actions=corporate_actions,
            membership=membership,
            execution_price=execution_price,
            delistings=self.delistings,
        )

    @staticmethod
    def _validate_bundle(
        request: EvaluationRequest, snapshot_dir: Path, replay_dirs: Sequence[Path]
    ) -> tuple[dict[str, object], list[dict[str, object]]]:
        decision = load_snapshot_manifest(snapshot_dir)
        replays = [load_snapshot_manifest(replay_dir) for replay_dir in replay_dirs]
        if decision.get("kind") != "decision_input":
            raise ValueError("EvaluationRequest decision_ref is not a decision snapshot")
        for replay in replays:
            if replay.get("kind") != "replay_slot":
                raise ValueError("EvaluationRequest replay_ref is not a replay slot")
            if str(replay.get("label") or "") != request.mode:
                raise ValueError("EvaluationRequest mode does not match its immutable replay slot")
        if str(replays[0].get("period_start")) != yyyymmdd(request.start) or str(
            replays[-1].get("period_end")
        ) != yyyymmdd(request.end):
            raise ValueError("EvaluationRequest range does not match its immutable replay slot")
        _require_continuous_slots(replay_dirs, replays)
        snapshot_id = str(decision.get("snapshot_id") or "")
        if snapshot_id != request.snapshot.snapshot_id:
            raise ValueError("EvaluationRequest snapshot_id does not match decision manifest")
        return decision, replays


def _revision_models_dir(models_path: Path | None) -> Path | None:
    """The revision's frozen ``models/`` tree, mounted read-only when present."""

    if models_path is None:
        return None
    path = Path(models_path).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"strategy revision models directory is missing: {path}")
    return path


def _discard_ephemeral_asof(asof_dir: Path) -> None:
    """Drop the per-replay Timeview scratch. Durable evidence is result.json
    plus the immutable decision/replay refs; keeping asof here copies the
    text library and minutes into every Validation."""

    if not asof_dir.exists():
        return
    try:
        # Directories must be writable to unlink children. Do not chmod files:
        # Timeview hardlinks snapshot parquet into asof, so mode changes would
        # unfreeze the decision snapshot and fail the next Validation.
        for path in [asof_dir, *(item for item in asof_dir.rglob("*") if item.is_dir())]:
            path.chmod(0o755)
        shutil.rmtree(asof_dir)
    except OSError as exc:
        raise RuntimeError(f"cannot discard ephemeral asof view: {asof_dir}: {exc}") from exc


class _AsOfReadOnlyView:
    """Keep a trusted strategy's rolling view read-only between refreshes.

    The as-of tree is append-only for the length of a replay: Timeview publishes
    each part under a fresh name and never rewrites a published one. So a file
    this view has already set to 0444 stays correct for the rest of the run, and
    re-chmod'ing it every day is pure overhead that grows with the tree.

    That overhead was the dominant cost of the ``data_view`` phase: a full
    ``rglob`` + sort + chmod of every path, twice per decision day, measured at
    roughly 25 us per file per day. A quarter of minute parts and text shards
    reaches hundreds of thousands of files, which is how a single day's as-of
    build reached tens of seconds late in a replay. Discovery now walks with
    ``os.walk`` (no sort) and only newly-appeared files are chmod'ed, so the
    chmod cost tracks what actually landed; the walk itself still visits the
    whole tree, which is why only a trusted replay re-locks every day.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self._locked_files: set[str] = set()
        self._known_dirs: set[str] = set()

    def unlock_directories(self) -> None:
        # Directories only: files stay read-only, and new parts land under a new
        # name rather than overwriting one. After the first pass the known-dir
        # set makes this a handful of chmods instead of a tree walk.
        self._chmod_dirs(0o755)

    def lock(self) -> None:
        if not self.root.exists():
            return
        for directory, dirnames, filenames in os.walk(self.root):
            base = Path(directory)
            self._known_dirs.add(str(base))
            for name in dirnames:
                self._known_dirs.add(str(base / name))
            for name in filenames:
                path = base / name
                key = str(path)
                if key in self._locked_files:
                    continue
                self._locked_files.add(key)
                try:
                    path.chmod(0o444)
                except OSError:
                    # Same tolerant policy as chmod_tree: a path the host cannot
                    # chmod must not crash a replay mid-flight.
                    pass
        self._chmod_dirs(0o555)

    def _chmod_dirs(self, mode: int) -> None:
        self._known_dirs.add(str(self.root))
        for key in self._known_dirs:
            try:
                Path(key).chmod(mode)
            except OSError:
                pass


# v2: the contract states the data identity of the parts (release, config,
# schedule, slot keys) instead of the paths and snapshot_ids of one build, so
# one region's phases and an offline prebuild share a single stash.
_STASH_CONTRACT_SCHEMA_VERSION = 2
# What a finished offline prebuild leaves inside the stash it filled.
_STASH_PREBUILD_RECORD = "prebuild.json"


def _asof_stash_dir(
    snapshot_dir: Path,
    replay_dir: Path,
    schedule: StrategySchedule,
    phase: str,
    window_start: str = "",
) -> Path:
    """Return the complete semantic stash hierarchy for one scheduled replay.

    The phase is validated but is NOT part of the key: every phase view of one
    region is a hardlink of the single unphased store, so the as-of parts they
    produce for a given decision snapshot and schedule are identical and are
    encoded once.

    The replay window is not part of the key either, because a replay of the
    span writes the same parts whatever day it stops on -- except when it opens
    late: a part is named by its position in the part stream, and a window
    opening after the span's first trading day publishes everything accumulated
    before it as one first part. That stream is its own, so it hangs under
    ``window/start=<day>`` instead, beside the span's rather than inside it.
    """

    snapshot = Path(snapshot_dir).resolve()
    replay = Path(replay_dir).resolve()
    if (
        snapshot.parent.name != "decision"
        or replay.parent.parent.name != "replay"
        or snapshot.parent.parent != replay.parent.parent.parent
    ):
        raise RuntimeError(
            "PIT stash inputs must be decision/replay slots under one cache root"
        )
    if phase not in _PHASES:
        raise ValueError(f"unsupported PIT stash phase: {phase}")
    safe_phase = _safe_path_component(phase, label="evaluation phase")
    if replay.parent.name != safe_phase:
        raise RuntimeError("PIT replay slot phase does not match the evaluation phase")
    decision_slot = _safe_path_component(snapshot.name, label="decision slot")
    replay_slot = _safe_path_component(replay.name, label="replay slot")
    schedule_record = schedule.to_record()
    period = _safe_path_component(schedule_record["period"], label="schedule period")
    try:
        hour, minute = schedule_record["inference_time"].split(":")
    except ValueError as exc:
        raise RuntimeError("invalid StrategySchedule inference_time") from exc
    hour = _safe_path_component(hour, label="inference hour")
    minute = _safe_path_component(minute, label="inference minute")
    root = snapshot.parent.parent / "asof_stash"
    if window_start:
        start = _safe_path_component(window_start, label="replay window start")
        root = root / "window" / f"start={start}"
    target = (
        root
        / "decision"
        / decision_slot
        / "replay"
        / replay_slot
        / "schedule"
        / f"period={period}"
        / "inference_time"
        / f"hour={hour}"
        / f"minute={minute}"
    )
    if not target.resolve().is_relative_to(root.resolve()):
        raise RuntimeError(f"PIT stash path escapes its cache root: {target}")
    return target


def _bind_asof_stash_contract(
    *,
    snapshot_dir: Path,
    replay_dir: Path,
    schedule: StrategySchedule,
    phase: str,
    generation_id: str,
    decision_manifest: dict[str, object],
    replay_manifest: dict[str, object],
    preceding_replay_slots: Sequence[str] = (),
    window_start: str = "",
) -> Path:
    """Bind a part stash to complete, directly-comparable PIT semantics.

    The contract names what DETERMINES the parts — the pinned release, the
    exact SnapshotConfig, the refresh schedule, and the two slot keys that
    carry the decision anchor and the replay boundary — and deliberately not
    where the slots happen to live or which build wrote them. A view is a pure
    function of those inputs, so an identical contract means identical parts
    whether they were encoded by this experiment, by a sibling phase of the
    same region, or by the offline seed prebuild that experiments hardlink.
    A slot replayed after others in one span continues their as-of tree, so
    its parts also depend on those slots, which its contract names
    (``preceding_replay_slots``, absent for a span's first slot). A window that
    opens inside the span writes its own part stream and names the day it opens
    on (``window_start``, absent for a replay of the span itself).
    The manifests are still verified against the requested release here; a part
    is additionally row-count checked against a fresh slice before it is
    reused.
    """

    stash_dir = _asof_stash_dir(snapshot_dir, replay_dir, schedule, phase, window_start)
    cache_root = Path(snapshot_dir).resolve().parent.parent
    provider_record = read_json_object(cache_root / "provider.json")
    expected_provider_keys = {
        "schema_version",
        "generation_id",
        "release_raw_dir",
        "snapshot_config",
    }
    wrong = (expected_provider_keys - set(provider_record)) | (
        set(provider_record) - expected_provider_keys - PROVIDER_RECORD_ANNOTATIONS
    )
    if wrong:
        raise RuntimeError(f"PIT provider contract has missing or unknown fields: {sorted(wrong)}")
    if provider_record.get("schema_version") != SNAPSHOT_CACHE_FORMAT_VERSION:
        raise RuntimeError(
            f"PIT view cache {cache_root} was built under cache format {provider_record.get('schema_version')!r}, "
            f"this code requires {SNAPSHOT_CACHE_FORMAT_VERSION}: remove {cache_root} and rebuild it"
        )
    configured_generation = str(provider_record.get("generation_id") or "")
    if not generation_id or configured_generation != generation_id:
        raise RuntimeError("PIT stash generation does not match the provider contract")
    snapshot_config = provider_record.get("snapshot_config")
    if not isinstance(snapshot_config, dict):
        raise TypeError("PIT provider contract has no SnapshotConfig record")
    _require_record_shape(
        snapshot_config,
        SnapshotConfig().to_record(),
        label="PIT provider SnapshotConfig",
    )
    safe_phase = _safe_path_component(phase, label="evaluation phase")
    if str(replay_manifest.get("label") or "") != safe_phase:
        raise RuntimeError("PIT replay manifest phase does not match the evaluation phase")
    for label, manifest in (
        ("decision", decision_manifest),
        ("replay", replay_manifest),
    ):
        raw_generation = manifest.get("raw_generation")
        if not isinstance(raw_generation, dict):
            raise TypeError(f"PIT {label} manifest has no raw generation record")
        manifest_generation = str(raw_generation.get("generation_id") or "")
        if manifest_generation != generation_id:
            raise RuntimeError(
                f"PIT {label} raw generation does not match the requested release"
            )
    contract: dict[str, object] = {
        "schema_version": _STASH_CONTRACT_SCHEMA_VERSION,
        "snapshot_cache_schema_version": SNAPSHOT_CACHE_FORMAT_VERSION,
        "generation_id": generation_id,
        "release_raw_dir": provider_record["release_raw_dir"],
        "snapshot_config": snapshot_config,
        "schedule": schedule.to_record(),
        "decision_slot": Path(snapshot_dir).resolve().name,
        "replay_slot": Path(replay_dir).resolve().name,
    }
    if preceding_replay_slots:
        contract["preceding_replay_slots"] = list(preceding_replay_slots)
    if window_start:
        contract["window_start"] = window_start
    contract_path = stash_dir / "contract.json"
    lock_path = stash_dir.parent / f".{stash_dir.name}.contract.lock"
    with _exclusive_lock(lock_path):
        if stash_dir.exists():
            if not stash_dir.is_dir():
                raise RuntimeError(f"PIT stash path is not a directory: {stash_dir}")
            existing = read_json_object(contract_path)
            recorded = existing.get("snapshot_cache_schema_version", SNAPSHOT_CACHE_FORMAT_VERSION)
            if recorded != SNAPSHOT_CACHE_FORMAT_VERSION:
                raise RuntimeError(
                    f"PIT stash {stash_dir} was encoded under cache format {recorded!r}, this code requires "
                    f"{SNAPSHOT_CACHE_FORMAT_VERSION}: remove {stash_dir} and its parts are encoded again"
                )
            if contract_identity(existing) != contract_identity(contract):
                raise RuntimeError(
                    f"PIT stash contract conflicts with requested semantics: {contract_path}"
                )
        else:
            stash_dir.mkdir(parents=True)
            write_json_atomic(contract_path, contract)
    return stash_dir


def prebuild_asof_stash(
    *,
    snapshot_dir: str | Path,
    replay_dir: str | Path,
    schedule: StrategySchedule,
    phase: str,
    generation_id: str,
    start: str,
    end: str,
    host_dir: str | Path,
    continuation: Sequence[str | Path] = (),
) -> dict[str, object]:
    """Encode one replay's as-of parts into its stash without a strategy.

    The first backtest over a slot otherwise pays the whole per-day encode
    inside a research session. Everything that decides a part — the frozen
    snapshot, the replay frames, and the refresh instants the replay engine
    would reach — is read through the same functions the evaluation uses, and
    the parts are published through the same stash contract, so a later
    backtest hardlinks them instead of re-encoding. ``host_dir`` receives the
    throwaway as-of tree and is removed afterwards. ``continuation`` names the
    slots that continue ``replay_dir`` in one span, exactly as
    ``EvaluationRequest.continuation`` does: each slot's parts land in its own
    stash, and ``stash_dir`` names the first.

    Idempotent: a prebuild that already finished this region under the same
    contract left ``prebuild.json`` in each slot's stash naming the slot's part
    of the region and its parts, so a rerun returns those records (``reused``)
    without replaying the window. Reuse is the only work skipped — a hardlinked
    part is still row-count checked against a fresh slice when an evaluation
    actually reads it.
    """

    snapshot = Path(snapshot_dir).resolve(strict=True)
    replay_dirs = tuple(
        Path(path).resolve(strict=True) for path in (replay_dir, *continuation)
    )
    host = Path(host_dir)
    decision_manifest = load_snapshot_manifest(snapshot)
    replay_manifests = [load_snapshot_manifest(path) for path in replay_dirs]
    _require_continuous_slots(replay_dirs, replay_manifests)
    slots = _bind_span_stashes(
        snapshot_dir=snapshot,
        replay_dirs=replay_dirs,
        replay_manifests=replay_manifests,
        schedule=schedule,
        phase=phase,
        generation_id=generation_id,
        decision_manifest=decision_manifest,
    )
    # Each slot's part of start..end: the span's own ends, the slot boundaries inside.
    windows = [
        (
            start if index == 0 else str(manifest.get("period_start")),
            end if index == len(slots) - 1 else str(manifest.get("period_end")),
        )
        for index, manifest in enumerate(replay_manifests)
    ]
    started = perf_counter()
    finished = [
        _finished_stash_prebuild(slot.stash_dir, start=slot_start, end=slot_end)
        for slot, (slot_start, slot_end) in zip(slots, windows, strict=True)
    ]
    if all(record is not None for record in finished):
        return {
            "stash_dir": str(slots[0].stash_dir),
            "trade_days": sum(int(record["trade_days"]) for record in finished),  # type: ignore[arg-type,index]
            "refresh_calls": 0,
            "seconds": round(perf_counter() - started, 1),
            "reused": True,
        }
    daily = span_daily(replay_dirs, start, end)
    if daily.empty:
        raise ValueError(f"PIT daily replay is empty for {start}..{end}")
    # The replay engine's own decision points: one per trading day of the
    # window on which the schedule is due, at its fixed inference time.
    trade_dates = sorted(set(_trade_date_keys(daily)))
    del daily
    refresh_dates: list[str] = []
    try:
        span = _ReplaySpanView(
            host_dir=host,
            snapshot_dir=snapshot,
            slots=slots,
            open_slot=lambda slot: _open_replay_rows(slot.replay_dir),
            max_intraday_row_group_rows=2_000_000,
            timer=PhaseTimer(),
        )
        previous: str | None = None
        for trade_date in trade_dates:
            if schedule.is_due(trade_date, previous):
                span.refresh(schedule.at(trade_date))
                refresh_dates.append(trade_date)
            previous = trade_date
    finally:
        shutil.rmtree(host, ignore_errors=True)
    # Written only once the whole window has been replayed, so a prebuild
    # killed mid-window leaves no record and the next one resumes the build.
    for slot, (slot_start, slot_end) in zip(slots, windows, strict=True):
        first, last = yyyymmdd(slot_start), yyyymmdd(slot_end)
        write_json_atomic(
            slot.stash_dir / _STASH_PREBUILD_RECORD,
            {
                "start": slot_start,
                "end": slot_end,
                "trade_days": sum(1 for day in trade_dates if first <= day <= last),
                "refresh_calls": sum(1 for day in refresh_dates if first <= day <= last),
                "parts": _stash_part_counts(slot.stash_dir),
            },
        )
    # Published, the stash's files are read-only, as a replay's lock leaves
    # them; its directories stay writable for the days a replay reaches beyond
    # the prebuild. A seed hardlinks these parts into every experiment, so a
    # mode left for the experiment's lock to set would move on the seed's own
    # inodes (2026-11-10: a deploy's verifying rsync found 2,013 parts changed
    # under it). Hidden entries are the publish locks, which a resumed
    # prebuild opens for writing and no seed shares (hardlink_tree).
    for slot in slots:
        for path in slot.stash_dir.rglob("*"):
            if path.is_file() and not path.name.startswith("."):
                path.chmod(0o444)
    return {
        "stash_dir": str(slots[0].stash_dir),
        "trade_days": len(trade_dates),
        "refresh_calls": len(refresh_dates),
        "seconds": round(perf_counter() - started, 1),
        "reused": False,
    }


def _stash_part_counts(stash_dir: Path) -> dict[str, int]:
    """How many parts each domain of the stash holds right now."""

    return {
        # Text body parts are named ``<dataset>__part_NNNN.parquet``; every
        # other domain writes a bare ``part_NNNN.parquet``. A month's parts
        # merged into one (``merged_<first>_<last>.parquet``) are derived from
        # these and not counted: a missing one is simply written again.
        domain.name: len(list(domain.glob("*part_*.parquet")))
        for domain in sorted(stash_dir.iterdir())
        if domain.is_dir() and not domain.is_symlink()
    }


def _finished_stash_prebuild(
    stash_dir: Path, *, start: str, end: str
) -> dict[str, object] | None:
    """The finished prebuild record for ``start..end``, or None to build.

    A stash directory cannot say by itself whether it is complete: a domain
    writes a part only at the refresh instants where it actually grows, so the
    part set is a result of the replay, not something the region predicts. The
    finishing prebuild therefore records the region it covered and the parts it
    left, and this reads that record back. Anything else — no record (a run
    killed mid-window), another region, or a part set that no longer matches —
    rebuilds, which republishes the record.
    """

    path = stash_dir / _STASH_PREBUILD_RECORD
    if not path.is_file():
        return None
    record = read_json_object(path)
    if record.get("start") != start or record.get("end") != end:
        return None
    if "trade_days" not in record:
        raise RuntimeError(f"PIT stash prebuild record is incomplete: {path}")
    if record.get("parts") != _stash_part_counts(stash_dir):
        return None
    return record


def _safe_path_component(value: object, *, label: str) -> str:
    component = str(value)
    if (
        not component
        or component in {".", ".."}
        or Path(component).name != component
        or os.sep in component
        or (os.altsep is not None and os.altsep in component)
        or "\x00" in component
    ):
        raise RuntimeError(f"unsafe {label} in PIT stash path: {component!r}")
    return component


def _require_record_shape(
    record: dict[str, object], template: dict[str, object], *, label: str
) -> None:
    if set(record) != set(template):
        raise RuntimeError(
            f"{label} has missing or unknown fields: {sorted(set(record) ^ set(template))}"
        )
    for key, expected in template.items():
        actual = record[key]
        if isinstance(expected, dict):
            if not isinstance(actual, dict):
                raise TypeError(f"{label}.{key} must be an object")
            _require_record_shape(actual, expected, label=f"{label}.{key}")
        elif isinstance(expected, list) and not isinstance(actual, list):
            raise TypeError(f"{label}.{key} must be an array")


def _open_replay_rows(replay_dir: Path) -> dict[str, ReplayRows]:
    """Every agent-readable domain of one slot, opened for the Timeview to roll.

    Only the footer is read here, and the Timeview reads only each domain's
    gating columns; a domain's rows are read from its row groups at the rolls
    that publish them (``ReplayRows``), so no slot is ever decoded whole.
    """

    rows: dict[str, ReplayRows] = {}
    for name, filename in (
        ("daily", "daily.parquet"),
        ("events", "events.parquet"),
        ("macro", "macro.parquet"),
        ("fundamentals", "fundamentals.parquet"),
        ("auction", "auction.parquet"),
        ("text_index", "text_index.parquet"),
    ):
        path = replay_dir / filename
        if path.exists():
            rows[name] = ReplayRows(path)
        elif name == "daily":
            raise FileNotFoundError(f"replay slot has no daily.parquet: {replay_dir}")
    return rows


def load_slot_corporate_actions(
    replay_dir: Path, replay_manifest: Mapping[str, object]
) -> pd.DataFrame:
    """The slot's ex-date table for the Broker.

    Every slot the builder writes carries the file and declares the domain in
    its manifest. A manifest without the domain is a slot cached before
    ex-dates were settled and must be rebuilt; a declared domain whose file is
    missing is a broken slot. Neither is a slot without dividends. The table is
    host-side Broker truth and is never a Timeview domain.
    """

    domains = replay_manifest.get("domains")
    if not isinstance(domains, Mapping) or "corporate_actions" not in domains:
        raise RuntimeError(
            "replay slot manifest declares no corporate_actions domain; the slot predates "
            f"ex-date settlement and must be rebuilt: {replay_dir}"
        )
    path = replay_dir / "corporate_actions.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"replay slot declares corporate_actions but has no corporate_actions.parquet: {replay_dir}"
        )
    return pd.read_parquet(path)


def _require_read_only_tree(root: Path) -> None:
    writable = []
    for path in (root, *root.rglob("*")):
        try:
            mode = stat.S_IMODE(path.stat().st_mode)
        except OSError as exc:
            raise RuntimeError(f"cannot inspect decision snapshot permissions: {path}: {exc}") from exc
        if mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
            writable.append(path)
            if len(writable) >= 3:
                break
    if writable:
        raise RuntimeError(f"decision snapshot is not read-only: {[str(path) for path in writable]}")


def _cn_datetime(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=CN_TZ)
    return value.astimezone(CN_TZ)


def _optional_cn_datetime(value: object) -> datetime | None:
    if value in (None, ""):
        return None
    return _cn_datetime(datetime.fromisoformat(str(value)))


def _replay_source_reusable(
    manifest: Mapping[str, object],
    *,
    start: str,
    end: str,
    decision: datetime,
    generation_id: str,
) -> bool:
    """A store is reusable on time boundary and raw generation, not on label.

    The store carries no phase: its label is whatever built it (older caches
    carry a phase name), and the phase view written from it restates the phase
    in its own manifest.
    """

    if not _replay_manifest_matches(
        manifest, start=start, end=end, decision=decision, phase=None
    ):
        return False
    raw_generation = manifest.get("raw_generation")
    if not isinstance(raw_generation, dict):
        return False
    return str(raw_generation.get("generation_id") or "") == str(generation_id or "")


def _materialize_phased_replay(source: Path, staging: Path, *, phase: str) -> None:
    manifest = load_snapshot_manifest(source)
    _hardlink_replay_payload(source, staging)
    published = dict(manifest)
    published["label"] = phase
    published["snapshot_id"] = new_id("replay")
    write_json_atomic(staging / "manifest.json", published)


def _hardlink_replay_payload(source: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=False)
    for child in sorted(source.iterdir()):
        if (
            child.name.startswith(".")
            or child.name.endswith(".lock")
            or child.name == "manifest.json"
        ):
            continue
        hardlink_tree(child, dest / child.name, skip=lambda name: name.startswith("."))


def _replay_manifest_matches(
    manifest: Mapping[str, object],
    *,
    start: str,
    end: str,
    decision: datetime,
    phase: str | None,
) -> bool:
    """Time boundary always; the immutable phase label unless ``phase`` is None.

    ``None`` is the unphased store, whose label names no phase.
    """

    if (
        manifest.get("kind") != "replay_slot"
        or str(manifest.get("period_start")) != start
        or str(manifest.get("period_end")) != end
        or _optional_cn_datetime(manifest.get("available_from")) != decision
    ):
        return False
    return phase is None or str(manifest.get("label") or "") == phase


def _cn_timestamp(value: object) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        return stamp.tz_localize(CN_TZ)
    return stamp.tz_convert(CN_TZ)


def _result_json(result_ref: str | Path) -> Path:
    """The ``result.json`` a result reference names, directory or file."""

    path = Path(str(result_ref))
    return path / "result.json" if path.is_dir() else path


def _result_replay_slots(result_json: Path) -> tuple[Path, tuple[Path, ...]]:
    """The decision view and the replay slots a result was evaluated against.

    Read from the host-only sidecar written with the record, so ranking a node
    never depends on the backend instance that produced it still being alive.
    A sidecar that does not name both is refused.
    """

    sidecar = result_json.parent / REPLAY_SLOTS_SIDECAR
    if not sidecar.is_file():
        raise FileNotFoundError(
            f"completed result has no {REPLAY_SLOTS_SIDECAR}, so its PIT replay "
            f"slots are unknown: {result_json}"
        )
    record = read_json_object(sidecar)
    slots = record.get("replay_slots")
    if not isinstance(slots, list) or not slots:
        raise ValueError(f"{sidecar} names no PIT replay slot")
    decision = record.get("decision_slot")
    if not isinstance(decision, str) or not decision:
        raise ValueError(f"{sidecar} names no decision view")
    return (
        Path(decision).resolve(strict=True),
        tuple(Path(str(slot)).resolve(strict=True) for slot in slots),
    )


@contextmanager
def _exclusive_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


__all__ = [
    "BASELINE_SEED",
    "REPLAY_SLOTS_SIDECAR",
    "REPLAY_SOURCE_LABEL",
    "HistoricalMinuteSource",
    "PITDailyEvaluationBackend",
    "ResearchPITSnapshotProvider",
    "StepCheckpoint",
    "prebuild_asof_stash",
    "required_release_raw_datasets",
]
