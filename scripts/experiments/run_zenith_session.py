#!/usr/bin/env python3
"""Docker-less AutoResearch session runner for Zenith low-priority pods and local trusted runs.

Executes a complete AutoResearch experiment — research session, registration,
Forward & Held-out OOS replay, and terminal ledger/status readout — inside an
already-isolated container pod where ``dockerd`` is unavailable (such as a
Zenith Zone 5 ``low_priority`` training job), or locally on ``ADM-Server-1``
for pre-submission validation.

Key operational design:
- Stages a PIT view seed (directory or ``.tar.zst`` / ``.tar.gz`` / ``.tar``
  archive) into ``/dev/shm/autotrade_pit`` (falling back to
  ``/tmp/autotrade_pit`` when ``/dev/shm`` lacks space) and places the
  experiment's ``pit_views`` cache on that same fast ephemeral filesystem so
  ``seed_pit_views`` hardlinks instantaneously with zero ``EXDEV`` and zero
  ``/personal_fast_storage`` quota consumption.
- Keeps the experiment output directory directly on durable storage
  (``/personal_fast_storage/auto-trade/experiments/<exp_id>/`` on Zenith) so
  every turn, validation node, artifact, and ``experiment_ledger.jsonl`` entry
  persists across ``low_priority`` preemptions (``STOPPED``).
- Resumes seamlessly in place when invoked again after a preemption: recovers
  interrupted run markers into ledger evidence and continues from the last
  completed step, or immediately republishes terminal status if a verdict is
  already recorded.
- Runs strategies in ``trusted`` mode and Agent shell commands via
  :class:`PodCommandRunner` with isolated cache/bytecode directories and
  optional ``/mnt/*`` pod symlinks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

# Process-level memory and threading hygiene, matching run_interactive_experiment.py.
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
os.environ.setdefault("MALLOC_MMAP_THRESHOLD_", "131072")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

_SCRIPTS = Path(__file__).resolve().parents[1]
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from _bootstrap import add_repo_src

REPO_ROOT = add_repo_src(__file__)

from autotrade.common.records import read_json_object, write_json_atomic
from autotrade.common.time import utc_now
from autotrade.environment.artifacts import FilesystemArtifactStore
from autotrade.environment.broker import default_permitted_boards
from autotrade.environment.commands import CommandResult, run_limited_capture
from autotrade.environment.data.research_release import require_benchmark_index
from autotrade.environment.delisting import DelistingTable
from autotrade.environment.llm import LLMProxy
from autotrade.environment.pretrained import PretrainedStoreError
from autotrade.environment.runtime import rmtree_keeping_file_modes
from autotrade.environment.sandbox import (
    PRETRAINED_SESSION_MOUNT,
    SCREENING_TOOL_SOURCE,
    LocalSandbox,
    SandboxPaths,
    SandboxSpec,
)
from autotrade.pipelines.config import acceptance_for
from autotrade.pipelines.experiment import ExperimentPipeline, SessionContext
from autotrade.pipelines.experiment_params import console_request
from autotrade.pipelines.hitl_state import (
    HITL_DIR_NAME,
    PARAMS_NAME,
    SCHEDULE_NAME,
    STATUS_NAME,
    WEB_CREATE_DEFAULTS,
    ExperimentState,
    PlannedSession,
    StatusReporter,
    build_session_plan,
    planned_sessions,
    read_status,
)
from autotrade.pipelines.interactive import InteractiveExperimentRunner
from autotrade.pipelines.ledger import (
    ExperimentLedger,
    RegisteredArtifactMutated,
    RunMarkers,
    assert_no_registered_artifact_mutation,
    experiment_verdict,
    paper_candidate,
    research_records,
)
from autotrade.pipelines.pit_backend import (
    PITDailyEvaluationBackend,
    ResearchPITSnapshotProvider,
    required_release_raw_datasets,
)
from autotrade.pipelines.pit_views_seed import (
    UNFINISHED_BUILD_MARKER,
    assert_seed_snapshot_config,
)
from autotrade.pipelines.research_session import LLMResearchDeveloper
from autotrade.pipelines.skills import latest_skills_snapshot
from autotrade.pipelines.worker import (
    InteractiveWorkerOptions,
    resolve_worker_options,
    strategy_boundary,
    strategy_sandbox_from_spec,
)
from autotrade.webui.manager import create_experiment_record, creation_stamps

DEFAULT_SHM_PIT_ROOT = Path("/dev/shm/autotrade_pit")
DEFAULT_TMP_PIT_ROOT = Path("/tmp/autotrade_pit")
PIT_STAGE_SAFETY_MARGIN_BYTES = 2 * 1024**3
STAGED_SOURCE_MARKER = ".staged_source.json"
ZENITH_READOUT_NAME = "zenith_readout.json"
ResumeState = Literal["fresh", "resume", "complete"]

_ARCHIVE_SUFFIXES = (".tar.zst", ".tar.gz", ".tgz", ".tar")


@dataclass(frozen=True)
class StagedPitLayout:
    """Fast ephemeral staging paths for one pod execution."""

    fast_pit_root: Path
    seed_dir: Path | None
    cache_root: Path
    bundled_repo_root: Path | None = None


def _terminate(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


def _is_archive(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(suffix) for suffix in _ARCHIVE_SUFFIXES)


def _existing_ancestor(path: Path) -> Path:
    current = path
    while not current.exists():
        parent = current.parent
        if parent == current:
            break
        current = parent
    return current


def _directory_bytes(root: Path) -> int:
    """Sum regular file bytes below ``root``, counting each inode once."""

    seen: set[tuple[int, int]] = set()
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            try:
                info = os.lstat(os.path.join(dirpath, name))
            except OSError:
                continue
            if not os.path.islink(os.path.join(dirpath, name)) and (info.st_dev, info.st_ino) not in seen:
                seen.add((info.st_dev, info.st_ino))
                total += info.st_size
    return total


def _estimate_required_bytes(source: Path) -> int:
    if source.is_file():
        size = source.stat().st_size
        # Compressed parquet archives expand modestly (~1.5-2.5x); leave headroom for cache metadata.
        multiplier = 1.2 if source.name.lower().endswith(".tar") else 2.5
        return int(size * multiplier)
    if source.is_dir():
        return _directory_bytes(source)
    raise FileNotFoundError(f"PIT seed source does not exist: {source}")


def select_fast_pit_root(
    required_bytes: int,
    *,
    shm_root: Path = DEFAULT_SHM_PIT_ROOT,
    tmp_root: Path = DEFAULT_TMP_PIT_ROOT,
    safety_margin_bytes: int = PIT_STAGE_SAFETY_MARGIN_BYTES,
) -> Path:
    """Choose ``/dev/shm/autotrade_pit`` when free space covers ``required_bytes`` + margin,
    otherwise fall back to ``/tmp/autotrade_pit``; fail explicitly if neither fits."""

    needed = max(0, int(required_bytes)) + max(0, int(safety_margin_bytes))
    checked: list[str] = []
    for candidate in (shm_root, tmp_root):
        probe = _existing_ancestor(candidate)
        try:
            free = shutil.disk_usage(probe).free
        except OSError as exc:
            checked.append(f"{candidate} (unreadable: {exc})")
            continue
        if free >= needed:
            candidate.mkdir(parents=True, exist_ok=True)
            return candidate
        checked.append(
            f"{candidate} ({free / (1024**3):.2f} GiB free < {needed / (1024**3):.2f} GiB required)"
        )
    raise RuntimeError(
        "insufficient ephemeral space to stage PIT views: " + "; ".join(checked)
    )


def _source_signature(source: Path) -> dict[str, object]:
    stat_info = source.stat()
    return {
        "source": str(source.resolve()),
        "is_file": source.is_file(),
        "size": stat_info.st_size,
        "mtime_ns": stat_info.st_mtime_ns,
    }


def _extract_archive(archive: Path, dest: Path) -> None:
    lower = archive.name.lower()
    if lower.endswith(".tar.zst"):
        zstd = shutil.which("zstd")
        tar = shutil.which("tar")
        if zstd is None or tar is None:
            raise RuntimeError("unpacking .tar.zst requires both 'zstd' and 'tar' on PATH")
        proc = subprocess.run(
            [tar, f"--use-compress-program={zstd} -dc", "-xf", str(archive), "-C", str(dest)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"failed to unpack {archive}: {proc.stderr.strip()}")
        return
    with tarfile.open(archive, "r:*") as tf:
        members = tf.getmembers()
        for member in members:
            member_path = (dest / member.name).resolve()
            if member_path != dest.resolve() and dest.resolve() not in member_path.parents:
                raise ValueError(f"archive member escapes destination: {member.name}")
        tf.extractall(dest)


def _locate_unpacked_seed(root: Path) -> tuple[Path, Path | None]:
    """Locate the PIT seed directory (containing ``provider.json``) and any bundled
    repository root (containing ``data/research_releases/``) inside an unpacked archive."""

    seed_dir: Path | None = None
    if (root / "provider.json").is_file():
        seed_dir = root
    elif (root / "seed" / "provider.json").is_file():
        seed_dir = root / "seed"
    else:
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "provider.json").is_file():
                seed_dir = child
                break
    if seed_dir is None:
        raise ValueError(f"unpacked PIT bundle at {root} contains no provider.json")
    bundled_repo_root = root if (root / "data" / "research_releases").is_dir() else None
    return seed_dir, bundled_repo_root


def _copy_seed_tree(source: Path, dest: Path) -> None:
    """Copy a seed directory onto ``dest`` using hardlinks when on the same device,
    otherwise regular file copies, skipping lock/temp entries."""

    dest.mkdir(parents=True, exist_ok=True)
    same_dev = source.stat().st_dev == dest.stat().st_dev
    for dirpath, dirnames, filenames in os.walk(source):
        rel = Path(dirpath).relative_to(source)
        dirnames[:] = [
            d for d in dirnames if not d.startswith(".") and ".tmp" not in d.lower()
        ]
        target_dir = dest / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in filenames:
            if name.startswith(".") or name.lower().endswith(".lock") or ".tmp" in name.lower():
                continue
            src_file = Path(dirpath) / name
            dst_file = target_dir / name
            if src_file.is_symlink():
                raise ValueError(f"symbolic link is forbidden in PIT seed: {src_file}")
            if same_dev:
                os.link(src_file, dst_file)
            else:
                shutil.copy2(src_file, dst_file)


def stage_pit_seed(
    source: Path,
    *,
    experiment_id: str,
    shm_root: Path = DEFAULT_SHM_PIT_ROOT,
    tmp_root: Path = DEFAULT_TMP_PIT_ROOT,
    safety_margin_bytes: int = PIT_STAGE_SAFETY_MARGIN_BYTES,
    stage_to_fast: bool = True,
) -> StagedPitLayout:
    """Stage a PIT view seed directory or archive onto fast ephemeral storage and
    prepare an experiment cache directory on the exact same filesystem."""

    resolved = Path(source).resolve(strict=True)
    if resolved.is_dir():
        if (resolved / UNFINISHED_BUILD_MARKER).exists():
            raise ValueError(
                f"PIT seed {resolved} has an unfinished build marker ({UNFINISHED_BUILD_MARKER})"
            )
        if not (resolved / "provider.json").is_file():
            raise ValueError(f"PIT seed directory is missing provider.json: {resolved}")
        if not stage_to_fast:
            cache_root = resolved.parent / ".zenith_pit_cache" / experiment_id
            cache_root.mkdir(parents=True, exist_ok=True)
            return StagedPitLayout(
                fast_pit_root=resolved.parent,
                seed_dir=resolved,
                cache_root=cache_root,
            )

    required = _estimate_required_bytes(resolved)
    fast_root = select_fast_pit_root(
        required,
        shm_root=shm_root,
        tmp_root=tmp_root,
        safety_margin_bytes=safety_margin_bytes,
    )
    key = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]
    target_root = fast_root / "bundles" / f"{resolved.stem}-{key}"
    marker_path = target_root / STAGED_SOURCE_MARKER
    signature = _source_signature(resolved)

    already_staged = False
    if marker_path.is_file():
        existing = read_json_object(marker_path, missing_ok=True)
        if existing == signature:
            already_staged = True

    if not already_staged:
        target_root.parent.mkdir(parents=True, exist_ok=True)
        staging = target_root.parent / f".{target_root.name}.staging-{os.getpid()}"
        if staging.exists():
            rmtree_keeping_file_modes(staging)
        staging.mkdir(parents=True, exist_ok=True)
        try:
            if resolved.is_file() and _is_archive(resolved):
                _extract_archive(resolved, staging)
            elif resolved.is_dir():
                _copy_seed_tree(resolved, staging / "seed")
            else:
                raise ValueError(f"unsupported PIT seed source (expected directory or archive): {resolved}")
            seed_check, _ = _locate_unpacked_seed(staging)
            if (seed_check / UNFINISHED_BUILD_MARKER).exists():
                raise ValueError(
                    f"staged PIT seed contains unfinished marker {UNFINISHED_BUILD_MARKER}"
                )
            write_json_atomic(staging / STAGED_SOURCE_MARKER, signature)
            if target_root.exists():
                rmtree_keeping_file_modes(target_root)
            staging.replace(target_root)
        finally:
            if staging.exists():
                rmtree_keeping_file_modes(staging)

    seed_dir, bundled_repo_root = _locate_unpacked_seed(target_root)
    cache_root = fast_root / "cache" / experiment_id
    cache_root.mkdir(parents=True, exist_ok=True)
    return StagedPitLayout(
        fast_pit_root=fast_root,
        seed_dir=seed_dir,
        cache_root=cache_root,
        bundled_repo_root=bundled_repo_root,
    )


def detect_experiment_resume_state(experiment_dir: Path) -> ResumeState:
    """Classify an experiment directory as ``fresh``, ``resume``, or ``complete``."""

    exp_dir = Path(experiment_dir)
    params_path = exp_dir / HITL_DIR_NAME / PARAMS_NAME
    ledger_path = exp_dir / "ledgers" / "experiment_ledger.jsonl"
    if ledger_path.is_file():
        records = ExperimentLedger(ledger_path).read()
        if experiment_verdict(records) is not None:
            return "complete"
    if params_path.is_file():
        return "resume"
    return "fresh"


def _atomic_symlink(target: Path, link_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = link_path.parent / f".{link_path.name}.lnk.{os.getpid()}"
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    os.symlink(str(target), str(tmp))
    os.replace(str(tmp), str(link_path))


def _bind_pod_mnt_links(
    workspace_root: Path,
    *,
    tools_dir: Path,
    pretrained_dir: Path | None = None,
) -> bool:
    """Bind ``/mnt/{snapshot,artifacts,agent,tools[,pretrained]}`` inside a root pod
    so Agent scripts using Docker sandbox paths work identically without dockerd.
    Returns True if links were bound, False when ``/mnt`` is not writable (e.g.
    local non-root execution)."""

    # LocalSandbox layout: <runtime_root>/<session_key>/agent/workspace
    agent_dir = workspace_root.parent
    session_root = agent_dir.parent
    paths = SandboxPaths(session_root)
    mnt_root = Path("/mnt")
    if not (os.geteuid() == 0 and mnt_root.is_dir() and os.access(mnt_root, os.W_OK)):
        return False
    _atomic_symlink(paths.current_snapshot, mnt_root / "snapshot")
    _atomic_symlink(paths.artifacts, mnt_root / "artifacts")
    _atomic_symlink(paths.agent, mnt_root / "agent")
    _atomic_symlink(tools_dir, mnt_root / "tools")
    if pretrained_dir is not None and pretrained_dir.is_dir():
        _atomic_symlink(pretrained_dir, Path(PRETRAINED_SESSION_MOUNT))
    return True


class PodCommandRunner:
    """Trusted in-pod CommandRunner replacing DockerSandbox for Docker-less pods.

    Matches DockerSandbox's workspace confinement, timeout enforcement, stdin
    forwarding, and isolated bytecode/cache directories so ``__pycache__`` never
    pollutes ``output/`` and fails ``modification_check``.
    """

    def __init__(
        self,
        workspace_root: Path,
        *,
        cache_root: Path | None = None,
        tools_dir: Path | None = None,
        pretrained_dir: Path | None = None,
        sandbox_spec: SandboxSpec | None = None,
        bind_mnt: bool = True,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.cache_root = (
            Path(cache_root).resolve()
            if cache_root is not None
            else Path(tempfile.gettempdir()) / f"autotrade_pod_cache_{os.getpid()}"
        )
        self.tools_dir = (tools_dir or SCREENING_TOOL_SOURCE.parent).resolve()
        self.pretrained_dir = pretrained_dir.resolve() if pretrained_dir is not None else None
        self.mnt_bound = False
        if bind_mnt:
            self.mnt_bound = _bind_pod_mnt_links(
                self.workspace_root,
                tools_dir=self.tools_dir,
                pretrained_dir=self.pretrained_dir,
            )
            if self.mnt_bound:
                session_root = self.workspace_root.parent.parent
                LocalSandbox(session_root).write_runtime_env(
                    mode="docker", sandbox_spec=sandbox_spec
                )

    def _command_env(self) -> dict[str, str]:
        self.cache_root.mkdir(parents=True, exist_ok=True)
        agent_dir = self.workspace_root.parent
        paths = SandboxPaths(agent_dir.parent)
        env = dict(os.environ)
        # Keep the active conda/venv bin directory first on PATH so `python` and
        # `python3` in Agent shell calls resolve to the same interpreter as this runner.
        py_bin_dir = str(Path(sys.executable).parent.resolve())
        existing_path = env.get("PATH", "")
        path_parts = [part for part in existing_path.split(os.pathsep) if part]
        if not path_parts or path_parts[0] != py_bin_dir:
            env["PATH"] = (
                f"{py_bin_dir}{os.pathsep}{existing_path}" if existing_path else py_bin_dir
            )
        env.update(
            {
                "PYTHONPYCACHEPREFIX": str(self.cache_root / "pycache"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "XDG_CACHE_HOME": str(self.cache_root / "xdg"),
                "PIP_CACHE_DIR": str(self.cache_root / "pip"),
                "HF_HOME": str(self.cache_root / "hf"),
                "MPLCONFIGDIR": str(self.cache_root / "mpl"),
                "NUMPY_MADVISE_HUGEPAGE": "0",
                "AUTOTRADE_WORKSPACE_DIR": str(self.workspace_root),
                "AUTOTRADE_SNAPSHOT_DIR": str(paths.current_snapshot),
                "AUTOTRADE_ARTIFACTS_DIR": str(paths.artifacts),
                "AUTOTRADE_TOOLS_DIR": str(self.tools_dir),
            }
        )
        return env

    def run(
        self,
        argv: Sequence[str],
        *,
        cwd: str,
        timeout_seconds: float,
        max_output_chars: int,
        input_text: str | None = None,
    ) -> CommandResult:
        if not argv or any(not str(item) for item in argv):
            raise ValueError("argv must contain non-empty strings")
        rel = Path(cwd)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("sandbox cwd must stay inside the workspace")
        work_dir = (self.workspace_root / rel).resolve()
        if work_dir != self.workspace_root and self.workspace_root not in work_dir.parents:
            raise ValueError("sandbox cwd escapes workspace root")
        env = self._command_env()
        if input_text is None:
            return run_limited_capture(
                argv,
                cwd=work_dir,
                env=env,
                timeout_seconds=timeout_seconds,
                max_output_chars=max_output_chars,
                stdin=subprocess.DEVNULL,
            )
        with tempfile.TemporaryFile() as stdin_file:
            stdin_file.write(input_text.encode("utf-8"))
            stdin_file.flush()
            stdin_file.seek(0)
            return run_limited_capture(
                argv,
                cwd=work_dir,
                env=env,
                timeout_seconds=timeout_seconds,
                max_output_chars=max_output_chars,
                stdin=stdin_file.fileno(),
            )


def _zenith_creation_stamps(
    merged: Mapping[str, object], *, allow_no_pretrained: bool
) -> dict[str, object]:
    """Stamp creation metadata identically to the console, with explicit opt-in
    support for Docker-less pods that do not carry the 51 GiB pretrained store."""

    try:
        return creation_stamps(merged)
    except PretrainedStoreError:
        if not allow_no_pretrained:
            raise
        boards = merged["permitted_boards"]
        return {
            "pretrained_manifest_sha256": None,
            **acceptance_for(merged).to_record(),
            "permitted_boards": (
                list(default_permitted_boards(float(merged["initial_cash"])))  # type: ignore[arg-type]
                if boards is None
                else boards
            ),
            "delisting_rules": True,
            "_created_at": utc_now("auto"),
        }


def _terminal_status_payload(
    ledger: ExperimentLedger, source: Mapping[str, object]
) -> dict[str, object]:
    records = ledger.read()
    return {
        "schema_version": 1,
        "state": ExperimentState.COMPLETED,
        "pid": os.getpid(),
        "completed_at": source.get("completed_at") or utc_now("auto"),
        "completed_sessions": len(research_records(records))
        + sum(1 for record in records if record.get("record_type") == "forward"),
        "verdict": experiment_verdict(records),
        "paper_candidate": paper_candidate(records),
    }


def _prepare_or_load_params(
    *,
    request: Mapping[str, object] | None,
    experiment_id: str | None,
    experiments_root: Path,
    work_root: Path,
    repo_root: Path,
    allow_no_pretrained: bool,
    has_external_seed: bool,
) -> tuple[Path, dict[str, object], ResumeState]:
    """Create a fresh experiment record or load an existing one for resume."""

    resolved_id = (
        str(request["experiment_id"]).strip()
        if request is not None and request.get("experiment_id")
        else (experiment_id or "").strip()
    )
    if not resolved_id:
        raise ValueError("experiment_id is required (via --request JSON or --experiment-id)")

    experiment_dir = (experiments_root / resolved_id).resolve()
    state = detect_experiment_resume_state(experiment_dir)
    if state in {"resume", "complete"}:
        params_path = experiment_dir / HITL_DIR_NAME / PARAMS_NAME
        params = read_json_object(params_path, missing_ok=True)
        if not params:
            raise ValueError(f"cannot resume experiment without {params_path}")
        return experiment_dir, dict(params), state

    if request is None:
        raise ValueError(
            f"experiment {resolved_id!r} does not exist at {experiment_dir}; pass --request <json> to create it"
        )
    merged_request = dict(request)
    if has_external_seed:
        # External /dev/shm seed is wired directly to ResearchPITSnapshotProvider;
        # keep params.json free of an ephemeral path that won't exist after pod exit.
        merged_request["pit_views_seed"] = ""
    params = console_request(
        merged_request,
        defaults=WEB_CREATE_DEFAULTS,
        experiments_root=str(experiments_root),
        work_root=str(repo_root / ".runtime/sandboxes"),
    )
    params["execution_mode"] = "trusted"
    params.update(_zenith_creation_stamps(params, allow_no_pretrained=allow_no_pretrained))
    # Validate all parameter invariants before writing any experiment files.
    resolve_worker_options(params, experiment_dir=experiment_dir, repo_root=repo_root, preflight=True)
    create_experiment_record(experiment_dir, params, repo_root=repo_root)
    return experiment_dir, params, state


def _assemble_options(
    params: Mapping[str, object],
    *,
    experiment_dir: Path,
    repo_root: Path,
    work_root: Path,
    staged: StagedPitLayout | None,
    require_credentials: bool = True,
) -> tuple[InteractiveWorkerOptions, str | None]:
    """Resolve worker options for trusted in-pod execution and validate seed contract."""

    effective_params = dict(params)
    effective_params["execution_mode"] = "trusted"
    if staged is not None:
        effective_params["pit_views_seed"] = ""
    options = resolve_worker_options(
        effective_params, experiment_dir=experiment_dir, repo_root=repo_root, preflight=True
    )
    options = replace(options, work_root=work_root)
    # Enforce live deployment checks that preflight=True skips.
    if require_credentials:
        for role in ("main", "subagent", "compact"):
            options.llm.build_gateway(role, require_credentials=True)
    if shutil.which("rg") is None:
        raise ValueError("ripgrep ('rg') is required on PATH for the Agent grep tool")

    seed_generation: str | None = None
    if staged is not None and staged.seed_dir is not None:
        seed_generation, _ = assert_seed_snapshot_config(staged.seed_dir, options.snapshot_config)
        if staged.bundled_repo_root is not None:
            rel_raw = options.raw_dir.relative_to(repo_root)
            rel_events = options.fundamental_events_root.relative_to(repo_root)
            rel_status = options.fundamental_events_status.relative_to(repo_root)
            options = replace(
                options,
                raw_dir=staged.bundled_repo_root / rel_raw,
                fundamental_events_root=staged.bundled_repo_root / rel_events,
                fundamental_events_status=staged.bundled_repo_root / rel_status,
            )
    elif options.pit_views_seed is not None:
        seed_generation, _ = assert_seed_snapshot_config(
            options.pit_views_seed, options.snapshot_config
        )
    return options, seed_generation


def run_zenith_experiment(
    *,
    request: Mapping[str, object] | None = None,
    experiment_id: str | None = None,
    experiments_root: Path,
    work_root: Path,
    repo_root: Path = REPO_ROOT,
    pit_seed_source: Path | None = None,
    shm_pit_root: Path = DEFAULT_SHM_PIT_ROOT,
    tmp_pit_root: Path = DEFAULT_TMP_PIT_ROOT,
    stage_to_fast: bool = True,
    allow_no_pretrained: bool = False,
    bind_mnt: bool = True,
    llm: LLMProxy | None = None,
) -> dict[str, object]:
    """Run or resume one complete AutoResearch experiment in Docker-less trusted mode."""

    experiments_root = Path(experiments_root).resolve()
    work_root = Path(work_root).resolve()
    repo_root = Path(repo_root).resolve(strict=True)
    experiments_root.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    experiment_dir, params, resume_state = _prepare_or_load_params(
        request=request,
        experiment_id=experiment_id,
        experiments_root=experiments_root,
        work_root=work_root,
        repo_root=repo_root,
        allow_no_pretrained=allow_no_pretrained,
        has_external_seed=pit_seed_source is not None,
    )
    hitl = experiment_dir / HITL_DIR_NAME
    status_path = hitl / STATUS_NAME
    ledger = ExperimentLedger(experiment_dir / "ledgers" / "experiment_ledger.jsonl")

    records = ledger.read()
    try:
        assert_no_registered_artifact_mutation(records)
    except RegisteredArtifactMutated as exc:
        write_json_atomic(
            status_path,
            {
                "schema_version": 1,
                "state": ExperimentState.FAILED,
                "pid": os.getpid(),
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        raise

    # Recover any markers left by a previous pod killed mid-turn (Zenith preemption).
    RunMarkers(experiment_dir).recover(ledger)

    if experiment_verdict(ledger.read()) is not None:
        payload = _terminal_status_payload(ledger, read_status(status_path))
        write_json_atomic(status_path, payload)
        return {
            **payload,
            "experiment_id": experiment_dir.name,
            "experiment_dir": str(experiment_dir),
            "resume_state": "complete",
            "already_complete": True,
        }

    staged: StagedPitLayout | None = None
    if pit_seed_source is not None:
        staged = stage_pit_seed(
            pit_seed_source,
            experiment_id=experiment_dir.name,
            shm_root=shm_pit_root,
            tmp_root=tmp_pit_root,
            stage_to_fast=stage_to_fast,
        )

    bootstrap = StatusReporter(status_path)
    bootstrap.start()
    bootstrap.set(state=ExperimentState.PREPARING, phase="zenith_pod_bootstrap")
    try:
        options, seed_generation = _assemble_options(
            params,
            experiment_dir=experiment_dir,
            repo_root=repo_root,
            work_root=work_root,
            staged=staged,
            require_credentials=llm is None,
        )
        cache_root = staged.cache_root if staged is not None else None
        seed_path = staged.seed_dir if staged is not None else options.pit_views_seed
        snapshots = ResearchPITSnapshotProvider(
            experiment_dir=options.experiment_dir,
            raw_dir=options.raw_dir,
            fundamental_events_root=options.fundamental_events_root,
            fundamental_events_status=options.fundamental_events_status,
            config=options.snapshot_config,
            cache_root=cache_root,
            pit_views_seed=seed_path,
            generation_id=seed_generation,
        )
        required_raw = required_release_raw_datasets(options.snapshot_config)
        require_benchmark_index(
            snapshots.release.raw_dir,
            options.experiment.benchmark_index,
            datasets=required_raw,
            research_start=options.experiment.geometry.research_start,
        )
        heldout = options.experiment.geometry.heldout(snapshots.trading_days)

        store = FilesystemArtifactStore(options.experiment_dir / "artifacts" / "strategy")
        evaluator = PITDailyEvaluationBackend(
            options.experiment_dir / "artifacts" / "results",
            execution_mode="trusted",
            max_intraday_row_group_rows=options.max_intraday_row_group_rows,
            sandbox=strategy_sandbox_from_spec(
                options.agent_sandbox,
                **strategy_boundary(options.experiment),
                experiment_id=options.experiment_id,
            ),
            benchmark_index=options.experiment.benchmark_index,
            delistings=(
                DelistingTable.from_raw(snapshots.release.raw_dir)
                if options.experiment.broker_profile.delisting_rules
                else None
            ),
        )
        pod_cache_dir = (
            (staged.fast_pit_root / "pod_cache" / options.experiment_id)
            if staged is not None
            else (Path(tempfile.gettempdir()) / f"autotrade_pod_cache_{options.experiment_id}")
        )

        def runner_factory(workspace_root: Path) -> PodCommandRunner:
            return PodCommandRunner(
                workspace_root,
                cache_root=pod_cache_dir,
                sandbox_spec=options.agent_sandbox,
                bind_mnt=bind_mnt,
            )

        main_gateway = llm or options.llm.build_gateway("main")
        subagent_gateway = llm or options.llm.build_gateway("subagent")
        compact_gateway = llm or options.llm.build_gateway("compact")
        developer = LLMResearchDeveloper(
            llm=main_gateway,
            subagent_llm=subagent_gateway,
            compact_llm=compact_gateway,
            context_compaction=options.llm.compaction,
            subagent_compaction=options.llm.compaction_for("subagent"),
            baseline_strategy=options.baseline_strategy,
            artifact_store=store,
            evaluator=evaluator,
            schedule=options.experiment.schedule,
            broker_profile=options.experiment.broker_profile,
            ledger=ledger,
            experiment_dir=options.experiment_dir,
            runtime_root=options.work_root / options.experiment_id,
            sandbox_spec=options.agent_sandbox,
            command_runner_factory=runner_factory,
            max_response_tokens=options.llm.max_tokens_for("main"),
            subagent_max_response_tokens=options.llm.max_tokens_for("subagent"),
            research_directive=options.experiment.research_directive,
            workspace_reference=options.experiment.workspace_reference,
            skill_library=options.experiment.skill_library,
            repo_root=options.repo_root,
        )
        pipeline = ExperimentPipeline(
            options.experiment,
            snapshots=snapshots,
            artifacts=store,
            evaluator=evaluator,
            developer=developer,
            trading_days=snapshots.trading_days,
            ledger=ledger,
        )
        plan = build_session_plan(
            forward={
                "start": options.experiment.geometry.forward_start,
                "forward_end": options.experiment.geometry.forward_end,
                "heldout_start": heldout.start,
                "replay_end": heldout.end,
                "requested_end": heldout.requested_end,
                "truncation_reason": heldout.truncation_reason,
            },
        )
        write_json_atomic(hitl / SCHEDULE_NAME, plan)
        sessions = planned_sessions()
        latest_skills_snapshot(ledger.read(), experiment_dir=options.experiment_dir)
        bootstrap.stop()

        def execute(session: PlannedSession, context: SessionContext) -> None:
            if session.kind == "research":
                pipeline.run_research_session(session_context=context)
            else:
                pipeline.run_forward(session_context=context)

        interactive = InteractiveExperimentRunner(
            experiment_id=options.experiment_id,
            sessions=sessions,
            execute_session=execute,
            ledger=ledger,
            control_path=hitl / "control.json",
            status_path=status_path,
            ref_store=developer.ref_store,
            session_max_attempts=options.experiment.session_max_attempts,
        )
        result = interactive.run()
        if result["status"] != "complete":
            return {
                **result,
                "experiment_id": options.experiment_id,
                "experiment_dir": str(options.experiment_dir),
                "resume_state": resume_state,
            }

        payload = _terminal_status_payload(ledger, {"completed_at": utc_now("auto")})
        write_json_atomic(status_path, payload)
        readout = {
            **payload,
            "experiment_id": options.experiment_id,
            "experiment_dir": str(options.experiment_dir),
            "resume_state": resume_state,
            "fast_pit_root": str(staged.fast_pit_root) if staged is not None else None,
        }
        write_json_atomic(options.experiment_dir / ZENITH_READOUT_NAME, readout)
        # Clean ephemeral cache on completion; keep persistent experiment outputs intact.
        if staged is not None and staged.cache_root.is_dir():
            rmtree_keeping_file_modes(staged.cache_root)
        return readout
    except SystemExit as exc:
        bootstrap.stop()
        status = read_json_object(status_path, missing_ok=True)
        status.update(
            {
                "schema_version": 1,
                "state": ExperimentState.TERMINATED,
                "error": None,
                "terminated_at": utc_now("auto"),
            }
        )
        write_json_atomic(status_path, status)
        raise exc
    except Exception as exc:
        bootstrap.stop()
        write_json_atomic(
            status_path,
            {
                "schema_version": 1,
                "state": ExperimentState.FAILED,
                "pid": os.getpid(),
                "failed_at": utc_now("auto"),
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--request",
        type=Path,
        help="JSON file of console create parameters (required on first run).",
    )
    parser.add_argument(
        "--experiment-id",
        help="Experiment id to resume when --request is omitted.",
    )
    parser.add_argument(
        "--experiments-root",
        type=Path,
        default=REPO_ROOT / "experiments",
        help="Durable experiments directory (e.g. /personal_fast_storage/auto-trade/experiments).",
    )
    parser.add_argument(
        "--work-root",
        type=Path,
        default=REPO_ROOT / ".runtime/sandboxes",
        help="Persistent sandbox workspace root for resume continuity.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--pit-seed-dir",
        type=Path,
        help="Staged PIT view seed directory or .tar.zst/.tar.gz/.tar archive.",
    )
    parser.add_argument(
        "--shm-pit-root",
        type=Path,
        default=DEFAULT_SHM_PIT_ROOT,
        help=f"Primary fast staging root (default: {DEFAULT_SHM_PIT_ROOT}).",
    )
    parser.add_argument(
        "--tmp-pit-root",
        type=Path,
        default=DEFAULT_TMP_PIT_ROOT,
        help=f"Fallback fast staging root (default: {DEFAULT_TMP_PIT_ROOT}).",
    )
    parser.add_argument(
        "--no-stage-pit",
        action="store_true",
        help="Use a directory --pit-seed-dir in place without copying into /dev/shm.",
    )
    parser.add_argument(
        "--allow-no-pretrained",
        action="store_true",
        help="Allow creation without a local data/pretrained store (for compact Zenith pods).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    signal.signal(signal.SIGTERM, _terminate)
    args = build_parser().parse_args(argv)
    request = read_json_object(args.request) if args.request is not None else None
    try:
        result = run_zenith_experiment(
            request=request,
            experiment_id=args.experiment_id,
            experiments_root=args.experiments_root,
            work_root=args.work_root,
            repo_root=args.repo_root,
            pit_seed_source=args.pit_seed_dir,
            shm_pit_root=args.shm_pit_root,
            tmp_pit_root=args.tmp_pit_root,
            stage_to_fast=not args.no_stage_pit,
            allow_no_pretrained=args.allow_no_pretrained,
        )
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        print(f"zenith session terminated: exit {code}", file=sys.stderr)
        return code
    except Exception as exc:  # noqa: BLE001 - CLI entrypoint reports any failure cleanly
        print(f"zenith session failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
