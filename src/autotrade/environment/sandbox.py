"""The sandbox containers' boundary and the Agent session's container.

``SandboxSpec`` is one container's boundary (image, user, CPU, memory, PIDs,
scratch, GPUs), shared by the Agent session's persistent container and every
strategy container; ``SandboxConfig`` adds a strategy container's call limits
and state quota. ``LocalSandbox`` lays out the host tree the session mounts and
``DockerSandbox`` runs that session container. Trees containers wrote into are
removed with ``remove_sandbox_tree``. The strategy container itself is
``executor.DockerStrategyExecutor``.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import shutil
import stat
import subprocess
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path

from autotrade.common.records import (
    dataclass_from_record,
    dataclass_record,
    write_json_atomic,
)
from autotrade.common.time import utc_now

from .commands import (
    HOST_TIMEOUT_BUFFER_SECONDS,
    CommandResult,
    run_limited_capture,
    with_container_timeout,
)
from .gpu import GpuUnavailableError, device_request, host_gpu_name
from .pretrained import pretrained_pin, require_pretrained_store
from .runtime import (
    ARTIFACT_TOP_LEVEL,
    HOST_RUN_MANIFEST_NAME,
    RUNTIME_CACHE_DIR_NAMES,
    RUNTIME_CACHE_SUFFIXES,
    SandboxPaths,
    chmod_tree,
    link_or_copy,
    new_id,
    rmtree_keeping_file_modes,
)

DEFAULT_IMAGE = "autotrade-sandbox:latest"


@contextmanager
def attached_stdin(data: bytes = b"") -> Iterator[int]:
    """The stdin of one attached ``docker run -i`` / ``docker exec -i``.

    The Docker client half-closes its attach stream once its stdin ends, and a
    daemon reached through a socket proxy that cannot half-close then drops
    everything the process writes afterwards: the command prints nothing and
    exits 0. So the stream must not end while the command runs. The yielded
    descriptor is a pipe holding ``data`` that stays open until the block
    exits, after the command returned; a payload that needs EOF gets it from
    an in-band byte count instead (``_EXEC_PAYLOAD``). ``data`` is buffered in
    the pipe up front, so no writer outlives the call; more than the pipe can
    be grown to hold fails here, explicitly.
    """

    read_fd, write_fd = os.pipe()
    try:
        if data:
            fcntl.fcntl(write_fd, fcntl.F_SETPIPE_SZ, len(data))
            view = memoryview(data)
            while view:
                view = view[os.write(write_fd, view):]
        yield read_fd
    finally:
        os.close(read_fd)
        os.close(write_fd)


# Wall clock for the container that deletes what the host cannot; one that
# outlives it is removed by name.
_PURGE_TIMEOUT_SECONDS = 300.0


def remove_sandbox_tree(path: Path, spec: SandboxSpec | None = None) -> bool:
    """Remove a directory tree sandbox containers wrote into.

    Host-owned directories are unlocked and removed first. Files a container
    created belong to its subuid, so what remains is deleted from a
    root-in-userns container, which can see those ids, started from ``spec``'s
    Docker executable and image (an experiment's pinned image) without a pull;
    without a spec, from ``docker`` and ``DEFAULT_IMAGE``. Returns True when
    the tree is gone.
    """

    target = Path(path)
    # Snapshot directories are 0555 and a payload may be a hard link into a
    # shared PIT view, so only the directories are unlocked.
    rmtree_keeping_file_modes(target, ignore_errors=True)
    if not target.exists():
        return True
    docker = spec.docker_executable if spec is not None else "docker"
    name = new_id("admpurge")
    try:
        subprocess.run(
            [
                docker,
                "run",
                "--pull",
                "never",
                "--rm",
                "--name",
                name,
                "--user",
                "0",
                "--network=none",
                "-v",
                f"{target}:/purge",
                spec.image if spec is not None else DEFAULT_IMAGE,
                "sh",
                "-c",
                "rm -rf /purge/* /purge/.[!.]* /purge/..?*",
            ],
            capture_output=True,
            text=True,
            timeout=_PURGE_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        # The killed client leaves its container running.
        try:
            subprocess.run(
                [docker, "rm", "--force", name],
                capture_output=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass
    except (OSError, subprocess.SubprocessError):
        pass
    rmtree_keeping_file_modes(target, ignore_errors=True)
    return not target.exists()


# Trusted research tooling bind-mounted read-only into the Agent session: the
# signal screen and fast cost-aware portfolio simulator are self-contained
# scripts (numpy/pandas/pyarrow, all in the image), so shipping them is a mount,
# not an image rebuild. The mount paths are the single source the experiment
# facts and docs quote; LocalSandbox also stages read-only links under
# ``<session_root>/tools/`` for local/trusted mode.
SCREENING_TOOL_SOURCE = Path(__file__).resolve().parent / "screening" / "screen.py"
SCREENING_TOOL_MOUNT = "/mnt/tools/screen.py"
PORTFOLIO_SIM_TOOL_SOURCE = Path(__file__).resolve().parent / "screening" / "sim_portfolio.py"
PORTFOLIO_SIM_TOOL_MOUNT = "/mnt/tools/sim_portfolio.py"
RESEARCH_TOOL_SOURCES: dict[str, Path] = {
    "screen.py": SCREENING_TOOL_SOURCE,
    "sim_portfolio.py": PORTFOLIO_SIM_TOOL_SOURCE,
}
# Where the Agent session sees the generation of the pretrained-model store
# (``environment.pretrained``) its experiment pinned; a strategy sees the same
# directory as ``context.pretrained_dir``.
PRETRAINED_SESSION_MOUNT = "/mnt/pretrained"

RUNTIME_ENV_SCHEMA_VERSION = 2
_MEMORY_LIMIT = re.compile(r"^[1-9][0-9]*(?:[kKmMgG])?$")
_IMAGE_TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/+-]{0,200}$")


# Numeric-thread ceiling for BOTH containers. Without an explicit cap
# NumPy/OpenBLAS size their pools by the number of cores the HOST exposes
# (192 here), fill the container's PID slot and leave PyArrow/jemalloc unable
# to create the threads they need. The CPU quota is the real bound; this is
# the ceiling above which more threads only cost PIDs.
MAX_CONTAINER_THREADS = 16


def container_numeric_env(cpus: float) -> dict[str, str]:
    """Numeric-library environment for a container with ``cpus`` of quota.

    One source for the Agent session container and the strategy container:
    the Agent runs the same pandas/pyarrow/duckdb stack under ``shell`` that a
    strategy runs under ``fit``, and the mounted refs promise both are capped.
    NumPy's huge-page hint is off: the host runs transparent hugepages in
    ``always`` mode with ``defrag=madvise`` and other tenants keep its memory
    fragmented, so every large array madvised MADV_HUGEPAGE stalls in
    synchronous compaction (a 2 GiB copy over 120 s against 4 s without the
    hint, 2026-11-10); host processes get the same from the quant
    interpreter's site hook (docs/deployment.md 环境准备).
    """

    limit = str(max(1, min(MAX_CONTAINER_THREADS, math.ceil(cpus))))
    return {
        "MKL_NUM_THREADS": limit,
        "NUMEXPR_NUM_THREADS": limit,
        "NUMPY_MADVISE_HUGEPAGE": "0",
        "OMP_NUM_THREADS": limit,
        "OPENBLAS_NUM_THREADS": limit,
    }


class GpuMode(StrEnum):
    """A GPU request that names no device yet: whoever starts the container
    pins them first (an experiment's worker the cards the console claimed,
    ``pipelines.worker.load_worker_options``; anything else
    ``pipelines.hitl_state.select_gpus``), and a container still on it
    refuses to start."""

    AUTO = "auto"


# Scratch inside the read-only strategy container: ``/tmp``, sized for
# multi-process training inside ``fit``, whose spills and intermediate parquet
# files fail on a small ``/tmp``. The session container keeps its own, smaller
# one (``SandboxSpec.tmpfs_size``).
STRATEGY_TMPFS_SIZE = "2g"


@dataclass(frozen=True)
class SandboxSpec:
    """One sandbox container's boundary: the Agent session's persistent
    container, or a strategy container (``SandboxConfig.spec``)."""

    image: str = DEFAULT_IMAGE
    build_generation_id: str = ""
    user: str = "61000:61000"
    network: str = "none"
    # The same CPU and memory boundary for the session container and the
    # strategy container, so a session that profiles its ``fit`` under ``shell``
    # measures against the very ceiling the formal replay enforces; the pair is
    # published as the run facts ``budgets.strategy_cpus`` and
    # ``budgets.strategy_memory_bytes``. Both containers also pass ``memory`` as
    # ``--memory-swap``: with no swap above it the cap is a boundary the
    # container fails at rather than a slope it pages down, so it is sized for
    # what a ``fit`` needs, an in-process vLLM engine included. It is a
    # ceiling, not a reservation: the host relies on concurrent containers not
    # all filling it at once.
    cpus: float = 8.0
    memory: str = "32g"
    # A fork-bomb guard, not a budget. It counts threads as well as processes,
    # and a vLLM engine run tensor parallel across two cards (its engine and two
    # GPU worker processes) needs about 280.
    pids: int = 1024
    # ``/tmp``: the session's own default; a strategy container gets
    # ``STRATEGY_TMPFS_SIZE``. Both are charged to the container's own
    # ``memory`` cap, and only what it actually writes.
    tmpfs_size: str = "1g"
    # ``/dev/shm``, sized for multi-process training: a torch
    # ``DataLoader(num_workers>0)`` and joblib's memmapped parallel backend
    # both fail on Docker's 64 MB default, and so does a model server the
    # session runs across its cards (``vllm serve`` with tensor parallel).
    shm_size: str = "2g"
    # The GPU request: None runs CPU-only, ``GpuMode.AUTO`` asks for
    # ``gpu_count`` devices and names none yet, a tuple pins exactly
    # ``gpu_count`` devices. A strategy container carries its experiment's
    # request, because ``fit(context)`` runs there rather than in the session.
    gpu: GpuMode | tuple[int, ...] | None = GpuMode.AUTO
    gpu_count: int = 1
    gpu_name_filter: str | None = field(default_factory=host_gpu_name)
    docker_executable: str = "docker"
    # The generation of the pretrained store the experiment pinned
    # (``environment.pretrained``): set, the container mounts that generation's
    # directory read-only after comparing its manifest; empty, it mounts nothing.
    pretrained_manifest_sha256: str = ""

    def __post_init__(self) -> None:
        _validate_explicit_image_tag(self.image)
        pretrained_pin(self.pretrained_manifest_sha256)
        if self.build_generation_id:
            try:
                generation = uuid.UUID(self.build_generation_id)
            except ValueError as exc:
                raise ValueError("sandbox build_generation_id must be UUID4") from exc
            if generation.version != 4 or str(generation) != self.build_generation_id:
                raise ValueError("sandbox build_generation_id must be canonical UUID4")
        if not self.user.strip() or not self.docker_executable.strip():
            raise ValueError("sandbox user and Docker executable must be non-empty")
        if self.network != "none":
            raise ValueError("ordinary Agent sandboxes require network='none'")
        if isinstance(self.cpus, bool) or not math.isfinite(self.cpus) or self.cpus <= 0:
            raise ValueError("sandbox cpus must be a positive finite number")
        if not all(
            _MEMORY_LIMIT.fullmatch(value)
            for value in (self.memory, self.tmpfs_size, self.shm_size)
        ):
            raise ValueError("invalid Docker memory limit")
        if isinstance(self.pids, bool) or not isinstance(self.pids, int) or self.pids <= 0:
            raise ValueError("sandbox pids must be a positive integer")
        if (
            isinstance(self.gpu_count, bool)
            or not isinstance(self.gpu_count, int)
            or self.gpu_count < 0
        ):
            raise ValueError("sandbox gpu_count must be a non-negative integer")
        if self.gpu is None:
            # A CPU-only container holds no device, whatever count it was given.
            object.__setattr__(self, "gpu_count", 0)
            return
        if self.gpu_count <= 0:
            raise ValueError("gpu_count must be a positive integer when GPUs are requested")
        if isinstance(self.gpu, str):
            object.__setattr__(self, "gpu", GpuMode(self.gpu))
        elif not isinstance(self.gpu, tuple) or any(
            isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in self.gpu
        ):
            raise ValueError("sandbox gpu must be None, 'auto' or a tuple of device indexes")
        elif len(self.gpu) != self.gpu_count:
            raise ValueError("sandbox gpu must pin exactly gpu_count devices")

    @property
    def memory_bytes(self) -> int:
        """``memory`` as the byte count the container's cgroup will carry.

        The same number a replay reports as ``memory_limit_bytes``, so the
        session compares its measured peak against the ceiling in the same
        unit instead of parsing a Docker suffix itself.
        """

        return _memory_limit_bytes(self.memory)

    def devices(self) -> list[int]:
        """The devices this container attaches: the ones it was given.

        Choosing a device is not the Environment's (``environment.gpu``). There
        is no CPU fallback either -- ``fit(context)`` training on a device the
        experiment did not get would be a different computation reported as the
        same result -- so a request that names no device raises
        ``GpuUnavailableError``.
        """

        if self.gpu is None:
            return []
        if self.gpu == GpuMode.AUTO:
            raise GpuUnavailableError(
                f"this container asks for {self.gpu_count} GPU(s) and was given no "
                "device: an experiment's worker attaches the cards the console claimed for it, "
                "and anything else takes its cards from pipelines.hitl_state.select_gpus"
            )
        return list(self.gpu)

    def boundary_args(
        self,
        *,
        labels: Mapping[str, str],
        gpu_indices: Sequence[int],
        env: Sequence[tuple[str, str]] = (),
    ) -> list[str]:
        """The ``docker run`` flags the session and the strategy container share:
        the network, user and filesystem boundary, the limits, the labels, the
        devices and the environment (``env`` ahead of the thread counts)."""

        args = [
            "--network", self.network, "--user", self.user, "--read-only",
            # exec: Triton compiles the launcher modules of its kernels into
            # its cache under /tmp (the image's TRITON_CACHE_DIR) and loads
            # them from there; Docker mounts a tmpfs noexec unless told.
            "--tmpfs", f"/tmp:rw,exec,nosuid,nodev,size={self.tmpfs_size}",
            # Shared memory for multi-process training inside fit(context):
            # without it Docker's 64 MB default makes a torch DataLoader with
            # workers or a joblib memmapped backend fail on a container that
            # otherwise has 8 CPUs to use.
            "--shm-size", self.shm_size,
            # Swap ceiling equal to the memory cap: see ``memory`` for why the
            # two are the same number.
            "--cpus", f"{self.cpus:g}", "--memory", self.memory, "--memory-swap", self.memory,
            # No core files: a crashing process would write one into its
            # working directory, the /tmp scratch or a strategy's state
            # directory included, charged to the memory cap or the state quota.
            "--pids-limit", str(self.pids), "--ulimit", "core=0:0",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        ]
        for key, value in sorted(labels.items()):
            args.extend(["--label", f"{key}={value}"])
        if gpu_indices:
            args.extend(["--gpus", device_request(gpu_indices)])
        for key, value in (*env, *sorted(container_numeric_env(self.cpus).items())):
            args.extend(["--env", f"{key}={value}"])
        return args

    def to_record(self) -> dict[str, object]:
        return dataclass_record(self)

    @classmethod
    def from_record(cls, record: object) -> SandboxSpec:
        return dataclass_from_record(cls, record)


_MEMORY_SUFFIX_BYTES = {"k": 1024, "m": 1024**2, "g": 1024**3}


def _memory_limit_bytes(value: str) -> int:
    suffix = value[-1].lower()
    if suffix in _MEMORY_SUFFIX_BYTES:
        return int(value[:-1]) * _MEMORY_SUFFIX_BYTES[suffix]
    return int(value)


# The label every container an experiment starts carries, so the console can
# list and reclaim them by experiment: the session container and the strategy
# container of every replay alike.
EXPERIMENT_LABEL = "adm.experiment"


def experiment_container_labels(
    experiment_id: str, *, run_id: str | None = None
) -> dict[str, str]:
    """Docker labels that tie a container to its experiment (and run)."""

    labels = {EXPERIMENT_LABEL: experiment_id}
    if run_id:
        labels["adm.run"] = run_id
    return labels


def _strategy_spec() -> SandboxSpec:
    return SandboxSpec(gpu=None, tmpfs_size=STRATEGY_TMPFS_SIZE)


@dataclass(frozen=True)
class SandboxConfig:
    """A strategy container: its boundary and the worker protocol's limits."""

    spec: SandboxSpec = field(default_factory=_strategy_spec)
    # Wall clock for one ``generate_orders(context)`` call (published as
    # ``strategy_inference_timeout_seconds``) and for one ``fit(context)``
    # call; the pipeline knob ``strategy_fit_timeout_seconds`` sets the latter.
    # Both start only once the worker holds the decision inputs, so neither
    # bills container scheduling or host-side request materialization to the
    # strategy. The defaults are runaway guards, an hour for either call: about
    # 60x the heaviest measured decision, so a genuine runaway still dies while
    # neither host contention nor a heavier method decides a verdict. The
    # system prompt states an experiment's two values as the floor of the
    # strategy's compute budget (``prompts.SESSION_BUDGET_ORIENTATION_BULLET``).
    timeout_seconds: float = 3600.0
    fit_timeout_seconds: float = 3600.0
    # Environment-side bound on bringing one strategy container up to its
    # request loop: container scheduling, interpreter start and the strategy
    # module import. Generous on purpose — a loaded host must not turn into a
    # strategy timeout — but finite, so a wedged Docker daemon or container
    # still fails explicitly instead of blocking the replay forever.
    startup_timeout_seconds: float = 900.0
    max_output_chars: int = 1_000_000
    # What the replay's state directory may hold on disk (Docker size syntax,
    # the experiment parameter ``strategy_state_disk``): the executor measures
    # the directory after every ``fit`` and ``generate_orders`` call and fails
    # the replay past it (``executor.StrategyStateExceeded``). 64 GiB is far
    # more than a strategy's working store needs -- a full seven-year panel of
    # 5,000 stocks with 200 float32 features is about 7 GB -- while concurrent
    # replays at the cap stay far below the disks the directories live on.
    state_disk: str = "64g"
    # Rendered as ``--label`` on the strategy container; the experiment's
    # labels from ``experiment_container_labels``.
    labels: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.spec, SandboxSpec):
            raise TypeError("SandboxConfig.spec must be a SandboxSpec")
        for name in ("timeout_seconds", "fit_timeout_seconds", "startup_timeout_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"sandbox {name} must be positive")
        if (
            isinstance(self.max_output_chars, bool)
            or not isinstance(self.max_output_chars, int)
            or self.max_output_chars <= 0
        ):
            raise ValueError("sandbox max_output_chars must be a positive integer")
        if not isinstance(self.state_disk, str) or not _MEMORY_LIMIT.fullmatch(self.state_disk):
            raise ValueError("sandbox state_disk must be a positive Docker size")

    @property
    def state_disk_bytes(self) -> int:
        """``state_disk`` in bytes, the unit a replay reports its state in
        (``state_quota_bytes`` beside ``peak_state_bytes``)."""

        return _memory_limit_bytes(self.state_disk)

    def on_devices(self, devices: tuple[int, ...] | None) -> SandboxConfig:
        """This boundary with its containers attaching exactly ``devices``.

        A leg of a concurrent batch replays on one card of the experiment's claim
        (``pipelines.session_tools.leg_cards``); None keeps every device the
        spec pins, which is what a replay running alone attaches.
        """

        if devices is None:
            return self
        return replace(
            self, spec=replace(self.spec, gpu=tuple(devices) or None, gpu_count=len(devices))
        )

    def to_record(self) -> dict[str, object]:
        return dataclass_record(self)

    @classmethod
    def from_record(cls, record: object) -> SandboxConfig:
        if not isinstance(record, Mapping):
            raise TypeError("SandboxConfig record must be a JSON object")
        return dataclass_from_record(
            cls, {**record, "spec": SandboxSpec.from_record(record.get("spec"))}
        )


class LocalSandbox:
    """Host layout mounted by a persistent Agent container."""

    def __init__(self, root: str | Path) -> None:
        self.paths = SandboxPaths(Path(root))
        self.tools_dir = self.paths.root / "tools"

    def prepare_layout(self) -> SandboxPaths:
        for path in (
            self.paths.snapshot_views, self.paths.current_snapshot,
            self.paths.parent_output, self.paths.parent_model_artifacts,
            self.paths.steps, self.paths.workspace,
            self.paths.runtime, self.tools_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
        self.tools_dir.chmod(0o755)
        for name, source in RESEARCH_TOOL_SOURCES.items():
            if source.is_file():
                staged = self.tools_dir / name
                if staged.exists() and staged.stat().st_nlink == 1:
                    staged.chmod(0o644)
                link_or_copy(source, staged)
                if staged.stat().st_nlink == 1:
                    staged.chmod(0o444)
        self.tools_dir.chmod(0o555)
        self.paths.agent.chmod(0o555)
        self.paths.artifacts.chmod(0o755)
        self.paths.runtime.chmod(0o700)
        self.paths.workspace.chmod(0o777)
        self.write_runtime_env(mode="local")
        return self.paths

    def write_runtime_env(
        self,
        *,
        mode: str,
        sandbox_spec: SandboxSpec | None = None,
        image_probe: dict[str, object] | None = None,
    ) -> Path:
        if mode not in {"local", "docker"}:
            raise ValueError(f"unsupported runtime mode: {mode}")
        tools = (
            {
                "screen": SCREENING_TOOL_MOUNT,
                "sim_portfolio": PORTFOLIO_SIM_TOOL_MOUNT,
            }
            if mode == "docker"
            else {
                "screen": str(self.tools_dir / "screen.py"),
                "sim_portfolio": str(self.tools_dir / "sim_portfolio.py"),
            }
        )
        record = {
            "schema_version": RUNTIME_ENV_SCHEMA_VERSION,
            "generated_at": utc_now("auto"),
            "mode": mode,
            "network": sandbox_spec.network if sandbox_spec else ("host" if mode == "local" else "none"),
            "sandbox_spec": sandbox_spec.to_record() if sandbox_spec else None,
            "image": dict(image_probe or {}),
            "tools": tools,
        }
        write_json_atomic(self.paths.runtime_env, record)
        self.paths.runtime_env.chmod(0o444)
        return self.paths.runtime_env

    def bind_snapshot_view(self, view_dir: Path) -> None:
        """Replace the mounted snapshot with a read-only hard-linked copy of
        ``view_dir``; the old view's links go without a chmod."""

        chmod_tree(
            link_copytree(view_dir, self.paths.current_snapshot),
            file_mode=0o444,
            dir_mode=0o555,
        )

    def collect_artifacts(self, dest_dir: Path) -> Path:
        """Collect runtime outputs into the host experiment run directory.

        Runtime separates trusted `/mnt/artifacts` from agent-writable
        `/mnt/agent`; the collected experiment directory keeps a flat layout
        for reports and ledgers. The formal working copies live inside the
        workspace (``workspace/output``, ``workspace/models``) and are
        collected with it; the formal record of a strategy is its revision
        in the artifact store, not this copy.
        """
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        if dest_dir.exists():
            raise FileExistsError(f"artifact collection target already exists: {dest_dir}")
        dest_dir.mkdir()
        for name in ARTIFACT_TOP_LEVEL:
            source = self.paths.artifacts / name
            if source.exists():
                _copy_path(source, dest_dir / name)
        if self.paths.host_run_manifest.exists():
            _copy_path(self.paths.host_run_manifest, dest_dir / HOST_RUN_MANIFEST_NAME)
        # ``workspace`` is collected best-effort — a single unreadable/special
        # file there is skipped and logged instead of aborting the collection.
        # A file over ARCHIVE_MAX_FILE_BYTES and the Pack copy in
        # WORKSPACE_REFS_DIR are left out and listed instead.
        workspace_source = self.paths.agent / _AGENT_WORKSPACE
        if workspace_source.exists():
            omitted: dict[str, int] = {}
            try:
                shutil.copytree(
                    workspace_source, dest_dir / _AGENT_WORKSPACE, symlinks=True,
                    ignore=_archive_ignore(workspace_source, omitted),
                )
            except (OSError, shutil.Error) as exc:
                _record_collect_skip(dest_dir, _AGENT_WORKSPACE, exc)
            if omitted:
                write_json_atomic(
                    dest_dir / WORKSPACE_OMITTED_NAME,
                    {
                        "max_file_bytes": ARCHIVE_MAX_FILE_BYTES,
                        "omitted": [
                            {"path": path, "bytes": size} for path, size in sorted(omitted.items())
                        ],
                    },
                )
        chmod_tree(dest_dir, file_mode=0o644, dir_mode=0o755)
        return dest_dir


def probe_image_runtime(image: str, *, docker_executable: str = "docker", timeout_seconds: float = 120.0) -> dict[str, object]:
    _validate_explicit_image_tag(image)
    script = "import json,platform; print(json.dumps({'python_version':platform.python_version()}))"
    with attached_stdin() as stdin:
        completed = subprocess.run(
            [docker_executable, "run", "--pull", "never", "--rm", "-i", "--network", "none", "--entrypoint", "python", image, "-c", script],
            stdin=stdin, capture_output=True, text=True, timeout=timeout_seconds, check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(f"sandbox image probe failed: {completed.stderr.strip()}")
    value = json.loads(completed.stdout)
    if not isinstance(value, dict):
        raise RuntimeError("sandbox image probe returned an invalid record")
    return value


# The workspace is shared through a bind mount, but the two sides are
# different users: `shell` runs as the container's `agent` (a subuid the host
# does not own), the typed writers (`tools.files`) run as the host project
# user. The host already keeps its own creations reachable from the container
# (0o666/0o777, `tools.files._SANDBOX_FILE_MODE`); a zero umask closes the
# reverse direction, so a file the Agent creates in `shell` stays editable by
# `write_file`/`edit_file` instead of arriving 0o644 and refusing them.
# The exec's own stdin stays open until it returns (``attached_stdin``), so the
# payload reads its input through `head -c "$0"`, the input's byte count: it
# gets exactly those bytes and then EOF, at once when there are none. The
# payload is handed to `sh` as positional parameters and is never re-parsed,
# and as the last command of the pipeline it owns the stdout, the stderr and
# the exit status (`timeout`'s 124 included).
_EXEC_PAYLOAD = ("sh", "-c", 'umask 0000; head -c "$0" | exec "$@"')


class DockerSandbox:
    """One persistent, network-disabled container for an Agent session."""

    def __init__(self, local: LocalSandbox, spec: SandboxSpec, labels: dict[str, str] | None = None) -> None:
        self.local = local
        self.spec = spec
        self.labels = {"adm.role": "agent-session", **dict(labels or {})}
        self.container = new_id("admsbx")
        self.session_id = new_id("sandbox_session")
        self.image_runtime: dict[str, object] = {}
        self.gpu_indices: list[int] = []
        # The pinned generation's directory, verified at start when the experiment pins one.
        self.pretrained_dir: Path | None = None
        self._started = False

    def docker_command(self) -> list[str]:
        paths = self.local.paths
        command = [
            self.spec.docker_executable, "run", "--pull", "never", "--detach", "--init",
            "--name", self.container,
            *self.spec.boundary_args(
                labels=self.labels,
                gpu_indices=self.gpu_indices,
                env=(
                    ("XDG_CACHE_HOME", "/tmp/cache"), ("PIP_CACHE_DIR", "/tmp/cache/pip"),
                    ("HF_HOME", "/tmp/cache/hf"), ("MPLCONFIGDIR", "/tmp/cache/mpl"),
                    # py_compile and compileall write bytecode whatever
                    # PYTHONDONTWRITEBYTECODE says, and a __pycache__ left under
                    # output/ or a candidate fails modification_check; the prefix
                    # sends every .pyc to the tmpfs instead.
                    ("PYTHONPYCACHEPREFIX", "/tmp/cache/pycache"),
                ),
            ),
        ]
        command.extend([
            "--mount", f"type=bind,src={paths.current_snapshot},dst=/mnt/snapshot,readonly",
            "--mount", f"type=bind,src={paths.artifacts},dst=/mnt/artifacts,readonly",
            "--mount", f"type=bind,src={SCREENING_TOOL_SOURCE},dst={SCREENING_TOOL_MOUNT},readonly",
            "--mount", f"type=bind,src={PORTFOLIO_SIM_TOOL_SOURCE},dst={PORTFOLIO_SIM_TOOL_MOUNT},readonly",
        ])
        if self.pretrained_dir is not None:
            command.extend([
                "--mount",
                f"type=bind,src={self.pretrained_dir},dst={PRETRAINED_SESSION_MOUNT},readonly",
            ])
        command.extend([
            "--mount", f"type=bind,src={paths.agent},dst=/mnt/agent",
            "--workdir", "/mnt/agent/workspace", self.spec.image, "sleep", "infinity",
        ])
        return command

    def start(self) -> str:
        if self._started:
            return self.container
        self.gpu_indices = self.spec.devices()
        if self.spec.pretrained_manifest_sha256:
            self.pretrained_dir = require_pretrained_store(self.spec.pretrained_manifest_sha256)
        self.image_runtime = probe_image_runtime(
            self.spec.image,
            docker_executable=self.spec.docker_executable,
        )
        completed = subprocess.run(
            self.docker_command(), capture_output=True, text=True, timeout=120, check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"failed to start persistent sandbox: {completed.stderr.strip()}")
        self._started = True
        self.local.write_runtime_env(
            mode="docker",
            sandbox_spec=self.spec,
            image_probe={
                "image_ref": self.spec.image,
                "build_generation_id": self.spec.build_generation_id or None,
                "session_id": self.session_id,
                "runtime": self.image_runtime,
            },
        )
        return self.container

    def exec_limited(
        self,
        argv: Sequence[str],
        *,
        cwd: str = ".",
        timeout_seconds: float = 30.0,
        max_output_chars: int,
        input_text: str | None = None,
    ) -> CommandResult:
        data = (input_text or "").encode("utf-8")
        command = self._exec_command(
            with_container_timeout(argv, timeout_seconds), cwd=cwd, input_bytes=len(data)
        )
        with attached_stdin(data) as stdin:
            return run_limited_capture(
                command,
                timeout_seconds=timeout_seconds + HOST_TIMEOUT_BUFFER_SECONDS,
                max_output_chars=max_output_chars,
                stdin=stdin,
            )

    def _exec_command(
        self, argv: Sequence[str], *, cwd: str, input_bytes: int
    ) -> list[str]:
        if not self._started:
            raise RuntimeError("persistent sandbox is not started")
        relative = Path(cwd)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("sandbox cwd must stay inside the workspace")
        work = Path("/mnt/agent/workspace") / relative
        return [
            self.spec.docker_executable,
            "exec",
            "--user",
            self.spec.user,
            "--workdir",
            str(work),
            "-i",
            self.container,
            *_EXEC_PAYLOAD,
            str(input_bytes),
            *map(str, argv),
        ]

    def stop(self) -> None:
        if not self._started:
            return
        completed = subprocess.run(
            [self.spec.docker_executable, "rm", "--force", self.container],
            capture_output=True, text=True, timeout=60, check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"failed to destroy persistent sandbox: {completed.stderr.strip()}")
        self._started = False


def link_copytree(source: str | Path, dest: str | Path) -> Path:
    """Replace ``dest`` with a hard-linked copy of ``source``. The old files
    may be links to frozen files elsewhere (a published step tree links the
    session's node snapshots, a mounted snapshot the shared PIT view), so they
    go without a chmod."""

    source, dest = Path(source), Path(dest)
    rmtree_keeping_file_modes(dest)
    shutil.copytree(source, dest, copy_function=link_or_copy)
    return dest


# Transient caches/tooling dirs are scratch, not experiment artifacts. They are
# also often written by the container user with restrictive perms (e.g. pip's
# 0600 cache), which the host collector cannot read; archiving them is both
# wrong and a copy failure. Excluded from artifact collection.
_COLLECT_IGNORE = shutil.ignore_patterns(
    ".cache",
    ".nv",
    *RUNTIME_CACHE_DIR_NAMES,  # __pycache__ (shared with artifacts._is_runtime_cache)
    *(f"*{_suffix}" for _suffix in RUNTIME_CACHE_SUFFIXES),  # *.pyc, *.pyo
    ".git",
    ".hg",
    ".svn",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".ipynb_checkpoints",
    "node_modules",
    ".venv",
    ".conda",
    ".npm",
)


# The single agent-writable tree under /mnt/agent.
_AGENT_WORKSPACE = "workspace"

# A workspace file larger than this stays out of the session's archived
# workspace and is listed, by its path in the workspace and its size, in
# WORKSPACE_OMITTED_NAME beside it; nothing is written when nothing is left
# out. Agents keep multi-GiB derived arrays in the workspace (title
# embeddings, feature panels, caches): archived whole at the end of every
# attempt they were stored twice under the instance's hard quota and crossed
# the sync link with the experiment. Every file over 8 MiB in the 2026-11
# archives was such an array (.npy, .parquet, .npz, .pt) and none was under
# output/, models/ or skills/; the archive's readers need none of them (the
# formal strategy is its revision in the artifact store, the skills tree is
# capped far below this, a resume continues in the live session root).
ARCHIVE_MAX_FILE_BYTES = 64 * 2**20
WORKSPACE_OMITTED_NAME = f"{_AGENT_WORKSPACE}.omitted.json"
# The workspace's copy of the experiment's Pack, tracked files and verified
# payload, re-made from the repository and the payload store at every session
# start. It stays out of the archive too (a payload is up to 512 MiB of
# reproducible bytes per attempt) and is listed in WORKSPACE_OMITTED_NAME as
# "refs/" with the bytes of its files; nothing reads it from an archive.
WORKSPACE_REFS_DIR = "refs"


def _copy_path(source: Path, dest: Path) -> None:
    if source.is_dir():
        shutil.copytree(source, dest, symlinks=True, ignore=_COLLECT_IGNORE)
    else:
        shutil.copy2(source, dest)


def _archive_ignore(root: Path, omitted: dict[str, int]):
    """``_COLLECT_IGNORE`` plus every regular file over ARCHIVE_MAX_FILE_BYTES,
    each of which is recorded in ``omitted`` by its path under ``root``, and
    the directory WORKSPACE_REFS_DIR at the top of ``root``, recorded as
    ``refs/`` with the bytes of the regular files under it.

    A symbolic link or a special file is not measured: the copy keeps the
    link and records a special file as a collection error, as before.
    """

    def ignore(directory: str, names: list[str]) -> set[str]:
        ignored = set(_COLLECT_IGNORE(directory, names))
        for name in names:
            if name in ignored:
                continue
            path = Path(directory) / name
            try:
                status = path.lstat()
            except OSError:
                continue  # gone or unreadable: the copy itself reports it
            if name == WORKSPACE_REFS_DIR and path.parent == root and stat.S_ISDIR(status.st_mode):
                ignored.add(name)
                omitted[f"{name}/"] = _tree_file_bytes(path)
            elif stat.S_ISREG(status.st_mode) and status.st_size > ARCHIVE_MAX_FILE_BYTES:
                ignored.add(name)
                omitted[path.relative_to(root).as_posix()] = status.st_size
        return ignored

    return ignore


def _tree_file_bytes(root: Path) -> int:
    """The bytes of the regular files under ``root``; what cannot be read
    counts nothing."""

    total = 0
    for directory, _dirs, files in os.walk(root):
        for name in files:
            try:
                status = os.lstat(os.path.join(directory, name))
            except OSError:
                continue
            if stat.S_ISREG(status.st_mode):
                total += status.st_size
    return total


def _record_collect_skip(dest_dir: Path, name: str, exc: Exception) -> None:
    """Record a best-effort collection skip so a partially-collected workspace is
    visible in the run directory rather than silently dropped."""
    try:
        (dest_dir / f"{name}.collect_error.txt").write_text(
            f"{type(exc).__name__}: {exc}\n", encoding="utf-8"
        )
    except OSError:
        pass


def _validate_explicit_image_tag(image: str) -> None:
    value = image.strip()
    final_segment = value.rsplit("/", maxsplit=1)[-1]
    if not _IMAGE_TAG.fullmatch(value) or "@" in value or ":" not in final_segment:
        raise ValueError("sandbox image must be an explicit local tag")


__all__ = [
    "ARCHIVE_MAX_FILE_BYTES",
    "DEFAULT_IMAGE",
    "EXPERIMENT_LABEL",
    "PORTFOLIO_SIM_TOOL_MOUNT",
    "PORTFOLIO_SIM_TOOL_SOURCE",
    "PRETRAINED_SESSION_MOUNT",
    "RESEARCH_TOOL_SOURCES",
    "SCREENING_TOOL_MOUNT",
    "SCREENING_TOOL_SOURCE",
    "WORKSPACE_OMITTED_NAME",
    "WORKSPACE_REFS_DIR",
    "DockerSandbox",
    "GpuMode",
    "LocalSandbox",
    "SandboxConfig",
    "SandboxSpec",
    "attached_stdin",
    "container_numeric_env",
    "experiment_container_labels",
    "link_copytree",
    "probe_image_runtime",
]
