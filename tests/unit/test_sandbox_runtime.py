from __future__ import annotations

import errno
import json
import os
import stat
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from autotrade.common.records import write_json_atomic
from autotrade.environment import artifacts, strategy_worker
from autotrade.environment.artifacts import (
    ArtifactError,
    ArtifactSnapshotUnstable,
    FilesystemArtifactStore,
    artifact_fingerprint,
    copy_artifact,
    copy_model_artifacts,
    modification_delta,
    readonly_baseline,
    restore_working_artifacts_writable,
)
from autotrade.environment.commands import PersistentCommandRunner, run_limited_capture
from autotrade.environment.container_stats import ContainerResourceMonitor
from autotrade.environment.executor import (
    DockerStrategyExecutor,
    GpuMemoryContention,
    StrategyCall,
    StrategyExecutionError,
    StrategyMemoryExceeded,
    StrategyRaised,
    StrategyStateExceeded,
    attach_strategy_resources,
    caused_by,
    discard_strategy_state,
    strategy_resource_usage,
    strategy_resources_of,
)
from autotrade.environment.gpu import MIN_FREE_GPU_MEMORY_MIB, GpuUnavailableError
from autotrade.environment.replay.market import DailyMarketData
from autotrade.environment.replay.stats import compute_return_stats
from autotrade.environment.runtime import chmod_tree
from autotrade.environment.sandbox import (
    ARCHIVE_MAX_FILE_BYTES,
    EXPERIMENT_LABEL,
    SCREENING_TOOL_MOUNT,
    SCREENING_TOOL_SOURCE,
    STRATEGY_TMPFS_SIZE,
    WORKSPACE_OMITTED_NAME,
    DockerSandbox,
    GpuMode,
    LocalSandbox,
    SandboxConfig,
    SandboxSpec,
    attached_stdin,
    container_numeric_env,
    experiment_container_labels,
    link_copytree,
)
from autotrade.environment.sandbox_images import prepare_experiment_sandbox_image
from autotrade.environment.strategy import (
    CN_TZ,
    AccountSnapshot,
    StrategyContext,
    StrategySchedule,
    validate_order_payload,
)
from autotrade.environment.strategy_loader import StrategyLoadError
from autotrade.environment.strategy_worker import BarStream, WorkerProtocolError
from autotrade.environment.tools.base import CommandResult
from autotrade.environment.tools.files import EditFileTool, WriteFileTool
from autotrade.environment.tools.workspace import SafeWorkspace
from autotrade.pipelines import DailyStrategyPipeline, StrategyExperimentConfig
from autotrade.pipelines.hitl_state import (
    free_gpus,
    gpu_claims,
    proc_start_ticks,
    running_experiments,
    select_gpus,
    write_gpu_claim,
)
from autotrade.pipelines.session_tools import resource_reading
from autotrade.pipelines.worker import strategy_sandbox_from_spec
from tests.unit.support.fixtures_sandbox import _executor_for_process

from .support.fixtures_sandbox import real_docker
from .support.gpu_probe import gpu_roster, stubbed_gpu_probe


def _strategy(tmp_path: Path, source: str = "def generate_orders(context):\n    return []\n") -> Path:
    path = tmp_path / "main.py"
    path.write_text(source, encoding="utf-8")
    return path


def _context() -> StrategyContext:
    return StrategyContext(
        inference_at=datetime(2026, 1, 2, 8, 30, tzinfo=CN_TZ),
        bars=(),
        account=AccountSnapshot(cash=10_000, positions={}),
    )


def _wire_request(
    context: StrategyContext,
    *,
    sequence: int = 0,
    reset: bool = True,
    base_count: int = 0,
    bars: list[dict[str, object]] | None = None,
    total_count: int | None = None,
) -> dict[str, object]:
    record = context.to_record()
    full_bars = record.pop("bars")
    assert isinstance(full_bars, list)
    delta = full_bars if bars is None else bars
    return {
        "type": "execute",
        "sequence": sequence,
        "reset": reset,
        "base_count": base_count,
        "total_count": base_count + len(delta) if total_count is None else total_count,
        "context": record,
        "bars": delta,
    }


def _strategy_config(**fields: object) -> SandboxConfig:
    """A strategy sandbox from ``SandboxConfig`` and ``SandboxSpec`` fields alike,
    on the strategy container's defaults."""

    clocks = {
        name: fields.pop(name)
        for name in (
            "timeout_seconds", "fit_timeout_seconds", "startup_timeout_seconds", "max_output_chars", "state_disk"
        )
        if name in fields
    }
    spec = SandboxSpec(**{"gpu": None, "tmpfs_size": STRATEGY_TMPFS_SIZE, **fields})
    return SandboxConfig(spec=spec, **clocks)


def test_persistent_sandbox_command_has_bounded_explicit_identity_mounts(tmp_path: Path):
    local = LocalSandbox(tmp_path / "session")
    local.prepare_layout()
    sandbox = DockerSandbox(local, SandboxSpec(gpu=None), labels={"adm.experiment": "exp1"})
    command = sandbox.docker_command()
    assert command[:5] == ["docker", "run", "--pull", "never", "--detach"]
    assert "--read-only" in command
    # Docker mounts a tmpfs noexec unless told; Triton loads the launcher
    # modules it compiles from its cache there.
    assert command[command.index("--tmpfs") + 1] == "/tmp:rw,exec,nosuid,nodev,size=1g"
    # The strategy container's /dev/shm, for a model server the session runs
    # tensor parallel; Docker's 64 MB default is too small for it.
    assert command[command.index("--shm-size") + 1] == SandboxSpec().shm_size
    assert command[command.index("--network") + 1] == "none"
    assert command[command.index("--cap-drop") + 1] == "ALL"
    assert command[command.index("--security-opt") + 1] == "no-new-privileges"
    rendered = " ".join(command)
    assert "/var/run/docker.sock" not in rendered
    assert ".git" not in rendered
    assert "adm.experiment=exp1" in command
    # The signal screen rides in as a read-only bind of the repo file, so the
    # Agent can run it without an image rebuild and cannot alter it.
    assert SCREENING_TOOL_SOURCE.is_file()
    assert f"type=bind,src={SCREENING_TOOL_SOURCE},dst={SCREENING_TOOL_MOUNT},readonly" in command
    assert SCREENING_TOOL_MOUNT == "/mnt/tools/screen.py"


def test_both_containers_cap_numeric_threads_from_the_same_cpu_quota(tmp_path: Path):
    """Without the cap NumPy/OpenBLAS size their pools by the host's 192 cores
    and fill the container's PID slot. The Agent runs the same stack under
    ``shell`` that a strategy runs under ``fit``, and the mounted model refs
    promise the session container is capped too."""

    local = LocalSandbox(tmp_path / "session")
    local.prepare_layout()

    def env_of(command: list[str]) -> dict[str, str]:
        pairs = [command[i + 1] for i, value in enumerate(command) if value == "--env"]
        return dict(pair.split("=", 1) for pair in pairs)

    numeric = container_numeric_env(8.0)
    assert numeric == {
        "MKL_NUM_THREADS": "8",
        "NUMEXPR_NUM_THREADS": "8",
        "NUMPY_MADVISE_HUGEPAGE": "0",
        "OMP_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
    }
    session = env_of(DockerSandbox(local, SandboxSpec(cpus=8.0, gpu=None)).docker_command())
    assert {key: session[key] for key in numeric} == numeric
    # The caches the session container also needs are untouched.
    assert session["XDG_CACHE_HOME"] == "/tmp/cache"

    package = tmp_path / "package"
    package.mkdir()
    strategy = _strategy(package)
    with patch.object(DockerStrategyExecutor, "_start"):
        executor = DockerStrategyExecutor(strategy, _strategy_config(cpus=8.0))
    assert env_of(executor.docker_command()) == numeric
    executor.close()

    # A fractional quota rounds up, and the ceiling holds above it.
    capped = env_of(DockerSandbox(local, SandboxSpec(cpus=64.0, gpu=None)).docker_command())
    assert capped["OMP_NUM_THREADS"] == "16"
    tiny = env_of(DockerSandbox(local, SandboxSpec(cpus=0.5, gpu=None)).docker_command())
    assert tiny["OMP_NUM_THREADS"] == "1"


def test_a_syntax_check_in_the_session_shell_leaves_no_bytecode_in_the_workspace(tmp_path: Path):
    """``python -m py_compile`` writes ``__pycache__`` beside its source even
    under the image's PYTHONDONTWRITEBYTECODE, and modification_check then
    refuses the package (31 of 34 such refusals followed one). The session
    container sends bytecode to its tmpfs instead."""

    local = LocalSandbox(tmp_path / "session")
    local.prepare_layout()
    command = DockerSandbox(local, SandboxSpec(gpu=None)).docker_command()
    pairs = [command[i + 1] for i, value in enumerate(command) if value == "--env"]
    prefix = dict(pair.split("=", 1) for pair in pairs)["PYTHONPYCACHEPREFIX"]
    assert prefix.startswith("/tmp/") and "/tmp:rw" in " ".join(command)

    source = tmp_path / "output" / "lib" / "score.py"
    source.parent.mkdir(parents=True)
    source.write_text("VALUE = 1\n", encoding="utf-8")
    environment = {
        key: value for key, value in os.environ.items() if key != "PYTHONPYCACHEPREFIX"
    }
    environment["PYTHONDONTWRITEBYTECODE"] = "1"

    def compiles_into_the_package(**extra: str) -> bool:
        subprocess.run(
            [sys.executable, "-m", "py_compile", str(source)],
            env={**environment, **extra},
            check=True,
        )
        return (source.parent / "__pycache__").exists()

    # The same variable, rooted in the test's own directory.
    assert not compiles_into_the_package(PYTHONPYCACHEPREFIX=str(tmp_path / "cache"))
    assert compiles_into_the_package()


def test_both_containers_pin_swap_to_their_memory_cap(tmp_path: Path):
    """Docker's default grants a container as much swap again as its memory
    cap, and the cap then degrades into paging: two live session sandboxes were
    measured sitting at exactly their then-8 GiB cap with GiB of anonymous memory
    swapped out and no OOM kill. The published cap has to be the boundary, so
    both containers pass it as ``--memory-swap`` as well -- the same value, not
    a second literal that can drift from it."""

    local = LocalSandbox(tmp_path / "session")
    local.prepare_layout()
    session = DockerSandbox(local, SandboxSpec(memory="3g", gpu=None)).docker_command()
    assert session[session.index("--memory") + 1] == "3g"
    assert session[session.index("--memory-swap") + 1] == "3g"

    package = tmp_path / "package"
    package.mkdir()
    strategy = _strategy(package)
    with patch.object(DockerStrategyExecutor, "_start"):
        executor = DockerStrategyExecutor(
            strategy, _strategy_config(memory="5g")
        )
    command = executor.docker_command()
    assert command[command.index("--memory") + 1] == "5g"
    assert command[command.index("--memory-swap") + 1] == "5g"
    executor.close()


def test_persistent_sandbox_renders_a_quoted_device_list(tmp_path: Path):
    """Docker parses an unquoted ``device=0,1`` as one id plus a device count
    and refuses the request; the quotes are part of the argument."""

    local = LocalSandbox(tmp_path / "session")
    local.prepare_layout()
    sandbox = DockerSandbox(local, SandboxSpec(gpu="auto", gpu_count=2))
    sandbox.gpu_indices = [0, 1]
    command = sandbox.docker_command()
    assert command[command.index("--gpus") + 1] == '"device=0,1"'


def test_local_sandbox_runtime_contract_has_no_git_and_no_image_record(tmp_path: Path):
    local = LocalSandbox(tmp_path / "session")
    paths = local.prepare_layout()
    payload = json.loads(paths.runtime_env.read_text(encoding="utf-8"))
    assert payload["policy"]["external_source_control"] == "disabled"
    assert payload["image"] == {}
    assert not list(paths.artifacts.glob("*.jsonl"))
    assert {path.name for path in paths.artifacts.iterdir()} == {
        "parent_models",
        "parent_output",
        "runtime_env.json",
        "steps",
    }


def test_bounded_capture_streams_output_without_a_communicate_buffer(tmp_path: Path):
    """The reader every sandbox command goes through (``exec_limited`` ->
    ``PersistentCommandRunner``) must cap each stream as it arrives."""

    result = run_limited_capture(
        [sys.executable, "-c", "import sys; print('x' * 10000); print('y' * 10000, file=sys.stderr)"],
        cwd=tmp_path,
        timeout_seconds=30.0,
        max_output_chars=64,
    )
    assert result.exit_code == 0 and not result.timed_out
    assert len(result.stdout) == 64 and result.stdout_truncated
    assert len(result.stderr) == 64 and result.stderr_truncated
    slow = run_limited_capture(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        timeout_seconds=0.2,
        max_output_chars=64,
    )
    assert (slow.exit_code, slow.timed_out) == (124, True)


def test_persistent_sandbox_start_records_tag_session_and_runtime_probe(tmp_path: Path):
    local = LocalSandbox(tmp_path / "session")
    paths = local.prepare_layout()
    generation_id = "123e4567-e89b-42d3-a456-426614174000"
    sandbox = DockerSandbox(
        local,
        SandboxSpec(
            image="autotrade-sandbox:exp-base-123e4567-e89b-42d3-a456-426614174000",
            build_generation_id=generation_id,
            gpu=None,
        ),
    )
    completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="container\n", stderr="")
    with (
        patch(
            "autotrade.environment.sandbox.probe_image_runtime",
            return_value={"python_version": "3.11.13"},
        ),
        patch("autotrade.environment.sandbox.subprocess.run", return_value=completed),
    ):
        sandbox.start()
    payload = json.loads(paths.runtime_env.read_text(encoding="utf-8"))
    assert payload["image"] == {
        "image_ref": sandbox.spec.image,
        "build_generation_id": generation_id,
        "session_id": sandbox.session_id,
        "runtime": {"python_version": "3.11.13"},
    }
    # The spec record the run manifests carry names the image by tag and build
    # generation, never by a host-local image id or digest.
    spec_record = sandbox.spec.to_record()
    assert spec_record["image"] == sandbox.spec.image
    assert spec_record["build_generation_id"] == generation_id
    assert "image_id" not in spec_record
    assert "image_repo_digests" not in spec_record


def test_persistent_command_timeout_keeps_sandbox_for_followup_work():
    sandbox = Mock()
    timed_out = CommandResult(124, "partial", "timed out", timed_out=True)
    sandbox.exec_limited.return_value = timed_out
    result = PersistentCommandRunner(sandbox).run(
        ["python", "-c", "pass"],
        cwd=".",
        timeout_seconds=1,
        max_output_chars=100,
    )
    assert result is timed_out
    sandbox.stop.assert_not_called()


def test_attached_stdin_delivers_its_data_and_stays_open_while_the_command_runs():
    """An attached Docker command must never see its stdin end while it runs:
    the client half-closes the attach stream at EOF, and a daemon behind a
    proxy that cannot half-close then drops all later output."""

    probe = (
        "import os, select, sys; size = int(sys.argv[1]); "
        "data = os.read(0, size) if size else b''; "
        "ready, _, _ = select.select([0], [], [], 0.5); "
        "print(repr(data), 'eof' if ready else 'open')"
    )
    for data in (b"", "h\u00e9".encode()):
        with attached_stdin(data) as stdin:
            completed = subprocess.run(
                [sys.executable, "-c", probe, str(len(data))],
                stdin=stdin, capture_output=True, text=True, timeout=30, check=False,
            )
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.strip() == f"{data!r} open"


@real_docker
def test_real_exec_input_reaches_the_payload_in_band_while_stdin_stays_open(tmp_path: Path):
    image = "autotrade-sandbox:latest"
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False).returncode:
        pytest.skip(f"local sandbox image is unavailable: {image}")
    sandbox = DockerSandbox(
        LocalSandbox(tmp_path / "session"),
        SandboxSpec(image=image, gpu=None, cpus=1, memory="1g", pids=64, tmpfs_size="64m"),
    )
    sandbox.local.prepare_layout()
    sandbox.start()
    try:
        runner = PersistentCommandRunner(sandbox)
        # Exactly the input, then EOF: `cat` returns instead of waiting on the
        # still-open exec stdin, and the output after it is kept.
        echoed = runner.run(
            ["sh", "-c", "cat; printf '|end'"],
            cwd=".", timeout_seconds=10, max_output_chars=4_000, input_text="h\u00e9\nx",
        )
        assert (echoed.exit_code, echoed.stdout) == (0, "h\u00e9\nx|end")
        # No input is an immediate EOF, as before.
        empty = runner.run(
            ["sh", "-c", "cat; printf end"], cwd=".", timeout_seconds=10, max_output_chars=4_000
        )
        assert (empty.exit_code, empty.stdout, empty.timed_out) == (0, "end", False)
        failing = runner.run(
            ["sh", "-c", "cat >&2; exit 3"],
            cwd=".", timeout_seconds=10, max_output_chars=4_000, input_text="why",
        )
        assert (failing.exit_code, failing.stderr) == (3, "why")
    finally:
        sandbox.stop()


@real_docker
def test_real_persistent_timeout_kills_command_only_and_preserves_session(tmp_path: Path):
    image = "autotrade-sandbox:latest"
    inspected = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        check=False,
    )
    if inspected.returncode != 0:
        pytest.skip(f"local sandbox image is unavailable: {image}")
    local = LocalSandbox(tmp_path / "session")
    paths = local.prepare_layout()
    sandbox = DockerSandbox(
        local,
        SandboxSpec(
            image=image,
            gpu=None,
            cpus=1,
            memory="1g",
            pids=64,
            tmpfs_size="64m",
        ),
    )
    sandbox.start()
    runner = PersistentCommandRunner(sandbox)
    try:
        marker = "adm_persistent_timeout_child"
        timed_out = runner.run(
            [
                "sh",
                "-c",
                (
                    "printf retained > timeout-proof.txt; "
                    f"python -c 'import time; time.sleep(60)' {marker} & "
                    "echo $! > timeout-child.pid; wait"
                ),
            ],
            cwd=".",
            timeout_seconds=0.2,
            max_output_chars=4_000,
        )
        assert timed_out.exit_code == 124
        assert timed_out.timed_out is True
        assert (paths.workspace / "timeout-proof.txt").read_text(encoding="utf-8") == "retained"

        child_pid = (paths.workspace / "timeout-child.pid").read_text(encoding="ascii").strip()
        no_residual = runner.run(
            [
                "sh",
                "-c",
                (
                    f"if [ -e /proc/{child_pid}/cmdline ] && "
                    f"tr '\\0' ' ' < /proc/{child_pid}/cmdline | grep -Fq {marker}; "
                    "then exit 9; fi"
                ),
            ],
            cwd=".",
            timeout_seconds=5,
            max_output_chars=4_000,
        )
        assert no_residual.exit_code == 0
        assert no_residual.timed_out is False

        followup = runner.run(
            ["sh", "-c", "cat timeout-proof.txt; printf '\\nready\\n'"],
            cwd=".",
            timeout_seconds=5,
            max_output_chars=4_000,
        )
        assert followup.exit_code == 0
        assert followup.stdout == "retained\nready\n"
        assert (paths.workspace / "timeout-proof.txt").is_file()
        assert runner.run(["true"], cwd=".", timeout_seconds=5, max_output_chars=4_000).exit_code == 0
    finally:
        sandbox.stop()


def test_experiment_image_prepare_is_atomic_and_resume_uses_the_same_uuid4_tag(
    tmp_path: Path,
):
    experiment_dir = tmp_path / "experiment"
    completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    def docker(command, **_kwargs):
        if command[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(command, 1, "", "missing")
        return completed

    results: list[SandboxSpec] = []
    errors: list[BaseException] = []

    def prepare() -> None:
        try:
            results.append(
                prepare_experiment_sandbox_image(
                    SandboxSpec(image="autotrade-sandbox:latest", gpu=None),
                    experiment_id="experiment_001",
                    experiment_dir=experiment_dir,
                )
            )
        except BaseException as exc:  # pragma: no cover - asserted below  # noqa: BLE001 - worker thread hands any failure to the main thread
            errors.append(exc)

    with (
        patch(
            "autotrade.environment.sandbox_images.subprocess.run",
            side_effect=docker,
        ) as run,
        patch(
            "autotrade.environment.sandbox_images.probe_image_runtime",
            return_value={"python_version": "3.11.13"},
        ) as probe,
    ):
        threads = [threading.Thread(target=prepare) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        assert all(not thread.is_alive() for thread in threads)
        resumed = prepare_experiment_sandbox_image(
            SandboxSpec(image="operator-retargeted:ignored", gpu=None),
            experiment_id="experiment_001",
            experiment_dir=experiment_dir,
        )

    assert errors == []
    assert len(results) == 2
    assert results[0].image == results[1].image == resumed.image
    assert results[0].build_generation_id == results[1].build_generation_id
    assert results[0].image != "autotrade-sandbox:latest"
    assert len([call for call in run.call_args_list if call.args[0][1] == "tag"]) == 1
    probe.assert_called_once()
    state = json.loads(
        (experiment_dir / "hitl/sandbox_image.json").read_text(encoding="utf-8")
    )
    assert state["image_ref"] == resumed.image
    assert state["build_generation_id"] == resumed.build_generation_id
    assert state["owned_image_refs"] == [resumed.image]
    assert state["kind"] == "base_clone"
    assert "operator-retargeted:ignored" not in json.dumps(state)
    assert "image_id" not in state and "image_repo_digests" not in state


def test_an_image_state_without_its_ownership_list_is_refused(tmp_path: Path):
    """Every state file lists the tags it owns; one without the list is not
    resumed on a guessed owner."""
    import uuid

    experiment_dir = tmp_path / "experiment"
    generation_id = str(uuid.uuid4())
    write_json_atomic(
        experiment_dir / "hitl/sandbox_image.json",
        {
            "experiment_id": "experiment_001",
            "image_ref": f"autotrade-sandbox:experiment_001-base-{generation_id}",
            "build_generation_id": generation_id,
        },
    )
    with pytest.raises(RuntimeError, match="ownership list is invalid"):
        prepare_experiment_sandbox_image(
            SandboxSpec(gpu=None),
            experiment_id="experiment_001",
            experiment_dir=experiment_dir,
        )


def test_experiment_image_smoke_failure_does_not_publish_state(tmp_path: Path):
    experiment_dir = tmp_path / "experiment"

    def docker(command, **_kwargs):
        return subprocess.CompletedProcess(
            command,
            1 if command[1:3] == ["image", "inspect"] else 0,
            "",
            "",
        )

    with (
        patch(
            "autotrade.environment.sandbox_images.subprocess.run",
            side_effect=docker,
        ) as run,
        patch(
            "autotrade.environment.sandbox_images.probe_image_runtime",
            side_effect=RuntimeError("offline smoke failed"),
        ),
        pytest.raises(RuntimeError, match="offline smoke failed"),
    ):
        prepare_experiment_sandbox_image(
            SandboxSpec(gpu=None),
            experiment_id="experiment_001",
            experiment_dir=experiment_dir,
        )
    assert not (experiment_dir / "hitl/sandbox_image.json").exists()
    assert any(call.args[0][1:3] == ["image", "rm"] for call in run.call_args_list)


def test_experiment_gpu_request_reaches_the_formal_strategy_container() -> None:
    """The session spec is the single source of the experiment's GPU request;
    the strategy container of every formal replay carries the same one."""

    requested = strategy_sandbox_from_spec(
        SandboxSpec(gpu="auto", gpu_count=2, gpu_name_filter="L20"),
        fit_timeout_seconds=3600,
    )
    assert (requested.spec.gpu_count, requested.spec.gpu_name_filter) == (2, "L20")
    assert requested.fit_timeout_seconds == 3600.0
    cpu_only = strategy_sandbox_from_spec(
        SandboxSpec(gpu=None, gpu_count=0), fit_timeout_seconds=3600
    )
    assert cpu_only.spec.gpu_count == 0
    assert (
        strategy_sandbox_from_spec(None, fit_timeout_seconds=3600).spec.gpu_count == 0
    )


def test_the_experiments_boundary_reaches_the_strategy_containers_flags(tmp_path: Path) -> None:
    """CPUs, memory and the per-call inference limit are the experiment's: the docker
    flags and thread variables of its strategy containers carry what the
    builder is given, and a builder given none keeps the executor's defaults."""

    default = strategy_sandbox_from_spec(SandboxSpec(gpu=None), fit_timeout_seconds=3600)
    executor = SandboxConfig()
    assert (default.spec.cpus, default.spec.memory, default.timeout_seconds) == (
        executor.spec.cpus,
        executor.spec.memory,
        executor.timeout_seconds,
    )
    # The strategy container's own /tmp, not the session's.
    assert default.spec.tmpfs_size == executor.spec.tmpfs_size == STRATEGY_TMPFS_SIZE == "2g"
    config = strategy_sandbox_from_spec(
        SandboxSpec(gpu=None),
        fit_timeout_seconds=10_800,
        inference_timeout_seconds=1_080,
        cpus=16,
        memory="64g",
    )
    assert (config.spec.cpus, config.spec.memory, config.timeout_seconds, config.fit_timeout_seconds) == (
        16.0,
        "64g",
        1080.0,
        10800.0,
    )
    package = tmp_path / "output"
    package.mkdir()
    with patch.object(DockerStrategyExecutor, "_start"):
        command = DockerStrategyExecutor(_strategy(package), config).docker_command()
    assert command[command.index("--cpus") + 1] == "16"
    assert command[command.index("--memory") + 1] == "64g"
    assert command[command.index("--memory-swap") + 1] == "64g"
    assert "OMP_NUM_THREADS=16" in command


def test_the_consoles_claim_pins_every_container_of_the_experiment() -> None:
    """A spec carrying the console's claim attaches exactly its devices: every
    strategy container, and a session that asks for fewer gets that many of
    the experiment's own cards, never another one. A spec without a claim gives its
    strategy containers no device."""
    from autotrade.pipelines.research_session import session_sandbox_spec

    claimed = SandboxSpec(gpu=(3, 6), gpu_count=2)
    spec = strategy_sandbox_from_spec(claimed, fit_timeout_seconds=60).spec
    assert (spec.gpu_count, spec.gpu) == (2, (3, 6))
    assert spec.devices() == [3, 6]
    unclaimed = strategy_sandbox_from_spec(SandboxSpec(gpu_count=2), fit_timeout_seconds=60)
    assert unclaimed.spec.gpu == GpuMode.AUTO
    with pytest.raises(GpuUnavailableError, match="was given no device"):
        unclaimed.spec.devices()

    def session(count: int) -> SandboxSpec:
        return session_sandbox_spec(claimed, count)

    assert (session(1).gpu, session(1).gpu_count) == ((3,), 1)
    assert (session(0).gpu, session(0).gpu_count) == (None, 0)
    with pytest.raises(GpuUnavailableError, match=r"asks for 3 GPU\(s\) but the experiment holds 2"):
        session(3)


def test_every_container_of_an_experiment_carries_its_label(tmp_path: Path):
    """The console reclaims an experiment's containers by one label; the
    session container and the strategy container of every replay carry it
    from the same helper, so neither can be left behind on terminate."""

    labels = experiment_container_labels("exp_x", run_id="run_1")
    assert labels == {EXPERIMENT_LABEL: "exp_x", "adm.run": "run_1"}
    local = LocalSandbox(tmp_path / "session")
    local.prepare_layout()
    session = DockerSandbox(local, SandboxSpec(gpu=None), labels=labels).docker_command()
    assert "adm.experiment=exp_x" in session and "adm.run=run_1" in session

    config = strategy_sandbox_from_spec(
        SandboxSpec(gpu=None, gpu_count=0), fit_timeout_seconds=60, experiment_id="exp_x"
    )
    assert dict(config.labels) == {EXPERIMENT_LABEL: "exp_x"}
    package = tmp_path / "output"
    package.mkdir()
    with patch.object(DockerStrategyExecutor, "_start"):
        executor = DockerStrategyExecutor(_strategy(package), config)
    command = executor.docker_command()
    assert command[command.index("--label") + 1] == "adm.experiment=exp_x"
    # Without an experiment (a Paper account, the console preview) no label.
    assert not strategy_sandbox_from_spec(None, fit_timeout_seconds=60).labels
    with patch.object(DockerStrategyExecutor, "_start"):
        unlabelled = DockerStrategyExecutor(_strategy(package)).docker_command()
    assert "--label" not in unlabelled


def test_filesystem_artifact_store_registers_explicit_revision_identity(tmp_path: Path):
    output = tmp_path / "output"
    output.mkdir()
    (output / "main.py").write_text("def generate_orders(context):\n    return []\n", encoding="utf-8")
    store = FilesystemArtifactStore(tmp_path / "store")
    revision, _fingerprint = store.create_revision(output, revision_id="revision_001")
    frozen = store.register_revision(
        revision.revision_id,
        artifact_id="artifact_001",
        experiment_id="experiment_001",
        epoch_id="epoch_001",
        fold_id="fold_001",
        run_id="run_001",
        step_id="step_001",
    )
    assert frozen.source_step_id == "step_001"
    metadata = json.loads((tmp_path / "store/registered/artifact_001/revision.json").read_text(encoding="utf-8"))
    assert metadata["revision_id"] == "revision_001"
    assert metadata["artifact_id"] == "artifact_001"


def test_registered_artifacts_copy_to_writable_fold_workspace_without_mutating_source(tmp_path: Path):
    source = tmp_path / "source"
    models = tmp_path / "source-models"
    source.mkdir()
    models.mkdir()
    strategy_text = "def generate_orders(context):\n    return []\n"
    (source / "main.py").write_text(strategy_text, encoding="utf-8")
    (source / "README.md").write_text("contract\n", encoding="utf-8")
    (models / "weights.bin").write_bytes(b"parent-model")
    store = FilesystemArtifactStore(tmp_path / "store")
    revision, _fingerprint = store.create_revision(source, models_path=models, revision_id="revision_parent")
    frozen = store.register_revision(
        revision.revision_id,
        artifact_id="artifact_parent",
        experiment_id="experiment_001",
        epoch_id="epoch_001",
        fold_id="fold_001",
        run_id="run_001",
        step_id="step_001",
    )

    work = tmp_path / "workspace"
    output = work / "output"
    work_models = work / "models"
    copy_artifact(frozen.path, output)
    copy_model_artifacts(frozen.model_path, work_models)
    restore_working_artifacts_writable(output, work_models)

    assert stat.S_IMODE(output.stat().st_mode) == 0o777
    assert stat.S_IMODE((output / "main.py").stat().st_mode) == 0o666
    # The contract file too: a 0o444 anywhere under the Agent's workspace is
    # reproduced by every `cp` out of it and locks the typed writers out of the
    # copy, while what actually holds the file is its seeded digest.
    assert stat.S_IMODE((output / "README.md").stat().st_mode) == 0o666
    assert stat.S_IMODE(work_models.stat().st_mode) == 0o777
    assert stat.S_IMODE((work_models / "weights.bin").stat().st_mode) == 0o666
    assert stat.S_IMODE(Path(frozen.path).stat().st_mode) == 0o555
    assert stat.S_IMODE((Path(frozen.path) / "main.py").stat().st_mode) == 0o444
    assert (Path(frozen.path) / "main.py").read_text(encoding="utf-8") == strategy_text
    assert (Path(frozen.model_path) / "weights.bin").read_bytes() == b"parent-model"


def test_relinking_a_tree_leaves_the_modes_of_files_it_replaces_alone(tmp_path: Path):
    # The step tree is published by relinking it over the experiment's copy,
    # whose files are hard links to the session's frozen node files: the old
    # destination must go without touching the modes those inodes share.
    frozen = tmp_path / "session" / "frozen.txt"
    frozen.parent.mkdir()
    frozen.write_text("node output\n", encoding="utf-8")
    frozen.chmod(0o444)
    dest = tmp_path / "published"
    (dest / "node").mkdir(parents=True)
    os.link(frozen, dest / "node" / "frozen.txt")
    (dest / "node").chmod(0o555)
    source = tmp_path / "source"
    source.mkdir()
    (source / "tree.json").write_text("{}\n", encoding="utf-8")

    link_copytree(source, dest)

    assert stat.S_IMODE(frozen.stat().st_mode) == 0o444
    assert sorted(path.name for path in dest.iterdir()) == ["tree.json"]
    assert (dest / "tree.json").stat().st_ino == (source / "tree.json").stat().st_ino


def test_a_second_snapshot_view_replaces_the_first_without_touching_the_shared_views(
    tmp_path: Path,
):
    # A mounted snapshot is a read-only hard-linked copy of a shared PIT view;
    # a resumed attempt mounts its view over the one already there.
    views = {
        "first": {"manifest.json": b"first\n", "only_first.parquet": b"old", "daily/a.parquet": b"a1"},
        "second": {"manifest.json": b"second\n", "daily/a.parquet": b"a2"},
    }
    for name, files in views.items():
        for relative, payload in files.items():
            path = tmp_path / "views" / name / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        chmod_tree(tmp_path / "views" / name, file_mode=0o444, dir_mode=0o555)
    local = LocalSandbox(tmp_path / "session")
    current = local.prepare_layout().current_snapshot

    local.bind_snapshot_view(tmp_path / "views" / "first")
    local.bind_snapshot_view(tmp_path / "views" / "second")

    assert sorted(
        path.relative_to(current).as_posix() for path in current.rglob("*") if path.is_file()
    ) == sorted(views["second"])
    assert (current / "manifest.json").read_bytes() == b"second\n"
    for name, files in views.items():
        for relative, payload in files.items():
            shared = tmp_path / "views" / name / relative
            assert shared.read_bytes() == payload
            assert stat.S_IMODE(shared.stat().st_mode) == 0o444


def test_working_artifact_permission_restore_fails_closed(tmp_path: Path):
    output = tmp_path / "output"
    models = tmp_path / "models"
    output.mkdir()
    models.mkdir()
    (output / "main.py").write_text("def generate_orders(context):\n    return []\n", encoding="utf-8")
    with (
        patch("autotrade.environment.artifacts.chmod_tree"),
        pytest.raises(ArtifactError, match="unsafe permissions"),
    ):
        restore_working_artifacts_writable(output, models)


@real_docker
def test_real_inherited_fold_workspace_is_writable_only_inside_agent_boundary(tmp_path: Path):
    image = "autotrade-sandbox:latest"
    inspected = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        check=False,
    )
    if inspected.returncode != 0:
        pytest.skip(f"local sandbox image is unavailable: {image}")

    source = tmp_path / "source"
    source_models = tmp_path / "source-models"
    source.mkdir()
    source_models.mkdir()
    original_strategy = "def generate_orders(context):\n    return []\n"
    (source / "main.py").write_text(original_strategy, encoding="utf-8")
    (source / "README.md").write_text("read only\n", encoding="utf-8")
    (source_models / "weights.bin").write_bytes(b"parent")
    store = FilesystemArtifactStore(tmp_path / "store")
    revision, _fingerprint = store.create_revision(source, models_path=source_models, revision_id="revision_parent")
    frozen = store.register_revision(
        revision.revision_id,
        artifact_id="artifact_parent",
        experiment_id="experiment_001",
        epoch_id="epoch_001",
        fold_id="fold_001",
        run_id="run_001",
        step_id="step_001",
    )

    local = LocalSandbox(tmp_path / "session")
    paths = local.prepare_layout()
    output = paths.workspace / "output"
    models = paths.workspace / "models"
    copy_artifact(frozen.path, output)
    copy_model_artifacts(frozen.model_path, models)
    restore_working_artifacts_writable(output, models)
    baseline = readonly_baseline(output)
    sandbox = DockerSandbox(
        local,
        SandboxSpec(
            image=image,
            gpu=None,
            cpus=1,
            memory="1g",
            pids=64,
            tmpfs_size="64m",
        ),
    )
    sandbox.start()
    try:
        result = sandbox.exec_limited(
            [
                "python",
                "-c",
                (
                    "import os; from pathlib import Path; "
                    "assert os.geteuid() == 61000; "
                    "Path('output/main.py').write_text('def generate_orders(context):\\n    return [1]\\n'); "
                    "Path('models/weights.bin').write_bytes(b'child'); "
                    "Path('output/README.md').write_text('tampered\\n'); "
                    "denied = 0; "
                    "\nfor path in (Path('../escape.txt'), Path('/mnt/artifacts/runtime_env.json')):\n"
                    "    try: path.write_text('forbidden')\n"
                    "    except OSError: denied += 1\n"
                    "assert denied == 2"
                ),
            ],
            timeout_seconds=15,
            max_output_chars=4_000,
        )
        assert result.exit_code == 0, result.stderr
    finally:
        sandbox.stop()

    assert "return [1]" in (output / "main.py").read_text(encoding="utf-8")
    assert (models / "weights.bin").read_bytes() == b"child"
    # The workspace mount grants no file a mode of its own, so the contract
    # file is reachable from `shell` as well; what refuses the edit is the
    # seeded digest every replay checks first, not the filesystem.
    violations = modification_delta(
        Path(frozen.path), output, readonly_baseline=baseline
    ).readonly_violations
    assert any("README.md" in violation for violation in violations), violations
    assert (Path(frozen.path) / "main.py").read_text(encoding="utf-8") == original_strategy
    assert (Path(frozen.path) / "README.md").read_text(encoding="utf-8") == "read only\n"
    assert (Path(frozen.model_path) / "weights.bin").read_bytes() == b"parent"


@real_docker
def test_real_shell_created_workspace_files_stay_writable_for_the_typed_writers(
    tmp_path: Path,
):
    """The two sides of the bind mount are different users, both ways.

    ``shell`` runs as the container user, the typed writers run as the host
    project user, and neither can chmod the other's files. The host already
    creates 0o666/0o777 for the sandbox; without the matching zero umask on the
    container side a file the Agent wrote in ``shell`` arrives 0o644 and every
    later ``write_file``/``edit_file`` on it is refused as "not writable" —
    eleven such refusals across two experiments, and the published ``u+w`` recovery
    cannot repair any of them.
    """

    image = "autotrade-sandbox:latest"
    inspected = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        check=False,
    )
    if inspected.returncode != 0:
        pytest.skip(f"local sandbox image is unavailable: {image}")

    local = LocalSandbox(tmp_path / "session")
    paths = local.prepare_layout()
    # As the host seeds it: the formal tree is created host-side and opened to
    # the sandbox user, the same 0o777 restore_working_artifacts_writable sets.
    (paths.workspace / "output").mkdir()
    (paths.workspace / "output").chmod(0o777)
    sandbox = DockerSandbox(
        local,
        SandboxSpec(
            image=image,
            gpu=None,
            cpus=1,
            memory="1g",
            pids=64,
            tmpfs_size="64m",
        ),
    )
    sandbox.start()
    runner = PersistentCommandRunner(sandbox)
    try:
        created = runner.run(
            [
                "python",
                "-c",
                (
                    "from pathlib import Path\n"
                    "Path('output/lib').mkdir(parents=True)\n"
                    "Path('output/lib/features.py').write_text('VALUE = 1\\n')\n"
                ),
            ],
            cwd=".",
            timeout_seconds=30,
            max_output_chars=4_000,
        )
        assert created.exit_code == 0, created.stderr
    finally:
        sandbox.stop()

    directory = paths.workspace / "output" / "lib"
    target = directory / "features.py"
    # The container user owns both, which is exactly why the mode has to grant
    # write to others rather than to the owner.
    assert target.stat().st_uid != os.getuid()
    assert stat.S_IMODE(target.stat().st_mode) == 0o666
    assert stat.S_IMODE(directory.stat().st_mode) == 0o777

    workspace = SafeWorkspace(paths.workspace)
    edited = EditFileTool(workspace).invoke(
        {"path": "output/lib/features.py", "old_text": "VALUE = 1", "new_text": "VALUE = 2"}
    )
    assert edited.ok, edited.value
    assert target.read_text(encoding="utf-8") == "VALUE = 2\n"
    # A new file inside the container-created directory too: the audited experiment
    # lost that case as well, not only in-place edits.
    written = WriteFileTool(workspace).invoke(
        {"path": "output/lib/probe.txt", "content": "ok\n"}
    )
    assert written.ok, written.value
    assert (directory / "probe.txt").read_text(encoding="utf-8") == "ok\n"


def test_docker_command_has_fail_closed_boundary(tmp_path: Path):
    (tmp_path / ".env").write_text("SECRET=do-not-mount\n", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "private.csv").write_text("private\n", encoding="utf-8")
    package = tmp_path / "output"
    package.mkdir()
    strategy = _strategy(package)
    with patch.object(DockerStrategyExecutor, "_start"):
        executor = DockerStrategyExecutor(strategy)
    command = executor.docker_command()
    assert command[:5] == ["docker", "run", "--pull", "never", "--rm"]
    for pair in (
        ["--network", "none"],
        ["--user", "61000:61000"],
        ["--ulimit", "core=0:0"],
        ["--cap-drop", "ALL"],
        ["--security-opt", "no-new-privileges"],
    ):
        offset = command.index(pair[0])
        assert command[offset : offset + 2] == pair
    assert "--read-only" in command
    assert "--cpus" in command
    assert "--memory" in command
    assert "--pids-limit" in command
    assert command[command.index("--cpus") + 1] == "8"
    assert command[command.index("--memory") + 1] == "32g"
    assert command[command.index("--pids-limit") + 1] == "1024"
    # Scratch large enough for the 8 CPUs the container is given: a 64 MB
    # /tmp and Docker's 64 MB default /dev/shm rule out multi-process training
    # inside fit() whatever else the boundary allows. Both are charged to the
    # container's own memory cap. /tmp is exec because Triton loads the
    # launcher modules it compiles from its cache there.
    assert command[command.index("--tmpfs") + 1] == (
        "/tmp:rw,exec,nosuid,nodev,size=2g"
    )
    assert command[command.index("--shm-size") + 1] == "2g"
    env_pairs = [
        command[index + 1]
        for index, value in enumerate(command)
        if value == "--env"
    ]
    assert env_pairs == [
        "MKL_NUM_THREADS=8",
        "NUMEXPR_NUM_THREADS=8",
        "NUMPY_MADVISE_HUGEPAGE=0",
        "OMP_NUM_THREADS=8",
        "OPENBLAS_NUM_THREADS=8",
    ]
    # Exactly the strategy package directory is bound, never its parent.
    mount = command[command.index("--mount") + 1]
    assert mount == f"type=bind,src={package},dst=/strategy,readonly"
    assert f"src={tmp_path}," not in mount
    assert str(tmp_path / ".env") not in command
    assert str(tmp_path / "data") not in command
    assert command[-1] == "/strategy/main.py"
    executor.close()


def test_strategy_container_attaches_exactly_the_gpus_it_is_given(tmp_path: Path):
    """``fit(context)`` trains inside this container, so an experiment that
    asked for GPUs must reach it, on the devices pinned for it: the container
    chooses none and never consults nvidia-smi, and an experiment that asked
    for none runs exactly the CPU-only boundary it ran before."""

    strategy = _strategy(tmp_path)
    with (
        patch.object(DockerStrategyExecutor, "_start"),
        patch("autotrade.environment.gpu.list_gpus", side_effect=AssertionError("probed")),
    ):
        executor = DockerStrategyExecutor(
            strategy,
            _strategy_config(gpu=(2,), gpu_count=1),
        )
        two = DockerStrategyExecutor(
            strategy, _strategy_config(gpu=(0, 1), gpu_count=2)
        )
        cpu_only = DockerStrategyExecutor(strategy)
    command = executor.docker_command()
    # The quotes belong to the value: Docker splits an unquoted device= list on
    # commas and reads the second field as a device count.
    assert command[command.index("--gpus") + 1] == '"device=2"'
    assert two.docker_command()[two.docker_command().index("--gpus") + 1] == '"device=0,1"'
    assert "--gpus" not in cpu_only.docker_command()
    for started in (executor, two, cpu_only):
        started.close()


def test_strategy_container_gpu_request_fails_instead_of_falling_back_to_cpu(
    tmp_path: Path,
):
    """A request that was given no device must abort the replay: training on
    CPU would be a different computation reported under the same result, and
    picking a card here could land on one a running experiment holds."""

    strategy = _strategy(tmp_path)
    with (
        patch.object(DockerStrategyExecutor, "_start") as start,
        patch("autotrade.environment.gpu.list_gpus", side_effect=AssertionError("probed")),
        pytest.raises(GpuUnavailableError, match=r"asks for 1 GPU\(s\) and was given no device"),
    ):
        DockerStrategyExecutor(
            strategy, _strategy_config(gpu=GpuMode.AUTO, gpu_count=1)
        )
    start.assert_not_called()


@pytest.mark.parametrize(("cpus", "expected"), [(0.25, "1"), (1.5, "2"), (32.0, "16")])
def test_strategy_thread_limit_tracks_fractional_cpus_and_stays_bounded(
    tmp_path: Path,
    cpus: float,
    expected: str,
):
    strategy = _strategy(tmp_path)
    config = _strategy_config(cpus=cpus)
    with patch.object(DockerStrategyExecutor, "_start"):
        executor = DockerStrategyExecutor(strategy, config)
    command = executor.docker_command()
    assert {
        command[index + 1]
        for index, value in enumerate(command)
        if value == "--env"
    } == {
        f"MKL_NUM_THREADS={expected}",
        f"NUMEXPR_NUM_THREADS={expected}",
        "NUMPY_MADVISE_HUGEPAGE=0",
        f"OMP_NUM_THREADS={expected}",
        f"OPENBLAS_NUM_THREADS={expected}",
    }
    executor.close()


def test_docker_missing_fails_without_trusted_fallback(tmp_path: Path):
    strategy = _strategy(tmp_path)
    with (
        patch("autotrade.environment.executor.shutil.which", return_value=None),
        pytest.raises(StrategyExecutionError, match="Docker executable is unavailable"),
    ):
        DockerStrategyExecutor(strategy)


def test_sandbox_strategy_contract_checks_sibling_modules_before_start(tmp_path: Path):
    """A sibling module is part of the package: it is importable, and it is
    held to the same import rules as main.py before any container starts."""

    (tmp_path / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")
    strategy = _strategy(
        tmp_path,
        "import helper\ndef generate_orders(context):\n    return []\n",
    )
    with patch.object(DockerStrategyExecutor, "_start"):
        executor = DockerStrategyExecutor(strategy)
    executor.close()
    (tmp_path / "helper.py").write_text("import subprocess\nVALUE = 1\n", encoding="utf-8")
    with (
        patch.object(DockerStrategyExecutor, "_start"),
        pytest.raises(StrategyLoadError, match=r"helper\.py: strategy imports unsupported module: subprocess"),
    ):
        DockerStrategyExecutor(strategy)


def test_strategy_image_inspect_failure_never_starts_container(tmp_path: Path):
    strategy = _strategy(tmp_path)
    inspected = subprocess.CompletedProcess([], 1, stderr=b"image missing")
    with (
        patch("autotrade.environment.executor.shutil.which", return_value="/usr/bin/docker"),
        patch("autotrade.environment.executor.subprocess.run", return_value=inspected) as run,
        patch("autotrade.environment.executor.subprocess.Popen") as popen,
        pytest.raises(StrategyExecutionError, match="unavailable locally"),
    ):
        DockerStrategyExecutor(strategy)
    run.assert_called_once()
    assert run.call_args.args[0] == [
        "/usr/bin/docker",
        "image",
        "inspect",
        "autotrade-sandbox:latest",
    ]
    popen.assert_not_called()


def test_persistent_sandbox_run_args_forbid_pull_network_and_privilege_escalation(tmp_path: Path):
    """The container hardening the deleted one-shot runner used to assert now
    belongs to the persistent sandbox, which is the live Fold execution path."""
    local = LocalSandbox(tmp_path / "session")
    local.prepare_layout()
    sandbox = DockerSandbox(local, SandboxSpec(gpu=None))
    completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="container\n", stderr="")
    with (
        patch("autotrade.environment.sandbox.probe_image_runtime", return_value={}),
        patch("autotrade.environment.sandbox.subprocess.run", return_value=completed) as run,
    ):
        sandbox.start()
    runs = [call.args[0] for call in run.call_args_list]
    command = next(argv for argv in runs if argv[1] == "run")
    assert command[:3] == ["docker", "run", "--pull"]
    assert command[3] == "never"  # a local image only: never reach a registry
    assert command[command.index("--network") : command.index("--network") + 2] == ["--network", "none"]
    assert command[command.index("--security-opt") + 1] == "no-new-privileges"
    assert command[command.index("--cap-drop") + 1] == "ALL"
    assert "/var/run/docker.sock" not in " ".join(command)


STRATEGY_BODY = "def generate_orders(context):\n    return []\n"


def _working_artifact(root: Path, body: str = STRATEGY_BODY) -> tuple[Path, Path]:
    """An Agent working copy: the permissions the container writes through."""
    output = root / "output"
    models = root / "models"
    output.mkdir(parents=True)
    models.mkdir(parents=True)
    (output / "main.py").write_text(body, encoding="utf-8")
    (models / "weights.bin").write_bytes(b"parent")
    restore_working_artifacts_writable(output, models)
    return output, models


def test_an_evaluation_snapshot_is_immutable_and_keeps_the_bytes_it_fingerprinted(
    tmp_path: Path,
):
    """A formal call replays a snapshot instead of registering the session, so the
    snapshot is what makes the result reproducible: it is addressed by the
    content it was taken from, the Agent's later writes cannot reach it, and it
    is mode-locked against the unprivileged container user, which owns the
    working copy but not this tree."""
    output, models = _working_artifact(tmp_path)
    store = FilesystemArtifactStore(tmp_path / "store")
    revision, fingerprint = store.create_revision(output, models_path=models)

    assert fingerprint == artifact_fingerprint(output, models)

    # The Agent keeps working while the replay runs.
    (output / "main.py").write_text(STRATEGY_BODY + "# later\n", encoding="utf-8")
    (models / "weights.bin").write_bytes(b"later")

    assert (revision.output_path / "main.py").read_text(encoding="utf-8") == STRATEGY_BODY
    assert (revision.models_path / "weights.bin").read_bytes() == b"parent"
    assert (
        artifact_fingerprint(revision.output_path, revision.models_path)
        == fingerprint
    )
    assert artifact_fingerprint(output, models) != fingerprint

    # uid 61000 owns nothing here and every path denies writes, so no process in
    # the session can reach the evaluated bytes even by path.
    root = revision.output_path.parent
    for path in (root, *root.rglob("*")):
        assert not path.is_symlink()
        info = path.stat()
        assert info.st_mode & 0o222 == 0, path
        assert info.st_uid == os.getuid()


def test_a_write_during_the_snapshot_is_retaken_once(tmp_path: Path):
    """One concurrent write is the expected case — a child's shell job saving
    output/main.py as the copy runs — and it must not be evaluated half-copied.
    The snapshot is compared with its source and retaken; the retake replays the
    settled bytes."""
    output, models = _working_artifact(tmp_path)
    real_copy_models = artifacts.copy_model_artifacts
    moved = "def generate_orders(context):\n    return [1]\n"

    def write_then_copy(source, dest):
        # Lands after output/ was copied and before the copy is verified.
        if (output / "main.py").read_text(encoding="utf-8") != moved:
            (output / "main.py").write_text(moved, encoding="utf-8")
        return real_copy_models(source, dest)

    store = FilesystemArtifactStore(tmp_path / "store")
    with patch.object(artifacts, "copy_model_artifacts", write_then_copy):
        revision, fingerprint = store.create_revision(output, models_path=models)

    assert (revision.output_path / "main.py").read_text(encoding="utf-8") == moved
    assert fingerprint == artifact_fingerprint(output, models)


def test_a_source_that_never_settles_fails_explicitly_and_leaves_no_revision(
    tmp_path: Path,
):
    """A tree still being written after the retake cannot be evaluated at all:
    the alternative is replaying a strategy that never existed, so the snapshot
    fails loudly and the candidate revision is not left behind."""
    output, models = _working_artifact(tmp_path)
    real_copy_models = artifacts.copy_model_artifacts
    writes = iter(range(100))

    def write_then_copy(source, dest):
        (output / "main.py").write_text(
            f"{STRATEGY_BODY}# {next(writes)}\n", encoding="utf-8"
        )
        return real_copy_models(source, dest)

    store = FilesystemArtifactStore(tmp_path / "store")
    with (
        patch.object(artifacts, "copy_model_artifacts", write_then_copy),
        pytest.raises(ArtifactSnapshotUnstable, match="kept changing"),
    ):
        store.create_revision(output, models_path=models, revision_id="revision_x")
    assert list((tmp_path / "store" / "revisions").iterdir()) == []


def test_persistent_command_runner_rejects_an_empty_or_blank_argv():
    sandbox = Mock()
    runner = PersistentCommandRunner(sandbox)
    for argv in ([], [""], ["python", ""]):
        with pytest.raises(ValueError, match="non-empty"):
            runner.run(argv, cwd=".", timeout_seconds=1, max_output_chars=100)
    sandbox.exec_limited.assert_not_called()


def test_worker_protocol_and_host_order_revalidation(tmp_path: Path):
    strategy = _strategy(
        tmp_path,
        """def generate_orders(context):
    print("strategy output goes to stderr")
    return [{
        "symbol": "000001.SZ",
        "action": "buy",
        "quantity": 100,
        "execute_at": "2026-01-02T09:30:00+08:00",
    }]
""",
    )
    process = subprocess.Popen(
        [sys.executable, "-m", "autotrade.environment.strategy_worker", str(strategy)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdin is not None
    assert process.stdout is not None
    process.stdin.write(json.dumps(_wire_request(_context())) + "\n")
    process.stdin.flush()
    response = json.loads(process.stdout.readline())
    orders = validate_order_payload(response["orders"], inference_at=_context().inference_at)
    assert orders[0].symbol == "000001.SZ"
    process.stdin.write('{"type":"close"}\n')
    process.stdin.flush()
    assert process.wait(timeout=5) == 0
    assert "strategy output goes to stderr" in process.stderr.read()  # type: ignore[union-attr]


def test_worker_protocol_isolated_from_raw_fd_one_writes(tmp_path: Path):
    strategy = _strategy(
        tmp_path,
        '''def generate_orders(context):
    importer = __builtins__["__import__"]
    importer("os").write(1, b"native-noise-without-newline")
    return []
''',
    )
    process = subprocess.Popen(
        [sys.executable, "-m", "autotrade.environment.strategy_worker", str(strategy)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdin is not None
    assert process.stdout is not None
    process.stdin.write(json.dumps(_wire_request(_context())) + "\n")
    process.stdin.flush()
    response = json.loads(process.stdout.readline())
    assert isinstance(response.pop("resources"), dict)
    assert response == {"type": "orders", "sequence": 0, "orders": []}
    process.stdin.write('{"type":"close"}\n')
    process.stdin.flush()
    assert process.wait(timeout=5) == 0
    assert "native-noise-without-newline" in process.stderr.read()  # type: ignore[union-attr]


def test_incremental_worker_receives_only_delta_and_rebuilds_full_history(tmp_path: Path):
    strategy = _strategy(
        tmp_path,
        '''def generate_orders(context):
    latest = context.latest("000001.SZ")
    return [{
        "symbol": "000001.SZ",
        "action": "buy",
        "quantity": 100,
        "execute_at": context.inference_at.isoformat(),
        "seen_count": len(context.bars),
        "history_count": len(context.history("000001.SZ")),
        "latest_close": latest["close"],
    }]
''',
    )
    process = subprocess.Popen(
        [sys.executable, "-m", "autotrade.environment.strategy_worker", str(strategy)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    executor = _executor_for_process(process, drain_stderr=True)
    market = DailyMarketData(
        pd.DataFrame(
            [
                {
                    "trade_date": "20260102",
                    "symbol": "000001.SZ",
                    "open": 10.0,
                    "close": 11.0,
                    "pre_close": 11.0,
                },
                {
                    "trade_date": "20260105",
                    "symbol": "000001.SZ",
                    "open": 12.0,
                    "close": 13.0,
                    "pre_close": 11.0,
                },
            ]
        )
    )
    sent: list[dict[str, object]] = []
    original_send = executor._send

    def capture(message, deadline):
        if message.get("type") == "execute":
            sent.append(message)
        original_send(message, deadline)

    try:
        with patch.object(executor, "_send", side_effect=capture):
            first_at = datetime(2026, 1, 2, 18, 0, tzinfo=CN_TZ)
            first = executor.execute(
                StrategyContext(
                    inference_at=first_at,
                    bars=market.visible_at(first_at),
                    account=AccountSnapshot(cash=10_000, positions={}),
                )
            )
            second_at = datetime(2026, 1, 5, 18, 0, tzinfo=CN_TZ)
            second = executor.execute(
                StrategyContext(
                    inference_at=second_at,
                    bars=market.visible_at(second_at),
                    account=AccountSnapshot(cash=10_000, positions={}),
                )
            )
        assert first[0]["seen_count"] == first[0]["history_count"] == 1
        assert second[0]["seen_count"] == second[0]["history_count"] == 2
        assert second[0]["latest_close"] == 13.0
        assert [(item["reset"], item["base_count"], item["total_count"]) for item in sent] == [
            (True, 0, 1),
            (False, 1, 2),
        ]
        assert [len(item["bars"]) for item in sent] == [1, 1]
        assert "20260102" not in json.dumps(sent[1])
        assert len(json.dumps(sent[1])) <= len(json.dumps(sent[0])) + 32
    finally:
        executor.close()
    assert executor._transport_sequence == -1
    assert executor._transport_count == 0


def test_worker_bar_stream_rejects_inconsistent_updates_without_mutation():
    first_at = datetime(2026, 1, 2, 18, 0, tzinfo=CN_TZ)
    first_context = StrategyContext(
        inference_at=first_at,
        bars=(
            {
                "trade_date": "20260102",
                "symbol": "000001.SZ",
                "close": 11.0,
                "available_at": "2026-01-02T17:30:00+08:00",
            },
        ),
        account=AccountSnapshot(cash=10_000, positions={}),
    )
    later_context = StrategyContext(
        inference_at=datetime(2026, 1, 5, 18, 0, tzinfo=CN_TZ),
        bars=tuple(dict(bar) for bar in first_context.bars),
        account=first_context.account,
    )
    stream = BarStream()
    assert len(stream.context(_wire_request(first_context)).bars) == 1
    valid = _wire_request(
        later_context,
        sequence=1,
        reset=False,
        base_count=1,
        bars=[],
        total_count=1,
    )
    invalid = []
    for update in (
        {"sequence": 2},
        {"base_count": 0},
        {"total_count": 2},
        {"context": {**valid["context"], "inference_at": first_at.isoformat()}},
        {
            "bars": [
                {
                    "trade_date": "20260101",
                    "symbol": "000001.SZ",
                    "close": 10.0,
                    "available_at": "2026-01-02T17:00:00+08:00",
                }
            ],
            "total_count": 2,
        },
        {
            "bars": [
                {
                    "trade_date": "20260106",
                    "symbol": "000001.SZ",
                    "close": 14.0,
                    "available_at": "2026-01-06T17:30:00+08:00",
                }
            ],
            "total_count": 2,
        },
    ):
        invalid.append({**valid, **update})
    for request in invalid:
        with pytest.raises(WorkerProtocolError):
            stream.context(request)

    restored = stream.context(valid)
    assert len(restored.bars) == 1
    replacement = stream.context(_wire_request(later_context))
    assert len(replacement.bars) == 1
    assert replacement.latest("000001.SZ")["close"] == 11.0


@pytest.mark.parametrize(
    ("original", "revised"),
    [(1, True), (True, 1), (1, 1.0), (0.0, -0.0)],
)
def test_executor_rejects_strict_json_type_or_value_drift_in_cached_prefix(
    original: object,
    revised: object,
):
    executor = object.__new__(DockerStrategyExecutor)
    executor.snapshot_dir = None
    executor.asof_dir = None
    executor._reset_transport_state()

    def context(day: int, value: object) -> StrategyContext:
        return StrategyContext(
            inference_at=datetime(2026, 1, day, 18, 0, tzinfo=CN_TZ),
            bars=(
                {
                    "trade_date": "20260102",
                    "symbol": "000001.SZ",
                    "signal": value,
                    "available_at": "2026-01-02T17:30:00+08:00",
                },
            ),
            account=AccountSnapshot(cash=10_000, positions={}),
        )

    initial = StrategyCall.of(context(2, original))
    request, last_available_at = executor._prepare_execute(initial)
    executor._transport_sequence = request["sequence"]
    executor._transport_inference_at = initial.inference_at
    executor._transport_count = initial.bar_count
    executor._transport_table = initial.bar_table
    executor._transport_last_available_at = last_available_at

    with pytest.raises(StrategyExecutionError, match="changed before base_count"):
        executor._prepare_execute(StrategyCall.of(context(5, revised)))
    assert executor._transport_sequence == 0
    assert executor._transport_inference_at == initial.inference_at
    assert executor._transport_count == initial.bar_count
    assert executor._transport_table is initial.bar_table
    # An equal prefix built separately is accepted on its values.
    request, _ = executor._prepare_execute(StrategyCall.of(context(5, original)))
    assert (request["reset"], request["base_count"], request["bars"]) == (False, 1, [])


def test_inference_timeout_aborts_and_closes_worker():
    config = _strategy_config(timeout_seconds=0.05)
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys,time; print('worker-tail', file=sys.stderr, flush=True); time.sleep(60)",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    executor = _executor_for_process(process, config=config, drain_stderr=True)
    pipes = (process.stdin, process.stdout, process.stderr)
    with (
        patch.object(executor, "_remove_container") as remove,
        pytest.raises(StrategyExecutionError, match="exceeded") as timed_out,
    ):
        executor.execute(_context())
    # A deadline miss measured the environment, not the strategy.
    assert not caused_by(timed_out.value, StrategyRaised)
    assert process.poll() is not None
    assert executor._closed is True
    assert executor._process is None
    assert executor._stderr_thread is None
    assert all(pipe is not None and pipe.closed for pipe in pipes)
    remove.assert_called_once()
    executor.close()
    executor.close()
    remove.assert_called_once()


def test_a_worker_error_reply_is_the_strategys_own_exception():
    """The worker answers a call whose strategy code raised with ``error``:
    the one executor failure that is a measurement of the strategy."""
    reply = {"type": "error", "sequence": 0, "error": "KeyError: 'close'"}
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import json,sys,time; sys.stdin.readline(); "
                f"print(json.dumps({reply!r}), flush=True); time.sleep(60)"
            ),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    executor = _executor_for_process(process, drain_stderr=True)
    try:
        with (
            patch.object(executor, "_remove_container"),
            pytest.raises(StrategyRaised, match="KeyError: 'close'") as raised,
        ):
            executor.execute(_context())
        assert caused_by(raised.value, StrategyRaised)
    finally:
        executor.close()


def test_a_worker_protocol_error_reply_is_an_environment_failure():
    """The other half of the same wire: the worker answers a message it cannot
    speak to with ``protocol_error``. The host built that message, so the
    failure measures the environment and the replay year is refunded instead
    of being charged to a candidate whose code never ran."""
    reply = {
        "type": "protocol_error",
        "sequence": 0,
        "error": "execute context has missing or unsupported fields",
    }
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import json,sys,time; sys.stdin.readline(); "
                f"print(json.dumps({reply!r}), flush=True); time.sleep(60)"
            ),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    executor = _executor_for_process(process, drain_stderr=True)
    try:
        with (
            patch.object(executor, "_remove_container"),
            pytest.raises(StrategyExecutionError) as failed,
        ):
            executor.execute(_context())
        assert not isinstance(failed.value, StrategyRaised)
        assert not caused_by(failed.value, StrategyRaised)
        assert "missing or unsupported fields" in str(failed.value)
    finally:
        executor.close()


def test_orders_over_the_protocol_cap_fail_with_a_message_naming_cap_and_remedy(
    tmp_path: Path,
):
    """A session that logs into order metadata meets the protocol cap on the
    real worker; the error it reads names the cap and what to shrink. The
    strategy contract states the cap, so the overflow is the strategy's own
    failure and is charged to it."""
    strategy = _strategy(
        tmp_path,
        """def generate_orders(context):
    return [{
        "symbol": "000001.SZ",
        "action": "buy",
        "quantity": 100,
        "execute_at": "2026-01-02T09:30:00+08:00",
        "audit": ["event"] * 1000,
    }]
""",
    )
    process = subprocess.Popen(
        [sys.executable, "-m", "autotrade.environment.strategy_worker", str(strategy)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    executor = _executor_for_process(process, config=_strategy_config(max_output_chars=2_000))
    try:
        with (
            patch.object(executor, "_remove_container"),
            pytest.raises(StrategyRaised) as failed,
        ):
            executor.execute(_context())
        assert (
            "strategy output of one call exceeded the 2,000-character protocol cap "
            "on orders plus metadata (counted in UTF-8 bytes); shrink metadata"
        ) == str(failed.value)
        assert caused_by(failed.value, StrategyRaised)
    finally:
        executor.close()
    # Charging it is fair only because the contract states this very cap.
    readme = Path(__file__).resolve().parents[2] / "configs/agent_output_template/README.md"
    stated = f"at most {SandboxConfig().max_output_chars:,} characters of JSON"
    assert stated in readme.read_text(encoding="utf-8")


def test_the_worker_answers_a_host_protocol_violation_and_a_strategy_raise_apart(
    tmp_path: Path,
):
    """The worker's side of that boundary, on the real worker: a message it
    cannot speak to -- the readiness probe included -- is answered with
    ``protocol_error``, while an exception out of strategy code stays
    ``error`` and is charged to the candidate."""
    strategy = _strategy(
        tmp_path,
        """def generate_orders(context):
    raise KeyError("close")
""",
    )
    process = subprocess.Popen(
        [sys.executable, "-m", "autotrade.environment.strategy_worker", str(strategy)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdin is not None
    assert process.stdout is not None

    def exchange(message: dict[str, object]) -> dict[str, object]:
        process.stdin.write(json.dumps(message) + "\n")  # type: ignore[union-attr]
        process.stdin.flush()  # type: ignore[union-attr]
        return json.loads(process.stdout.readline())  # type: ignore[union-attr]

    # The readiness probe is an unknown message type, and the handshake still
    # reads the echoed sequence off the reply.
    ready = exchange({"type": "ready", "sequence": -1})
    assert ready["type"] == "protocol_error"
    assert ready["sequence"] == -1

    malformed = _wire_request(_context())
    malformed["total_count"] = 99
    rejected = exchange(malformed)
    assert rejected["type"] == "protocol_error"
    assert rejected["sequence"] == 0

    raised = exchange(_wire_request(_context()))
    assert raised["type"] == "error"
    assert "close" in str(raised["error"])

    process.stdin.write('{"type":"close"}\n')
    process.stdin.flush()
    assert process.wait(timeout=5) == 0


# PyTorch's own report of a CUDA out-of-memory error, as captured in the sandbox
# image with another container holding 38 GiB of the same L20.
_CUDA_OOM = (
    "CUDA out of memory. Tried to allocate 8.00 GiB. GPU 0 has a total capacity of 44.39 GiB "
    "of which {free} is free. Process 786062 has 38.28 GiB memory in use. Process 788217 has "
    "3.28 GiB memory in use. Of the allocated memory {own} is allocated by PyTorch, and 0 bytes "
    "is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try "
    "setting PYTORCH_ALLOC_CONF=expandable_segments:True to avoid fragmentation."
)


@pytest.mark.parametrize(
    ("text", "gpu_indices", "environment"),
    [
        # The card was taken: 2.82 GiB free plus 3 GiB of its own is below the floor.
        (_CUDA_OOM.format(free="2.82 GiB", own="3.00 GiB"), [3], True),
        # The strategy had 30 GiB and still ran out: its own error.
        (_CUDA_OOM.format(free="1.20 GiB", own="29.00 GiB"), [3], False),
        # Without a device the same text cannot be contention.
        (_CUDA_OOM.format(free="2.82 GiB", own="3.00 GiB"), [], False),
        # Another library's wording is not judged.
        ("xgboost: out of memory on device 0", [3], False),
    ],
)
def test_a_cuda_out_of_memory_reply_on_a_taken_card_is_an_environment_failure(
    text: str, gpu_indices: list[int], environment: bool
):
    """An out-of-memory error is the strategy's only when it had at least the
    free-memory floor to work with; below it the shared card failed the call,
    and the attempt must fail and retry instead of scoring the strategy."""
    reply = {"type": "error", "sequence": 0, "error": text}
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import json,sys,time; sys.stdin.readline(); "
                f"print(json.dumps({reply!r}), flush=True); time.sleep(60)"
            ),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    executor = _executor_for_process(process, drain_stderr=True)
    executor.gpu_indices = gpu_indices
    try:
        with (
            patch.object(executor, "_remove_container"),
            pytest.raises(StrategyExecutionError) as failed,
        ):
            executor.execute(_context())
        assert isinstance(failed.value, GpuMemoryContention) is environment
        assert caused_by(failed.value, StrategyRaised) is not environment
        assert text in str(failed.value)
    finally:
        executor.close()


def test_request_write_timeout_aborts_worker_that_does_not_read_stdin():
    config = _strategy_config(timeout_seconds=0.05)
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    executor = _executor_for_process(process, config=config)
    started = time.monotonic()
    with (
        patch.object(executor, "_context_record", return_value={"payload": "x" * 2_000_000}),
        patch.object(executor, "_remove_container") as remove,
        pytest.raises(StrategyExecutionError, match="exceeded"),
    ):
        executor.execute(_context())
    elapsed = time.monotonic() - started
    assert elapsed < 1
    assert process.poll() is not None
    assert executor._closed is True
    assert executor._process is None
    remove.assert_called_once()


def test_request_write_retries_eintr_and_completes_partial_writes():
    executor = object.__new__(DockerStrategyExecutor)
    executor.config = SandboxConfig()
    read_fd, write_fd = os.pipe()
    chunks: list[bytes] = []
    calls = 0

    def partial_write(_fd, data):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise InterruptedError(errno.EINTR, "interrupted")
        size = min(3, len(data))
        chunks.append(bytes(data[:size]))
        return size

    try:
        with os.fdopen(write_fd, "wb", buffering=0) as stream, patch(
            "autotrade.environment.executor.os.write",
            side_effect=partial_write,
        ):
            executor._write(stream, {"value": "x"}, time.monotonic() + 1)
    finally:
        os.close(read_fd)
    assert calls > 2
    assert b"".join(chunks) == b'{"value": "x"}\n'


def test_request_write_propagates_epipe():
    executor = object.__new__(DockerStrategyExecutor)
    executor.config = SandboxConfig()
    read_fd, write_fd = os.pipe()
    try:
        with (
            os.fdopen(write_fd, "wb", buffering=0) as stream,
            patch(
                "autotrade.environment.executor.os.write",
                side_effect=BrokenPipeError(errno.EPIPE, "broken pipe"),
            ),
            pytest.raises(BrokenPipeError),
        ):
            executor._write(stream, {"value": "x"}, time.monotonic() + 1)
    finally:
        os.close(read_fd)


def test_worker_exit_before_response_is_reaped_and_cleared():
    process = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.readline(); raise SystemExit(7)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    executor = _executor_for_process(process, drain_stderr=True)
    pipes = (process.stdin, process.stdout, process.stderr)
    with (
        patch.object(executor, "_remove_container") as remove,
        pytest.raises(StrategyExecutionError, match="worker exited before a response") as error,
    ):
        executor.execute(_context())
    # Any exit but the memory cap's measured the host, not the strategy.
    assert not caused_by(error.value, StrategyRaised)
    assert process.returncode == 7
    assert executor._closed is True
    assert executor._process is None
    assert executor._stderr_thread is None
    assert all(pipe is not None and pipe.closed for pipe in pipes)
    remove.assert_called_once()


def test_a_worker_killed_before_a_response_names_the_memory_cap():
    """Exit 137 is what the container's memory boundary looks like from the
    host once swap is pinned to the cap. A bare signal number would leave the
    session guessing, and ``--rm`` takes the cgroup with the container, so the
    failure is also the only place that says this run has no peak to read.

    ``docker run``'s stdout closes as it exits, a moment before its status can
    be collected, so the worker here closes the pipe first and exits later:
    the read has to wait for that status rather than report a killed worker as
    one that merely exited."""

    process = subprocess.Popen(
        [sys.executable, "-c", "import os, time; os.close(1); time.sleep(0.5); os._exit(137)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    executor = _executor_for_process(process, config=_strategy_config(memory="5g"))
    try:
        with pytest.raises(BrokenPipeError) as error:
            executor._read_line(time.monotonic() + 5)
        message = str(error.value)
        assert "killed before a response (exit 137, SIGKILL)" in message
        assert "5g memory cap" in message
        assert "no peak memory" in message
    finally:
        with patch.object(executor, "_remove_container"):
            executor.close()


def test_a_call_killed_at_the_memory_cap_is_the_strategys_own_failure():
    """The cap is a budget published to the session with swap pinned to it, so
    a worker killed there mid-call measured the strategy: it is charged like an
    exception the strategy raised, through every layer that wraps it."""

    process = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.readline(); raise SystemExit(137)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    executor = _executor_for_process(
        process, config=_strategy_config(memory="5g"), drain_stderr=True
    )
    with (
        patch.object(executor, "_remove_container"),
        pytest.raises(StrategyMemoryExceeded) as error,
    ):
        executor.execute(_context())
    message = str(error.value)
    assert message.startswith("Docker strategy inference failed: strategy worker was killed")
    assert "5g memory cap" in message
    assert "no peak memory" in message
    replay_failure = RuntimeError("generate_orders failed")
    replay_failure.__cause__ = error.value
    assert caused_by(replay_failure, StrategyRaised)
    assert executor._process is None


# A strategy that leaves one ``size``-byte array in its working directory,
# which the worker process below runs in: the host-process stand-in for the
# container writing into its bind-mounted state directory.
_STATE_WRITER = """import numpy as np


def generate_orders(context):
    np.save("panel.npy", np.zeros({size}, dtype=np.uint8))
    return []
"""


def _state_writer(tmp_path: Path, *, size: int, quota: str) -> tuple[DockerStrategyExecutor, Path]:
    state = tmp_path / "state"
    state.mkdir()
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "autotrade.environment.strategy_worker",
            str(_strategy(tmp_path, _STATE_WRITER.format(size=size))),
        ],
        cwd=state,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    executor = _executor_for_process(process, config=_strategy_config(state_disk=quota), drain_stderr=True)
    executor.state_dir = state
    return executor, state


def test_a_state_directory_within_its_quota_passes_and_reports_its_peak(tmp_path: Path):
    executor, state = _state_writer(tmp_path, size=1024, quota="4k")
    try:
        assert executor.execute(_context()) == []
        written = (state / "panel.npy").stat().st_size
        usage = executor.resource_usage()
        assert (usage["peak_state_bytes"], usage["state_quota_bytes"]) == (written, 4096)
    finally:
        with patch.object(executor, "_remove_container"):
            executor.close()


def test_a_state_directory_past_its_quota_is_the_strategys_own_failure(tmp_path: Path):
    """The host measures the state directory after every call, so a call that
    leaves it past the published quota measured the strategy, like the memory
    cap; the failure names what was measured against what, and the resources
    carry both."""

    executor, state = _state_writer(tmp_path, size=4096, quota="4k")
    with (
        patch.object(executor, "_remove_container"),
        pytest.raises(StrategyStateExceeded) as error,
    ):
        executor.execute(_context())
    written = (state / "panel.npy").stat().st_size
    assert written > 4096
    assert str(error.value) == (
        f"Docker strategy inference failed: the strategy state directory holds {written:,} "
        "bytes, over its 4,096-byte quota (4k, budgets.strategy_state_disk_bytes)"
    )
    assert caused_by(error.value, StrategyRaised)
    assert executor._process is None
    usage = executor.resource_usage()
    assert (usage["peak_state_bytes"], usage["state_quota_bytes"]) == (written, 4096)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any directory")
def test_a_state_directory_the_host_cannot_read_fails_rather_than_undercounts(tmp_path: Path):
    """A subdirectory the container made unreadable to the host hides its
    size, so the directory cannot be shown to be within its quota."""

    executor, state = _state_writer(tmp_path, size=16, quota="4k")
    hidden = state / "cache"
    hidden.mkdir()
    (hidden / "blob").write_bytes(b"x" * 8192)
    hidden.chmod(0)
    try:
        with (
            patch.object(executor, "_remove_container"),
            pytest.raises(StrategyStateExceeded, match="'cache' in it is unreadable to the host") as error,
        ):
            executor.execute(_context())
        assert "4,096-byte quota" in str(error.value)
        assert caused_by(error.value, StrategyRaised)
        assert "peak_state_bytes" not in executor.resource_usage()
    finally:
        hidden.chmod(0o700)


@pytest.mark.skipif(os.geteuid() == 0, reason="root removes any tree from the host")
def test_a_state_tree_the_host_cannot_empty_is_purged_from_the_replays_own_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """What a worker wrote belongs to its subuid, and the host cannot unlock a
    directory it does not own. The rest is deleted from a container of the
    replay's boundary -- its Docker, its pinned image, never a pull -- and a
    purge that outlives its clock is removed by the name it was started under
    instead of being left running."""

    log = tmp_path / "docker.log"
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        f'echo "$*" >> "{log}"\n'
        'if [ "$1" = run ]; then\n'
        '  [ -n "$PURGE_HANGS" ] && exec sleep 30\n'
        '  for arg; do case "$arg" in *:/purge) tree="${arg%:/purge}";; esac; done\n'
        '  chmod -R u+w "$tree" && rm -rf "$tree"/*\n'
        "fi\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    spec = SandboxSpec(image="autotrade-sandbox:exp-pinned", docker_executable=str(docker), gpu=None)
    monkeypatch.setattr("autotrade.environment.runtime._tree_directories", lambda _root: ())

    def written_state(name: str) -> Path:
        state = tmp_path / name
        (state / "model").mkdir(parents=True)
        (state / "model" / "weights.pt").write_bytes(b"w")
        (state / "model").chmod(0o555)
        return state

    state = written_state("state")
    discard_strategy_state(state, spec)
    assert not state.exists()
    (run,) = log.read_text(encoding="utf-8").splitlines()
    assert run.startswith("run --pull never --rm --name admpurge_")
    assert f"-v {state}:/purge autotrade-sandbox:exp-pinned sh -c " in run

    monkeypatch.setenv("PURGE_HANGS", "1")
    monkeypatch.setattr("autotrade.environment.sandbox._PURGE_TIMEOUT_SECONDS", 0.5)
    hung = written_state("hung")
    try:
        with pytest.raises(OSError, match="cannot remove strategy state"):
            discard_strategy_state(hung, spec)
        run, removed = log.read_text(encoding="utf-8").splitlines()[1:]
        assert removed == f"rm --force {run.split('--name ')[1].split()[0]}"
    finally:
        (hung / "model").chmod(0o755)


def test_a_worker_killed_while_starting_stays_a_startup_failure(tmp_path: Path):
    """The readiness handshake (container start and module import, an import
    failure included) is the host's side of the contract, so a kill there
    stays that startup failure and does not ride the chain as the strategy's."""

    strategy = _strategy(tmp_path)
    with (
        patch.object(DockerStrategyExecutor, "_remove_container"),
        pytest.raises(StrategyExecutionError, match=r"did not become ready.*exit 137") as error,
    ):
        _started_executor(
            strategy,
            [sys.executable, "-c", "import sys; sys.stdin.readline(); raise SystemExit(137)"],
            _strategy_config(),
        )
    assert not caused_by(error.value, StrategyRaised)


def test_close_reaps_worker_closes_pipes_and_is_idempotent():
    process = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.readline()"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    executor = _executor_for_process(process, drain_stderr=True)
    pipes = (process.stdin, process.stdout, process.stderr)
    with patch.object(executor, "_remove_container") as remove:
        executor.close()
        executor.close()
    assert process.returncode == 0
    assert executor._closed is True
    assert executor._process is None
    assert executor._stderr_thread is None
    assert all(pipe is not None and pipe.closed for pipe in pipes)
    remove.assert_not_called()


def test_pipeline_factory_reuses_replay_and_always_closes(tmp_path: Path):
    strategy = _strategy(tmp_path)
    daily = pd.DataFrame(
        [{"trade_date": "20260102", "symbol": "000001.SZ", "open": 10.0, "close": 11.0, "pre_close": 11.0}]
    )

    class FakeExecutor:
        def __init__(self) -> None:
            self.calls = 0
            self.closed = False

        def execute(self, _context):
            self.calls += 1
            return []

        def close(self):
            self.closed = True

    executor = FakeExecutor()
    config = StrategyExperimentConfig(strategy_path=strategy, schedule=StrategySchedule())
    result = DailyStrategyPipeline(config, executor_factory=lambda _config: executor).run(daily)
    assert result.executions == ()
    assert executor.calls == 1
    assert executor.closed is True


def test_the_default_sandbox_spec_asks_for_one_matching_gpu():
    """`gpu="auto"` + `gpu_name_filter="L20"` is the shipped default: one L20,
    to be pinned by whoever starts the container.

    With `gpu=None` the per-session GPU count the console offers means
    nothing, so the defaults are part of the contract, not incidental.
    """
    spec = SandboxSpec()
    assert (spec.gpu, spec.gpu_count, spec.gpu_name_filter) == ("auto", 1, "L20")
    record = spec.to_record()
    assert record["image"] == "autotrade-sandbox:latest"
    assert record["build_generation_id"] == ""
    assert SandboxSpec.from_record(json.loads(json.dumps(record))) == spec
    assert record["gpu"] == "auto" and record["gpu_count"] == 1
    assert record["gpu_name_filter"] == "L20"


def test_the_host_gpu_name_setting_moves_every_selection_to_that_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An A100 host names its model once, in the environment the console and
    its workers share; the L20 cards it does not have are then never offered,
    and the setting cannot be blanked into "any card"."""

    a100 = [{**row, "name": "NVIDIA A100-SXM4-80GB"} for row in gpu_roster((0,))]
    monkeypatch.setenv("AUTOTRADE_GPU_NAME", "A100")
    spec = SandboxSpec()
    assert spec.gpu_name_filter == "A100"
    with patch("autotrade.environment.gpu.list_gpus", return_value=a100):
        assert select_gpus(tmp_path, 1, require_name=spec.gpu_name_filter) == [0]
    with stubbed_gpu_probe((0,)), pytest.raises(GpuUnavailableError):
        select_gpus(tmp_path, 1, require_name=spec.gpu_name_filter)
    monkeypatch.setenv("AUTOTRADE_GPU_NAME", " ")
    assert SandboxSpec().gpu_name_filter == "L20"


def _nvidia_smi(used: dict[int, int]) -> Mock:
    """A ``subprocess.run`` reporting L20 cards, ``index -> memory used (MiB)``."""

    rows = "".join(f"{index}, NVIDIA L20, {mib}, {46068 - mib}, 46068, 0, 30\n" for index, mib in used.items())
    return Mock(return_value=subprocess.CompletedProcess([], 0, stdout=rows, stderr=""))


def test_a_card_is_eligible_when_it_keeps_the_floor_free_and_no_running_experiment_claims_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """One rule for every caller, read from what nvidia-smi reports: a card is
    eligible when no running experiment claims it and it keeps at least the host's
    floor free (12 GiB unset), whoever else holds memory on it, the most free
    first. A card one MiB short of the floor, or claimed, is never taken however
    few are left, and a refusal names the rule and who holds the rest."""

    from autotrade.environment import gpu

    monkeypatch.delenv(gpu.MIN_FREE_GPU_GIB_ENV, raising=False)
    root = tmp_path / "experiments"
    _running_experiment(root, "holder", [3])
    floor = MIN_FREE_GPU_MEMORY_MIB
    used = {
        0: 30_000,  # another user's 30 GB, 16 GB still free
        1: 0,
        2: 46_068 - floor,  # exactly the floor free
        3: 0,  # empty, but a running experiment claims it
        4: 46_068 - floor + 1,  # one MiB short
    }
    with patch("autotrade.environment.gpu.subprocess.run", _nvidia_smi(used)):
        assert [row["index"] for row in gpu.list_gpus()] == [0, 1, 2, 3, 4]
        assert free_gpus(root, require_name="L20") == [1, 0, 2]
        assert select_gpus(root, 2, require_name="L20") == [1, 0]
        with pytest.raises(GpuUnavailableError) as refused:
            select_gpus(root, 4, require_name="L20")
        monkeypatch.setenv(gpu.MIN_FREE_GPU_GIB_ENV, "20")  # the host floor moves every selection
        assert free_gpus(root, require_name="L20") == [1]
    assert str(refused.value) == (
        f"requested 4 GPU(s), 3 free (1, 0, 2); a card is free only when it keeps {floor} MiB free "
        "and no running experiment claims it; claimed by running experiments: holder [3]"
    )


def _running_experiment(root: Path, name: str, devices: list[int] | None, *, state: str = "running_session") -> None:
    """An experiment under ``root`` whose worker is this process, holding ``devices``."""

    hitl = root / name / "hitl"
    hitl.mkdir(parents=True)
    write_json_atomic(
        hitl / "status.json",
        {
            "schema_version": 1,
            "state": state,
            "pid": os.getpid(),
            "pid_start_ticks": proc_start_ticks(os.getpid()),
        },
    )
    if devices is not None:
        write_gpu_claim(hitl, devices)


def test_the_one_selection_never_hands_out_a_card_a_running_experiment_claims(tmp_path: Path):
    """Whoever asks -- the console for an experiment, a Paper run, an operator's
    replay -- never gets a card a running experiment claims, though it shows nothing
    in use; the claim an ended worker left behind holds nothing, an experiment that
    asked for no GPU claims none, and a request the eligible cards cannot meet
    is refused naming who holds the rest instead of landing on one of them."""

    root = tmp_path / "experiments"
    _running_experiment(root, "holder", [1, 3])
    _running_experiment(root, "cpu_experiment", None)
    _running_experiment(root, "ended", [0], state="stopped")
    assert running_experiments(root) == ["cpu_experiment", "holder"]
    assert gpu_claims(root) == {"holder": [1, 3]}
    with stubbed_gpu_probe([0, 1, 2, 3]):
        assert free_gpus(root, require_name="L20") == [0, 2]
        assert select_gpus(root, 2, require_name="L20") == [0, 2]
        with pytest.raises(GpuUnavailableError) as refused:
            select_gpus(root, 3, require_name="L20")
        assert "requested 3 GPU(s), 2 free (0, 2)" in str(refused.value)
        assert "claimed by running experiments: holder [1, 3]" in str(refused.value)
        assert free_gpus(root, require_name="H100") == []
    # No experiments at all: every eligible card is free.
    with stubbed_gpu_probe([4]):
        assert select_gpus(tmp_path / "absent", 1) == [4]


def test_the_console_gpu_margin_setting_defaults_to_the_promised_memory(
    monkeypatch: pytest.MonkeyPatch,
):
    """The console's admission margin is one host setting: unset, a card must
    keep what a GPU strategy is promised anyway (12 GiB); a positive whole
    number of GiB moves it, and anything else is refused instead of quietly
    choosing a rule for the operator."""
    from autotrade.environment import gpu

    monkeypatch.delenv(gpu.MIN_FREE_GPU_GIB_ENV, raising=False)
    assert gpu.host_min_free_gpu_memory_mib() == gpu.MIN_FREE_GPU_MEMORY_MIB
    monkeypatch.setenv(gpu.MIN_FREE_GPU_GIB_ENV, "20")
    assert gpu.host_min_free_gpu_memory_mib() == 20 * 1024
    for bad in ("0", "-4", "twelve"):
        monkeypatch.setenv(gpu.MIN_FREE_GPU_GIB_ENV, bad)
        with pytest.raises(ValueError, match=gpu.MIN_FREE_GPU_GIB_ENV):
            gpu.host_min_free_gpu_memory_mib()


def test_a_paper_run_takes_free_cards_only_when_a_container_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A Paper account's strategy container is pinned to cards the one selection
    gives it, never to a card a running experiment claims, and a run that starts no
    container (a session already decided) asks for none. A CPU book never
    reads the devices."""
    from scripts.paper import run_paper

    _running_experiment(tmp_path / "experiments", "holder", [0])
    monkeypatch.setattr(run_paper, "REPO_ROOT", tmp_path)
    started: list[SandboxConfig] = []
    monkeypatch.setattr(
        run_paper, "docker_executor", lambda path, sandbox, *rest: started.append(sandbox)
    )
    book = _strategy_config(gpu=GpuMode.AUTO, gpu_count=1, gpu_name_filter="L20")

    with stubbed_gpu_probe([0, 1]):
        run_paper._executor_on_free_gpus(tmp_path, book, None, None, None)
    assert started[-1].spec.gpu == (1,)
    assert book.spec.gpu == GpuMode.AUTO
    # The only eligible card is the experiment's: looking once, the book cannot decide.
    with stubbed_gpu_probe([0]), pytest.raises(GpuUnavailableError, match="holder"):
        run_paper._executor_on_free_gpus(tmp_path, book, None, None, None)
    with patch("autotrade.environment.gpu.list_gpus", side_effect=AssertionError("probed")):
        run_paper._executor_on_free_gpus(tmp_path, SandboxConfig(), None, None, None)
    assert len(started) == 2 and started[-1].spec.gpu is None


def test_a_gpu_book_waits_for_an_eligible_card_until_the_run_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """With no eligible card as its container starts, a GPU book looks again
    every poll interval and starts the container on the first card that
    becomes eligible; when none does by the run's deadline, the last look is
    at the deadline and the book fails with the selection's own refusal."""
    from autotrade.environment import gpu
    from scripts.paper import run_paper

    monkeypatch.delenv(gpu.MIN_FREE_GPU_GIB_ENV, raising=False)
    monkeypatch.setattr(run_paper, "REPO_ROOT", tmp_path)
    started: list[SandboxConfig] = []
    monkeypatch.setattr(
        run_paper, "docker_executor", lambda path, sandbox, *rest: started.append(sandbox)
    )
    book = _strategy_config(gpu=GpuMode.AUTO, gpu_count=1, gpu_name_filter="L20")
    crowded = gpu_roster(idle=(), busy=[2, 5])
    for row in crowded:
        row["memory_free_mib"] = MIN_FREE_GPU_MEMORY_MIB - 1  # other users leave too little
    freed = [dict(row) for row in crowded]
    freed[1]["memory_free_mib"] = 20_000  # card 5 frees up on the third look
    looks = iter([crowded, crowded, freed])
    now = [0.0]
    slept: list[float] = []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    wait = run_paper.CardWait(deadline=600.0, poll_seconds=60.0, clock=lambda: now[0], sleep=sleep)
    with patch("autotrade.environment.gpu.list_gpus", side_effect=lambda: next(looks)):
        run_paper._executor_on_free_gpus(tmp_path, book, None, None, None, card_wait=wait)
    assert started[-1].spec.gpu == (5,) and slept == [60.0, 60.0]

    refusal = r"requested 1 GPU\(s\), 0 free \(none\); .*until the run's deadline"
    with (
        patch("autotrade.environment.gpu.list_gpus", return_value=crowded),
        pytest.raises(GpuUnavailableError, match=refusal),
    ):
        run_paper._executor_on_free_gpus(tmp_path, book, None, None, None, card_wait=wait)
    assert now[0] == 600.0 and len(started) == 1


def test_persistent_sandbox_start_attaches_the_devices_it_is_given(tmp_path: Path):
    """A session container chooses no card: it attaches the ones pinned on its
    spec, and a spec that asks for devices and names none does not start."""

    local = LocalSandbox(tmp_path / "session")
    local.prepare_layout()
    completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="container\n", stderr="")
    with (
        patch("autotrade.environment.gpu.list_gpus", side_effect=AssertionError("probed")),
        patch("autotrade.environment.sandbox.probe_image_runtime", return_value={}),
        patch("autotrade.environment.sandbox.subprocess.run", return_value=completed) as run,
    ):
        sandbox = DockerSandbox(local, SandboxSpec(gpu=(1, 5), gpu_count=2))
        sandbox.start()
        assert sandbox.gpu_indices == [1, 5]
        command = run.call_args_list[0][0][0]
        assert command[command.index("--gpus") + 1] == '"device=1,5"'
        run.reset_mock()
        with pytest.raises(GpuUnavailableError, match=r"asks for 2 GPU\(s\) and was given no device"):
            DockerSandbox(local, SandboxSpec(gpu_count=2)).start()
        run.assert_not_called()


def test_a_cpu_only_sandbox_never_consults_the_gpu_selector(tmp_path: Path):
    local = LocalSandbox(tmp_path / "session")
    local.prepare_layout()
    sandbox = DockerSandbox(local, SandboxSpec(gpu=None))
    completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="container\n", stderr="")
    with (
        patch("autotrade.environment.gpu.list_gpus", side_effect=AssertionError("selector ran")),
        patch("autotrade.environment.sandbox.probe_image_runtime", return_value={}),
        patch("autotrade.environment.sandbox.subprocess.run", return_value=completed) as run,
    ):
        sandbox.start()
    assert sandbox.gpu_indices == []
    assert "--gpus" not in run.call_args_list[0][0][0]


def test_layout_has_no_decoy_output_siblings_and_collects_the_workspace(tmp_path: Path):
    """The formal working copies live inside the workspace; the layout must not
    create empty ``agent/output`` / ``agent/models`` siblings that documents,
    tools or a model could mistake for the real ones."""
    local = LocalSandbox(tmp_path / "session")
    paths = local.prepare_layout()
    assert not (paths.agent / "output").exists()
    assert not (paths.agent / "models").exists()
    work_output = paths.workspace / "output"
    work_models = paths.workspace / "models"
    work_output.mkdir(parents=True, exist_ok=True)
    work_models.mkdir(parents=True, exist_ok=True)
    (work_output / "main.py").write_text("working copy\n", encoding="utf-8")
    (work_models / "weights.json").write_text('{"src": "workspace"}\n', encoding="utf-8")
    dest = local.collect_artifacts(tmp_path / "collected")
    assert (dest / "workspace" / "output" / "main.py").read_text(encoding="utf-8") == "working copy\n"
    assert (dest / "workspace" / "models" / "weights.json").read_text(encoding="utf-8") == (
        '{"src": "workspace"}\n'
    )
    assert not (dest / "output").exists() and not (dest / "models").exists()
    # Nothing was left out, so nothing says anything was.
    assert not (dest / WORKSPACE_OMITTED_NAME).exists()


def test_collect_leaves_large_workspace_files_out_and_lists_them(tmp_path: Path):
    """The archived workspace keeps code, notes, results and the directory
    structure; a file over the size cap is not copied but listed beside the
    archive with its size, and a link to it stays a link."""
    local = LocalSandbox(tmp_path / "session")
    workspace = local.prepare_layout().workspace
    (workspace / "output").mkdir()
    (workspace / "output" / "main.py").write_text("code\n", encoding="utf-8")
    (workspace / "notes" / "data" / "empty").mkdir(parents=True)
    (workspace / "notes" / "result.md").write_text("finding\n", encoding="utf-8")
    with (workspace / "notes" / "data" / "embeddings.npy").open("wb") as handle:
        handle.truncate(ARCHIVE_MAX_FILE_BYTES + 1)  # sparse: no bytes are written
    (workspace / "notes" / "latest.npy").symlink_to("data/embeddings.npy")

    dest = local.collect_artifacts(tmp_path / "collected")

    archived = dest / "workspace"
    assert (archived / "output" / "main.py").read_text(encoding="utf-8") == "code\n"
    assert (archived / "notes" / "result.md").read_text(encoding="utf-8") == "finding\n"
    assert (archived / "notes" / "data" / "empty").is_dir()
    assert not os.path.lexists(archived / "notes" / "data" / "embeddings.npy")
    assert os.readlink(archived / "notes" / "latest.npy") == "data/embeddings.npy"
    assert json.loads((dest / WORKSPACE_OMITTED_NAME).read_text(encoding="utf-8")) == {
        "max_file_bytes": ARCHIVE_MAX_FILE_BYTES,
        "omitted": [{"path": "notes/data/embeddings.npy", "bytes": ARCHIVE_MAX_FILE_BYTES + 1}],
    }
    assert not (dest / "workspace.collect_error.txt").exists()


def test_collect_leaves_the_pack_copy_out_and_lists_it(tmp_path: Path):
    """The workspace's refs/ is re-made from the Pack at every session start,
    so the archive lists it with the bytes of its files instead of storing
    it; a refs directory deeper in the workspace is the Agent's and is kept."""
    local = LocalSandbox(tmp_path / "session")
    workspace = local.prepare_layout().workspace
    (workspace / "refs" / "papers").mkdir(parents=True)
    (workspace / "refs" / "README.md").write_text("direction\n", encoding="utf-8")
    (workspace / "refs" / "papers" / "a.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (workspace / "notes" / "refs").mkdir(parents=True)
    (workspace / "notes" / "refs" / "mine.md").write_text("kept\n", encoding="utf-8")

    dest = local.collect_artifacts(tmp_path / "collected")

    assert not os.path.lexists(dest / "workspace" / "refs")
    assert (dest / "workspace" / "notes" / "refs" / "mine.md").read_text(encoding="utf-8") == "kept\n"
    assert json.loads((dest / WORKSPACE_OMITTED_NAME).read_text(encoding="utf-8")) == {
        "max_file_bytes": ARCHIVE_MAX_FILE_BYTES,
        "omitted": [{"path": "refs/", "bytes": len("direction\n") + len(b"%PDF-1.4\n%%EOF\n")}],
    }


def _worker_argv(strategy: Path, *, boot_delay: float = 0.0) -> list[str]:
    """Run the real container-side worker as a local process.

    ``boot_delay`` stands in for what ``docker run`` hides on a loaded host:
    container scheduling, interpreter start and the strategy module import all
    finish after the executor's constructor has already returned.
    """
    boot = (
        "import time\n"
        f"time.sleep({boot_delay!r})\n"
        "from autotrade.environment.strategy_worker import main\n"
        f"raise SystemExit(main([{str(strategy)!r}]))\n"
    )
    return [sys.executable, "-c", boot]


def _started_executor(strategy: Path, argv: list[str], config: SandboxConfig):
    """A real DockerStrategyExecutor whose container is a local worker process."""
    with (
        patch.object(DockerStrategyExecutor, "docker_command", return_value=argv),
        patch("autotrade.environment.executor.require_local_image"),
    ):
        return DockerStrategyExecutor(strategy, config)


def test_worker_startup_is_not_charged_to_the_per_decision_clock(tmp_path: Path):
    strategy = _strategy(tmp_path)
    config = _strategy_config(timeout_seconds=0.5, startup_timeout_seconds=30.0)
    started = time.monotonic()
    executor = _started_executor(
        strategy, _worker_argv(strategy, boot_delay=1.5), config
    )
    startup_seconds = time.monotonic() - started
    try:
        assert executor.execute(_context()) == []
    finally:
        executor.close()
    # The wait happened, and it was spent before the strategy's own clock began.
    assert startup_seconds >= 1.5


def test_host_side_request_materialization_is_not_charged_to_the_strategy(tmp_path: Path):
    strategy = _strategy(tmp_path)
    executor = _started_executor(
        strategy, _worker_argv(strategy), _strategy_config(timeout_seconds=0.5)
    )
    prepare = executor._prepare_execute

    def slow_prepare(context):
        time.sleep(1.0)
        return prepare(context)

    started = time.monotonic()
    try:
        with patch.object(executor, "_prepare_execute", slow_prepare):
            assert executor.execute(_context()) == []
    finally:
        executor.close()
    assert time.monotonic() - started >= 1.0


def test_a_worker_that_never_becomes_ready_fails_as_a_host_side_error(tmp_path: Path):
    strategy = _strategy(tmp_path)
    process_holder: list[subprocess.Popen[bytes]] = []
    real_popen = subprocess.Popen

    def capture(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        process_holder.append(process)
        return process

    started = time.monotonic()
    with (
        patch.object(DockerStrategyExecutor, "_remove_container") as remove,
        patch("autotrade.environment.executor.subprocess.Popen", capture),
        pytest.raises(
            StrategyExecutionError,
            match=r"did not become ready.*not strategy compute",
        ),
    ):
        _started_executor(
            strategy,
            [sys.executable, "-c", "import time; time.sleep(60)"],
            _strategy_config(startup_timeout_seconds=0.2),
        )
    assert time.monotonic() - started < 5
    assert process_holder and process_holder[0].poll() is not None
    remove.assert_called_once()


def test_a_worker_whose_strategy_import_fails_is_reported_as_a_startup_failure(
    tmp_path: Path,
):
    strategy = _strategy(
        tmp_path,
        "import numpy as np\n\nBOOM = np.zeros(1)[5]\n\n\n"
        "def generate_orders(context):\n    return []\n",
    )
    with (
        patch.object(DockerStrategyExecutor, "_remove_container"),
        pytest.raises(
            StrategyExecutionError, match="failed to start: strategy import failed"
        ),
    ):
        _started_executor(strategy, _worker_argv(strategy), _strategy_config())


def test_container_peak_memory_is_reported_only_where_it_was_measured(tmp_path: Path):
    """The monitor reports what the cgroup said, and nothing it did not read.

    A strategy container runs with ``--rm``, so this reading has to be taken
    while it still exists; a container whose cgroup cannot be resolved must
    leave the fields out instead of reporting a zero nobody measured.
    """

    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    (cgroup / "memory.peak").write_text("7883149312\n", encoding="utf-8")
    (cgroup / "memory.max").write_text("34359738368\n", encoding="utf-8")
    monitor = ContainerResourceMonitor("test-container")
    monitor._cgroup = cgroup
    monitor.stop()
    assert monitor.record() == {
        "peak_memory_bytes": 7883149312,
        "memory_limit_bytes": 34359738368,
    }
    # stop() is idempotent: an executor that aborts and then closes reads once.
    (cgroup / "memory.peak").write_text("1\n", encoding="utf-8")
    monitor.stop()
    assert monitor.record()["peak_memory_bytes"] == 7883149312

    # An unlimited container states no limit rather than a parsed "max".
    unlimited = ContainerResourceMonitor("test-container")
    unlimited._cgroup = cgroup
    (cgroup / "memory.max").write_text("max\n", encoding="utf-8")
    unlimited.stop()
    assert "memory_limit_bytes" not in unlimited.record()

    # Nothing resolved, nothing reported — and no GPU sampler was ever started.
    absent = ContainerResourceMonitor("autotrade-strategy-does-not-exist")
    absent.start()
    absent.stop()
    assert absent.record() == {}


def _fake_cgroup(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


def test_the_worker_reads_its_own_cgroup_on_v2_v1_and_neither(tmp_path: Path, monkeypatch):
    """Where the host cannot see a container's cgroup, the container still can.

    A cgroup v2 container finds its high-water mark at the root of its own
    cgroup, a v1 container under the memory controller; one exposing neither
    reports no figure at all, never a zero.
    """

    # Video memory is read only off a strategy's own torch; keep it out here.
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    v2 = _fake_cgroup(
        tmp_path / "v2",
        {"memory.peak": "7888896\n", "memory.max": "34359738368\n", "memory.current": "1\n"},
    )
    monkeypatch.setattr(strategy_worker, "CGROUP_ROOT", v2)
    assert strategy_worker.container_resources() == {
        "peak_memory_bytes": 7888896,
        "memory_limit_bytes": 34359738368,
    }
    # No limit reads "max" on v2: the peak stands, the ceiling is left out.
    (v2 / "memory.max").write_text("max\n", encoding="utf-8")
    assert strategy_worker.container_resources() == {"peak_memory_bytes": 7888896}

    v1 = _fake_cgroup(
        tmp_path / "v1",
        {
            "memory/memory.max_usage_in_bytes": "6332416\n",
            "memory/memory.limit_in_bytes": "1073741824\n",
            "memory/memory.usage_in_bytes": "1\n",
            "cpu/cpu.shares": "1024\n",
        },
    )
    monkeypatch.setattr(strategy_worker, "CGROUP_ROOT", v1)
    assert strategy_worker.container_resources() == {
        "peak_memory_bytes": 6332416,
        "memory_limit_bytes": 1073741824,
    }

    monkeypatch.setattr(strategy_worker, "CGROUP_ROOT", tmp_path / "absent")
    assert strategy_worker.container_resources() == {}


def test_the_workers_reading_reaches_resources_only_for_answered_calls(tmp_path: Path):
    """The worker's reading crosses the real protocol into ``resource_usage``.

    It rides on every answer, so it stands for the run only while the worker
    has answered its last call. A call that ran out of its clock never
    answered; its usage is in no reading the worker sent, so with no host-side
    reading (as on a host whose Docker exposes no cgroup) the peak is absent
    rather than the smaller figure of the calls before it.
    """

    root = _fake_cgroup(
        tmp_path / "cgroup",
        {
            "memory/memory.max_usage_in_bytes": "6332416\n",
            "memory/memory.limit_in_bytes": "34359738368\n",
        },
    )
    strategy = _strategy(
        tmp_path,
        "CALLS = []\n\n\n"
        "def generate_orders(context):\n"
        "    CALLS.append(context.inference_at)\n"
        "    while len(CALLS) > 1:\n"
        "        pass\n"
        "    return []\n",
    )
    boot = (
        "from pathlib import Path\n"
        "import autotrade.environment.strategy_worker as worker\n"
        f"worker.CGROUP_ROOT = Path({str(root)!r})\n"
        f"raise SystemExit(worker.main([{str(strategy)!r}]))\n"
    )
    config = _strategy_config(timeout_seconds=1.0, startup_timeout_seconds=30.0)
    executor = _started_executor(strategy, [sys.executable, "-c", boot], config)
    try:
        assert executor.execute(_context()) == []
        usage = executor.resource_usage()
        assert usage["peak_memory_bytes"] == 6332416
        assert usage["memory_limit_bytes"] == 34359738368

        later = StrategyContext(
            inference_at=datetime(2026, 1, 5, 8, 30, tzinfo=CN_TZ),
            bars=(),
            account=AccountSnapshot(cash=10_000, positions={}),
        )
        with (
            patch.object(DockerStrategyExecutor, "_remove_container"),
            pytest.raises(StrategyExecutionError, match="exceeded"),
        ):
            executor.execute(later)
        usage = executor.resource_usage()
        assert "peak_memory_bytes" not in usage
        assert "memory_limit_bytes" not in usage
        assert usage["decision_timeout_seconds"] == 1.0
    finally:
        executor.close()


def test_each_due_decision_is_timed_and_a_row_carries_their_summary(tmp_path: Path):
    """A replay with N due days times N ``generate_orders`` calls.

    Only due days call the strategy, so the count follows the schedule, not
    the trading days, and equals ``decision_calls``. A batch row carries the
    seconds as count, p50, p95 and max instead of the per-call list, and a
    strategy without ``fit`` gets that summary all the same.
    """

    strategy = _strategy(tmp_path)
    days = ("20260129", "20260130", "20260202", "20260203", "20260302")
    daily = pd.DataFrame(
        [
            {"trade_date": day, "symbol": "000001.SZ", "open": 10.0, "close": 11.0, "pre_close": 11.0}
            for day in days
        ]
    )
    executor = _started_executor(
        strategy, _worker_argv(strategy), _strategy_config(startup_timeout_seconds=30.0)
    )
    config = StrategyExperimentConfig(
        strategy_path=strategy, schedule=StrategySchedule(period="month")
    )
    stats = compute_return_stats(
        DailyStrategyPipeline(config, executor_factory=lambda _config: executor).run(daily)
    )

    assert stats["decision_calls"] == 3
    assert len(stats["resources"]["decision_seconds"]) == 3
    block = resource_reading(stats["resources"])["resources"]
    summary = block["decision_seconds"]
    assert set(summary) == {"count", "p50", "p95", "max"}
    assert summary["count"] == stats["decision_calls"]
    assert 0 <= summary["p50"] <= summary["p95"] <= summary["max"]
    assert "fit_seconds" not in block


def test_container_gpu_peak_counts_only_this_containers_own_processes(tmp_path: Path):
    """Shared cards carry other tenants, so the peak is attributed by pid.

    A card the strategy was admitted to can hold several processes at once; the
    sample that becomes the peak is the sum over the pids this container's own
    cgroup lists, and a sample that matches none of them is not a measurement
    of zero.
    """

    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    (cgroup / "memory.peak").write_text("1\n", encoding="utf-8")
    (cgroup / "cgroup.procs").write_text("4242\n4243\n", encoding="utf-8")
    monitor = ContainerResourceMonitor("test-container", sample_gpu=True)
    monitor._cgroup = cgroup

    with patch(
        "autotrade.environment.container_stats.compute_app_memory_bytes",
        return_value={9999: 40 * 1024**3},
    ):
        monitor._sample_gpu_once()
    assert "peak_gpu_memory_bytes" not in monitor.record()

    with patch(
        "autotrade.environment.container_stats.compute_app_memory_bytes",
        return_value={4242: 6 * 1024**3, 4243: 3 * 1024**3, 9999: 40 * 1024**3},
    ):
        monitor._sample_gpu_once()
    assert monitor.record()["peak_gpu_memory_bytes"] == 9 * 1024**3

    # A later, smaller sample does not lower the high-water mark.
    with patch(
        "autotrade.environment.container_stats.compute_app_memory_bytes",
        return_value={4242: 1024**3},
    ):
        monitor._sample_gpu_once()
    assert monitor.record()["peak_gpu_memory_bytes"] == 9 * 1024**3


def test_a_failed_replay_carries_its_container_telemetry_to_the_row(tmp_path: Path):
    """The measurement has to survive the exception that ends the replay.

    A failed candidate has no result to put it in, and a fit that ran out of
    clock is exactly the run whose peak and ceiling the session needs, so the
    block rides on the error and is read off the whole cause chain the way the
    strategy/environment classification is.
    """

    usage = {"peak_memory_bytes": 7883149312, "fit_timeout_seconds": 10800.0}
    executor = SimpleNamespace(resource_usage=lambda: dict(usage))
    inner = StrategyExecutionError("Docker strategy fit failed: timeout")
    attach_strategy_resources(inner, executor)
    outer = RuntimeError("fit failed at 2022-10-10T08:30")
    outer.__cause__ = inner

    assert strategy_resources_of(outer) == usage
    # An executor with nothing to report attaches nothing, and an error that
    # carries nothing reads as empty rather than as a block of zeros.
    assert strategy_resource_usage(object()) == {}
    assert strategy_resources_of(RuntimeError("plain")) == {}
