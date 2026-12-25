#!/usr/bin/env python3
"""Zenith free low-priority autonomous batch job manager (0.00 card-hours/h).

Drives ``scripts/experiments/run_zenith_session.py`` on ZGCA Zenith Zone 5
(``volcengine``) as free personal ``execution_class: "low_priority"`` training
jobs through ``~/compute/zgca-zenith`` and ``compute wait zenith``.

Verified Zenith API & security invariants enforced here:
- ``execution_class`` is always ``"low_priority"`` and ``project_id`` is always
  omitted (personal low-priority training consumes 0.00 card-hours/h).
- Explicit storage mount flags (``mount_personal``, ``mount_public``,
  ``mount_project``, ``storage_mode``) are omitted because API tokens reject
  them and the platform default mounts ``/personal_fast_storage``.
- The JSON ``envs`` field is omitted (platform drops custom vars) and secrets
  never appear on the ``entrypoint`` command line; instead, the bash entrypoint
  sources ``0600`` ``/personal_fast_storage/auto-trade/.env`` (containing ONLY
  LightingTheWord relay keys — never ``TUSHARE_TOKEN*``) and exports
  ``LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat``.
- Every mutating ``POST`` (submit / cancel) persists a validated
  ``ZENITH_IDEMPOTENCY_KEY`` to an ``fsync``ed local ledger BEFORE sending the
  request so lost responses can be safely retried without creating duplicate
  jobs.
- ``supervise`` blocks in plain OS process via ``compute wait zenith`` and
  resubmits automatically with exponential backoff on quick preemptions
  (``STOPPED``) until ``experiment_ledger.jsonl`` reaches a terminal verdict,
  then syncs the finished experiment back to local ``experiments/``.

Subcommands:
    stage     Build (and optionally upload via cheap CPU sync instance) compact zstd bundle
    precheck  Read-only platform admission check for a low_priority job
    submit    Precheck, persist idempotency key, and submit a low_priority job
    status    Query operation or job status
    logs      Fetch ordered platform logs for a job
    cancel    Idempotently cancel an autotrade-* job
    supervise Unattended submit/wait/preemption-resubmit/sync loop
    sync      Pull a finished experiment from /personal_fast_storage via CPU sync instance
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parents[2]


def _with_project_src() -> None:
    src = str(REPO_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def _read_json_object(path: Path, *, missing_ok: bool = False) -> dict[str, Any]:
    if missing_ok and not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object in {path}")
    return data

GIB = 1024**3
RESOURCE_ZONE = "5"
OFFERINGS: dict[int, str] = {
    1: "4t1wljq0txvl12f0s4h9r5hg9",  # A100-80GB-1
    2: "5u5uztodd6f42r1jxrdh9lq87",  # A100-80GB-2
    4: "23s9s8ldwynshb07y427vvmw3",  # A100-80GB-4
}
DEFAULT_IMAGE = (
    "vemlp-cn-beijing.cr.volces.com/preset-images/"
    "pytorch:2.9.1-cu13.0.3-py3.12-ubuntu24.04"
)
# Cheap Zone 5 CPU dev machine (C3A 8vCPU/16GB, 0.1 card-hour/h vs 1.0 for A100).
DEFAULT_SYNC_INSTANCE = "ft9swp9ac7m2alpe6tnuzkir2"
COMPUTE_TOOLS = "~/compute/zgca-zenith"
COMPUTE_BIN = "~/compute/bin/compute"

REMOTE_STORAGE = "/personal_fast_storage"
REMOTE_ROOT = f"{REMOTE_STORAGE}/auto-trade"
REMOTE_VENV = f"{REMOTE_STORAGE}/envs/quant"
REMOTE_PY312_VENV = f"{REMOTE_STORAGE}/envs/py312_venv"
POD_PYPI_MIRROR = "https://mirrors.aliyun.com/pypi/simple/"
POD_REQUIRED_PACKAGES: tuple[str, ...] = (
    "pandas",
    "pyarrow",
    "duckdb",
    "scipy",
    "httpx",
    "pydantic",
    "scikit-learn",
    "lightgbm",
    "joblib",
    "safetensors",
)
REMOTE_EXPERIMENTS = f"{REMOTE_ROOT}/experiments"
REMOTE_WORK_ROOT = f"{REMOTE_ROOT}/.runtime/sandboxes"
REMOTE_BUNDLES = f"{REMOTE_ROOT}/.runtime/zenith_lowpri/bundles"
REMOTE_REQUESTS = f"{REMOTE_ROOT}/.runtime/zenith_lowpri/requests"
REMOTE_ENV_FILE = f"{REMOTE_ROOT}/.env"
CUDA_COMPAT_DIR = "/usr/local/cuda-13.0/compat"

STORAGE_QUOTA_BYTES = 100 * GIB
DEFAULT_QUOTA_HEADROOM_BYTES = 10 * GIB
JOB_NAME_PREFIX = "autotrade-"

STATE_DIR = Path(".runtime") / "zgca"
LEDGER_PATH = STATE_DIR / "lowpri_ledger.jsonl"
INCOMING_DIR = STATE_DIR / "incoming"

IDEMPOTENCY_KEY_RE = re.compile(r"^[A-Za-z0-9._:-]{8,128}$")
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
ALLOWED_RELAY_ENV_KEYS = frozenset(
    {"LIGHTING_API_KEY", "LIGHTING_API_KEY_ALT", "LIGHTING_BASE_URL"}
)
FORBIDDEN_PAYLOAD_KEYS = frozenset(
    {
        "project_id",
        "mount_personal",
        "mount_public",
        "mount_project",
        "storage_mode",
        "envs",
    }
)
_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?:^|[\s'\"])(?:LIGHTING_API_KEY(?:_ALT)?|TUSHARE_TOKEN(?:_TMP)?|VLLM_API_KEY|DEEPSEEK_API_KEY|MIMO_API_KEY|HF_TOKEN)\s*=",
    re.IGNORECASE,
)

# Preemption & supervisor constants.
ACTIVE_JOB_STATUSES = frozenset({"PENDING", "PROVISIONING", "RUNNING", "RECOVERING", "RESTARTING"})
PREEMPTED_STATUSES = frozenset({"STOPPED", "PREEMPTED", "KILLED", "TERMINATED"})
TRANSIENT_GET_MARKERS: tuple[str, ...] = (
    "failed (124)",
    "exit 124",
    "did not answer",
    "timed out",
    "timeout",
    "connection reset",
    "connection refused",
    "temporarily unavailable",
    "502",
    "503",
    "504",
)
STATUS_POLL_MAX_RETRIES = 5
STATUS_POLL_BASE_BACKOFF_SECONDS = 30
STATUS_POLL_MAX_BACKOFF_SECONDS = 300
PENDING_OP_STATES = frozenset({"CLAIMED", "RUNNING", "PENDING"})
QUICK_STOP_THRESHOLD_SECONDS = 600
QUICK_STOP_BACKOFF_SCHEDULE = (600, 1200, 2400, 3600)
PRESERVE_RSYNC = ("-a", "--no-owner", "--no-group")

SupervisorActionKind = Literal["done", "resubmit", "abort"]


class LowPriError(RuntimeError):
    """Explicit operational failure in Zenith low-priority job management."""


class PrecheckRefused(LowPriError):
    """Zenith precheck refused the low-priority job request."""


@dataclass(frozen=True)
class SupervisorDecision:
    action: SupervisorActionKind
    wait_seconds: int
    next_quick_stop_streak: int
    next_failure_streak: int
    reason: str


def _say(message: str) -> None:
    print(f"{datetime.now(tz=UTC):%H:%M:%S}Z {message}", flush=True)


def validate_idempotency_key(key: str) -> str:
    if not isinstance(key, str) or not IDEMPOTENCY_KEY_RE.fullmatch(key):
        raise ValueError(
            f"invalid ZENITH_IDEMPOTENCY_KEY {key!r}: must match {IDEMPOTENCY_KEY_RE.pattern}"
        )
    return key


def make_idempotency_key(prefix: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._:-]+", "-", prefix).strip("-") or "job"
    suffix = secrets.token_hex(6)
    max_head = 128 - len(suffix) - 1
    key = f"{cleaned[:max_head]}-{suffix}"
    return validate_idempotency_key(key)


def filter_relay_env_bytes(env_text: str) -> bytes:
    """Keep ONLY LightingTheWord relay settings; strip TuShare, local vLLM, and all other secrets."""

    kept: list[str] = []
    for raw_line in env_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        if key in ALLOWED_RELAY_ENV_KEYS and value.strip():
            kept.append(f"{key}={value.strip()}\n")
    return "".join(kept).encode("utf-8")


def build_pod_entrypoint(
    *,
    experiment_id: str,
    remote_request_path: str | None,
    remote_pit_bundle: str | None,
    remote_root: str = REMOTE_ROOT,
    remote_venv: str = REMOTE_VENV,
    remote_py312_venv: str = REMOTE_PY312_VENV,
    pypi_mirror: str = POD_PYPI_MIRROR,
    required_packages: Sequence[str] = POD_REQUIRED_PACKAGES,
    remote_experiments: str = REMOTE_EXPERIMENTS,
    remote_work_root: str = REMOTE_WORK_ROOT,
    remote_env_file: str = REMOTE_ENV_FILE,
    allow_no_pretrained: bool = True,
) -> str:
    """Build the bash entrypoint executed inside a Zenith Zone 5 low_priority pod.

    Sources the ``0600`` ``.env`` file from ``/personal_fast_storage``, exports
    ``LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat`` (plus tool libs), and
    bootstraps a cached ``python3 -m venv --system-site-packages`` overlay on
    ``/personal_fast_storage`` via the Aliyun PyPI mirror (preserving native
    preset PyTorch + CUDA 13 on A100) without ever embedding secrets in the
    entrypoint string.
    """

    if not SAFE_ID_RE.fullmatch(experiment_id):
        raise ValueError(f"unsafe experiment_id: {experiment_id!r}")
    py_exe = f"{remote_py312_venv}/bin/python"
    py_cmd: list[str] = [
        py_exe,
        "-u",
        f"{remote_root}/scripts/experiments/run_zenith_session.py",
        "--repo-root",
        remote_root,
        "--experiments-root",
        remote_experiments,
        "--work-root",
        remote_work_root,
        "--experiment-id",
        experiment_id,
    ]
    if remote_request_path:
        py_cmd.extend(["--request", remote_request_path])
    if remote_pit_bundle:
        py_cmd.extend(["--pit-seed-dir", remote_pit_bundle])
    if allow_no_pretrained:
        py_cmd.append("--allow-no-pretrained")

    ready_marker = f"{remote_py312_venv}/.ready_v2"
    pkgs = " ".join(shlex.quote(pkg) for pkg in required_packages)
    script = (
        "set -euo pipefail; "
        f"set -a; [ -f {shlex.quote(remote_env_file)} ] && . {shlex.quote(remote_env_file)}; set +a; "
        f"export LD_LIBRARY_PATH={shlex.quote(CUDA_COMPAT_DIR)}:{shlex.quote(remote_venv + '/lib')}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}; "
        f"export PATH={shlex.quote(remote_py312_venv + '/bin')}:{shlex.quote(remote_venv + '/bin')}:$PATH; "
        f"if [ ! -f {shlex.quote(ready_marker)} ]; then "
        f"python3 -m venv --system-site-packages {shlex.quote(remote_py312_venv)}; "
        f"{shlex.quote(remote_py312_venv + '/bin/pip')} install -q --no-cache-dir -i {shlex.quote(pypi_mirror)} {pkgs}; "
        f"touch {shlex.quote(ready_marker)}; "
        "fi; "
        f"cd {shlex.quote(remote_root)}; "
        f"exec {shlex.join(py_cmd)}"
    )
    return f"bash -lc {shlex.quote(script)}"


def build_job_payload(
    *,
    job_name: str,
    entrypoint: str,
    image_id: str = DEFAULT_IMAGE,
    resource_zone: str = RESOURCE_ZONE,
    replicas: int = 1,
) -> dict[str, object]:
    """Construct and validate a Zenith free ``low_priority`` training job payload."""

    payload: dict[str, object] = {
        "name": job_name,
        "entrypoint": entrypoint,
        "resource_zone": resource_zone,
        "image_id": image_id,
        "execution_class": "low_priority",
        "replicas": replicas,
    }
    validate_job_payload(payload)
    return payload


def validate_job_payload(payload: Mapping[str, object]) -> None:
    """Enforce Zenith low-priority billing, API compatibility, and secret-hygiene invariants."""

    forbidden_present = sorted(FORBIDDEN_PAYLOAD_KEYS.intersection(payload.keys()))
    if forbidden_present:
        raise ValueError(
            f"job payload contains forbidden Zenith keys: {', '.join(forbidden_present)}"
        )
    if payload.get("execution_class") != "low_priority":
        raise ValueError(
            f"execution_class must be 'low_priority' for free jobs, got {payload.get('execution_class')!r}"
        )
    name = payload.get("name")
    if not isinstance(name, str) or not name.startswith(JOB_NAME_PREFIX) or len(name) > 128:
        raise ValueError(
            f"job name must start with {JOB_NAME_PREFIX!r} and be <= 128 chars, got {name!r}"
        )
    entrypoint = payload.get("entrypoint")
    if not isinstance(entrypoint, str) or not entrypoint.strip():
        raise ValueError("entrypoint must be a non-empty string")
    if _SECRET_ASSIGNMENT_RE.search(entrypoint):
        raise ValueError("entrypoint must never contain inline API key or token assignments")
    if payload.get("replicas") != 1:
        raise ValueError(f"replicas must be 1, got {payload.get('replicas')!r}")


class LowPriLedger:
    """Append-only ``fsync``ed local ledger recording idempotency keys before every mutating POST."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def append(self, event: Mapping[str, object]) -> dict[str, object]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {"time": int(time.time()), **dict(event)}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return record

    def events(self) -> list[dict[str, object]]:
        if not self.path.is_file():
            return []
        rows: list[dict[str, object]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
        return rows

    def pending_submission(self, experiment_id: str) -> dict[str, object] | None:
        """Return the latest submission for ``experiment_id`` that was recorded before POST
        but has not yet recorded a receipt, so retries reuse the exact same idempotency key."""

        pending: dict[str, dict[str, object]] = {}
        for row in self.events():
            kind = row.get("event")
            key = str(row.get("key") or "")
            if kind == "submit" and row.get("experiment_id") == experiment_id and key:
                pending[key] = row
            elif kind == "receipt" and key in pending:
                pending.pop(key, None)
        return list(pending.values())[-1] if pending else None

    def is_cancelled(self, job_id: str) -> bool:
        return any(
            row.get("event") == "cancel" and row.get("job_id") == job_id
            for row in self.events()
        )

    def latest_for_experiment(self, experiment_id: str) -> dict[str, object] | None:
        latest: dict[str, object] | None = None
        for row in self.events():
            if row.get("experiment_id") == experiment_id:
                latest = row
        return latest


def quick_stop_backoff_seconds(quick_stop_streak: int) -> int:
    """Exponential backoff (10m -> 20m -> 40m -> 60m cap) after consecutive quick preemptions."""

    if quick_stop_streak <= 0:
        return 0
    index = min(quick_stop_streak - 1, len(QUICK_STOP_BACKOFF_SCHEDULE) - 1)
    return QUICK_STOP_BACKOFF_SCHEDULE[index]


def is_experiment_terminal(experiment_dir: Path) -> bool:
    """Return True iff ``ledgers/experiment_ledger.jsonl`` under ``experiment_dir`` records a terminal verdict."""

    ledger_path = Path(experiment_dir) / "ledgers" / "experiment_ledger.jsonl"
    if not ledger_path.is_file():
        return False
    _with_project_src()
    from autotrade.pipelines.ledger import ExperimentLedger, experiment_verdict

    return experiment_verdict(ExperimentLedger(ledger_path).read()) is not None


def decide_next_action(
    *,
    job_status: str,
    run_duration_seconds: float,
    experiment_terminal: bool,
    locally_cancelled: bool,
    quick_stop_streak: int,
    failure_streak: int,
    max_failures: int = 3,
    quick_stop_threshold_seconds: int = QUICK_STOP_THRESHOLD_SECONDS,
) -> SupervisorDecision:
    """Pure preemption-resubmit state machine transition for one ended Zenith job."""

    status = job_status.strip().upper()
    if locally_cancelled or status == "CANCELLED":
        return SupervisorDecision(
            action="abort",
            wait_seconds=0,
            next_quick_stop_streak=0,
            next_failure_streak=failure_streak,
            reason=f"job ended {status} (cancelled); not resubmitting",
        )
    if status == "SUCCEEDED":
        if experiment_terminal:
            return SupervisorDecision(
                action="done",
                wait_seconds=0,
                next_quick_stop_streak=0,
                next_failure_streak=0,
                reason="job succeeded and experiment ledger has a terminal verdict",
            )
        return SupervisorDecision(
            action="resubmit",
            wait_seconds=0,
            next_quick_stop_streak=0,
            next_failure_streak=0,
            reason="job exited 0 before terminal verdict; resubmitting to continue",
        )
    if status in PREEMPTED_STATUSES:
        if run_duration_seconds < quick_stop_threshold_seconds:
            streak = quick_stop_streak + 1
            wait = quick_stop_backoff_seconds(streak)
            return SupervisorDecision(
                action="resubmit",
                wait_seconds=wait,
                next_quick_stop_streak=streak,
                next_failure_streak=0,
                reason=f"quick preemption ({status} after {run_duration_seconds:.0f}s); backing off {wait}s",
            )
        return SupervisorDecision(
            action="resubmit",
            wait_seconds=0,
            next_quick_stop_streak=0,
            next_failure_streak=0,
            reason=f"preempted ({status} after {run_duration_seconds:.0f}s); resubmitting immediately",
        )
    if status == "FAILED":
        failures = failure_streak + 1
        if failures >= max_failures:
            return SupervisorDecision(
                action="abort",
                wait_seconds=0,
                next_quick_stop_streak=quick_stop_streak,
                next_failure_streak=failures,
                reason=f"worker failed {failures}/{max_failures} consecutive times; stopping supervisor",
            )
        wait = quick_stop_backoff_seconds(failures)
        return SupervisorDecision(
            action="resubmit",
            wait_seconds=wait,
            next_quick_stop_streak=0,
            next_failure_streak=failures,
            reason=f"worker failure {failures}/{max_failures}; backing off {wait}s before retry",
        )
    return SupervisorDecision(
        action="abort",
        wait_seconds=0,
        next_quick_stop_streak=quick_stop_streak,
        next_failure_streak=failure_streak,
        reason=f"unrecognized terminal job status {status!r}; leaving for operator review",
    )


def check_storage_quota(
    *,
    used_bytes: int,
    added_bytes: int,
    quota_bytes: int = STORAGE_QUOTA_BYTES,
    headroom_bytes: int = DEFAULT_QUOTA_HEADROOM_BYTES,
) -> int:
    """Verify ``used_bytes + added_bytes + headroom_bytes <= quota_bytes``; return free bytes after."""

    remaining_after = quota_bytes - used_bytes - added_bytes
    if remaining_after < headroom_bytes:
        raise LowPriError(
            f"/personal_fast_storage quota exceeded: used {used_bytes / GIB:.2f} GiB + "
            f"bundle {added_bytes / GIB:.2f} GiB leaves {remaining_after / GIB:.2f} GiB "
            f"below {headroom_bytes / GIB:.2f} GiB headroom (quota {quota_bytes / GIB:.0f} GiB)"
        )
    return remaining_after


def _sed_escape(literal: str) -> str:
    return re.sub(r"([\\/.*^$\[\]|&])", r"\\\1", literal)


def build_stage_bundle(
    *,
    repo_root: Path,
    seed_dir: Path,
    output_archive: Path,
    include_release: bool = True,
) -> dict[str, object]:
    """Create a compact ``.tar.zst`` (or ``.tar.gz`` if ``zstd`` unavailable) bundle
    carrying the selected PIT view seed (and optionally its slimmed research release)."""

    seed_path = seed_dir.resolve(strict=True)
    if (seed_path / "prebuild_unfinished.json").exists():
        raise LowPriError(f"seed {seed_path} has an unfinished prebuild")
    provider = _read_json_object(seed_path / "provider.json")
    generation_id = str(provider.get("generation_id") or "")
    if not SAFE_ID_RE.fullmatch(generation_id):
        raise LowPriError(f"seed {seed_path}/provider.json has no valid generation_id")

    excluded_datasets: set[str] = set()
    release_dir: Path | None = None
    if include_release:
        _with_project_src()
        from autotrade.environment.data.contracts import (
            INTRADAY_BARS_DATASETS,
            SELECTABLE_DATASETS,
        )
        from autotrade.environment.data.intraday_flow import MINUTE_DATASET
        from autotrade.environment.data.snapshot_config import SnapshotConfig
        from autotrade.pipelines.pit_backend import required_release_raw_datasets

        cfg = provider["snapshot_config"]
        ds = cfg["datasets"]
        snap_cfg = SnapshotConfig(
            fundamental_datasets=tuple(ds["fundamentals"]),
            events_datasets=tuple(ds["events"]),
            macro_datasets=tuple(ds["macro"]),
            text_datasets=tuple(ds["text"]),
            include_intraday=bool(cfg["include_intraday"]),
        )
        required = set(required_release_raw_datasets(snap_cfg))
        candidates = (*SELECTABLE_DATASETS["text"], MINUTE_DATASET, *INTRADAY_BARS_DATASETS)
        excluded_datasets = {name for name in candidates if name not in required}
        release_dir = repo_root / "data" / "research_releases" / generation_id
        if not (release_dir / "manifest.json").is_file():
            raise LowPriError(f"research release {generation_id} is not published at {release_dir}")

    output_archive.parent.mkdir(parents=True, exist_ok=True)
    part = output_archive.with_name(output_archive.name + ".part")
    if part.exists():
        part.unlink()

    use_zstd = output_archive.name.endswith(".tar.zst")
    if use_zstd:
        zstd = shutil.which("zstd")
        tar = shutil.which("tar")
        if zstd is None or tar is None:
            raise LowPriError("building a .tar.zst bundle requires both 'zstd' and 'tar' on PATH")
        cmd = [
            tar,
            f"--use-compress-program={zstd} -T0 -3",
            "-cf",
            str(part),
        ]
        for skipped in sorted(excluded_datasets):
            cmd.extend(["--exclude", f"{generation_id}/raw/{skipped}"])
        cmd.extend(
            [
                "--transform",
                f"s|^{_sed_escape(seed_path.name)}|seed|",
            ]
        )
        if release_dir is not None:
            cmd.extend(
                [
                    "--transform",
                    f"s|^{_sed_escape(generation_id)}|data/research_releases/{generation_id}|",
                ]
            )
        cmd.extend(["-C", str(seed_path.parent), seed_path.name])
        if release_dir is not None:
            cmd.extend(["-C", str(release_dir.parent), generation_id])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            part.unlink(missing_ok=True)
            raise LowPriError(f"bundle creation failed: {proc.stderr.strip()}")
    else:
        mode = "w:gz" if output_archive.name.endswith((".tar.gz", ".tgz")) else "w"
        with tarfile.open(part, mode) as tf:
            tf.add(seed_path, arcname="seed")
            if release_dir is not None:
                def _filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
                    parts = Path(info.name).parts
                    if (
                        len(parts) >= 5
                        and parts[0] == "data"
                        and parts[1] == "research_releases"
                        and parts[3] == "raw"
                        and parts[4] in excluded_datasets
                    ):
                        return None
                    return info

                tf.add(
                    release_dir,
                    arcname=f"data/research_releases/{generation_id}",
                    filter=_filter,
                )

    part.replace(output_archive)
    return {
        "archive": str(output_archive),
        "bytes": output_archive.stat().st_size,
        "generation_id": generation_id,
        "excluded_release_datasets": sorted(excluded_datasets),
    }


@dataclass
class ZenithLowPriClient:
    """Thin wrapper over ``~/compute/zgca-zenith`` and ``compute wait zenith``."""

    repo_root: Path
    tools_dir: Path
    compute_bin: Path
    ledger: LowPriLedger
    sync_instance: str = DEFAULT_SYNC_INSTANCE
    api_fn: Callable[[str, str, Mapping[str, object] | None, str | None], dict[str, Any]] | None = None
    wait_fn: Callable[[str, int], int] | None = None
    sleep_fn: Callable[[float], None] = time.sleep

    def api(
        self,
        method: str,
        path: str,
        body: Mapping[str, object] | None = None,
        *,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        if self.api_fn is not None:
            return self.api_fn(method, path, body, idempotency_key)
        zenith_exe = self.tools_dir / "zenith"
        if not os.access(zenith_exe, os.X_OK):
            raise LowPriError(f"Zenith CLI not executable at {zenith_exe}")
        env = dict(os.environ)
        if idempotency_key is not None:
            env["ZENITH_IDEMPOTENCY_KEY"] = validate_idempotency_key(idempotency_key)
        payload = json.dumps(body, ensure_ascii=False) if body is not None else ""
        proc = subprocess.run(
            [str(zenith_exe), method, path],
            input=payload,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            raise LowPriError(
                f"zenith {method} {path} failed ({proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        return json.loads(proc.stdout)

    def wait_job(self, job_id: str, *, interval: int = 60) -> int:
        if self.wait_fn is not None:
            return self.wait_fn(job_id, interval)
        exe = str(self.compute_bin) if os.access(self.compute_bin, os.X_OK) else "compute"
        proc = subprocess.run(
            [exe, "wait", "zenith", "--id", job_id, "--interval", str(interval)],
            check=False,
        )
        return proc.returncode

    def _dev_call(
        self, tool: str, *args: str, data: bytes | None = None, capture: bool = False
    ) -> subprocess.CompletedProcess[bytes]:
        exe = self.tools_dir / tool
        if not os.access(exe, os.X_OK):
            raise LowPriError(f"{exe} is not executable")
        env = {**os.environ, "ZGCA_INSTANCE": self.sync_instance}
        return subprocess.run(
            [str(exe), *args],
            input=data,
            stdin=subprocess.DEVNULL if data is None else None,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.PIPE if capture else None,
            env=env,
            check=False,
        )

    def _with_sync_instance(self, manage: bool, fn: Callable[[], Any]) -> Any:
        started_here = False
        if manage:
            state = self._dev_call("instance", "state", self.sync_instance, capture=True)
            current = (state.stdout or b"").decode("utf-8", errors="replace").strip()
            if current != "RUNNING":
                _say(f"starting cheap CPU sync instance {self.sync_instance} (0.1 ch/h)")
                up = self._dev_call("instance", "start", self.sync_instance)
                if up.returncode != 0:
                    raise LowPriError(f"failed to start sync instance {self.sync_instance}")
                started_here = True
        try:
            return fn()
        finally:
            if started_here:
                _say(f"stopping CPU sync instance {self.sync_instance}")
                self._dev_call("instance", "stop", self.sync_instance)

    def precheck(self, *, gpus: int, payload: Mapping[str, object]) -> dict[str, Any]:
        validate_job_payload(payload)
        offering = _offering_for_gpus(gpus)
        return self.api("POST", f"/pt/api/compute-offerings/{offering}/jobs/precheck", payload)

    def submit(
        self,
        *,
        experiment_id: str,
        gpus: int,
        payload: Mapping[str, object],
        skip_precheck: bool = False,
    ) -> dict[str, Any]:
        validate_job_payload(payload)
        offering = _offering_for_gpus(gpus)
        if not skip_precheck:
            check = self.precheck(gpus=gpus, payload=payload)
            if check.get("decision") != "allowed" and check.get("status") != "allowed":
                raise PrecheckRefused(
                    f"Zenith precheck refused {payload['name']}: {json.dumps(check, ensure_ascii=False)}"
                )
        pending = self.ledger.pending_submission(experiment_id)
        if pending is not None and pending.get("payload") == dict(payload):
            key = validate_idempotency_key(str(pending["key"]))
            _say(f"reusing persisted idempotency key {key} after interrupted submit")
        else:
            key = make_idempotency_key(f"{payload['name']}")
            # Persist BEFORE POST so lost network responses never create a duplicate job.
            self.ledger.append(
                {
                    "event": "submit",
                    "experiment_id": experiment_id,
                    "key": key,
                    "offering": offering,
                    "payload": dict(payload),
                }
            )
        receipt = self.api(
            "POST",
            f"/pt/api/compute-offerings/{offering}/jobs",
            payload,
            idempotency_key=key,
        )
        op_id = str(receipt.get("operation_id") or receipt.get("id") or "")
        self.ledger.append(
            {
                "event": "receipt",
                "experiment_id": experiment_id,
                "key": key,
                "operation_id": op_id,
                "job_id": receipt.get("job_id") or receipt.get("platform_job_id"),
            }
        )
        return {"key": key, "operation_id": op_id, "receipt": receipt}

    def job_status(self, *, job_id: str | None = None, op_id: str | None = None) -> dict[str, Any]:
        if job_id:
            raw = self.api("GET", f"/pt/api/ai/jobs/by-id/{job_id}")
            return raw["job"] if isinstance(raw.get("job"), dict) else raw
        if op_id:
            raw = self.api("GET", f"/pt/api/operations/{op_id}")
            return raw["operation"] if isinstance(raw.get("operation"), dict) else raw
        return self.api("GET", "/pt/api/ai/jobs?page=1&page_size=50")

    def job_logs(self, job_id: str) -> list[str]:
        data = self.api("GET", f"/pt/api/ai/jobs/by-id/{job_id}/logs")
        entries = data.get("logs") or data.get("lines") or []
        if isinstance(entries, list) and entries and isinstance(entries[0], Mapping):
            ordered = sorted(entries, key=lambda row: row.get("sequence", row.get("seq", 0)))
            return [
                str(row.get("body", row.get("content", row.get("message", ""))))
                for row in ordered
            ]
        return [str(line) for line in entries]

    def cancel(self, *, job_id: str, job_name: str | None = None) -> dict[str, Any]:
        info = self.job_status(job_id=job_id) if job_name is None else {"name": job_name}
        resolved_name = str(info.get("name") or "")
        if not resolved_name.startswith(JOB_NAME_PREFIX):
            raise LowPriError(
                f"refusing to cancel non-autotrade job {job_id!r} (name={resolved_name!r})"
            )
        key = make_idempotency_key(f"cancel-{job_id}")
        self.ledger.append({"event": "cancel", "job_id": job_id, "key": key, "name": resolved_name})
        return self.api(
            "POST",
            f"/pt/api/ai/jobs/by-id/{job_id}/cancel",
            {},
            idempotency_key=key,
        )

    def _poll_status_with_retry(
        self,
        *,
        job_id: str | None = None,
        op_id: str | None = None,
        max_retries: int = STATUS_POLL_MAX_RETRIES,
        base_backoff: int = STATUS_POLL_BASE_BACKOFF_SECONDS,
    ) -> dict[str, Any]:
        """Poll read-only Zenith status with exponential backoff on transient GET timeouts."""

        target = f"job {job_id}" if job_id else f"operation {op_id}"
        for attempt in range(max_retries + 1):
            try:
                return self.job_status(job_id=job_id, op_id=op_id)
            except LowPriError as exc:
                if attempt >= max_retries or not _is_transient_get_error(exc):
                    raise
                delay = min(base_backoff * (2**attempt), STATUS_POLL_MAX_BACKOFF_SECONDS)
                _say(
                    f"transient status poll error for {target} "
                    f"(retry {attempt + 1}/{max_retries} in {delay}s): {exc}"
                )
                self.sleep_fn(delay)
        raise AssertionError("unreachable")

    def _resolve_operation_job_id(
        self, op_id: str, *, poll_interval: int = 30
    ) -> tuple[str | None, dict[str, Any]]:
        """Poll a creation operation until Zenith creates the underlying job (or fails)."""

        while True:
            op = self._poll_status_with_retry(op_id=op_id)
            state = str(op.get("state") or op.get("status") or "").upper()
            job_id = (
                op.get("platform_job_id")
                or (op.get("result") or {}).get("id")
                or (op.get("result") or {}).get("platform_job_id")
            )
            if not job_id and state == "SUCCEEDED" and op.get("job_id"):
                # Zenith's live /operations/<id> returns the vendor job_id (t-...) alongside
                # operation_id, while /by-id/<id> and `compute wait zenith --id` take the
                # internal platform ID (operation_id).
                job_id = op.get("operation_id") or op_id
            elif not job_id:
                job_id = op.get("job_id")
            if job_id:
                return str(job_id), op
            if state not in PENDING_OP_STATES:
                return None, op
            reason = op.get("queue_reason") or op.get("submission_state") or state
            _say(f"operation {op_id} queued ({reason}); checking again in {poll_interval}s")
            self.sleep_fn(poll_interval)

    def sync_experiment(
        self,
        experiment_id: str,
        *,
        manage_sync_instance: bool = True,
    ) -> Path:
        """Pull ``/personal_fast_storage/auto-trade/experiments/<experiment_id>`` back
        into local ``experiments/<experiment_id>`` via the cheap CPU sync instance."""

        if not SAFE_ID_RE.fullmatch(experiment_id):
            raise ValueError(f"unsafe experiment_id: {experiment_id!r}")
        local_dest = self.repo_root / "experiments" / experiment_id
        if local_dest.exists():
            params = _read_json_object(local_dest / "hitl" / "params.json", missing_ok=True)
            configured_root = str(params.get("experiments_root") or "")
            if not configured_root.startswith(REMOTE_STORAGE):
                raise LowPriError(
                    f"refusing to overwrite local-origin experiment at {local_dest}"
                )

        def _do_sync() -> Path:
            remote_src = f"dev:{REMOTE_EXPERIMENTS}/{experiment_id}/"
            if local_dest.exists():
                target = local_dest
            else:
                incoming = self.repo_root / INCOMING_DIR / experiment_id
                incoming.parent.mkdir(parents=True, exist_ok=True)
                target = incoming
            completed = self._dev_call(
                "dev",
                "copy",
                *PRESERVE_RSYNC,
                "--exclude",
                "pit_views/",
                remote_src,
                f"{target}/",
            )
            if completed.returncode != 0:
                raise LowPriError(
                    f"dev copy failed for {experiment_id} (exit {completed.returncode})"
                )
            if target != local_dest:
                local_dest.parent.mkdir(parents=True, exist_ok=True)
                target.replace(local_dest)
            return local_dest

        return self._with_sync_instance(manage_sync_instance, _do_sync)

    def upload_stage(
        self,
        *,
        archive_path: Path,
        request_file: Path | None,
        manage_sync_instance: bool = True,
        headroom_bytes: int = DEFAULT_QUOTA_HEADROOM_BYTES,
    ) -> dict[str, object]:
        """Measure ``/personal_fast_storage`` quota, upload tracked code + relay-only
        ``.env`` + compact PIT bundle (+ optional request JSON) via CPU sync instance."""

        env_file = self.repo_root / ".env"
        if not env_file.is_file():
            raise LowPriError(f"missing {env_file}: LightingTheWord relay keys are required")
        relay_env = filter_relay_env_bytes(env_file.read_text(encoding="utf-8"))
        if not relay_env:
            raise LowPriError(
                f"{env_file} sets none of {', '.join(sorted(ALLOWED_RELAY_ENV_KEYS))}"
            )
        bundle_bytes = archive_path.stat().st_size

        def _do_upload() -> dict[str, object]:
            du_proc = self._dev_call(
                "dev",
                "bash",
                "-lc",
                f"timeout 300 du -sxB1 {shlex.quote(REMOTE_STORAGE)} | awk '{{print $1}}'",
                capture=True,
            )
            if du_proc.returncode != 0:
                raise LowPriError(
                    f"failed to measure {REMOTE_STORAGE} usage: "
                    + (du_proc.stderr or b"").decode("utf-8", errors="replace").strip()
                )
            used_bytes = int((du_proc.stdout or b"").decode("utf-8").strip().splitlines()[-1])
            free_after = check_storage_quota(
                used_bytes=used_bytes,
                added_bytes=bundle_bytes,
                headroom_bytes=headroom_bytes,
            )
            prep = self._dev_call(
                "dev",
                "bash",
                "-lc",
                f"mkdir -p {shlex.quote(REMOTE_BUNDLES)} {shlex.quote(REMOTE_REQUESTS)} "
                f"{shlex.quote(REMOTE_EXPERIMENTS)} {shlex.quote(REMOTE_WORK_ROOT)}",
            )
            if prep.returncode != 0:
                raise LowPriError("failed to prepare remote directories")

            # Sync tracked code files (lightweight ~5 MB) so the pod runs the exact checkout.
            listed = subprocess.run(
                ["git", "ls-files", "-z"],
                cwd=self.repo_root,
                capture_output=True,
                check=False,
            )
            if listed.returncode != 0 or not listed.stdout:
                raise LowPriError("git ls-files failed while staging tracked code")
            tracked_list = self.repo_root / STATE_DIR / "lowpri_tracked.txt"
            tracked_list.parent.mkdir(parents=True, exist_ok=True)
            tracked_list.write_bytes(listed.stdout)
            cp_code = self._dev_call(
                "dev",
                "copy",
                *PRESERVE_RSYNC,
                f"--files-from={tracked_list}",
                "--from0",
                f"{self.repo_root}/",
                f"dev:{REMOTE_ROOT}/",
            )
            if cp_code.returncode != 0:
                raise LowPriError("failed to sync tracked code to remote root")

            # Sync relay-only .env (0600, atomic via dev put).
            put = self._dev_call("dev", "put", REMOTE_ENV_FILE, data=relay_env)
            if put.returncode != 0:
                raise LowPriError(f"failed to upload relay-only .env to {REMOTE_ENV_FILE}")

            # Sync compact PIT bundle.
            remote_bundle = f"{REMOTE_BUNDLES}/{archive_path.name}"
            cp_bundle = self._dev_call(
                "dev", "copy", *PRESERVE_RSYNC, str(archive_path), f"dev:{remote_bundle}"
            )
            if cp_bundle.returncode != 0:
                raise LowPriError(f"failed to upload bundle {archive_path.name}")

            remote_req: str | None = None
            if request_file is not None:
                remote_req = f"{REMOTE_REQUESTS}/{request_file.name}"
                cp_req = self._dev_call(
                    "dev", "copy", *PRESERVE_RSYNC, str(request_file), f"dev:{remote_req}"
                )
                if cp_req.returncode != 0:
                    raise LowPriError(f"failed to upload request {request_file.name}")

            return {
                "used_bytes_before": used_bytes,
                "bundle_bytes": bundle_bytes,
                "free_bytes_after": free_after,
                "remote_bundle": remote_bundle,
                "remote_request": remote_req,
                "remote_env": REMOTE_ENV_FILE,
            }

        return self._with_sync_instance(manage_sync_instance, _do_upload)

    def supervise(
        self,
        *,
        experiment_id: str,
        gpus: int,
        payload: Mapping[str, object],
        interval: int = 60,
        max_failures: int = 3,
        max_resubmits: int = 100,
        sync_on_finish: bool = True,
        manage_sync_instance: bool = True,
        check_terminal_fn: Callable[[str], bool] | None = None,
        sync_fn: Callable[[str], Path] | None = None,
    ) -> dict[str, object]:
        """Submit, block via ``compute wait zenith``, and automatically resubmit across
        ``low_priority`` preemptions until ``experiment_ledger.jsonl`` records a terminal verdict."""

        quick_stop_streak = 0
        failure_streak = 0
        attempts = 0
        last_job_id: str | None = None

        while attempts <= max_resubmits:
            attempts += 1
            submitted = self.submit(experiment_id=experiment_id, gpus=gpus, payload=payload)
            op_id = submitted["operation_id"]
            job_id, op_info = self._resolve_operation_job_id(op_id, poll_interval=min(interval, 30))
            if job_id is None:
                status = str(op_info.get("state") or op_info.get("status") or "FAILED").upper()
                http_status = int(op_info.get("http_status") or 0)
                if http_status >= 500:
                    decision = decide_next_action(
                        job_status="STOPPED",
                        run_duration_seconds=0.0,
                        experiment_terminal=False,
                        locally_cancelled=False,
                        quick_stop_streak=quick_stop_streak,
                        failure_streak=failure_streak,
                        max_failures=max_failures,
                    )
                else:
                    return {
                        "status": "aborted",
                        "reason": f"creation operation {op_id} ended {status} (http={http_status})",
                        "attempts": attempts,
                    }
            else:
                last_job_id = job_id
                while True:
                    _say(f"waiting on Zenith job {job_id} (attempt {attempts}, interval={interval}s)")
                    self.wait_job(job_id, interval=interval)
                    info = self._poll_status_with_retry(job_id=job_id)
                    job_status = str(info.get("status") or "UNKNOWN").upper()
                    if job_status not in ACTIVE_JOB_STATUSES:
                        break
                    _say(f"job {job_id} is still {job_status} after wait returned; continuing to wait")
                    self.sleep_fn(interval)
                duration = _job_duration_seconds(info)

                synced_path: Path | None = None
                terminal = False
                if job_status == "SUCCEEDED":
                    if sync_on_finish:
                        synced_path = (
                            sync_fn(experiment_id)
                            if sync_fn is not None
                            else self.sync_experiment(
                                experiment_id, manage_sync_instance=manage_sync_instance
                            )
                        )
                    terminal = (
                        check_terminal_fn(experiment_id)
                        if check_terminal_fn is not None
                        else is_experiment_terminal(
                            synced_path or (self.repo_root / "experiments" / experiment_id)
                        )
                    )

                decision = decide_next_action(
                    job_status=job_status,
                    run_duration_seconds=duration,
                    experiment_terminal=terminal,
                    locally_cancelled=self.ledger.is_cancelled(job_id),
                    quick_stop_streak=quick_stop_streak,
                    failure_streak=failure_streak,
                    max_failures=max_failures,
                )

            _say(f"supervisor decision: {decision.action} ({decision.reason})")
            if decision.action == "done":
                return {
                    "status": "completed",
                    "experiment_id": experiment_id,
                    "job_id": last_job_id,
                    "attempts": attempts,
                    "reason": decision.reason,
                }
            if decision.action == "abort":
                return {
                    "status": "aborted",
                    "experiment_id": experiment_id,
                    "job_id": last_job_id,
                    "attempts": attempts,
                    "reason": decision.reason,
                }
            quick_stop_streak = decision.next_quick_stop_streak
            failure_streak = decision.next_failure_streak
            if decision.wait_seconds > 0:
                self.sleep_fn(decision.wait_seconds)

        return {
            "status": "aborted",
            "experiment_id": experiment_id,
            "job_id": last_job_id,
            "attempts": attempts,
            "reason": f"reached max_resubmits={max_resubmits}",
        }


def _is_transient_get_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in TRANSIENT_GET_MARKERS)


def _offering_for_gpus(gpus: int) -> str:
    if gpus not in OFFERINGS:
        raise ValueError(f"--gpus must be one of {sorted(OFFERINGS)}, got {gpus!r}")
    return OFFERINGS[gpus]


def _job_duration_seconds(info: Mapping[str, object]) -> float:
    created = info.get("created_at")
    ended = info.get("ended_at") or info.get("updated_at")
    if isinstance(created, (int, float)) and isinstance(ended, (int, float)):
        # Zenith timestamps are epoch milliseconds.
        delta = float(ended - created)
        return max(0.0, delta / 1000.0 if created > 1e12 else delta)
    return 0.0


def _make_client(args: argparse.Namespace) -> ZenithLowPriClient:
    tools = Path(os.path.expanduser(os.environ.get("ZGCA_COMPUTE", COMPUTE_TOOLS)))
    compute_bin = Path(os.path.expanduser(COMPUTE_BIN))
    return ZenithLowPriClient(
        repo_root=REPO_ROOT,
        tools_dir=tools,
        compute_bin=compute_bin,
        ledger=LowPriLedger(REPO_ROOT / LEDGER_PATH),
        sync_instance=getattr(args, "sync_instance", DEFAULT_SYNC_INSTANCE),
    )


def _payload_from_args(args: argparse.Namespace) -> dict[str, object]:
    job_name = args.name or f"{JOB_NAME_PREFIX}{args.experiment_id}"
    entrypoint = build_pod_entrypoint(
        experiment_id=args.experiment_id,
        remote_request_path=args.remote_request,
        remote_pit_bundle=args.remote_bundle,
    )
    return build_job_payload(job_name=job_name, entrypoint=entrypoint, image_id=args.image)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--sync-instance",
        default=DEFAULT_SYNC_INSTANCE,
        help=f"Cheap CPU sync dev machine ID (default: {DEFAULT_SYNC_INSTANCE}).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_stage = sub.add_parser("stage", help="Build (and optionally upload) compact zstd PIT bundle.")
    p_stage.add_argument("--seed", type=Path, required=True, help="Local PIT view seed directory.")
    p_stage.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / STATE_DIR / "pit_bundle.tar.zst",
        help="Local bundle archive path.",
    )
    p_stage.add_argument("--request", type=Path, help="Optional experiment request JSON to upload.")
    p_stage.add_argument("--no-release", action="store_true", help="Exclude research_releases/ from bundle.")
    p_stage.add_argument("--upload", action="store_true", help="Upload bundle & relay .env via CPU sync instance.")
    p_stage.add_argument("--no-manage-instance", action="store_true", help="Assume sync instance is already running.")

    def _add_job_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--experiment-id", required=True, help="Target AutoResearch experiment ID.")
        p.add_argument("--name", help=f"Job display name (must start with {JOB_NAME_PREFIX!r}).")
        p.add_argument("--gpus", type=int, default=1, choices=sorted(OFFERINGS), help="A100 GPU count.")
        p.add_argument("--image", default=DEFAULT_IMAGE, help="Zenith Zone 5 registered job image ID.")
        p.add_argument("--remote-request", help="Remote path to request JSON on /personal_fast_storage.")
        p.add_argument("--remote-bundle", help="Remote path to staged PIT bundle/dir on /personal_fast_storage.")

    p_pre = sub.add_parser("precheck", help="Run read-only Zenith low_priority precheck.")
    _add_job_args(p_pre)

    p_sub = sub.add_parser("submit", help="Precheck, persist idempotency key, and submit low_priority job.")
    _add_job_args(p_sub)
    p_sub.add_argument("--skip-precheck", action="store_true")

    p_stat = sub.add_parser("status", help="Inspect Zenith job or creation operation status.")
    p_stat.add_argument("--job-id", help="Platform job ID.")
    p_stat.add_argument("--op-id", help="Creation operation ID.")

    p_logs = sub.add_parser("logs", help="Print ordered platform logs for a job.")
    p_logs.add_argument("--job-id", required=True)

    p_cancel = sub.add_parser("cancel", help="Idempotently cancel an autotrade-* job.")
    p_cancel.add_argument("--job-id", required=True)

    p_sup = sub.add_parser("supervise", help="Unattended submit/wait/preemption-resubmit/sync loop.")
    _add_job_args(p_sup)
    p_sup.add_argument("--interval", type=int, default=60, help="compute wait polling interval in seconds.")
    p_sup.add_argument("--max-failures", type=int, default=3, help="Consecutive worker failure cap.")
    p_sup.add_argument("--no-sync", action="store_true", help="Skip syncing experiment on completion.")
    p_sup.add_argument("--no-manage-instance", action="store_true")

    p_sync = sub.add_parser("sync", help="Sync a finished experiment from /personal_fast_storage.")
    p_sync.add_argument("--experiment-id", required=True)
    p_sync.add_argument("--no-manage-instance", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    client = _make_client(args)
    try:
        if args.command == "stage":
            info = build_stage_bundle(
                repo_root=REPO_ROOT,
                seed_dir=args.seed,
                output_archive=args.output,
                include_release=not args.no_release,
            )
            if args.upload:
                info["upload"] = client.upload_stage(
                    archive_path=args.output,
                    request_file=args.request,
                    manage_sync_instance=not args.no_manage_instance,
                )
            print(json.dumps(info, ensure_ascii=False, indent=2, sort_keys=True))
            return 0
        if args.command == "precheck":
            res = client.precheck(gpus=args.gpus, payload=_payload_from_args(args))
            print(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True))
            return 0 if (res.get("decision") == "allowed" or res.get("status") == "allowed") else 1
        if args.command == "submit":
            res = client.submit(
                experiment_id=args.experiment_id,
                gpus=args.gpus,
                payload=_payload_from_args(args),
                skip_precheck=args.skip_precheck,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True))
            return 0
        if args.command == "status":
            res = client.job_status(job_id=args.job_id, op_id=args.op_id)
            print(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True))
            return 0
        if args.command == "logs":
            for line in client.job_logs(args.job_id):
                print(line)
            return 0
        if args.command == "cancel":
            res = client.cancel(job_id=args.job_id)
            print(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True))
            return 0
        if args.command == "supervise":
            res = client.supervise(
                experiment_id=args.experiment_id,
                gpus=args.gpus,
                payload=_payload_from_args(args),
                interval=args.interval,
                max_failures=args.max_failures,
                sync_on_finish=not args.no_sync,
                manage_sync_instance=not args.no_manage_instance,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True))
            return 0 if res.get("status") == "completed" else 1
        if args.command == "sync":
            dest = client.sync_experiment(
                args.experiment_id, manage_sync_instance=not args.no_manage_instance
            )
            print(json.dumps({"synced": str(dest)}, ensure_ascii=False))
            return 0
    except (LowPriError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
