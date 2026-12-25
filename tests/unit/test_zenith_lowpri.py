"""Unit tests for Zenith free low-priority batch runner and Docker-less pod session runner."""

from __future__ import annotations

import importlib.util
import json
import sys
import tarfile
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


zenith_lowpri = _load_module("zenith_lowpri", "ops/zgca/zenith_lowpri.py")
run_zenith_session = _load_module(
    "run_zenith_session", "scripts/experiments/run_zenith_session.py"
)


# ---------------------------------------------------------------------------
# 1. Job payload schema, billing safety, and secret hygiene
# ---------------------------------------------------------------------------


def test_build_job_payload_enforces_free_low_priority_invariants() -> None:
    entrypoint = zenith_lowpri.build_pod_entrypoint(
        experiment_id="exp_lowpri_20261225",
        remote_request_path="/personal_fast_storage/auto-trade/.runtime/zenith_lowpri/requests/req.json",
        remote_pit_bundle="/personal_fast_storage/auto-trade/.runtime/zenith_lowpri/bundles/pit.tar.zst",
    )
    payload = zenith_lowpri.build_job_payload(
        job_name="autotrade-exp_lowpri_20261225",
        entrypoint=entrypoint,
    )

    assert payload["execution_class"] == "low_priority"
    assert payload["resource_zone"] == "5"
    assert payload["replicas"] == 1
    assert payload["image_id"] == zenith_lowpri.DEFAULT_IMAGE
    assert payload["name"] == "autotrade-exp_lowpri_20261225"

    for forbidden in zenith_lowpri.FORBIDDEN_PAYLOAD_KEYS:
        assert forbidden not in payload

    # Entrypoint sources 0600 .env and sets CUDA 13 compat path without inline secrets.
    assert ". /personal_fast_storage/auto-trade/.env" in entrypoint
    assert "LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat" in entrypoint
    assert "run_zenith_session.py" in entrypoint
    assert "LIGHTING_API_KEY=" not in entrypoint
    assert "TUSHARE_TOKEN" not in entrypoint


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda p: p.__setitem__("project_id", "proj123"), "forbidden"),
        (lambda p: p.__setitem__("mount_personal", True), "forbidden"),
        (lambda p: p.__setitem__("mount_public", False), "forbidden"),
        (lambda p: p.__setitem__("storage_mode", "personal"), "forbidden"),
        (lambda p: p.__setitem__("envs", {"FOO": "bar"}), "forbidden"),
        (lambda p: p.__setitem__("execution_class", "standard"), "low_priority"),
        (lambda p: p.__setitem__("name", "other-job"), "autotrade-"),
        (
            lambda p: p.__setitem__(
                "entrypoint", "LIGHTING_API_KEY=sk-secret bash run.sh"
            ),
            "inline API key",
        ),
        (
            lambda p: p.__setitem__(
                "entrypoint", "TUSHARE_TOKEN=abc123 bash run.sh"
            ),
            "inline API key",
        ),
    ],
)
def test_validate_job_payload_rejects_violations(mutator: Any, match: str) -> None:
    payload = zenith_lowpri.build_job_payload(
        job_name="autotrade-valid",
        entrypoint="bash -lc 'echo ok'",
    )
    mutator(payload)
    with pytest.raises(ValueError, match=match):
        zenith_lowpri.validate_job_payload(payload)


def test_filter_relay_env_bytes_keeps_only_lighting_keys() -> None:
    raw_env = "\n".join(
        [
            "# comment",
            "TUSHARE_TOKEN=ts-secret-1",
            "TUSHARE_TOKEN_TMP=ts-secret-2",
            "VLLM_API_KEY=vllm-local-secret",
            "DEEPSEEK_API_KEY=ds-secret",
            "HF_TOKEN=hf-secret",
            "export LIGHTING_API_KEY=ltw-primary",
            "LIGHTING_API_KEY_ALT=ltw-alt",
            "LIGHTING_BASE_URL=https://lightingtheword.com/v1",
            "",
        ]
    )
    filtered = zenith_lowpri.filter_relay_env_bytes(raw_env).decode("utf-8")
    lines = filtered.splitlines()
    assert lines == [
        "LIGHTING_API_KEY=ltw-primary",
        "LIGHTING_API_KEY_ALT=ltw-alt",
        "LIGHTING_BASE_URL=https://lightingtheword.com/v1",
    ]
    assert "TUSHARE" not in filtered
    assert "VLLM" not in filtered
    assert "DEEPSEEK" not in filtered
    assert "HF_TOKEN" not in filtered


# ---------------------------------------------------------------------------
# 2. Idempotency key validation, persistence before POST, and safe retries
# ---------------------------------------------------------------------------


def test_make_idempotency_key_shape_and_bounds() -> None:
    long_prefix = "autotrade-" + ("x" * 200)
    key = zenith_lowpri.make_idempotency_key(long_prefix)
    assert zenith_lowpri.IDEMPOTENCY_KEY_RE.fullmatch(key)
    assert 8 <= len(key) <= 128

    with pytest.raises(ValueError, match="invalid ZENITH_IDEMPOTENCY_KEY"):
        zenith_lowpri.validate_idempotency_key("short")
    with pytest.raises(ValueError, match="invalid ZENITH_IDEMPOTENCY_KEY"):
        zenith_lowpri.validate_idempotency_key("bad key with spaces!")


def test_submit_persists_idempotency_key_before_post_and_reuses_on_retry(
    tmp_path: Path,
) -> None:
    ledger = zenith_lowpri.LowPriLedger(tmp_path / "ledger.jsonl")
    calls: list[tuple[str, str, str | None]] = []
    attempt = {"n": 0}

    def fake_api(
        method: str,
        path: str,
        body: Mapping[str, object] | None,
        key: str | None,
    ) -> dict[str, Any]:
        calls.append((method, path, key))
        if path.endswith("/jobs/precheck"):
            return {"decision": "allowed"}
        if path.endswith("/jobs"):
            attempt["n"] += 1
            if attempt["n"] == 1:
                # Simulate dropped connection after server might have received POST.
                raise zenith_lowpri.LowPriError("connection reset mid-POST")
            return {"operation_id": "op_123456"}
        raise AssertionError(f"unexpected path {path}")

    client = zenith_lowpri.ZenithLowPriClient(
        repo_root=tmp_path,
        tools_dir=tmp_path,
        compute_bin=tmp_path / "compute",
        ledger=ledger,
        api_fn=fake_api,
    )
    payload = zenith_lowpri.build_job_payload(
        job_name="autotrade-retry_exp",
        entrypoint="bash -lc 'echo run'",
    )

    with pytest.raises(zenith_lowpri.LowPriError, match="connection reset"):
        client.submit(experiment_id="retry_exp", gpus=1, payload=payload)

    # Key was persisted to ledger BEFORE the failed POST.
    pending = ledger.pending_submission("retry_exp")
    assert pending is not None
    first_key = pending["key"]

    # Retry reuses the EXACT same idempotency key so Zenith never creates a duplicate job.
    res = client.submit(experiment_id="retry_exp", gpus=1, payload=payload)
    assert res["key"] == first_key
    assert res["operation_id"] == "op_123456"
    assert ledger.pending_submission("retry_exp") is None

    post_keys = [k for m, p, k in calls if m == "POST" and p.endswith("/jobs")]
    assert post_keys == [first_key, first_key]


def test_cancel_refuses_non_autotrade_job_and_persists_cancel_key(
    tmp_path: Path,
) -> None:
    ledger = zenith_lowpri.LowPriLedger(tmp_path / "ledger.jsonl")
    cancel_calls: list[tuple[str, str | None]] = []

    def fake_api(
        method: str,
        path: str,
        body: Mapping[str, object] | None,
        key: str | None,
    ) -> dict[str, Any]:
        if method == "GET" and path.endswith("/by-id/job_other"):
            return {"id": "job_other", "name": "evotaste-refine-low1"}
        if method == "GET" and path.endswith("/by-id/job_ours"):
            return {"id": "job_ours", "name": "autotrade-exp1"}
        if method == "POST" and path.endswith("/cancel"):
            cancel_calls.append((path, key))
            return {"status": "CANCELLING"}
        raise AssertionError(f"unexpected {method} {path}")

    client = zenith_lowpri.ZenithLowPriClient(
        repo_root=tmp_path,
        tools_dir=tmp_path,
        compute_bin=tmp_path / "compute",
        ledger=ledger,
        api_fn=fake_api,
    )

    with pytest.raises(zenith_lowpri.LowPriError, match="non-autotrade"):
        client.cancel(job_id="job_other")
    assert not cancel_calls

    client.cancel(job_id="job_ours")
    assert len(cancel_calls) == 1
    assert cancel_calls[0][1] is not None
    assert ledger.is_cancelled("job_ours")


def test_check_storage_quota_rejects_overflow() -> None:
    gib = zenith_lowpri.GIB
    free_after = zenith_lowpri.check_storage_quota(
        used_bytes=70 * gib, added_bytes=15 * gib, headroom_bytes=10 * gib
    )
    assert free_after == 15 * gib

    with pytest.raises(zenith_lowpri.LowPriError, match="quota exceeded"):
        zenith_lowpri.check_storage_quota(
            used_bytes=74 * gib, added_bytes=20 * gib, headroom_bytes=10 * gib
        )


# ---------------------------------------------------------------------------
# 3. /dev/shm staging, /tmp fallback, PodCommandRunner & resume detection
# ---------------------------------------------------------------------------


def test_select_fast_pit_root_prefers_shm_and_falls_back_to_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shm_root = tmp_path / "fake_shm" / "autotrade_pit"
    tmp_root = tmp_path / "fake_tmp" / "autotrade_pit"
    shm_root.parent.mkdir(parents=True, exist_ok=True)
    tmp_root.parent.mkdir(parents=True, exist_ok=True)

    # Case 1: /dev/shm has plenty of room -> picks shm_root.
    def disk_shm_ok(path: Path):
        free = 50 * 1024**3 if "fake_shm" in str(path) else 100 * 1024**3
        return SimpleNamespace(total=200 * 1024**3, used=0, free=free)

    monkeypatch.setattr(run_zenith_session.shutil, "disk_usage", disk_shm_ok)
    chosen = run_zenith_session.select_fast_pit_root(
        10 * 1024**3, shm_root=shm_root, tmp_root=tmp_root, safety_margin_bytes=2 * 1024**3
    )
    assert chosen == shm_root

    # Case 2: /dev/shm lacks space -> falls back to tmp_root.
    def disk_shm_small(path: Path):
        free = 5 * 1024**3 if "fake_shm" in str(path) else 100 * 1024**3
        return SimpleNamespace(total=200 * 1024**3, used=0, free=free)

    monkeypatch.setattr(run_zenith_session.shutil, "disk_usage", disk_shm_small)
    chosen = run_zenith_session.select_fast_pit_root(
        10 * 1024**3, shm_root=shm_root, tmp_root=tmp_root, safety_margin_bytes=2 * 1024**3
    )
    assert chosen == tmp_root

    # Case 3: neither fits -> explicit RuntimeError.
    def disk_both_small(_path: Path):
        return SimpleNamespace(total=10 * 1024**3, used=9 * 1024**3, free=1 * 1024**3)

    monkeypatch.setattr(run_zenith_session.shutil, "disk_usage", disk_both_small)
    with pytest.raises(RuntimeError, match="insufficient ephemeral space"):
        run_zenith_session.select_fast_pit_root(
            10 * 1024**3, shm_root=shm_root, tmp_root=tmp_root, safety_margin_bytes=2 * 1024**3
        )


def test_stage_pit_seed_unpacks_archive_idempotently_and_rejects_unfinished(
    tmp_path: Path,
) -> None:
    # Build a synthetic seed directory and archive it with tar.gz.
    src_seed = tmp_path / "src_seed"
    (src_seed / "decision").mkdir(parents=True)
    (src_seed / "provider.json").write_text(
        json.dumps({"generation_id": "gen_test_01", "schema_version": 17}),
        encoding="utf-8",
    )
    (src_seed / "decision" / "dummy.txt").write_text("ok\n", encoding="utf-8")

    archive = tmp_path / "bundle.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(src_seed, arcname="seed")

    shm_root = tmp_path / "fast_shm"
    tmp_root = tmp_path / "fast_tmp"
    layout1 = run_zenith_session.stage_pit_seed(
        archive,
        experiment_id="exp_stage_1",
        shm_root=shm_root,
        tmp_root=tmp_root,
        safety_margin_bytes=0,
    )
    assert layout1.fast_pit_root == shm_root
    assert layout1.seed_dir is not None
    assert (layout1.seed_dir / "provider.json").is_file()
    assert layout1.cache_root.parent == shm_root / "cache"
    assert layout1.seed_dir.stat().st_dev == layout1.cache_root.stat().st_dev

    # Second call hits idempotent marker without re-extracting.
    marker_mtime = (layout1.seed_dir.parent / run_zenith_session.STAGED_SOURCE_MARKER).stat().st_mtime_ns
    layout2 = run_zenith_session.stage_pit_seed(
        archive,
        experiment_id="exp_stage_1",
        shm_root=shm_root,
        tmp_root=tmp_root,
        safety_margin_bytes=0,
    )
    assert layout2.seed_dir == layout1.seed_dir
    assert (layout2.seed_dir.parent / run_zenith_session.STAGED_SOURCE_MARKER).stat().st_mtime_ns == marker_mtime

    # Unfinished seed directory is explicitly rejected.
    bad_seed = tmp_path / "bad_seed"
    bad_seed.mkdir()
    (bad_seed / "provider.json").write_text("{}", encoding="utf-8")
    (bad_seed / "prebuild_unfinished.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="unfinished"):
        run_zenith_session.stage_pit_seed(
            bad_seed,
            experiment_id="exp_bad",
            shm_root=shm_root,
            tmp_root=tmp_root,
            safety_margin_bytes=0,
        )


def test_stage_bundle_zstd_roundtrip_and_unmocked_pin_research_release(tmp_path: Path) -> None:
    from autotrade.environment.data.contracts import (
        RAW_GENERATION_FILENAME,
        READABLE_GENERATION_SCHEMAS,
    )
    from autotrade.environment.data.research_release import (
        _SCHEMA_VERSION,
        pin_research_release,
    )

    gen_id = "0123456789abcdef0123456789abcdef"
    src_repo = tmp_path / "source_repo"
    src_seed = src_repo / "data" / "pit_seed_zst"
    (src_seed / "decision").mkdir(parents=True)
    (src_seed / "provider.json").write_text(
        json.dumps(
            {
                "generation_id": gen_id,
                "schema_version": 17,
                "snapshot_config": {
                    "datasets": {
                        "fundamentals": ["income_vip"],
                        "events": [],
                        "macro": ["index_daily"],
                        "text": ["anns_d"],
                    },
                    "include_intraday": False,
                },
            }
        ),
        encoding="utf-8",
    )
    (src_seed / "decision" / "slice.txt").write_text("pit-data\n", encoding="utf-8")

    # Build a genuine published research release matching _load_global_release + _source_contract_matches.
    rel_dir = src_repo / "data" / "research_releases" / gen_id
    (rel_dir / "raw" / "daily").mkdir(parents=True)
    (rel_dir / "raw" / "news").mkdir(parents=True)
    (rel_dir / "fundamental_events").mkdir(parents=True)
    (rel_dir / "baseline_quality").mkdir(parents=True)
    (rel_dir / "raw" / "daily" / "part.parquet").write_bytes(b"PAR1")
    (rel_dir / "raw" / "news" / "part.parquet").write_bytes(b"PAR1")
    (rel_dir / "raw" / RAW_GENERATION_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": max(READABLE_GENERATION_SCHEMAS),
                "state": "committed",
                "generation_id": gen_id,
            }
        ),
        encoding="utf-8",
    )
    from autotrade.environment.data.quality import build_quality_report

    status_name = "fundamental_events_status.json"
    status_report = build_quality_report(
        report_type="fundamental_events",
        scope={
            "data_root": str((src_repo / "data" / "pit" / "fundamental_events").resolve()),
            "start_date": "20150101",
            "end_date": "20261225",
            "datasets": ["income_vip"],
        },
        findings=[],
    )
    (rel_dir / "baseline_quality" / status_name).write_text(
        json.dumps(status_report), encoding="utf-8"
    )
    (rel_dir / "manifest.json").write_text(
        json.dumps(
            {
                "kind": "research_release",
                "schema_version": _SCHEMA_VERSION,
                "generation_id": gen_id,
                "created_at": "2026-12-25T00:00:00+00:00",
                "fundamental_status_name": status_name,
                "quality_files": {status_name: True},
                "source": {
                    "raw_dir": str((src_repo / "data" / "raw").resolve()),
                    "fundamental_events_root": str(
                        (src_repo / "data" / "pit" / "fundamental_events").resolve()
                    ),
                    "quality_dir": str((src_repo / "results" / "data_quality").resolve()),
                },
            }
        ),
        encoding="utf-8",
    )

    out_archive = tmp_path / "out" / "pit_bundle.tar.zst"
    info = zenith_lowpri.build_stage_bundle(
        repo_root=src_repo,
        seed_dir=src_seed,
        output_archive=out_archive,
        include_release=True,
    )
    assert Path(str(info["archive"])).is_file()
    assert int(info["bytes"]) > 0
    assert info["generation_id"] == gen_id
    assert "news" in info["excluded_release_datasets"]

    layout = run_zenith_session.stage_pit_seed(
        out_archive,
        experiment_id="exp_zst",
        shm_root=tmp_path / "zst_shm",
        tmp_root=tmp_path / "zst_tmp",
        safety_margin_bytes=0,
    )
    assert layout.seed_dir is not None
    assert (layout.seed_dir / "decision" / "slice.txt").read_text(encoding="utf-8") == "pit-data\n"
    assert layout.bundled_repo_root is not None
    unpacked_rel = layout.bundled_repo_root / "data" / "research_releases" / gen_id
    assert (unpacked_rel / "raw" / "daily" / "part.parquet").is_file()
    assert not (unpacked_rel / "raw" / "news").exists()

    # Unmocked pin_research_release must accept the remapped 3-root contract!
    exp_dir = tmp_path / "durable_experiments" / "exp_zst"
    pinned = pin_research_release(
        experiment_dir=exp_dir,
        raw_dir=layout.bundled_repo_root / "data" / "raw",
        fundamental_events_root=layout.bundled_repo_root / "data" / "pit" / "fundamental_events",
        fundamental_events_status=layout.bundled_repo_root / "results" / "data_quality" / status_name,
        required_raw_datasets=("daily",),
        generation_id=gen_id,
    )
    assert pinned.generation_id == gen_id
    assert (pinned.raw_dir / "daily" / "part.parquet").is_file()


def test_run_zenith_experiment_already_complete_short_circuits(tmp_path: Path) -> None:
    from autotrade.pipelines.ledger import ExperimentLedger

    exp_root = tmp_path / "experiments"
    work_root = tmp_path / ".runtime" / "sandboxes"
    exp_dir = exp_root / "exp_done_01"
    (exp_dir / "hitl").mkdir(parents=True)
    (exp_dir / "hitl" / "params.json").write_text(
        json.dumps({"experiment_id": "exp_done_01"}), encoding="utf-8"
    )
    ledger_dir = exp_dir / "ledgers"
    ledger_dir.mkdir(parents=True)
    ExperimentLedger(ledger_dir / "experiment_ledger.jsonl").append(
        {
            "record_type": "forward",
            "experiment_id": "exp_done_01",
            "epoch_id": "forward",
            "fold_id": "forward",
            "run_id": "run_fwd_1",
            "readout": {"state": "registered_with_record"},
        }
    )

    result = run_zenith_session.run_zenith_experiment(
        experiment_id="exp_done_01",
        experiments_root=exp_root,
        work_root=work_root,
        repo_root=REPO_ROOT,
        bind_mnt=False,
    )
    assert result["already_complete"] is True
    assert result["state"] == "completed"
    assert result["verdict"]["status"] == "registered_with_record"
    status_disk = json.loads((exp_dir / "hitl" / "status.json").read_text(encoding="utf-8"))
    assert status_disk["state"] == "completed"


def test_detect_experiment_resume_state_fresh_resume_complete(tmp_path: Path) -> None:
    from autotrade.pipelines.ledger import ExperimentLedger

    exp_dir = tmp_path / "exp_resume_demo"
    assert run_zenith_session.detect_experiment_resume_state(exp_dir) == "fresh"

    # Once hitl/params.json exists without a verdict, state is resume.
    (exp_dir / "hitl").mkdir(parents=True)
    (exp_dir / "hitl" / "params.json").write_text(
        json.dumps({"experiment_id": "exp_resume_demo"}), encoding="utf-8"
    )
    assert run_zenith_session.detect_experiment_resume_state(exp_dir) == "resume"

    # Once canonical ledgers/experiment_ledger.jsonl records a terminal forward readout, state is complete.
    ledger_dir = exp_dir / "ledgers"
    ledger_dir.mkdir(parents=True)
    ledger = ExperimentLedger(ledger_dir / "experiment_ledger.jsonl")
    ledger.append(
        {
            "record_type": "forward",
            "experiment_id": "exp_resume_demo",
            "epoch_id": "forward",
            "fold_id": "forward",
            "run_id": "run_fwd_1",
            "readout": {"state": "registered_with_record"},
        }
    )
    assert run_zenith_session.detect_experiment_resume_state(exp_dir) == "complete"
    assert zenith_lowpri.is_experiment_terminal(exp_dir) is True


def test_pod_command_runner_confinement_stdin_and_pycache_isolation(
    tmp_path: Path,
) -> None:
    session_root = tmp_path / "session_01"
    ws = session_root / "agent" / "workspace"
    ws.mkdir(parents=True)
    cache_dir = tmp_path / "pod_cache"

    runner = run_zenith_session.PodCommandRunner(ws, cache_root=cache_dir, bind_mnt=False)

    res = runner.run(
        [
            sys.executable,
            "-c",
            "import os, sys; print(sys.stdin.read().strip()); print(os.environ['PYTHONPYCACHEPREFIX'])",
        ],
        cwd=".",
        timeout_seconds=10.0,
        max_output_chars=4096,
        input_text="hello-zenith\n",
    )
    assert res.exit_code == 0
    assert not res.timed_out
    lines = res.stdout.strip().splitlines()
    assert lines[0] == "hello-zenith"
    assert lines[1] == str((cache_dir / "pycache").resolve())
    assert not (ws / "__pycache__").exists()

    # Path escape is rejected.
    with pytest.raises(ValueError, match="stay inside"):
        runner.run(["echo", "bad"], cwd="..", timeout_seconds=5.0, max_output_chars=1024)
    with pytest.raises(ValueError, match="stay inside"):
        runner.run(["echo", "bad"], cwd="/tmp", timeout_seconds=5.0, max_output_chars=1024)


def test_pod_command_runner_updates_runtime_env_to_docker_when_mnt_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autotrade.environment.sandbox import LocalSandbox, SandboxSpec

    session_root = tmp_path / "pod_session_01"
    local = LocalSandbox(session_root)
    paths = local.prepare_layout()
    # prepare_layout starts with mode="local".
    before = json.loads(paths.runtime_env.read_text(encoding="utf-8"))
    assert before["mode"] == "local"

    monkeypatch.setattr(run_zenith_session, "_bind_pod_mnt_links", lambda *a, **kw: True)
    spec = SandboxSpec(image="autotrade-sandbox:latest", gpu_count=1)
    runner = run_zenith_session.PodCommandRunner(
        paths.workspace,
        cache_root=tmp_path / "pod_cache",
        sandbox_spec=spec,
        bind_mnt=True,
    )
    assert runner.mnt_bound is True

    after = json.loads(paths.runtime_env.read_text(encoding="utf-8"))
    assert after["mode"] == "docker"
    assert after["sandbox_spec"]["gpu_count"] == 1


# ---------------------------------------------------------------------------
# 4. Preemption-resubmit state machine & end-to-end supervisor loop
# ---------------------------------------------------------------------------


def test_quick_stop_backoff_schedule_and_cap() -> None:
    assert zenith_lowpri.quick_stop_backoff_seconds(0) == 0
    assert zenith_lowpri.quick_stop_backoff_seconds(1) == 600
    assert zenith_lowpri.quick_stop_backoff_seconds(2) == 1200
    assert zenith_lowpri.quick_stop_backoff_seconds(3) == 2400
    assert zenith_lowpri.quick_stop_backoff_seconds(4) == 3600
    assert zenith_lowpri.quick_stop_backoff_seconds(9) == 3600


def test_decide_next_action_transitions() -> None:
    # Quick preemption increments streak and applies exponential backoff.
    d1 = zenith_lowpri.decide_next_action(
        job_status="STOPPED",
        run_duration_seconds=120,
        experiment_terminal=False,
        locally_cancelled=False,
        quick_stop_streak=0,
        failure_streak=0,
    )
    assert d1.action == "resubmit"
    assert d1.wait_seconds == 600
    assert d1.next_quick_stop_streak == 1

    # Long run (>= 600s) before preemption resets streak and resubmits immediately.
    d2 = zenith_lowpri.decide_next_action(
        job_status="STOPPED",
        run_duration_seconds=7200,
        experiment_terminal=False,
        locally_cancelled=False,
        quick_stop_streak=3,
        failure_streak=0,
    )
    assert d2.action == "resubmit"
    assert d2.wait_seconds == 0
    assert d2.next_quick_stop_streak == 0

    # SUCCEEDED + terminal ledger -> done.
    d3 = zenith_lowpri.decide_next_action(
        job_status="SUCCEEDED",
        run_duration_seconds=3600,
        experiment_terminal=True,
        locally_cancelled=False,
        quick_stop_streak=0,
        failure_streak=0,
    )
    assert d3.action == "done"

    # SUCCEEDED without terminal verdict -> resubmit to finish remaining stage.
    d4 = zenith_lowpri.decide_next_action(
        job_status="SUCCEEDED",
        run_duration_seconds=3600,
        experiment_terminal=False,
        locally_cancelled=False,
        quick_stop_streak=0,
        failure_streak=0,
    )
    assert d4.action == "resubmit"
    assert d4.wait_seconds == 0

    # Consecutive worker FAILED hits max_failures -> abort.
    d5 = zenith_lowpri.decide_next_action(
        job_status="FAILED",
        run_duration_seconds=300,
        experiment_terminal=False,
        locally_cancelled=False,
        quick_stop_streak=0,
        failure_streak=2,
        max_failures=3,
    )
    assert d5.action == "abort"
    assert d5.next_failure_streak == 3

    # Locally cancelled job is never resubmitted.
    d6 = zenith_lowpri.decide_next_action(
        job_status="STOPPED",
        run_duration_seconds=100,
        experiment_terminal=False,
        locally_cancelled=True,
        quick_stop_streak=0,
        failure_streak=0,
    )
    assert d6.action == "abort"


def test_supervise_resubmits_on_preemption_then_syncs_on_completion(
    tmp_path: Path,
) -> None:
    ledger = zenith_lowpri.LowPriLedger(tmp_path / "lowpri_ledger.jsonl")
    sleeps: list[float] = []
    waited_jobs: list[tuple[str, int]] = []
    synced_ids: list[str] = []
    submit_count = {"n": 0}

    def fake_api(
        method: str,
        path: str,
        body: Mapping[str, object] | None,
        key: str | None,
    ) -> dict[str, Any]:
        if path.endswith("/jobs/precheck"):
            return {"decision": "allowed"}
        if method == "POST" and path.endswith("/jobs"):
            submit_count["n"] += 1
            return {"operation_id": f"op_{submit_count['n']}"}
        if method == "GET" and path == "/pt/api/operations/op_1":
            return {"state": "SUCCEEDED", "platform_job_id": "job_1"}
        if method == "GET" and path == "/pt/api/operations/op_2":
            return {"state": "SUCCEEDED", "platform_job_id": "job_2"}
        if method == "GET" and path == "/pt/api/ai/jobs/by-id/job_1":
            # Preempted after 180s -> quick stop backoff 600s.
            return {
                "id": "job_1",
                "status": "STOPPED",
                "created_at": 1_700_000_000_000,
                "ended_at": 1_700_000_180_000,
            }
        if method == "GET" and path == "/pt/api/ai/jobs/by-id/job_2":
            return {
                "id": "job_2",
                "status": "SUCCEEDED",
                "created_at": 1_700_001_000_000,
                "ended_at": 1_700_008_000_000,
            }
        raise AssertionError(f"unexpected {method} {path}")

    def fake_wait(job_id: str, interval: int) -> int:
        waited_jobs.append((job_id, interval))
        return 1 if job_id == "job_1" else 0

    def fake_sync(exp_id: str) -> Path:
        from autotrade.pipelines.ledger import ExperimentLedger

        synced_ids.append(exp_id)
        dest = tmp_path / "experiments" / exp_id
        ledger_dir = dest / "ledgers"
        ledger_dir.mkdir(parents=True, exist_ok=True)
        ExperimentLedger(ledger_dir / "experiment_ledger.jsonl").append(
            {
                "record_type": "forward",
                "experiment_id": exp_id,
                "epoch_id": "forward",
                "fold_id": "forward",
                "run_id": "run_fwd_1",
                "readout": {"state": "registered_with_record"},
            }
        )
        return dest

    client = zenith_lowpri.ZenithLowPriClient(
        repo_root=tmp_path,
        tools_dir=tmp_path,
        compute_bin=tmp_path / "compute",
        ledger=ledger,
        api_fn=fake_api,
        wait_fn=fake_wait,
        sleep_fn=sleeps.append,
    )
    payload = zenith_lowpri.build_job_payload(
        job_name="autotrade-exp_sup",
        entrypoint=zenith_lowpri.build_pod_entrypoint(
            experiment_id="exp_sup",
            remote_request_path="/personal_fast_storage/auto-trade/.runtime/zenith_lowpri/requests/req.json",
            remote_pit_bundle="/personal_fast_storage/auto-trade/.runtime/zenith_lowpri/bundles/pit.tar.zst",
        ),
    )

    result = client.supervise(
        experiment_id="exp_sup",
        gpus=1,
        payload=payload,
        interval=60,
        sync_fn=fake_sync,
    )

    assert result["status"] == "completed"
    assert result["attempts"] == 2
    assert result["job_id"] == "job_2"
    assert waited_jobs == [("job_1", 60), ("job_2", 60)]
    assert sleeps == [600]
    assert synced_ids == ["exp_sup"]


# ---------------------------------------------------------------------------
# 5. Zenith API envelope unwrapping, py312_venv pod bootstrap & PATH resolution
# ---------------------------------------------------------------------------


def test_build_pod_entrypoint_bootstraps_cached_py312_venv_via_aliyun_mirror() -> None:
    entrypoint = zenith_lowpri.build_pod_entrypoint(
        experiment_id="exp_py312_bootstrap",
        remote_request_path="/personal_fast_storage/auto-trade/.runtime/zenith_lowpri/requests/req.json",
        remote_pit_bundle="/personal_fast_storage/auto-trade/.runtime/zenith_lowpri/bundles/pit.tar.zst",
    )
    payload = zenith_lowpri.build_job_payload(
        job_name="autotrade-exp_py312_bootstrap",
        entrypoint=entrypoint,
    )
    assert payload["execution_class"] == "low_priority"
    assert "python3 -m venv --system-site-packages /personal_fast_storage/envs/py312_venv" in entrypoint
    assert "https://mirrors.aliyun.com/pypi/simple/" in entrypoint
    assert "/personal_fast_storage/envs/py312_venv/.ready_v2" in entrypoint
    assert "/personal_fast_storage/envs/py312_venv/bin/python" in entrypoint
    assert "/personal_fast_storage/envs/quant/lib" in entrypoint
    assert "LIGHTING_API_KEY=" not in entrypoint
    assert "TUSHARE_TOKEN" not in entrypoint


def test_zenith_client_unwraps_operation_job_and_logs_body_envelopes(
    tmp_path: Path,
) -> None:
    ledger = zenith_lowpri.LowPriLedger(tmp_path / "ledger.jsonl")
    poll_count = {"n": 0}

    def fake_api(
        method: str,
        path: str,
        body: Mapping[str, object] | None,
        key: str | None,
    ) -> dict[str, Any]:
        if method == "GET" and path == "/pt/api/operations/op_wrapped_1":
            poll_count["n"] += 1
            if poll_count["n"] == 1:
                return {
                    "operation": {
                        "operation_id": "op_wrapped_1",
                        "state": "RUNNING",
                        "submission_state": "QUEUED",
                        "queue_reason": "waiting for free low_priority GPU",
                    }
                }
            return {
                "operation": {
                    "operation_id": "op_wrapped_1",
                    "state": "SUCCEEDED",
                    "job_id": "t-20261225214601-z9c48",
                }
            }
        if method == "GET" and path == "/pt/api/ai/jobs/by-id/op_wrapped_1":
            return {
                "job": {
                    "id": "op_wrapped_1",
                    "job_id": "t-20261225214601-z9c48",
                    "name": "autotrade-wrapped_exp",
                    "status": "RUNNING",
                    "execution_class": "low_priority",
                }
            }
        if method == "GET" and path == "/pt/api/ai/jobs/by-id/op_wrapped_1/logs":
            return {
                "lines": [
                    {"sequence": 2, "body": "second line", "source": "worker-0"},
                    {"sequence": 1, "body": "first line", "source": "worker-0"},
                ]
            }
        if method == "POST" and path == "/pt/api/ai/jobs/by-id/op_wrapped_1/cancel":
            return {"accepted": True}
        raise AssertionError(f"unexpected {method} {path}")

    sleeps: list[float] = []
    client = zenith_lowpri.ZenithLowPriClient(
        repo_root=tmp_path,
        tools_dir=tmp_path,
        compute_bin=tmp_path / "compute",
        ledger=ledger,
        api_fn=fake_api,
        sleep_fn=sleeps.append,
    )

    resolved_id, op_info = client._resolve_operation_job_id("op_wrapped_1", poll_interval=5)
    assert resolved_id == "op_wrapped_1"
    assert op_info["job_id"] == "t-20261225214601-z9c48"
    assert sleeps == [5]

    job_info = client.job_status(job_id="op_wrapped_1")
    assert job_info["name"] == "autotrade-wrapped_exp"
    assert job_info["status"] == "RUNNING"

    assert client.job_logs("op_wrapped_1") == ["first line", "second line"]

    cancel_res = client.cancel(job_id="op_wrapped_1")
    assert cancel_res["accepted"] is True
    assert ledger.is_cancelled("op_wrapped_1")


def test_pod_command_runner_prepends_active_python_bin_to_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_root = tmp_path / "session_path_test"
    ws = session_root / "agent" / "workspace"
    ws.mkdir(parents=True)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    runner = run_zenith_session.PodCommandRunner(
        ws, cache_root=tmp_path / "pod_cache", bind_mnt=False
    )
    expected_bin = str(Path(sys.executable).parent.resolve())
    env = runner._command_env()
    assert env["PATH"].split(":")[0] == expected_bin

    res = runner.run(
        ["bash", "-c", "which python3"],
        cwd=".",
        timeout_seconds=10.0,
        max_output_chars=1024,
    )
    assert res.exit_code == 0
    assert Path(res.stdout.strip()).parent.resolve() == Path(expected_bin)


def test_supervise_retries_transient_get_timeout_and_fails_fast_on_404(
    tmp_path: Path,
) -> None:
    ledger = zenith_lowpri.LowPriLedger(tmp_path / "ledger.jsonl")
    op_calls = {"n": 0}
    status_calls = {"n": 0}
    waited: list[str] = []
    sleeps: list[float] = []

    def fake_api(
        method: str,
        path: str,
        body: Mapping[str, object] | None,
        key: str | None,
    ) -> dict[str, Any]:
        if method == "POST" and path.endswith("/jobs/precheck"):
            return {"decision": "allowed"}
        if method == "POST" and path.endswith("/jobs"):
            return {"operation_id": "op_retry_1"}
        if method == "GET" and path == "/pt/api/operations/op_retry_1":
            op_calls["n"] += 1
            if op_calls["n"] == 1:
                raise zenith_lowpri.LowPriError(
                    "zenith GET /pt/api/operations/op_retry_1 failed (124): "
                    "ERROR: the jump did not answer within 120 s"
                )
            return {
                "operation": {
                    "operation_id": "op_retry_1",
                    "state": "SUCCEEDED",
                    "job_id": "t-20261225215829-m5cm8",
                }
            }
        if method == "GET" and path == "/pt/api/ai/jobs/by-id/op_retry_1":
            status_calls["n"] += 1
            if status_calls["n"] <= 2:
                raise zenith_lowpri.LowPriError(
                    "zenith GET /pt/api/ai/jobs/by-id/op_retry_1 failed (124): "
                    "ERROR: the jump did not answer within 120 s"
                )
            return {
                "job": {
                    "id": "op_retry_1",
                    "status": "SUCCEEDED",
                    "created_at": 1_798_207_113_768,
                    "ended_at": 1_798_208_720_157,
                }
            }
        if method == "GET" and path == "/pt/api/ai/jobs/by-id/missing_job":
            raise zenith_lowpri.LowPriError(
                "zenith GET /pt/api/ai/jobs/by-id/missing_job failed (1): HTTP 404 Not Found"
            )
        raise AssertionError(f"unexpected {method} {path}")

    def fake_wait(job_id: str, interval: int) -> int:
        waited.append(job_id)
        return 0

    client = zenith_lowpri.ZenithLowPriClient(
        repo_root=tmp_path,
        tools_dir=tmp_path,
        compute_bin=tmp_path / "compute",
        ledger=ledger,
        api_fn=fake_api,
        wait_fn=fake_wait,
        sleep_fn=sleeps.append,
    )
    payload = zenith_lowpri.build_job_payload(
        job_name="autotrade-exp_retry",
        entrypoint=zenith_lowpri.build_pod_entrypoint(
            experiment_id="exp_retry",
            remote_request_path="/personal_fast_storage/auto-trade/.runtime/zenith_lowpri/requests/req.json",
            remote_pit_bundle="/personal_fast_storage/auto-trade/.runtime/zenith_lowpri/bundles/pit.tar.zst",
        ),
    )

    result = client.supervise(
        experiment_id="exp_retry",
        gpus=1,
        payload=payload,
        interval=60,
        sync_on_finish=False,
        check_terminal_fn=lambda _exp: True,
    )
    assert result["status"] == "completed"
    assert result["attempts"] == 1
    assert waited == ["op_retry_1"]
    assert op_calls["n"] == 2
    assert status_calls["n"] == 3
    # 1 retry on operation poll (30s) + 2 retries on job_status poll (30s, 60s).
    assert sleeps == [30, 30, 60]

    # Permanent 404 must fail fast without sleeping.
    sleeps.clear()
    with pytest.raises(zenith_lowpri.LowPriError, match="404"):
        client._poll_status_with_retry(job_id="missing_job")
    assert sleeps == []
