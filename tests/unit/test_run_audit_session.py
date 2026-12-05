from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from autotrade.common.records import read_json_object
from autotrade.environment.data.contracts import DEFAULT_BENCHMARK_INDEX
from autotrade.environment.sandbox import SandboxSpec
from autotrade.pipelines import worker as worker_module
from autotrade.pipelines.hitl_state import proc_start_ticks
from autotrade.webui import manager as manager_module
from autotrade.webui.registry import experiment_state
from scripts.experiments import run_audit_session


class _ProviderConstructed(RuntimeError):
    pass


def _options(tmp_path: Path, **overrides: object) -> SimpleNamespace:
    """One options set, shaped like the worker's validated options."""

    options = SimpleNamespace(
        experiment=SimpleNamespace(
            ledger_path=tmp_path / "ledger.jsonl",
            schedule=object(),
            broker_profile=SimpleNamespace(delisting_rules=False),
            research_directive="directive",
            max_llm_calls=800,
            max_research_minutes=20,
            strategy_fit_timeout_seconds=1800,
            strategy_inference_timeout_seconds=360,
            strategy_cpus=8.0,
            strategy_memory="32g",
            strategy_state_disk="64g",
            workspace_reference="configs/workspace_refs/pack",
            skill_library="curated",
            benchmark_index=DEFAULT_BENCHMARK_INDEX,
        ),
        experiment_dir=tmp_path / "experiments" / "audit",
        experiment_id="audit",
        work_root=tmp_path / "work",
        repo_root=tmp_path,
        baseline_strategy=tmp_path / "strategy",
        llm=SimpleNamespace(
            compact_enabled=True,
            compaction=object(),
            compaction_for=lambda role: object(),
            build_gateway=lambda role, **kwargs: object(),
            max_tokens_for=lambda role: {"main": 128_000, "subagent": 384_000}[role],
        ),
        agent_sandbox=SandboxSpec(image="audit-image:test"),
        raw_dir=tmp_path / "raw",
        fundamental_events_root=tmp_path / "fundamentals",
        fundamental_events_status=tmp_path / "fundamentals-status.json",
        snapshot_config=object(),
        pit_views_seed=None,
        execution_mode="sandbox",
        max_intraday_row_group_rows=2_000_000,
    )
    for key, value in overrides.items():
        setattr(options, key, value)
    return options


def _build(options: SimpleNamespace):
    return worker_module.build_experiment_pipeline(options, ledger=object(), store=object())


def _stub_the_pit_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """The assembly without a release on disk: a provider that only names its
    trading days and an evaluator that only keeps the sandbox it was given."""

    monkeypatch.setattr(
        worker_module,
        "ResearchPITSnapshotProvider",
        lambda **kwargs: SimpleNamespace(trading_days=["20240102"]),
    )
    monkeypatch.setattr(
        worker_module,
        "PITDailyEvaluationBackend",
        lambda *args, **kwargs: SimpleNamespace(sandbox=kwargs["sandbox"]),
    )


def _documented_request() -> dict[str, object]:
    """The worked request in the entrypoint's own help."""

    text = str(run_audit_session.__doc__)
    return json.loads(text[text.index("{") : text.index("}") + 1])


def test_an_audited_experiment_is_created_as_the_console_creates_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One parameter surface and one record: the request in the entrypoint's
    help, created by the console and by the audit, gives the same experiment
    directory and the same params.json, every default and creation stamp alike.
    Only what a request cannot carry differs: the executor and the session
    image the flags name."""

    monkeypatch.setattr(manager_module, "utc_now", lambda mode: "2026-12-05T00:00:00+08:00")
    request = _documented_request()
    manager = manager_module.ExperimentManager(run_audit_session.REPO_ROOT, tmp_path / "console")
    with patch.object(manager, "_preflight"), patch.object(manager, "start_worker", return_value={}):
        manager.create_experiment(dict(request))

    class SessionNotRun(Exception):
        pass

    def stop(*args: object, **kwargs: object) -> None:
        raise SessionNotRun

    monkeypatch.setattr(run_audit_session, "EXPERIMENTS_ROOT", tmp_path / "audit")
    # The pre-flight reads the seed's release; the session itself is not run.
    monkeypatch.setattr(run_audit_session, "resolve_worker_options", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_audit_session, "load_worker_options", stop)
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    with pytest.raises(SessionNotRun):
        run_audit_session.main(["--request", str(path), "--local-dev", "--sandbox-image", "audit-image:test"])

    console, audit = (tmp_path / root / str(request["experiment_id"]) for root in ("console", "audit"))
    assert sorted(p.relative_to(audit) for p in audit.rglob("*")) == sorted(
        p.relative_to(console) for p in console.rglob("*")
    )
    created, audited = read_json_object(console / "hitl/params.json"), read_json_object(audit / "hitl/params.json")
    # Where the console keeps its experiments, its mark on what it created, and the flags.
    own = {"experiments_root", "_creation_surface", "execution_mode", "agent_sandbox_image"}
    assert {k: v for k, v in audited.items() if k not in own} == {
        k: v for k, v in created.items() if k not in own
    }
    assert (audited["execution_mode"], audited["agent_sandbox_image"]) == ("trusted", "audit-image:test")


def test_a_refused_request_or_an_existing_experiment_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A misspelt parameter, and a host one that only a flag sets, are refused
    with the console's own message; so is the id of an experiment that exists,
    which an audit never rewrites. Nothing is created or changed."""

    root = tmp_path / "experiments"
    monkeypatch.setattr(run_audit_session, "EXPERIMENTS_ROOT", root)
    existing = root / "audit_existing_test" / "hitl"
    existing.mkdir(parents=True)
    (existing / "params.json").write_text('{"experiment_id": "audit_existing_test"}', encoding="utf-8")
    (existing / "status.json").write_text('{"schema_version": 1, "state": "completed"}', encoding="utf-8")
    record = {path: path.read_bytes() for path in existing.iterdir()}
    request = {**_documented_request(), "experiment_id": "audit_refused_test"}
    path = tmp_path / "request.json"
    for extra, message in (
        ({"max_research_minute": 20}, "unknown experiment parameters: max_research_minute"),
        ({"agent_sandbox_image": "x"}, "console-managed parameters are not accepted: agent_sandbox_image"),
        ({"experiment_id": "audit_existing_test"}, "experiment 'audit_existing_test' already exists"),
    ):
        path.write_text(json.dumps({**request, **extra}), encoding="utf-8")
        with pytest.raises(SystemExit) as refused:
            run_audit_session.main(["--request", str(path)])
        assert refused.value.code == 2
        assert message in capsys.readouterr().err
    assert [entry.name for entry in root.iterdir()] == ["audit_existing_test"]
    assert {path: path.read_bytes() for path in existing.iterdir()} == record


def test_a_running_audit_is_a_live_worker_to_the_console(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While the audited session runs, its process is the experiment's live
    worker, published by the worker's own status reporter: the console offers
    no resume, a resume request starts nothing and a start is refused, as for a
    live detached worker. When the run ends the status is what the reporter
    wrote last."""

    root = tmp_path / "experiments"
    request = _documented_request()
    directory = root / str(request["experiment_id"])
    manager = manager_module.ExperimentManager(run_audit_session.REPO_ROOT, root)

    class SessionEnded(Exception):
        pass

    def session(*args: object, **kwargs: object) -> None:
        # Asserted first, so a regression fails here instead of spawning a worker.
        state = experiment_state(directory)
        assert (state["worker_alive"], state["resumable"]) == (True, False)
        assert "spawned" not in manager.control(directory.name, "resume")
        with pytest.raises(manager_module.ManagerError, match="already has a live worker"):
            manager.start_worker(directory.name)
        raise SessionEnded

    monkeypatch.setattr(run_audit_session, "EXPERIMENTS_ROOT", root)
    monkeypatch.setattr(run_audit_session, "resolve_worker_options", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_audit_session, "load_worker_options", session)
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    with pytest.raises(SessionEnded):
        run_audit_session.main(["--request", str(path), "--local-dev"])

    status = read_json_object(directory / "hitl/status.json")
    assert (status["state"], status["pid"], status["pid_start_ticks"]) == (
        "initializing",
        os.getpid(),
        proc_start_ticks(os.getpid()),
    )


def test_the_one_assembly_builds_every_gateway_by_its_role(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The role builder owns each role's settings (the compaction gateway's
    single attempt among them), and every surface that assembles an
    experiment asks it for the three roles by name, because there is exactly
    one assembly."""

    roles: list[tuple[str, dict[str, object]]] = []

    def build_gateway(role: str, **kwargs: object) -> object:
        roles.append((role, kwargs))
        return object()

    _stub_the_pit_release(monkeypatch)
    monkeypatch.setattr(
        worker_module, "LLMResearchDeveloper", lambda **kwargs: SimpleNamespace(**kwargs)
    )
    monkeypatch.setattr(
        worker_module,
        "ExperimentPipeline",
        lambda *args, **kwargs: SimpleNamespace(**kwargs),
    )
    options = _options(tmp_path)
    options.llm.build_gateway = build_gateway

    _build(options)

    assert roles == [("main", {}), ("subagent", {}), ("compact", {})]


def test_the_assembled_session_mounts_the_image_refs_and_memory_it_was_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--sandbox-image has to reach the research developer, and the strategy
    wall clock the Agent is promised has to be the one the options carry rather
    than a library default."""

    captured: dict[str, dict[str, object]] = {}

    def capture(name: str):
        def build(**kwargs: object) -> object:
            captured[name] = kwargs
            return object()

        return build

    _stub_the_pit_release(monkeypatch)
    monkeypatch.setattr(worker_module, "LLMResearchDeveloper", capture("developer"))
    monkeypatch.setattr(
        worker_module,
        "ExperimentPipeline",
        lambda *args, **kwargs: SimpleNamespace(**kwargs),
    )

    options = _options(tmp_path)
    build = _build(options)

    assert build.trading_days == ["20240102"]
    assert build.pipeline.evaluator.sandbox.spec.image == "audit-image:test"
    assert build.pipeline.evaluator.sandbox.fit_timeout_seconds == 1800
    developer = captured["developer"]
    assert developer["sandbox_spec"] is options.agent_sandbox
    assert developer["evaluator"] is build.pipeline.evaluator
    assert developer["workspace_reference"] == "configs/workspace_refs/pack"
    assert developer["skill_library"] == "curated"
    assert developer["repo_root"] == tmp_path
    # The parent and its children each ask for their own model's longest reply.
    assert developer["max_response_tokens"] == 128_000
    assert developer["subagent_max_response_tokens"] == 384_000


def test_the_pipeline_uses_the_experiments_own_pit_view_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The seed is the experiment's resolved one, not a hardcoded default.

    An experiment whose dataset selection needs its own prebuilt tree must read that
    tree here too.
    """

    captured: dict[str, object] = {}

    def build_provider(**kwargs: object) -> object:
        captured.update(kwargs)
        raise _ProviderConstructed

    monkeypatch.setattr(
        worker_module, "ResearchPITSnapshotProvider", build_provider
    )
    options = _options(
        tmp_path,
        pit_views_seed=tmp_path / "data/pit_views_seed_ext",
    )

    with pytest.raises(_ProviderConstructed):
        _build(options)

    assert captured["pit_views_seed"] == tmp_path / "data/pit_views_seed_ext"
