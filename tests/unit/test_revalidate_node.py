"""The node replay outside a session: what it refuses before replaying, and
where a reading goes. The replay itself is the evaluator's, tested with it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from autotrade.pipelines.ledger import LEDGER_RECORD_SCHEMA_VERSION
from scripts.experiments import revalidate_node as tool

STEP = "research__session_ref_a__run_ref_b__valid_012"


def _experiment(root: Path, *, tamper: bool = False) -> Path:
    """A finished experiment with one recorded Step and its revision."""

    experiment = root / "experiment"
    revision = experiment / "artifacts" / "strategy" / "revisions" / "revision_1"
    files = {"output/main.py": "SEED_BASE = 1000\nMODE = 'x'\n", "output/lib.py": "def f(seed=1000):\n    return seed\n"}
    entries = []
    for path, text in files.items():
        (revision / path).parent.mkdir(parents=True, exist_ok=True)
        (revision / path).write_text(text, encoding="utf-8")
        entries.append({"path": path, "sha256": hashlib.sha256(text.encode()).hexdigest()})
    (revision / "manifest.json").write_text(json.dumps({"fingerprint": "fp", "files": entries}), encoding="utf-8")
    if tamper:
        (revision / "output/lib.py").write_text("def f(seed=2000):\n    return seed\n", encoding="utf-8")
    ledger = experiment / "ledgers" / "experiment_ledger.jsonl"
    ledger.parent.mkdir(parents=True)
    row = {"step_id": STEP, "revision_id": "revision_1", "fingerprint": "fp"}
    session = {
        "schema_version": LEDGER_RECORD_SCHEMA_VERSION,
        "record_type": "research_session",
        "experiment_end": {"status": "no_deliverable"},
        "steps": [row],
    }
    ledger.write_text(json.dumps(session) + "\n", encoding="utf-8")
    (experiment / "hitl").mkdir()
    params = {"experiment_id": "experiment", "alpha": 0.05, "research_years": 1}
    (experiment / "hitl" / "params.json").write_text(json.dumps(params), encoding="utf-8")
    return experiment


def test_a_reading_goes_below_runtime_revalidate_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert tool.REVALIDATE_ROOT == tool.REPO_ROOT / ".runtime" / "revalidate"
    monkeypatch.setattr(tool, "REVALIDATE_ROOT", tmp_path)
    assert tool.label_dir("experiment", "valid_012", "exact") == tmp_path / "experiment" / "valid_012" / "exact"
    (tmp_path / "experiment" / "valid_012" / "exact").mkdir(parents=True)
    with pytest.raises(ValueError, match="already used"):
        tool.label_dir("experiment", "valid_012", "exact")
    for label in ("", "../hitl", "a/b", ".hidden"):
        with pytest.raises(ValueError, match="label must match"):
            tool.label_dir("experiment", "valid_012", label)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--max-days", "0"], "--max-days must be positive"),
        (["--start-day", "2024-07-01"], "--start-day must be YYYYMMDD"),
        (["--slippage-bps", "-1"], "--slippage-bps must be in [0, 10000)"),
        (["--seed", "x"], "argument --seed: invalid int value: 'x'"),
        (["--gpus", "1"], "argument --gpus: invalid choice: 1"),
    ],
)
def test_bad_arguments_are_refused(
    extra: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        tool.main(["--experiment", "experiment", "--node", "valid_012", "--label", "l", *extra])
    assert exit_info.value.code == 2
    assert f"error: {message}" in capsys.readouterr().err


def test_a_refused_node_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    experiment = _experiment(tmp_path)
    before = sorted(path.relative_to(experiment) for path in experiment.rglob("*"))
    monkeypatch.setattr(tool, "EXPERIMENTS_ROOT", tmp_path)
    monkeypatch.setattr(tool, "REVALIDATE_ROOT", tmp_path / "revalidate")
    assert tool.main(["--experiment", "experiment", "--node", "valid_099", "--label", "l"]) == 2
    assert not (tmp_path / "revalidate").exists()
    assert sorted(path.relative_to(experiment) for path in experiment.rglob("*")) == before


def test_an_experiment_without_research_years_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its full span would otherwise be every year of the geometry: a record
    without its research years is refused, as its worker refuses it."""

    experiment = _experiment(tmp_path)
    (experiment / "hitl" / "params.json").write_text(json.dumps({"experiment_id": "experiment", "alpha": 0.05}), encoding="utf-8")
    before = sorted(path.relative_to(experiment) for path in experiment.rglob("*"))
    monkeypatch.setattr(tool, "EXPERIMENTS_ROOT", tmp_path)
    monkeypatch.setattr(tool, "REVALIDATE_ROOT", tmp_path / "revalidate")
    assert tool.main(["--experiment", "experiment", "--node", "valid_012", "--label", "l"]) == 2
    assert "lack the required research_years" in capsys.readouterr().err
    assert not (tmp_path / "revalidate").exists()
    assert sorted(path.relative_to(experiment) for path in experiment.rglob("*")) == before


def test_a_replay_is_resolved_without_the_experiments_reference_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A replay mounts no reference workspace, so the worker's resolution is
    handed none and an experiment whose Pack has left the repository is
    replayed all the same."""

    experiment = _experiment(tmp_path)
    params_path = experiment / "hitl" / "params.json"
    params = json.loads(params_path.read_text(encoding="utf-8"))
    params["workspace_reference"] = "configs/workspace_refs/retired_pack"
    params_path.write_text(json.dumps(params), encoding="utf-8")
    monkeypatch.setattr(tool, "EXPERIMENTS_ROOT", tmp_path)
    monkeypatch.setattr(tool, "REVALIDATE_ROOT", tmp_path / "revalidate")
    resolved: dict[str, object] = {}

    def resolve(replayed: dict[str, object], **_paths: object) -> None:
        resolved.update(replayed)
        raise RuntimeError("stop before the replay")

    monkeypatch.setattr(tool, "resolve_worker_options", resolve)
    with pytest.raises(RuntimeError, match="stop before the replay"):
        tool.main(["--experiment", "experiment", "--node", "valid_012", "--label", "l"])
    assert resolved["workspace_reference"] == ""
    assert resolved["research_years"] == params["research_years"]


def test_the_step_is_named_by_id_or_handle_in_the_session_that_ended_research(tmp_path: Path) -> None:
    records = [json.loads(line) for line in (_experiment(tmp_path) / "ledgers" / "experiment_ledger.jsonl").open()]
    assert tool.session_step(records, "valid_012")["step_id"] == STEP
    assert tool.session_step(records, STEP)["revision_id"] == "revision_1"
    with pytest.raises(ValueError, match="names 0 Steps"):
        tool.session_step(records, "valid_013")
    with pytest.raises(ValueError, match="no research session"):
        tool.session_step([{**records[0], "experiment_end": None}], "valid_012")


def test_only_the_recorded_bytes_are_replayed(tmp_path: Path) -> None:
    experiment = _experiment(tmp_path)
    row = {"revision_id": "revision_1", "fingerprint": "fp"}
    revision = tool.copy_revision(experiment, row, tmp_path / "copy")
    assert (revision.output_path / "main.py").read_text(encoding="utf-8").startswith("SEED_BASE = 1000")
    with pytest.raises(ValueError, match="not the bytes the ledger recorded"):
        tool.copy_revision(experiment, {**row, "fingerprint": "other"}, tmp_path / "copy2")
    with pytest.raises(ValueError, match="differs from its manifest"):
        tool.copy_revision(_experiment(tmp_path / "tampered", tamper=True), row, tmp_path / "copy3")


def test_a_seed_changes_the_one_seed_line_only(tmp_path: Path) -> None:
    revision = tool.copy_revision(_experiment(tmp_path), {"revision_id": "revision_1", "fingerprint": "fp"}, tmp_path / "c")
    assert tool.set_seed(revision.output_path, 2000) == "main.py: SEED_BASE = 2000"
    assert (revision.output_path / "main.py").read_text(encoding="utf-8") == "SEED_BASE = 2000\nMODE = 'x'\n"
    assert (revision.output_path / "lib.py").read_text(encoding="utf-8") == "def f(seed=1000):\n    return seed\n"
    (revision.output_path / "extra.py").write_text("FIT_SEED = 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="2 seed lines"):
        tool.set_seed(revision.output_path, 4000)


def test_a_variant_replays_its_own_files_and_records_the_diff(tmp_path: Path) -> None:
    revision = tool.copy_revision(_experiment(tmp_path), {"revision_id": "revision_1", "fingerprint": "fp"}, tmp_path / "c")
    variant = tmp_path / "variant"
    variant.mkdir()
    (variant / "main.py").write_text("SEED_BASE = 1000\nMODE = 'y'\n", encoding="utf-8")
    (variant / "lib.py").write_text("def f(seed=1000):\n    return seed\n", encoding="utf-8")
    record = tool.use_variant(revision.output_path, variant)
    assert "-MODE = 'x'\n+MODE = 'y'" in record["diff"] and "lib.py" not in record["diff"]
    assert (revision.output_path / "main.py").read_text(encoding="utf-8").endswith("MODE = 'y'\n")
    with pytest.raises(ValueError, match="holds the recorded bytes"):
        tool.use_variant(revision.output_path, variant)
