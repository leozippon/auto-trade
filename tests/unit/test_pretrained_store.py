"""The pretrained-model store: a generation pinned at experiment creation, and only that generation mounted.

Every test runs against a fixture store, the one ``tests/conftest.py`` points
``environment.pretrained.PRETRAINED_STORE`` at or one of two generations built
here in a temporary directory; none touches the host weights.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from autotrade.environment import pretrained
from autotrade.environment.executor import (
    CONTAINER_PRETRAINED_DIR,
    DockerStrategyExecutor,
    StrategyExecutionError,
)
from autotrade.environment.pretrained import (
    PretrainedStoreError,
    manifest_digest,
    pretrained_pin,
    require_pretrained_store,
)
from autotrade.environment.sandbox import (
    PRETRAINED_SESSION_MOUNT,
    DockerSandbox,
    LocalSandbox,
    SandboxConfig,
    SandboxSpec,
)
from autotrade.environment.strategy import CN_TZ, AccountSnapshot, StrategyContext
from autotrade.environment.strategy_loader import (
    StrategyLoadError,
    validate_strategy_source,
)
from autotrade.paper.book import create_book
from autotrade.paper.engine import DailyPaperEngine
from autotrade.pipelines.config import DEFAULT_RESEARCH_GEOMETRY
from autotrade.pipelines.worker import (
    resolve_worker_options,
    strategy_sandbox_from_spec,
)
from autotrade.webui.manager import ExperimentManager
from autotrade.webui.server import create_app
from tests.unit.support.acceptance_fixture import CREATE_RULES, NO_SEED
from tests.unit.support.fixtures_sandbox import real_docker
from tests.unit.support.gpu_probe import stubbed_gpu_probe
from tests.unit.support.paper_book_fixture import paper_root
from tests.unit.support.webui_research_experiment import build_experiment

OTHER_PIN = "0" * 64


def _strategy(directory: Path) -> Path:
    path = directory / "main.py"
    path.write_text("def generate_orders(context):\n    return []\n", encoding="utf-8")
    return path


def _generation(store: Path, files: dict[str, bytes]) -> str:
    """Install a generation holding ``files`` in ``store``: its directory named by
    the digest of the manifest written over exactly those files. Its pin."""

    manifest = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items()))
    pin = hashlib.sha256(manifest.encode()).hexdigest()
    for name, data in files.items():
        path = store / pin / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (store / pin / pretrained.MANIFEST_NAME).write_text(manifest, encoding="utf-8")
    return pin


def _make_current(store: Path, target: str) -> None:
    link = store / pretrained.CURRENT_NAME
    link.unlink(missing_ok=True)
    link.symlink_to(target)


@pytest.fixture
def generations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str, str]:
    """This test's store, its older generation and its current one, which added a
    model directory and replaced one of the older generation's files."""

    store = tmp_path / "pretrained"
    older = _generation(store, {"TinyModel/config.json": b"{}\n", "TinyModel/tokenizer.json": b"older\n"})
    current = _generation(
        store,
        {
            "TinyModel/config.json": b"{}\n",
            "TinyModel/tokenizer.json": b"current\n",
            "AddedModel/model.safetensors": b"weights",
        },
    )
    _make_current(store, current)
    monkeypatch.setattr(pretrained, "PRETRAINED_STORE", store)
    return store.resolve(), older, current


# ----- the store, its generations and the pin -----


def test_a_pin_resolves_to_its_own_generation_whatever_is_current(generations: tuple[Path, str, str]) -> None:
    store, older, current = generations
    # The pin is the digest of a generation's manifest; a new experiment pins the current one.
    assert current == hashlib.sha256((store / current / "MANIFEST.sha256").read_bytes()).hexdigest()
    assert manifest_digest() == current
    assert require_pretrained_store(current) == store / current
    # A party pinned earlier gets its own generation's directory: what the store
    # gained later is not in it, and a file replaced later reads as it did.
    mounted = require_pretrained_store(older)
    assert mounted == store / older
    assert sorted(path.relative_to(mounted).as_posix() for path in mounted.rglob("*")) == [
        "MANIFEST.sha256",
        "TinyModel",
        "TinyModel/config.json",
        "TinyModel/tokenizer.json",
    ]
    assert (mounted / "TinyModel" / "tokenizer.json").read_bytes() == b"older\n"
    assert (store / current / "TinyModel" / "tokenizer.json").read_bytes() == b"current\n"


def test_a_pin_the_store_cannot_reproduce_is_refused(generations: tuple[Path, str, str], tmp_path: Path) -> None:
    store, older, current = generations
    with pytest.raises(
        PretrainedStoreError,
        match=f"does not hold generation {OTHER_PIN}, which this experiment or book pinned",
    ):
        require_pretrained_store(OTHER_PIN)
    with pytest.raises(PretrainedStoreError, match=f"does not hold generation {current}"):
        require_pretrained_store(current, tmp_path / "missing")
    # A pin names a directory of the store and is never a path into or out of it.
    for not_a_pin in ("", "current", f"../pretrained/{older}", f"{current}/AddedModel"):
        with pytest.raises(PretrainedStoreError, match="names no generation"):
            require_pretrained_store(not_a_pin)
    # A directory whose manifest no longer hashes to its name is not that generation.
    (store / older / "MANIFEST.sha256").write_text("rewritten\n", encoding="utf-8")
    rewritten = hashlib.sha256(b"rewritten\n").hexdigest()
    with pytest.raises(
        PretrainedStoreError,
        match=rf"is not generation {older}: its MANIFEST\.sha256 has digest {rewritten}",
    ):
        require_pretrained_store(older)
    assert require_pretrained_store(current) == store / current


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (lambda store, current: (store / "current").unlink(), "names no current generation"),
        (lambda store, current: _make_current(store, OTHER_PIN), f"does not hold generation {OTHER_PIN}"),
        (lambda store, current: _make_current(store, f"{current}/AddedModel"), "names no generation"),
        (
            lambda store, current: (store / current / "MANIFEST.sha256").write_text("rewritten\n", encoding="utf-8"),
            "is not generation",
        ),
    ],
    ids=["no link", "a generation the store does not hold", "not a generation", "a rewritten manifest"],
)
def test_a_store_whose_current_link_names_no_whole_generation_pins_nothing(
    generations: tuple[Path, str, str], damage, reason: str
) -> None:
    store, _older, current = generations
    damage(store, current)
    with pytest.raises(PretrainedStoreError, match=reason):
        manifest_digest()


def test_a_missing_store_and_one_laid_out_as_before_generations_name_no_current_generation(tmp_path: Path) -> None:
    flat = tmp_path / "flat"
    (flat / "TinyModel").mkdir(parents=True)
    (flat / "TinyModel" / "config.json").write_bytes(b"{}\n")
    digest = hashlib.sha256(b"{}\n").hexdigest()
    (flat / "MANIFEST.sha256").write_text(f"{digest}  TinyModel/config.json\n", encoding="utf-8")
    for store in (flat, tmp_path / "missing"):
        with pytest.raises(
            PretrainedStoreError,
            match=r"names no current generation .*one directory per generation.*a `current` link to the newest",
        ):
            manifest_digest(store)
    # Nor does a party pinned to the flat store's own manifest get the flat store: only a
    # generation's directory is ever mounted, never the store's root.
    flat_pin = hashlib.sha256((flat / "MANIFEST.sha256").read_bytes()).hexdigest()
    with pytest.raises(PretrainedStoreError, match=f"does not hold generation {flat_pin}"):
        require_pretrained_store(flat_pin, flat)


def test_a_pin_is_empty_or_a_sha256_hex_digest() -> None:
    assert pretrained_pin(None) == pretrained_pin("") == ""
    assert pretrained_pin(OTHER_PIN) == OTHER_PIN
    for bad in ("abc", OTHER_PIN.upper().replace("0", "A"), 7, OTHER_PIN + "0"):
        with pytest.raises(ValueError, match="pretrained_manifest_sha256"):
            pretrained_pin(bad)
    with pytest.raises(ValueError, match="pretrained_manifest_sha256"):
        SandboxConfig(spec=SandboxSpec(gpu=None, pretrained_manifest_sha256="abc"))


# ----- strategy containers -----


def test_a_pinned_strategy_container_mounts_only_its_generation_read_only(
    tmp_path: Path, generations: tuple[Path, str, str]
) -> None:
    store, older, current = generations
    strategy = _strategy(tmp_path)
    with patch.object(DockerStrategyExecutor, "_start"):
        pinned = {
            pin: DockerStrategyExecutor(
                strategy, SandboxConfig(spec=SandboxSpec(gpu=None, pretrained_manifest_sha256=pin))
            )
            for pin in (older, current)
        }
        unpinned = DockerStrategyExecutor(strategy)
    for pin, executor in pinned.items():
        # One mount out of the store: the pinned generation's directory, whatever
        # is current, and neither the store itself nor another generation.
        assert [item for item in executor.docker_command() if str(store) in item] == [
            f"type=bind,src={store / pin},dst={CONTAINER_PRETRAINED_DIR},readonly"
        ]
        assert executor.context_pretrained_dir == CONTAINER_PRETRAINED_DIR == "/strategy-data/pretrained"
    # An experiment or book from before the store: exactly the boundary it had.
    assert not any(CONTAINER_PRETRAINED_DIR in item for item in unpinned.docker_command())
    assert unpinned.context_pretrained_dir == ""
    context = StrategyContext(
        inference_at=datetime(2026, 1, 2, 8, 30, tzinfo=CN_TZ),
        bars=(),
        account=AccountSnapshot(cash=1.0, positions={}),
        pretrained_dir=CONTAINER_PRETRAINED_DIR,
    )
    assert pinned[older]._context_record(context)["pretrained_dir"] == CONTAINER_PRETRAINED_DIR
    with pytest.raises(StrategyExecutionError, match="pretrained_dir without a mount"):
        unpinned._context_record(context)
    for executor in (*pinned.values(), unpinned):
        executor.close()


def test_no_strategy_container_starts_without_its_pinned_generation(
    tmp_path: Path, generations: tuple[Path, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    store, older, current = generations
    strategy = _strategy(tmp_path)
    (store / older / "MANIFEST.sha256").write_text("rewritten\n", encoding="utf-8")
    for root, pin, reason in (
        (store, OTHER_PIN, "does not hold generation"),
        (store, older, "is not generation"),
        (tmp_path / "gone", current, "does not hold generation"),
    ):
        monkeypatch.setattr(pretrained, "PRETRAINED_STORE", root)
        with (
            patch.object(DockerStrategyExecutor, "_start") as start,
            pytest.raises(StrategyExecutionError, match=reason),
        ):
            DockerStrategyExecutor(strategy, SandboxConfig(spec=SandboxSpec(gpu=None, pretrained_manifest_sha256=pin)))
        start.assert_not_called()


@real_docker
def test_a_real_strategy_container_reads_its_own_generation_and_nothing_the_store_gained_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through Docker: the bind is the pinned generation's directory, so a strategy
    pinned to the older generation reads that generation's bytes of a file
    replaced since and cannot open a model added since."""

    image = "autotrade-sandbox:latest"
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False).returncode:
        pytest.skip(f"local sandbox image is unavailable: {image}")

    def weights(value: float) -> bytes:
        buffer = io.BytesIO()
        np.save(buffer, np.array([value]))
        return buffer.getvalue()

    store = tmp_path / "pretrained"
    older = _generation(store, {"TinyModel/weights.npy": weights(1.0)})
    current = _generation(store, {"TinyModel/weights.npy": weights(2.0), "AddedModel/weights.npy": weights(3.0)})
    _make_current(store, current)
    for path in store.rglob("*"):  # the container's user is not this one
        if not path.is_symlink():
            path.chmod(0o755 if path.is_dir() else 0o644)
    monkeypatch.setattr(pretrained, "PRETRAINED_STORE", store)
    package = tmp_path / "output"
    package.mkdir()
    (package / "main.py").write_text(
        "import numpy as np\n\n\n"
        "def generate_orders(context):\n"
        "    seen = [float(np.load(context.pretrained_dir + '/TinyModel/weights.npy')[0])]\n"
        "    try:\n"
        "        seen.append(float(np.load(context.pretrained_dir + '/AddedModel/weights.npy')[0]))\n"
        "    except OSError:\n"
        "        seen.append(-1.0)\n"
        "    np.save(context.state_dir + '/seen.npy', np.array(seen))\n"
        "    return []\n",
        encoding="utf-8",
    )
    package.chmod(0o755)
    seen = {}
    for pin in (older, current):
        state = tmp_path / f"state_{pin[:8]}"
        state.mkdir()
        state.chmod(0o777)
        executor = DockerStrategyExecutor(
            package / "main.py",
            SandboxConfig(spec=SandboxSpec(gpu=None, pretrained_manifest_sha256=pin)),
            state_dir=state,
        )
        try:
            executor.execute(
                StrategyContext(
                    inference_at=datetime(2026, 1, 2, 8, 30, tzinfo=CN_TZ),
                    bars=(),
                    account=AccountSnapshot(cash=1.0, positions={}),
                    state_dir=executor.context_state_dir,
                    pretrained_dir=executor.context_pretrained_dir,
                )
            )
        finally:
            executor.close()
        seen[pin] = np.load(state / "seen.npy").tolist()
    assert seen == {older: [1.0, -1.0], current: [2.0, 3.0]}


def test_the_validator_roots_model_directories_like_every_other_file() -> None:
    reads = (
        "def generate_orders(context):\n"
        "    from transformers import AutoModelForCausalLM\n"
        "    root = context.pretrained_dir + '/Qwen3.5-0.8B'\n"
        "    AutoModelForCausalLM.from_pretrained(f'{context.pretrained_dir}/Qwen3-0.6B', dtype=None)\n"
        "    AutoModelForCausalLM.from_pretrained(root).save_pretrained(context.state_dir + '/adapter')\n"
        "    return []\n"
    )
    validate_strategy_source(reads)
    for source, reason in (
        # The session's path, or the container's spelled out, is not the context.
        ("AutoModelForCausalLM.from_pretrained('/mnt/pretrained/Qwen3-0.6B')", "absolute path literal"),
        ("AutoModelForCausalLM.from_pretrained('/strategy-data/pretrained/Qwen3-0.6B')", "context.pretrained_dir"),
        ("model.save_pretrained(context.pretrained_dir + '/x')", "mounted read-only"),
        ("torch.save(model, context.pretrained_dir + '/x.pt')", "mounted read-only"),
    ):
        with pytest.raises(StrategyLoadError, match=reason):
            validate_strategy_source(
                "import torch\nfrom transformers import AutoModelForCausalLM\n"
                f"def generate_orders(context):\n    model = None\n    {source}\n    return []\n"
            )


@pytest.mark.parametrize(
    ("directory", "allowed_spellings", "authors_spellings"),
    [
        # Kronos's authors load it through huggingface_hub (disallowed) and safetensors (allowed).
        (
            "Kronos-Tokenizer-base",
            ("from safetensors.torch import load_file",),
            (("from huggingface_hub import PyTorchModelHubMixin", "huggingface_hub"),),
        ),
        # Chronos-2's authors' package imports chronos and packaging (disallowed) plus copy/contextlib (allowed).
        (
            "/chronos-2",
            ("import copy", "import contextlib"),
            (
                ("from chronos import Chronos2Pipeline", "chronos"),
                ("from packaging import version", "packaging"),
            ),
        ),
    ],
    ids=["kronos", "chronos-2"],
)
def test_the_contract_loads_a_model_without_a_transformers_class_only_through_libraries_a_strategy_may_import(
    directory: str,
    allowed_spellings: tuple[str, ...],
    authors_spellings: tuple[tuple[str, str], ...],
) -> None:
    """Kronos and Chronos-2 have no transformers class, and their authors' code
    imports what no strategy may: the contract's block for each clears the
    static gate as a package module, the authors' spellings do not."""
    readme = (Path(__file__).resolve().parents[2] / "configs" / "agent_output_template" / "README.md").read_text(encoding="utf-8")
    blocks = [block for block in re.findall(r"```python\n(.*?)```", readme, re.DOTALL) if directory in block]
    assert len(blocks) == 1
    package = frozenset({"lib"})
    validate_strategy_source(blocks[0], local_modules=package, entrypoints=False)
    for spelling in allowed_spellings:
        validate_strategy_source(f"{spelling}\n{blocks[0]}", local_modules=package, entrypoints=False)
    for spelling, module in authors_spellings:
        with pytest.raises(StrategyLoadError, match=f"unsupported module: {module}"):
            validate_strategy_source(f"{spelling}\n{blocks[0]}", local_modules=package, entrypoints=False)


# ----- the session container -----


def test_a_pinned_session_mounts_only_its_generation_and_refuses_one_the_store_lacks(
    tmp_path: Path, generations: tuple[Path, str, str]
) -> None:
    store, older, _current = generations
    local = LocalSandbox(tmp_path / "session")
    local.prepare_layout()
    completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="container\n", stderr="")
    started = DockerSandbox(local, SandboxSpec(gpu=None, pretrained_manifest_sha256=older))
    with (
        patch("autotrade.environment.sandbox.probe_image_runtime", return_value={}),
        patch("autotrade.environment.sandbox.subprocess.run", return_value=completed) as run,
    ):
        started.start()
    command = run.call_args.args[0]
    # The generation the experiment pinned, though a newer one is current.
    assert [item for item in command if str(store) in item] == [
        f"type=bind,src={store / older},dst={PRETRAINED_SESSION_MOUNT},readonly"
    ]
    assert PRETRAINED_SESSION_MOUNT == "/mnt/pretrained"
    record = json.loads(local.paths.runtime_env.read_text(encoding="utf-8"))
    assert record["sandbox_spec"]["pretrained_manifest_sha256"] == older
    assert not any(PRETRAINED_SESSION_MOUNT in item for item in DockerSandbox(local, SandboxSpec(gpu=None)).docker_command())
    refused = DockerSandbox(local, SandboxSpec(gpu=None, pretrained_manifest_sha256=OTHER_PIN))
    with (
        patch("autotrade.environment.sandbox.probe_image_runtime") as probe,
        patch("autotrade.environment.sandbox.subprocess.run") as run,
        pytest.raises(PretrainedStoreError, match="does not hold generation"),
    ):
        refused.start()
    probe.assert_not_called()
    run.assert_not_called()


# ----- creation, worker options and Paper accounts -----


def _create(client: TestClient, experiment_id: str, **params: object):
    with stubbed_gpu_probe(), patch.object(ExperimentManager, "start_worker", return_value={}):
        return client.post(
            "/api/experiments",
            json={"params": {"experiment_id": experiment_id, **DEFAULT_RESEARCH_GEOMETRY.to_record(), **CREATE_RULES, **NO_SEED, **params}},
        )


def test_the_console_pins_the_current_generation_and_a_request_cannot(
    tmp_path: Path, generations: tuple[Path, str, str]
) -> None:
    store, older, current = generations
    client = TestClient(create_app(tmp_path))

    def pinned(experiment_id: str) -> str:
        params = json.loads((tmp_path / "experiments" / experiment_id / "hitl/params.json").read_text(encoding="utf-8"))
        return params["pretrained_manifest_sha256"]

    _make_current(store, older)
    assert _create(client, "earlier").status_code == 200
    # A generation made current later reaches only experiments created after it.
    _make_current(store, current)
    assert _create(client, "later").status_code == 200
    assert (pinned("earlier"), pinned("later")) == (older, current)
    chosen = _create(client, "chosen", pretrained_manifest_sha256=OTHER_PIN)
    assert chosen.status_code == 400
    assert "pretrained_manifest_sha256" in chosen.text
    # A host whose store names no whole current generation creates nothing.
    _make_current(store, OTHER_PIN)
    dangling = _create(client, "dangling")
    assert dangling.status_code == 400
    assert "does not hold generation" in dangling.text
    (store / "current").unlink()
    storeless = _create(client, "storeless")
    assert storeless.status_code == 400
    assert "names no current generation" in storeless.text
    for refused in ("chosen", "dangling", "storeless"):
        assert not (tmp_path / "experiments" / refused).exists()


def test_the_pin_reaches_the_session_and_every_strategy_container(tmp_path: Path) -> None:
    experiment = build_experiment(tmp_path / "experiments", "exp", "created")
    params = json.loads((experiment / "hitl/params.json").read_text(encoding="utf-8"))

    def spec(**extra: object) -> SandboxSpec:
        options = resolve_worker_options(
            {**params, **extra}, experiment_dir=experiment, repo_root=tmp_path, preflight=True
        )
        assert options.agent_sandbox is not None
        return options.agent_sandbox

    pinned = spec(pretrained_manifest_sha256=OTHER_PIN)
    assert pinned.pretrained_manifest_sha256 == OTHER_PIN
    strategy = strategy_sandbox_from_spec(pinned, fit_timeout_seconds=60)
    assert strategy.spec.pretrained_manifest_sha256 == OTHER_PIN
    assert spec().pretrained_manifest_sha256 == ""
    with pytest.raises(ValueError, match="pretrained_manifest_sha256"):
        spec(pretrained_manifest_sha256="latest")


def _registered_experiment(tmp_path: Path, pin: str) -> Path:
    """An experiment with a Paper candidate whose parameters pin generation ``pin``."""

    experiment = build_experiment(tmp_path / "experiments", "exp", "registered_with_record")
    path = experiment / "hitl/params.json"
    params = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**params, "pretrained_manifest_sha256": pin}), encoding="utf-8")
    return experiment


def _engine(tmp_path: Path, sandbox: SandboxConfig) -> DailyPaperEngine:
    return DailyPaperEngine(
        strategy_path=_strategy(tmp_path),
        strategy_revision="strategy_research_abc",
        state_root=tmp_path / "book",
        data_factory=lambda start, target: pytest.fail("no data before the store check"),
        sandbox=sandbox,
    )


def test_a_book_keeps_its_experiments_generation_whatever_is_current(
    tmp_path: Path, generations: tuple[Path, str, str]
) -> None:
    store, older, _current = generations
    book = create_book(
        paper_root(tmp_path) / "exp",
        experiment_dir=_registered_experiment(tmp_path, older),
        artifact_id="strategy_research_abc",
        repo_root=tmp_path,
    )
    assert book.sandbox.spec.pretrained_manifest_sha256 == older
    record = json.loads((book.root / "book.json").read_text(encoding="utf-8"))
    assert record["sandbox"]["spec"]["pretrained_manifest_sha256"] == older
    # Its runs are accepted and mount the generation it pinned, not the current one.
    _engine(tmp_path, book.sandbox)
    assert require_pretrained_store(book.sandbox.spec.pretrained_manifest_sha256) == store / older


def test_no_book_is_opened_on_a_store_that_lacks_its_experiments_generation(tmp_path: Path) -> None:
    root = paper_root(tmp_path) / "exp"
    with pytest.raises(
        ValueError,
        match=f"exp cannot run its strategy on this host: .*does not hold generation {OTHER_PIN}",
    ):
        create_book(
            root,
            experiment_dir=_registered_experiment(tmp_path, OTHER_PIN),
            artifact_id="strategy_research_abc",
            repo_root=tmp_path,
        )
    assert not root.exists()


def test_a_paper_run_needs_the_generation_its_book_pinned(tmp_path: Path, generations: tuple[Path, str, str]) -> None:
    _store, older, current = generations
    for pin in (older, current, ""):
        _engine(tmp_path, SandboxConfig(spec=SandboxSpec(gpu=None, pretrained_manifest_sha256=pin)))
    with pytest.raises(PretrainedStoreError, match="does not hold generation"):
        _engine(tmp_path, SandboxConfig(spec=SandboxSpec(gpu=None, pretrained_manifest_sha256=OTHER_PIN)))
