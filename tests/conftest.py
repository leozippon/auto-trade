"""Pin THIS repo's src ahead of any sibling editable install.

A sibling checkout pip-installed editable into the shared environment sorts
its .pth entry before ours, so bare `pytest` imported the sibling's
`autotrade` and 90 tests failed against foreign code. Tests must always run
against the tree they live in.
"""

import hashlib
import os
import stat
import sys
from pathlib import Path

import pytest

_SRC = str(Path(__file__).resolve().parents[1] / "src")
while _SRC in sys.path:
    sys.path.remove(_SRC)
sys.path.insert(0, _SRC)


def _restore_writable_tree(root: Path) -> None:
    """Add u+rwX as we descend so 000 / 0555 publish cannot block pytest
    basetemp retention or TemporaryDirectory cleanup."""
    try:
        info = root.lstat()
    except OSError:
        return
    if stat.S_ISLNK(info.st_mode):
        return
    try:
        os.chmod(root, stat.S_IMODE(info.st_mode) | stat.S_IRWXU)
    except OSError:
        return
    if not stat.S_ISDIR(info.st_mode):
        return
    try:
        with os.scandir(root) as entries:
            children = [Path(entry.path) for entry in entries]
    except OSError:
        return
    for child in children:
        _restore_writable_tree(child)


@pytest.fixture(scope="session")
def _fixture_pretrained_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A store of one generation, laid out as ``environment.pretrained`` reads it:
    the generation's directory named by its manifest's digest, and ``current``."""
    store = tmp_path_factory.mktemp("pretrained")
    manifest = "ca3d163bab055381827226140568f3bef7eaac187cebd76878e0b63e9e442356  TinyModel/config.json\n"
    generation = store / hashlib.sha256(manifest.encode()).hexdigest()
    (generation / "TinyModel").mkdir(parents=True)
    (generation / "TinyModel" / "config.json").write_text("{}\n", encoding="utf-8")
    (generation / "MANIFEST.sha256").write_text(manifest, encoding="utf-8")
    (store / "current").symlink_to(generation.name)
    return store


@pytest.fixture(autouse=True)
def _hermetic_pretrained_store(_fixture_pretrained_store: Path, monkeypatch: pytest.MonkeyPatch):
    """Every test sees a tiny fixture store, never the host's model weights:
    console creation pins it, and pinned containers compare against it."""
    from autotrade.environment import pretrained

    monkeypatch.setattr(pretrained, "PRETRAINED_STORE", _fixture_pretrained_store)


@pytest.fixture(autouse=True)
def _paper_image_on_host(monkeypatch: pytest.MonkeyPatch):
    """A Paper account a test opens finds its pinned sandbox image on the host:
    opening one asks Docker (``paper.book.create_book``), which a test host may
    lack or hold at another strategy runtime. The tests of that refusal put the
    real check back."""
    from autotrade.paper import book

    monkeypatch.setattr(book, "require_local_image", lambda _config: None)


@pytest.fixture(autouse=True)
def _restore_tmp_path_writable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    nested = tmp_path / "tmp"
    nested.mkdir()
    monkeypatch.setenv("TMPDIR", str(nested))
    monkeypatch.setenv("TEMP", str(nested))
    monkeypatch.setenv("TMP", str(nested))
    # The stubbed GPU rosters are L20 cards; a host that names another model
    # (``gpu.GPU_NAME_ENV``) must not move the suite's selections onto it.
    monkeypatch.delenv("AUTOTRADE_GPU_NAME", raising=False)
    yield
    _restore_writable_tree(tmp_path)


def pytest_sessionfinish(session, exitstatus):
    # Only this session's basetemp: the retained ``pytest-of-<user>`` root is
    # shared with every other pytest process of the same user, and walking it
    # would lift the 0600/0444 modes a concurrent session is asserting on.
    factory = getattr(session.config, "_tmp_path_factory", None)
    if factory is None:
        return
    root = Path(factory.getbasetemp())
    if root.is_dir():
        _restore_writable_tree(root)
