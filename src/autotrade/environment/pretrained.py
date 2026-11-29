"""The pretrained-model store: the only pretrained weights a strategy or session may load.

The host keeps the store under ``data/pretrained/`` as one directory per
generation. A generation holds Hugging Face model directories beside a
``MANIFEST.sha256`` that lists every file as ``<sha256>  <model>/<file>``
(``sha256sum -c`` verifies it), and its directory is named by the SHA-256 of
that manifest. It is never changed after it is installed: a change to the store
is a new generation, whose unchanged files are hard links of the previous
one's, and the store's ``current`` link names the newest.

An experiment pins the generation that is current when it is created (the
experiment parameter ``pretrained_manifest_sha256``, stamped by the console),
and every container that mounts the store -- each strategy container, research
and Paper alike, and the Agent's session container -- mounts the directory of
the pinned generation and nothing else of the store, after comparing the
manifest in it with the pin. A generation installed later therefore reaches
only experiments created after it, an earlier experiment or Paper account keeps
reading and listing exactly the files it was created with, and one whose
generation the store no longer holds refuses to start. An experiment or a Paper
account without the pin mounts nothing.

This is pin-and-compare only: hashing the weights themselves is the one pass
that writes a generation's manifest, and ``sha256sum -c MANIFEST.sha256`` in
its directory after the store is copied or deployed, not a cost every
container start pays.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

# The store this checkout's processes mount from; tests point it at a fixture.
PRETRAINED_STORE = Path(__file__).resolve().parents[3] / "data" / "pretrained"
MANIFEST_NAME = "MANIFEST.sha256"
# The store's link to the generation a new experiment pins.
CURRENT_NAME = "current"
_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_OPERATIONS = "docs/DEPLOYMENT_DOCUMENTATION.md, 预训练模型库"


class PretrainedStoreError(RuntimeError):
    """The store names no current generation, or does not hold the pinned one."""


def pretrained_pin(value: object) -> str:
    """A ``pretrained_manifest_sha256`` value: empty (no store) or a SHA-256 hex digest."""

    if value is None or value == "":
        return ""
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise ValueError(
            "pretrained_manifest_sha256 must be empty or a lowercase SHA-256 hex digest"
        )
    return value


def manifest_digest(store: Path | None = None) -> str:
    """The generation a new experiment pins: the one the store's ``current`` link names."""

    root = PRETRAINED_STORE if store is None else Path(store)
    try:
        current = os.readlink(root / CURRENT_NAME)
    except OSError as exc:
        raise PretrainedStoreError(
            f"the pretrained store at {root} names no current generation ({exc}): it holds one directory "
            f"per generation, named by the SHA-256 of its {MANIFEST_NAME}, and a `{CURRENT_NAME}` link to "
            f"the newest ({_OPERATIONS})"
        ) from exc
    return require_pretrained_store(current, root).name


def require_pretrained_store(pin: str, store: Path | None = None) -> Path:
    """The directory of the generation ``pin`` names: all a party pinned to it mounts."""

    root = (PRETRAINED_STORE if store is None else Path(store)).resolve()
    # The pin becomes a path component, and ``manifest_digest`` hands over a link target.
    if not _DIGEST.fullmatch(pin):
        raise PretrainedStoreError(
            f"{pin!r} names no generation of the pretrained store at {root}: a generation is the "
            f"SHA-256 of its {MANIFEST_NAME}"
        )
    generation = root / pin
    try:
        payload = (generation / MANIFEST_NAME).read_bytes()
    except OSError as exc:
        raise PretrainedStoreError(
            f"the pretrained store at {root} does not hold generation {pin}, which this experiment or "
            f"book pinned ({exc}): restore that generation's directory; one is removed only when no "
            f"experiment or book pins it ({_OPERATIONS})"
        ) from exc
    digest = hashlib.sha256(payload).hexdigest()
    if digest != pin:
        raise PretrainedStoreError(
            f"{generation} is not generation {pin}: its {MANIFEST_NAME} has digest {digest}. A "
            f"generation's directory is never changed after it is installed; restore it ({_OPERATIONS})"
        )
    return generation


__all__ = [
    "CURRENT_NAME",
    "MANIFEST_NAME",
    "PRETRAINED_STORE",
    "PretrainedStoreError",
    "manifest_digest",
    "pretrained_pin",
    "require_pretrained_store",
]
