#!/usr/bin/env python3
"""Run one experiment's research session alone, for a process audit.

This is intentionally narrower than the interactive worker. It is for manual
process audits where running the whole experiment would hide the session being
inspected: the Prompt, Trace, Sandbox and artifact handoff of the research
session alone, with a short budget.

The experiment is created from a console create request: ``--request`` names a
JSON object of create parameters, the request a round file sends for one of its
experiments or the console's creation form posts. It goes through the console's
own request checks (an unknown, console-managed or host parameter is refused,
every required one must be stated), pre-flight and creation stamps, and the
experiment directory is created as the console creates one, with the same
record; an id whose experiment directory exists is refused, and nothing is
written for a refused request. So the session audited here is configured
exactly as the same request created in the console. Only what a create request
cannot carry is a flag: the trusted executor instead of Docker
(``--local-dev``), another session image (``--sandbox-image``) and a directive
for this session alone (``--directive-file``). The research session then runs
directly instead of the session loop; the forward replay never runs here.

While the session runs, this process publishes itself in the experiment's
status the way a worker does (``hitl_state.StatusReporter``, its own process
id), so the console shows the experiment live and starts no second worker on
it. Once the process has ended the console reads the experiment as
interrupted, and resuming it there runs the rest of the experiment as a
console worker.

A request states its own budget; the console's default is a week. For example,
``audit.json``::

    {
      "experiment_id": "audit_flash_20261205",
      "research_years": 7,
      "max_research_minutes": 20,
      "model": "DeepSeek-V4.1-Flash",
      "research_directive": "Inspect how the session reads its views."
    }

    python scripts/experiments/run_audit_session.py --request audit.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[1]
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from _bootstrap import add_repo_src

REPO_ROOT = add_repo_src(__file__)
EXPERIMENTS_ROOT = REPO_ROOT / "experiments"

from autotrade.common.records import read_json_object
from autotrade.environment.artifacts import FilesystemArtifactStore
from autotrade.environment.contract_fingerprint import REBUILD_COMMAND
from autotrade.environment.pretrained import PretrainedStoreError
from autotrade.environment.sandbox import DEFAULT_IMAGE, GpuMode
from autotrade.pipelines import ExperimentLedger
from autotrade.pipelines.experiment import SessionContext
from autotrade.pipelines.experiment_params import console_request
from autotrade.pipelines.hitl_state import (
    HITL_DIR_NAME,
    STATUS_NAME,
    WEB_CREATE_DEFAULTS,
    StatusReporter,
    select_gpus,
)
from autotrade.pipelines.worker import (
    build_experiment_pipeline,
    load_worker_options,
    resolve_worker_options,
)
from autotrade.webui.manager import create_experiment_record, creation_stamps


def audit_params(
    request: Mapping[str, object], *, local_dev: bool, sandbox_image: str | None
) -> dict[str, object]:
    """The params.json ``request`` creates: the console's merge and checks, the
    trusted executor or another session image where asked, the console's
    creation stamps. Raises ``ValueError`` for a request the console refuses."""

    params = console_request(
        request,
        defaults=WEB_CREATE_DEFAULTS,
        experiments_root=str(EXPERIMENTS_ROOT),
        work_root=str(REPO_ROOT / ".runtime/sandboxes"),
    )
    if local_dev:
        params["execution_mode"] = "trusted"
    if sandbox_image:
        params["agent_sandbox_image"] = sandbox_image
    params.update(creation_stamps(params))
    return params


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--request", type=Path, required=True, help="JSON object of console create parameters."
    )
    parser.add_argument(
        "--local-dev", action="store_true", help="Run strategies in the trusted executor instead of Docker."
    )
    parser.add_argument("--sandbox-image", help=f"Session image instead of {DEFAULT_IMAGE}.")
    parser.add_argument(
        "--directive-file",
        type=Path,
        help="UTF-8 directive for this session alone, as the console's per-session directive.",
    )
    args = parser.parse_args(argv)
    try:
        params = audit_params(
            read_json_object(args.request), local_dev=args.local_dev, sandbox_image=args.sandbox_image
        )
        experiment_dir = EXPERIMENTS_ROOT / str(params["experiment_id"])
        if experiment_dir.exists():
            raise ValueError(f"experiment {experiment_dir.name!r} already exists")
        resolve_worker_options(params, experiment_dir=experiment_dir, repo_root=REPO_ROOT, preflight=True)
    except (TypeError, ValueError, PretrainedStoreError) as exc:
        parser.error(str(exc))
    if not args.local_dev:
        _require_docker_image(args.sandbox_image or DEFAULT_IMAGE)
    directive = args.directive_file.read_text(encoding="utf-8") if args.directive_file else ""

    # Created as the console creates it, then read back through the worker's
    # own loader, so a resumed or console-inspected run sees exactly this
    # configuration.
    create_experiment_record(experiment_dir, params, repo_root=REPO_ROOT)
    reporter = StatusReporter(experiment_dir / HITL_DIR_NAME / STATUS_NAME)
    reporter.start()
    try:
        options = load_worker_options(experiment_dir, repo_root=REPO_ROOT)
        # No console claims cards for a run started here, so a run that asks for
        # GPUs takes them for its duration from the same selection, and every
        # container it starts attaches them.
        spec = options.agent_sandbox
        if spec.gpu == GpuMode.AUTO:
            devices = select_gpus(experiment_dir.parent, spec.gpu_count, require_name=spec.gpu_name_filter)
            options = replace(options, agent_sandbox=replace(spec, gpu=tuple(devices)))

        # The console's own assembly, so a session audited here is configured
        # exactly like the same session run by the worker. Only the driving loop
        # differs, and with it the two things a single audited session has no place
        # for: the worker's per-experiment image (this entrypoint takes
        # ``--sandbox-image`` instead) and its smoke-test command runner.
        pipeline = build_experiment_pipeline(
            options,
            ledger=ExperimentLedger(options.experiment.ledger_path),
            store=FilesystemArtifactStore(options.experiment_dir / "artifacts" / "strategy"),
        ).pipeline
        record = pipeline.run_research_session(
            session_context=SessionContext(directive=directive) if directive else None,
        )
        registered = record.get("registered")
        result = {
            "status": "ok",
            "experiment_id": options.experiment_id,
            "session_key": record["session_key"],
            "run_id": record["run_id"],
            "outcome": record["outcome"],
            "validations": len(record.get("steps") or ()),
            "registered_strategy_artifact_id": (
                registered.get("artifact_id") if isinstance(registered, dict) else None
            ),
            "experiment_dir": str(options.experiment_dir),
        }
    finally:
        reporter.stop()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


def _require_docker_image(image: str) -> None:
    result = subprocess.run(
        ["docker", "image", "inspect", image],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(f"missing Docker image {image!r}. Build it first, for example: {REBUILD_COMMAND}")


if __name__ == "__main__":
    raise SystemExit(main())
