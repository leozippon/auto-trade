"""Console operations that touch REAL worker processes: terminate, restart, create.

`tests/unit/test_webui_backend.py` covers the rest of the console by
synthesizing state on disk and patching spawn out. These three cannot be: two
of them signal a live process and the third decides whether one is started at
all. Every test here drives the real HTTP route against a genuine detached
child or a genuine worker entrypoint, and asserts what happened to that
process and to the files on disk.

Two subtleties have their own tests. `_terminate` waits out a SIGTERM grace,
during which the exiting worker still has to take `control_lock` to run
`consume_session_controls`; dispatching the action inside that lock would
deadlock the worker against the console and silently turn every graceful stop
into a SIGKILL. And `create_experiment`'s pre-flight has to reject BEFORE
anything is written -- a create that fails after the mkdir leaves a `failed`
experiment for the researcher to diagnose instead of an error they can act on,
which is the exact failure mode it was restored to remove.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import autotrade
from autotrade.common.records import write_json_atomic
from autotrade.environment.identity import AgentRefStore
from autotrade.environment.replay.style import MIN_REGRESSION_DAYS
from autotrade.pipelines.config import DEFAULT_RESEARCH_GEOMETRY
from autotrade.pipelines.hitl_state import (
    ARCHIVED_NAME,
    GPU_CLAIM_NAME,
    WEB_CREATE_DEFAULTS,
    ControlState,
    build_session_plan,
    proc_start_ticks,
    read_control,
    write_control,
)
from autotrade.pipelines.pit_backend import required_release_raw_datasets
from autotrade.webui import manager as manager_module
from autotrade.webui.manager import ManagerError
from autotrade.webui.server import create_app
from tests.unit.support.acceptance_fixture import CREATE_RULES, NO_SEED, REQUIRED_RULES
from tests.unit.support.gpu_probe import gpu_roster, stubbed_gpu_probe
from tests.unit.support.research_release_fixture import (
    BACKFILLED_HISTORY_START,
    publish_release,
)

# Every test drives real worker processes, some through a real SIGTERM grace.
pytestmark = pytest.mark.slow

SRC_ROOT = str(Path(autotrade.__file__).resolve().parents[1])

# A worker that exits on SIGTERM, as the real one does.
_COOPERATIVE = """
import signal, sys, time
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
open({ready!r}, "w").close()
time.sleep(300)
"""

# A worker that exits on SIGTERM only after consuming its own session's
# controls -- the real runner's last act before returning from a session.
_CONSUMES_CONTROLS = """
import signal, sys, time
sys.path.insert(0, {src!r})
from autotrade.pipelines.hitl_state import consume_session_controls

def _handle(signum, frame):
    consume_session_controls({control!r}, {session!r})
    sys.exit(0)

signal.signal(signal.SIGTERM, _handle)
open({ready!r}, "w").close()
time.sleep(300)
"""

# A worker stuck in blocking work (an LLM retry, a docker build) that never
# gets to its handler.
_STUBBORN = """
import signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
open({ready!r}, "w").close()
time.sleep(300)
"""

# A worker that honours a session-boundary restart the way the real one does:
# it consumes the flag between sessions and calls the entrypoint's own
# ``_exec_self``. Written to a file (not ``python -c``) because that is what
# the console spawns and what ``sys.argv`` has to reproduce across the exec.
_DEFERRED_RESTART = """
import importlib.util, os, sys, time
from pathlib import Path

sys.path.insert(0, "__SRC__")
from autotrade.environment.runtime import write_json_atomic
from autotrade.pipelines.hitl_state import (
    consume_restart_request,
    proc_start_ticks,
    read_control,
)

_spec = importlib.util.spec_from_file_location("worker_entry", "__ENTRY__")
_entry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_entry)

pid = os.getpid()
with open("__MARKER__", "a", encoding="utf-8") as handle:
    handle.write(" ".join([str(pid), str(proc_start_ticks(pid)), *sys.argv[1:]]) + chr(10))
write_json_atomic(
    Path("__STATUS__"),
    dict(
        schema_version=1,
        state="running_session",
        pid=pid,
        pid_start_ticks=proc_start_ticks(pid),
        session_key="research",
    ),
)
open("__READY__", "w").close()
deadline = time.monotonic() + 60.0
while time.monotonic() < deadline:
    if read_control("__CONTROL__").restart_pending and consume_restart_request("__CONTROL__"):
        _entry._exec_self()
    time.sleep(0.05)
"""


class WorkerLifecycleTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.repo_root = Path(self._tmp.name)
        self.experiments_root = self.repo_root / "experiments"
        self.directory = self.experiments_root / "exp_ctl"
        AgentRefStore(self.directory)
        self.hitl = self.directory / "hitl"
        self.hitl.mkdir(parents=True)
        self.control_path = self.hitl / "control.json"
        self.status_path = self.hitl / "status.json"
        write_json_atomic(self.hitl / "params.json", {"experiment_id": "exp_ctl", **REQUIRED_RULES})
        write_control(self.control_path, ControlState())
        write_json_atomic(
            self.status_path, {"schema_version": 1, "pid": 999_999_999, "state": "stopped"}
        )
        write_json_atomic(
            self.hitl / "schedule.json",
            build_session_plan(forward={}),
        )
        # The research session is not settled: no durable record yet.
        self.client = TestClient(create_app(self.repo_root, self.experiments_root))
        # The experiment asks for the default GPU, so starting it claims a card; this
        # class is about the worker, not the host's devices.
        probe = stubbed_gpu_probe()
        probe.start()
        self.addCleanup(probe.stop)

    # ---- helpers ---------------------------------------------------------
    def _spawn(self, source: str) -> subprocess.Popen:
        ready = self.repo_root / f"ready_{os.urandom(4).hex()}"
        process = subprocess.Popen(
            [sys.executable, "-c", textwrap.dedent(source).format(
                ready=str(ready), src=SRC_ROOT,
                control=str(self.control_path), session="research",
            )],
            start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.addCleanup(self._reap, process)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and not ready.exists():
            time.sleep(0.02)
        self.assertTrue(ready.exists(), "the child never reached its signal handler install")
        return process

    def _spawn_deferred_worker(self) -> tuple[subprocess.Popen, Path]:
        """A live worker that re-execs itself when the flag is set."""
        entry = (
            Path(SRC_ROOT).parent / "scripts/experiments/run_interactive_experiment.py"
        )
        self.assertTrue(entry.is_file(), "the real worker entrypoint is missing")
        marker = self.repo_root / "restarts.txt"
        ready = self.repo_root / f"ready_{os.urandom(4).hex()}"
        script = self.repo_root / "fake_worker.py"
        script.write_text(
            textwrap.dedent(_DEFERRED_RESTART)
            .replace("__SRC__", SRC_ROOT)
            .replace("__ENTRY__", str(entry))
            .replace("__MARKER__", str(marker))
            .replace("__STATUS__", str(self.status_path))
            .replace("__READY__", str(ready))
            .replace("__CONTROL__", str(self.control_path)),
            encoding="utf-8",
        )
        process = subprocess.Popen(
            [sys.executable, str(script), "--experiment-dir", str(self.directory)],
            start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.addCleanup(self._reap, process)
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline and not ready.exists():
            time.sleep(0.02)
        self.assertTrue(ready.exists(), "the fake worker never published its status")
        return process, marker

    def _reap(self, process: subprocess.Popen) -> None:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                process.kill()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:  # pragma: no cover - defensive
            pass

    def _publish(self, process: subprocess.Popen, *, session_key: str) -> None:
        write_json_atomic(
            self.status_path,
            {
                "schema_version": 1, "pid": process.pid,
                "pid_start_ticks": proc_start_ticks(process.pid),
                "state": "running_session", "session_key": session_key,
            },
        )

    def _post(self, **payload):
        return self.client.post("/api/experiments/exp_ctl/control", json=payload)

    # ---- terminate -------------------------------------------------------
    def test_terminate_signals_the_worker_group_and_reports_a_graceful_exit(self) -> None:
        process = self._spawn(_COOPERATIVE)
        self._publish(process, session_key="research")
        started = time.monotonic()
        response = self._post(action="terminate")
        elapsed = time.monotonic() - started
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["terminated_pid"], process.pid)
        self.assertIs(body["escalated"], False)
        self.assertIsInstance(body["reclaimed_containers"], list)
        self.assertLess(elapsed, 9.0, "a cooperative worker must not wait out the grace")
        process.wait(timeout=10)
        self.assertEqual(process.returncode, 0, "the worker ran its own SIGTERM handler")

    def test_terminate_does_not_hold_control_lock_across_the_grace(self) -> None:
        """The regression that would make every graceful stop a kill.

        The child takes `control_lock` from inside its SIGTERM handler, which
        is exactly what `InteractiveExperimentRunner` does on the way out. If
        the console dispatched `terminate` while holding that lock, the child
        would block for the full 10 s grace and be SIGKILLed.
        """
        write_control(
            self.control_path,
            ControlState(
                directives={"research": "keep the turnover down"},
            ),
        )
        process = self._spawn(_CONSUMES_CONTROLS)
        self._publish(process, session_key="research")
        started = time.monotonic()
        body = self._post(action="terminate").json()
        elapsed = time.monotonic() - started
        process.wait(timeout=10)
        self.assertEqual(process.returncode, 0, "the worker was killed instead of exiting")
        self.assertIs(body["escalated"], False)
        self.assertLess(elapsed, 9.0)
        # Proof the worker really acquired the lock while terminate was waiting.
        self.assertEqual(read_control(self.control_path).directives, {})

    def test_a_slow_terminate_does_not_block_another_experiment(self) -> None:
        """The console-wide lock this replaced.

        `terminate` waits out a SIGTERM grace, `restart` waits longer still and
        `delete` can spend minutes escalating a stuck rmtree through docker.
        The researcher runs the whole round at once, so while one experiment
        sits in such a wait every other experiment's create, start, pause,
        resume, set_directive and approve has to keep being served. One
        manager-wide mutation lock made all of them queue behind the wait.

        Real child, real SIGTERM, real escalation; only the grace is shortened,
        because its true length is already pinned by the escalation test below
        and what this one needs is a wait long enough to observe.
        """
        other = self.experiments_root / "exp_other"
        AgentRefStore(other)
        (other / "hitl").mkdir(parents=True)
        write_json_atomic(other / "hitl/params.json", {"experiment_id": "exp_other", **REQUIRED_RULES})
        write_control(other / "hitl/control.json", ControlState())
        write_json_atomic(
            other / "hitl/status.json",
            {"schema_version": 1, "pid": 999_999_999, "state": "stopped"},
        )
        process = self._spawn(_STUBBORN)
        self._publish(process, session_key="research")

        waiting = threading.Event()
        real_await = manager_module._await_worker_exit

        def announce_the_wait(status_path, timeout):
            waiting.set()
            return real_await(status_path, timeout)

        terminated: dict[str, object] = {}

        def terminate() -> None:
            terminated.update(self._post(action="terminate").json())

        with patch.object(manager_module, "_TERMINATE_GRACE_SECONDS", 4.0), patch.object(
            manager_module, "_await_worker_exit", announce_the_wait
        ):
            caller = threading.Thread(target=terminate)
            caller.start()
            self.addCleanup(caller.join)
            self.assertTrue(waiting.wait(20.0), "terminate never reached its grace")
            started = time.monotonic()
            response = TestClient(self.client.app).post(
                "/api/experiments/exp_other/control",
                json={"action": "pause"},
            )
            elapsed = time.monotonic() - started
            still_waiting = caller.is_alive()
            caller.join(timeout=30.0)

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(read_control(other / "hitl/control.json").request, "pause")
        self.assertTrue(still_waiting, "the terminate had already returned")
        self.assertLess(elapsed, 2.0, "the other experiment queued behind the grace")
        # The wait was real: the stubborn child never handled SIGTERM.
        self.assertIs(terminated["escalated"], True)

    def test_terminate_refuses_when_no_worker_is_alive(self) -> None:
        refused = self._post(action="terminate")
        self.assertEqual(refused.status_code, 400)
        self.assertEqual(refused.json()["detail"], "no live worker to terminate")

    def test_terminate_escalates_to_sigkill_and_stamps_a_terminal_state(self) -> None:
        """A worker that ignores SIGTERM is killed once the grace (10 s) is out.

        Real wall time on purpose: the grace is the guarantee a researcher
        relies on when a fold is wedged in a blocking call, and a mocked clock
        would not prove the process ever dies. The wait is patched down to 1 s,
        which proves the same escalation; the 10 s itself is pinned here.
        """
        self.assertEqual(manager_module._TERMINATE_GRACE_SECONDS, 10.0)
        process = self._spawn(_STUBBORN)
        self._publish(process, session_key="research")
        started = time.monotonic()
        with patch.object(manager_module, "_TERMINATE_GRACE_SECONDS", 1.0):
            body = self._post(action="terminate").json()
        elapsed = time.monotonic() - started
        self.assertIs(body["escalated"], True)
        self.assertEqual(body["terminated_pid"], process.pid)
        process.wait(timeout=10)
        self.assertEqual(process.returncode, -signal.SIGKILL)
        self.assertGreaterEqual(elapsed, 1.0, "the grace was cut short")
        self.assertLess(elapsed, 10.0)
        # SIGKILL leaves nobody to write a terminal state, so the console does.
        status = json.loads(self.status_path.read_text(encoding="utf-8"))
        self.assertEqual(status["state"], "terminated")
        self.assertIsNone(status["error"])
        self.assertTrue(status["terminated_at"])

    # ---- restart ---------------------------------------------------------
    def _install_worker_script(self) -> None:
        script = self.repo_root / "scripts/experiments/run_interactive_experiment.py"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text("import time\ntime.sleep(120)\n", encoding="utf-8")

    def test_restart_terminates_the_old_worker_and_spawns_a_new_one(self) -> None:
        self._install_worker_script()
        write_control(
            self.control_path,
            ControlState(request="stop", restart_pending=True),
        )
        process = self._spawn(_COOPERATIVE)
        self._publish(process, session_key="research")
        response = self._post(action="restart")
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.addCleanup(self._kill_pid, int(body["spawned_pid"]))
        self.assertIs(body["restarted"], True)
        self.assertEqual(body["at"], "immediate")
        self.assertIs(body["escalated"], False)
        self.assertIs(body["spawned"], True)
        process.wait(timeout=10)
        self.assertEqual(process.returncode, 0)
        self.assertNotEqual(body["spawned_pid"], process.pid)
        status = json.loads(self.status_path.read_text(encoding="utf-8"))
        self.assertEqual(status["pid"], body["spawned_pid"])
        self.assertEqual(status["state"], "launching")
        # The restored `start_worker` clearing: a leftover stop request would
        # make the freshly spawned worker halt at its first gate, and a
        # leftover deferred restart belongs to the worker that was replaced.
        control = read_control(self.control_path)
        self.assertIsNone(control.request)
        self.assertFalse(control.restart_pending)

    def test_restart_does_not_hold_control_lock_while_the_old_worker_exits(self) -> None:
        """`restart` is exposed to the same deadlock as `terminate`, twice over.

        It waits for the old worker (which takes `control_lock` on its way
        out) and then calls `start_worker`, which takes the same lock to clear
        a stale stop request. Dispatching it inside the lock would hang both.
        """
        self._install_worker_script()
        write_control(
            self.control_path,
            ControlState(
                request="stop",
                directives={"research": "keep the turnover down"},
            ),
        )
        process = self._spawn(_CONSUMES_CONTROLS)
        self._publish(process, session_key="research")
        started = time.monotonic()
        response = self._post(action="restart")
        elapsed = time.monotonic() - started
        self.assertEqual(response.status_code, 200, response.text)
        self.addCleanup(self._kill_pid, int(response.json()["spawned_pid"]))
        process.wait(timeout=10)
        self.assertEqual(process.returncode, 0)
        self.assertLess(elapsed, 25.0, "restart waited out its budget instead of the worker")
        control = read_control(self.control_path)
        self.assertEqual(control.directives, {}, "the exiting worker never got the lock")
        self.assertIsNone(control.request)

    def test_start_worker_clears_a_stale_stop_request_but_keeps_the_directives(self) -> None:
        self._install_worker_script()
        write_control(
            self.control_path,
            ControlState(
                request="stop",
                directives={"research": "keep the turnover down"},
            ),
        )
        spawned = manager_module.ExperimentManager(
            self.repo_root, self.experiments_root
        ).start_worker("exp_ctl")
        self.addCleanup(self._kill_pid, int(spawned["spawned_pid"]))
        control = read_control(self.control_path)
        self.assertIsNone(control.request)
        self.assertEqual(
            control.directives, {"research": "keep the turnover down"}
        )

    def test_an_archived_experiment_is_never_started_again(self) -> None:
        """Archived is finished for good, and the prunes act on it: an experiment
        interrupted mid-research (its status still says running, its worker
        is gone), which the console otherwise reads as resumable, is refused
        on every start path before anything is claimed or spawned."""
        self._install_worker_script()
        write_json_atomic(
            self.status_path,
            {"schema_version": 1, "pid": 999_999_999, "state": "running_session"},
        )
        write_json_atomic(
            self.hitl / ARCHIVED_NAME,
            {"archived_at": "2026-10-24T00:00:00+00:00", "reason": "not resumed"},
        )
        for action in ("resume", "restart"):
            refused = self._post(action=action)
            self.assertEqual(refused.status_code, 400, refused.text)
            self.assertIn("is archived", refused.json()["detail"])
        with self.assertRaisesRegex(ManagerError, "is archived"):
            manager_module.ExperimentManager(
                self.repo_root, self.experiments_root
            ).start_worker("exp_ctl")
        # A spawn logs its start and publishes a launching status first.
        self.assertFalse((self.repo_root / "logs/workers/exp_ctl.log").exists())
        self.assertFalse((self.hitl / GPU_CLAIM_NAME).exists())
        self.assertEqual(
            json.loads(self.status_path.read_text(encoding="utf-8"))["state"],
            "running_session",
        )

    def test_a_completed_experiment_is_never_started_again(self) -> None:
        """Completed is final. The page offers neither restart nor resume for
        it, but the API took a restart and started a worker, which rewrote the
        record: one whose reference workspace had left the repository failed
        its option resolution and overwrote `completed` with `failed`; and a
        resume rewrote the control state although it started nothing. Every
        start path refuses it before anything is signalled, claimed, written or
        spawned."""
        self._install_worker_script()
        write_json_atomic(
            self.status_path,
            {"schema_version": 1, "pid": 999_999_999, "state": "completed", "verdict": "rejected"},
        )
        record = {path: path.read_bytes() for path in (self.status_path, self.control_path)}
        for action in ("resume", "restart"):
            refused = self._post(action=action)
            self.assertEqual(refused.status_code, 400, refused.text)
            self.assertIn("is completed", refused.json()["detail"])
        with self.assertRaisesRegex(ManagerError, "is completed"):
            manager_module.ExperimentManager(
                self.repo_root, self.experiments_root
            ).start_worker("exp_ctl")
        self.assertFalse((self.repo_root / "logs/workers/exp_ctl.log").exists())
        self.assertFalse((self.hitl / GPU_CLAIM_NAME).exists())
        self.assertEqual({path: path.read_bytes() for path in record}, record)

    def test_start_worker_keeps_worker_temp_files_off_the_shared_tmpfs(self) -> None:
        """The worker's temp root is its experiment's own dir, emptied at start.

        Every replay creates its strategy state dir through ``tempfile``; on
        the host's shared /tmp tmpfs, which other tenants fill, that mkdir
        failed with ENOSPC and took the replay with it. What a killed worker
        left there (frozen trees are read-only) must not survive either.
        """
        script = self.repo_root / "scripts/experiments/run_interactive_experiment.py"
        script.parent.mkdir(parents=True, exist_ok=True)
        report = self.repo_root / "created_temp_dir"
        script.write_text(
            "import os, tempfile, time\n"
            f"os.symlink(tempfile.mkdtemp(), {str(report)!r})\n"
            "time.sleep(120)\n",
            encoding="utf-8",
        )
        temp_root = self.repo_root.resolve() / ".runtime/tmp/exp_ctl"
        stale = temp_root / "strategy_state_left_behind/output"
        stale.mkdir(parents=True)
        (stale / "main.py").write_text("x", encoding="utf-8")
        stale.chmod(0o555)
        spawned = manager_module.ExperimentManager(
            self.repo_root, self.experiments_root
        ).start_worker("exp_ctl")
        self.addCleanup(self._kill_pid, int(spawned["spawned_pid"]))
        deadline = time.monotonic() + 30
        while not report.is_symlink() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(Path(os.readlink(report)).parent, temp_root)
        self.assertFalse(stale.parent.exists())

    def test_a_worker_that_exits_is_reaped_not_left_a_zombie(self) -> None:
        """A zombie keeps its pid and start time, so the console would go on
        reading an exited worker as live, holding its slot and its GPU."""
        script = self.repo_root / "scripts/experiments/run_interactive_experiment.py"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text("", encoding="utf-8")
        pid = manager_module.ExperimentManager(
            self.repo_root, self.experiments_root
        ).start_worker("exp_ctl")["spawned_pid"]
        proc = Path(f"/proc/{pid}")
        deadline = time.monotonic() + 30
        while proc.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(proc.exists(), "the exited worker lingers as a zombie")

    def test_the_serving_console_reads_its_childrens_real_exit_codes(self) -> None:
        """The console's own subprocess calls (nvidia-smi, the docker image
        checks of a Paper open) branch on the exit code; under an ignored
        SIGCHLD every child reads as exit 0."""
        serve = textwrap.dedent(
            """
            import subprocess, sys
            from pathlib import Path
            from unittest.mock import patch

            sys.path.insert(0, sys.argv[2])
            from autotrade.webui import server

            def serve(**options):
                failing = [sys.executable, "-c", "raise SystemExit(3)"]
                print(subprocess.run(failing).returncode)

            with patch("uvicorn.run", serve):
                server.run(Path(sys.argv[1]))
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", serve, str(self.repo_root), SRC_ROOT],
            capture_output=True, text=True, timeout=120, check=False,
        )
        self.assertEqual((result.returncode, result.stdout.strip()), (0, "3"), result.stderr)

    def test_deferred_restart_swaps_code_in_place_without_killing_the_session(
        self,
    ) -> None:
        """The whole point: a code swap that costs no in-progress Fold.

        The request only records a flag — the live worker is never signalled —
        and the worker re-executes itself at its next session boundary. The
        exec keeps the pid, its start time and its argv, which is what the
        console's liveness check, its signalling and ``status.json`` rely on.
        """
        process, marker = self._spawn_deferred_worker()
        started = time.monotonic()
        response = self._post(action="restart", at="session_boundary")
        elapsed = time.monotonic() - started
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["at"], "session_boundary")
        self.assertIs(body["restarted"], False)
        self.assertIs(body["restart_pending"], True)
        self.assertLess(elapsed, 5.0, "a deferred restart must not wait on the worker")
        self.assertTrue(read_control(self.control_path).restart_pending)

        deadline = time.monotonic() + 60.0
        lines: list[str] = []
        while time.monotonic() < deadline:
            lines = marker.read_text(encoding="utf-8").split("\n")
            lines = [line for line in lines if line]
            if len(lines) >= 2:
                break
            time.sleep(0.05)
        self.assertEqual(len(lines), 2, "the worker never re-executed itself")
        before, after = (line.split(" ", 2) for line in lines)
        self.assertEqual(after[0], str(process.pid), "the pid changed across the exec")
        self.assertEqual(after[1], before[1], "the process start time changed")
        self.assertEqual(
            after[2], f"--experiment-dir {self.directory}", "argv was not reproduced"
        )
        self.assertIsNone(process.poll(), "the worker process was replaced, not killed")
        # One-shot: the new image must not restart again at the next boundary.
        self.assertFalse(read_control(self.control_path).restart_pending)
        status = json.loads(self.status_path.read_text(encoding="utf-8"))
        self.assertEqual(status["pid"], process.pid)
        self.assertEqual(
            self.client.get("/api/experiments/exp_ctl").json()["worker_alive"],
            True,
            "the console lost the worker across the exec",
        )

    def test_deferred_restart_refuses_without_a_live_worker(self) -> None:
        refused = self._post(action="restart", at="session_boundary")
        self.assertEqual(refused.status_code, 400)
        self.assertEqual(
            refused.json()["detail"], "session_boundary restart requires a live worker"
        )
        self.assertFalse(read_control(self.control_path).restart_pending)

    def test_restart_rejects_an_unknown_boundary_and_at_on_other_actions(self) -> None:
        rejected = self._post(action="restart", at="tomorrow")
        self.assertEqual(rejected.status_code, 400)
        self.assertIn("immediate or session_boundary", rejected.json()["detail"])
        misplaced = self._post(action="pause", at="session_boundary")
        self.assertEqual(misplaced.status_code, 400)
        self.assertEqual(misplaced.json()["detail"], "at is only accepted by restart")

    def test_restart_sigkills_a_worker_that_outlives_its_grace_and_resumes(self) -> None:
        """A wedged worker is forced, not left to the researcher.

        The work a worker ignores SIGTERM for is a model call that routinely
        runs minutes, so refusing turned nearly every restart into a manual
        force-terminate followed by a resume. The grace is patched down: the
        branch under test is the escalation, not the length of the wait.
        """
        self._install_worker_script()
        process = self._spawn(_STUBBORN)
        self._publish(process, session_key="research")
        with patch.object(manager_module, "_RESTART_GRACE_SECONDS", 1.0):
            response = self._post(action="restart")
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.addCleanup(self._kill_pid, int(body["spawned_pid"]))
        self.assertIs(body["restarted"], True)
        self.assertIs(body["escalated"], True)
        process.wait(timeout=10)
        self.assertEqual(process.returncode, -signal.SIGKILL)
        self.assertNotEqual(body["spawned_pid"], process.pid)
        # The replacement worker owns the status file, so the console never
        # reports the killed pid as live.
        status = json.loads(self.status_path.read_text(encoding="utf-8"))
        self.assertEqual(status["pid"], body["spawned_pid"])
        self.assertEqual(status["state"], "launching")

    def _kill_pid(self, pid: int) -> None:
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                return
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass


if __name__ == "__main__":
    unittest.main()


#: (params override, the validator message the browser must be shown). Every
#: entry is a value that used to reach `params.json` and kill the worker a
#: second later; the pre-flight turns each into an actionable HTTP 400.
_REJECTED_CREATES = (
    ({"max_research_minutes": 0}, "max_research_minutes must be a positive integer"),
    ({"initial_cash": 0}, "initial_cash must be a positive finite number"),
    ({"max_drawdown": 1.5}, "max_drawdown must be between zero and one"),
    ({"tracking_error_cap": 0.08, "beta_min": 1.2}, "beta_min must be below beta_max"),
    ({"compact_max_calls": -1}, "compact_max_calls must be a non-negative integer"),
    ({"window_months": 0}, "window_months must be a positive integer"),
    # Range, not availability: a GPU-less host must still see this message.
    ({"gpu_count": 9}, "gpu_count must be between 0 and 4"),
    ({"inference_time": "25:00"}, "inference_time must use 24-hour HH:MM"),
    ({"strategy_period": "fortnight"}, "period must be one of"),
    ({"reasoning_effort": "turbo"}, "reasoning_effort must be one of"),
    ({"events_datasets": ["not_a_dataset"]}, "unknown events_datasets"),
    ({"screen_min_price": -1.0}, "screen_min_price must be a non-negative finite number"),
    # Twelve months after the default research end, not a year past them.
    ({"forward_end": "20270731"}, f"forward_end must be {DEFAULT_RESEARCH_GEOMETRY.forward_end}"),
)


class CreatePreflightTest(unittest.TestCase):
    """`create_experiment` validates the whole request before it writes anything.

    The property under test is not the status code -- it is that a refused
    create leaves NO trace: no experiment directory, no `status.json`, and no
    spawned worker. Spawn is deliberately NOT patched out; the worker
    entrypoint is a real script that records the fact it ran, because patching
    it would hide the regression this guards against.
    """

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.repo_root = Path(self._tmp.name)
        self.experiments_root = self.repo_root / "experiments"
        self.experiments_root.mkdir(parents=True)
        self.marker = self.repo_root / "worker_ran"
        script = self.repo_root / "scripts/experiments/run_interactive_experiment.py"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(
            f"import pathlib, time\n"
            f"pathlib.Path({str(self.marker)!r}).write_text('ran')\n"
            f"time.sleep(120)\n",
            encoding="utf-8",
        )
        self.client = TestClient(create_app(self.repo_root, self.experiments_root))
        # GPU admission is stubbed for the class; the one test about it
        # re-patches the probe with its own answers.
        probe = stubbed_gpu_probe()
        probe.start()
        self.addCleanup(probe.stop)

    def _create(self, **overrides):
        payload = {
            "experiment_id": "preflight_demo",
            **DEFAULT_RESEARCH_GEOMETRY.to_record(), **CREATE_RULES, **NO_SEED,
        }
        payload.update(overrides)
        return self.client.post("/api/experiments", json={"params": payload})

    def _assert_nothing_was_created(self) -> None:
        self.assertEqual(list(self.experiments_root.iterdir()), [])
        self.assertEqual(list(self.experiments_root.rglob("status.json")), [])

    def _await_marker(self, timeout: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self.marker.exists():
            time.sleep(0.02)
        return self.marker.exists()

    def test_a_bad_parameter_is_refused_with_its_own_message_and_writes_nothing(self) -> None:
        for overrides, message in _REJECTED_CREATES:
            with self.subTest(**overrides):
                response = self._create(**overrides)
                self.assertEqual(response.status_code, 400, response.text)
                # The validator's own words, not a generic "invalid request":
                # a refactor that swallowed the reason would still 400.
                self.assertIn(message, response.json()["detail"])
                self._assert_nothing_was_created()

    def test_a_refused_create_never_spawns_a_worker(self) -> None:
        """Spawn is not patched: the entrypoint records that it ran."""
        response = self._create(max_research_minutes=0)
        self.assertEqual(response.status_code, 400)
        self._assert_nothing_was_created()
        # A worker that DID start records itself in ~0.04 s on this host under
        # load; two seconds is ample margin for the negative assertion.
        time.sleep(2.0)
        self.assertFalse(self.marker.exists(), "a refused create started a worker")

    def test_a_good_create_still_works_end_to_end(self) -> None:
        response = self._create()
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertIs(body["spawned"], True)
        self.addCleanup(self._kill_pid, int(body["spawned_pid"]))
        directory = self.experiments_root / "preflight_demo"
        self.assertNotIn("experiment_dir", body)
        for name in ("params.json", "control.json", "status.json"):
            self.assertTrue((directory / "hitl" / name).is_file(), name)
        params = json.loads((directory / "hitl/params.json").read_text(encoding="utf-8"))
        self.assertEqual(params["_creation_surface"], "webui")
        self.assertTrue(params["_created_at"])
        self.assertTrue(self._await_marker(), "the worker entrypoint never ran")

    def test_the_params_a_create_persists_are_accepted_by_the_worker_itself(self) -> None:
        """The console must never write something its own worker would reject.

        The pre-flight runs `resolve_worker_options(..., preflight=True)`; the
        spawned worker runs the same function with `preflight=False`. This
        asserts the persisted file survives the stricter pass -- every
        parameter check, only the deployment-state steps skipped.
        """
        from autotrade.pipelines.experiment_params import PARAMETERS
        from autotrade.pipelines.worker import resolve_worker_options

        response = self._create()
        self.assertEqual(response.status_code, 200, response.text)
        self.addCleanup(self._kill_pid, int(response.json()["spawned_pid"]))
        directory = self.experiments_root / "preflight_demo"
        params = json.loads((directory / "hitl/params.json").read_text(encoding="utf-8"))
        self.assertTrue(
            set(params) - {key for key in params if key.startswith("_")} <= set(PARAMETERS)
        )
        # preflight=False would additionally stat the data roots and pin a
        # research release, neither of which exists under a tmp repo root; the
        # parameter checks are what must pass, and they are shared verbatim.
        resolve_worker_options(
            params, experiment_dir=directory, repo_root=self.repo_root, preflight=True
        )

    def test_the_console_and_the_worker_validate_through_one_shared_body(self) -> None:
        """Not two validators that happen to agree today -- one body both call.

        Proved by moving the shared validator and watching both paths follow:
        a change in the `positive_int` the worker calls has to surface in the console's
        create-time 400 AND in the worker's own load of a params.json it
        already accepted. Two copies would diverge here.

        The worker's pass (`preflight=False`) also pins a research release,
        reads its trading calendar, opens the output template and resolves
        each role's credential -- the steps the pre-flight skips -- so the
        repository gets a published synthetic lake reaching the default
        Held-out, the template and placeholder keys.
        """
        from autotrade.pipelines import worker as worker_module

        repository = self.repo_root
        manager = manager_module.ExperimentManager(repository, self.experiments_root)
        payload = {
            "experiment_id": "shared_body",
            **DEFAULT_RESEARCH_GEOMETRY.to_record(), **CREATE_RULES, **NO_SEED,
        }
        with patch.object(manager, "start_worker", lambda experiment_id: {"spawned": False}):
            created = manager.create_experiment(dict(payload))
        self.assertEqual(created, {"experiment_id": "shared_body", "spawned": False})
        directory = self.experiments_root / "shared_body"
        params = json.loads((directory / "hitl/params.json").read_text(encoding="utf-8"))
        template = repository / str(params["strategy_path"])
        template.parent.mkdir(parents=True)
        template.write_text("def generate_orders(context):\n    return []\n", encoding="utf-8")
        (repository / ".env").write_text(
            "LIGHTING_API_KEY=test-only\n", encoding="utf-8"
        )
        heldout = pd.bdate_range(
            pd.Timestamp(DEFAULT_RESEARCH_GEOMETRY.heldout_start), periods=MIN_REGRESSION_DAYS
        )
        publish_release(
            repository,
            "synthetic",
            datasets=required_release_raw_datasets(worker_module._snapshot_config(params)),
            trading_days=[DEFAULT_RESEARCH_GEOMETRY.research_end, *heldout.strftime("%Y%m%d")],
            history_start=BACKFILLED_HISTORY_START,
        )
        # Baseline: what the console persisted survives the worker's stricter pass.
        worker_module.load_worker_options(directory, repo_root=repository)

        original = worker_module.positive_int

        def stricter(value: object, name: str) -> int:
            if name == "window_months" and value == WEB_CREATE_DEFAULTS["window_months"]:
                raise ValueError("window_months is temporarily unavailable")
            return original(value, name)

        with patch.object(worker_module, "positive_int", stricter):
            with self.assertRaisesRegex(ValueError, "window_months is temporarily unavailable"):
                worker_module.load_worker_options(directory, repo_root=repository)
            with self.assertRaisesRegex(ManagerError, "window_months is temporarily unavailable"):
                with patch.object(manager, "start_worker", lambda experiment_id: {"spawned": False}):
                    manager.create_experiment({**payload, "experiment_id": "shared_body_2"})
        self.assertFalse((self.experiments_root / "shared_body_2").exists())

    def test_a_gpu_experiment_gets_a_card_it_can_use_and_holds_it_while_its_worker_lives(self) -> None:
        """A card somebody else uses is passed over while it keeps less than the
        console's admission margin free, one that keeps more is taken, a card a
        running experiment holds is never handed out again even while it shows nothing
        in use, and a GPU experiment with no such card left is refused before anything
        is written while a CPU experiment is still created. The margin is a start-up
        setting of the console, so the health view and the claim a start writes
        are the same selection. The worker is a real detached child, so the hold
        ends exactly when it dies."""
        from autotrade.environment.gpu import MIN_FREE_GPU_MEMORY_MIB

        # Card 0 carries a tenant's 38 GiB (8 GiB free: under the 12 GiB
        # margin), card 1 a tenant's 20 GiB (26 GiB free: above it), card 2 is
        # unused.
        roster = gpu_roster([2], busy=[0, 1])  # cards 0, 1, 2 in index order
        for row, mib in zip(roster, (38_000, 20_000, 0)):
            row["memory_used_mib"] = mib
            row["memory_free_mib"] = 46_068 - mib
        with patch("autotrade.environment.gpu.list_gpus", return_value=roster):
            first = self._create()
            self.assertEqual(first.status_code, 200, first.text)
            pid = int(first.json()["spawned_pid"])
            self.addCleanup(self._kill_pid, pid)
            claim = self.experiments_root / "preflight_demo/hitl/gpu_claim.json"
            self.assertEqual(json.loads(claim.read_text(encoding="utf-8"))["devices"], [2])
            health = self.client.get("/api/health").json()
            self.assertEqual(health["gpus_free"], [1])
            self.assertEqual(health["gpu_min_free_mib"], MIN_FREE_GPU_MEMORY_MIB)
            self.assertEqual(health["gpu_claims"], {"preflight_demo": [2]})

            shared = self._create(experiment_id="gpu_shared")
            self.assertEqual(shared.status_code, 200, shared.text)
            shared_pid = int(shared.json()["spawned_pid"])
            self.addCleanup(self._kill_pid, shared_pid)
            claim = self.experiments_root / "gpu_shared/hitl/gpu_claim.json"
            self.assertEqual(json.loads(claim.read_text(encoding="utf-8"))["devices"], [1])
            self.assertEqual(self.client.get("/api/health").json()["gpus_free"], [])

            refused = self._create(experiment_id="gpu_behind")
            self.assertEqual(refused.status_code, 400, refused.text)
            detail = refused.json()["detail"]
            self.assertIn("当前 GPU 无法满足实验默认分配", detail)
            self.assertIn("requested 1 GPU(s), 0 free (none)", detail)
            self.assertIn(
                f"a card is free only when it keeps {MIN_FREE_GPU_MEMORY_MIB} MiB free", detail
            )
            self.assertIn("claimed by running experiments: gpu_shared [1]; preflight_demo [2]", detail)
            self.assertFalse((self.experiments_root / "gpu_behind").exists())

            # The margin is what the console was started with: raising it in
            # the environment moves the health view and the refusal together.
            with patch.dict(os.environ, {"AUTOTRADE_GPU_MIN_FREE_GIB": "30"}):
                health = self.client.get("/api/health").json()
                self.assertEqual(health["gpu_min_free_mib"], 30 * 1024)
                self.assertEqual(health["gpus_free"], [])
                raised = self._create(experiment_id="gpu_margin")
                self.assertEqual(raised.status_code, 400, raised.text)
                self.assertIn("keeps 30720 MiB free", raised.json()["detail"])
                self.assertFalse((self.experiments_root / "gpu_margin").exists())

            cpu = self._create(experiment_id="cpu_behind", gpu_count=0)
            self.assertEqual(cpu.status_code, 200, cpu.text)
            self.addCleanup(self._kill_pid, int(cpu.json()["spawned_pid"]))
            self.assertFalse((self.experiments_root / "cpu_behind/hitl/gpu_claim.json").exists())

            self._kill_pid(pid)
            self.assertEqual(self.client.get("/api/health").json()["gpus_free"], [2])

    def _kill_pid(self, pid: int) -> None:
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                return
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass


class RestartSlotRaceTest(unittest.TestCase):
    """At a running-experiment limit, a restart owns the slot it is about to free.

    `restart` terminates the worker and then spawns a new one, and for as long
    as the SIGTERM grace lasts this experiment holds no running slot. While the
    slot lock was taken only inside `start_worker`, a create arriving in that
    window took the freed slot and the restart came back refused at the limit:
    the researcher asked for a restart and was left with a stopped experiment.
    What is asserted is that outcome, not an ordering -- whatever the create
    does, the restarted experiment runs.
    """

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.repo_root = Path(self._tmp.name)
        self.experiments_root = self.repo_root / "experiments"
        self.experiments_root.mkdir(parents=True)
        script = self.repo_root / "scripts/experiments/run_interactive_experiment.py"
        script.parent.mkdir(parents=True, exist_ok=True)
        # A real detached child that exits on SIGTERM, as the worker does.
        script.write_text(
            "import signal, sys, time\n"
            "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
            "time.sleep(300)\n",
            encoding="utf-8",
        )
        self.client = TestClient(create_app(self.repo_root, self.experiments_root))
        # This test is about the slot, not about admission: stub the live GPU
        # probe, which otherwise refuses every create while the host is busy.
        probe = stubbed_gpu_probe()
        probe.start()
        self.addCleanup(probe.stop)

    def _create(self, experiment_id: str, client: TestClient | None = None):
        response = (client or self.client).post(
            "/api/experiments",
            json={
                "params": {
                    "experiment_id": experiment_id,
                    **DEFAULT_RESEARCH_GEOMETRY.to_record(), **CREATE_RULES, **NO_SEED,
                }
            },
        )
        if response.status_code == 200:
            self.addCleanup(self._kill_pid, int(response.json()["spawned_pid"]))
        return response

    def _kill_pid(self, pid: int) -> None:
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            return
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass

    def test_a_restart_at_the_cap_is_not_robbed_of_its_slot_by_a_create(self) -> None:
        first = self._create("exp_a")
        self.assertEqual(first.status_code, 200, first.text)

        gap = threading.Event()
        created = threading.Event()
        second: dict[str, object] = {}

        def create_the_other() -> None:
            # Deliberately in the window the restart used to leave open: its
            # worker is gone and its replacement has not been spawned yet.
            if not gap.wait(60.0):  # pragma: no cover - the restart never ran
                return
            response = self._create("exp_b", client=TestClient(self.client.app))
            second["status"] = response.status_code
            second["detail"] = response.text
            created.set()

        real_reclaim = manager_module._reclaim_sandbox_containers

        def announce_the_gap(experiment_id: str) -> list[str]:
            gap.set()
            # Holding the slot across the restart, the create cannot get past
            # its slot check at all and this wait expires; without it, the
            # create finishes here and the respawn below finds no free slot.
            created.wait(2.0)
            return real_reclaim(experiment_id)

        caller = threading.Thread(target=create_the_other)
        caller.start()
        self.addCleanup(caller.join)
        with patch.object(manager_module, "MAX_RUNNING_EXPERIMENTS", 1), patch.object(
            manager_module, "_reclaim_sandbox_containers", announce_the_gap
        ):
            restarted = self.client.post(
                "/api/experiments/exp_a/control", json={"action": "restart"}
            )
            self.assertTrue(gap.is_set(), "the restart never terminated its worker")
            caller.join(timeout=60.0)

        self.assertEqual(restarted.status_code, 200, restarted.text)
        self.assertIs(restarted.json()["restarted"], True)
        self.addCleanup(self._kill_pid, int(restarted.json()["spawned_pid"]))
        # The invariant: exp_a is running again, and the create that raced it
        # was refused rather than served out of exp_a's slot.
        self.assertEqual(self.client.get("/api/experiments").json()["running"], ["exp_a"])
        self.assertEqual(second.get("status"), 400, second.get("detail"))
        self.assertIn("running-experiment limit reached", str(second.get("detail")))
        self.assertFalse((self.experiments_root / "exp_b").exists())
