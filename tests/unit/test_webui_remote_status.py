"""The home page's strip of the experiments on the ZGCA instance, and the marker
every page poll shows when its read fails.

The strip comes from the one file the sync pass leaves
(ops/zgca/README.md, sync-rounds; written for real by the pass in
test_zgca_workflow.py); the console reads that file alone and says how current
it is.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from autotrade.webui.remote import REMOTE_STATUS, remote_status
from autotrade.webui.server import create_app
from tests.unit.support.webui_js import js_const, js_function

APP_JS = Path(__file__).resolve().parents[2] / "src/autotrade/webui/static/app.js"
NOW = datetime(2026, 12, 2, 6, 30, tzinfo=UTC)
RUNNING = {
    "state": "running_session", "environment_stage": "test", "heartbeat_at": "2026-12-02T06:29:55+00:00",
    "environment_stage_started_at": "2026-12-02T02:41:18+00:00", "session_started_at": "2026-11-24T16:15:00+00:00",
    "tests_done": 10, "tests_total": 12, "validates_in_step": 0, "validates_per_step": 3,
    "llm_calls": 1234, "max_llm_calls": 19200, "api_spend_usd": 12.3456, "max_api_spend_usd": 150.0,
}


def _write(root: Path, *, checked: datetime = NOW, error: str | None = None, experiments: object = None) -> None:
    stamp = checked.isoformat(timespec="seconds")
    record = {
        "pass_at": stamp, "error": error, "checked_at": stamp,
        "experiments": [
            {"experiment_id": "tabm_done", "round": "r1.py", "state": "synced"},
            {"experiment_id": "copied_here", "round": "r1.py", "state": "untagged", "remote": {}},
            {"experiment_id": "alphaqcm_live", "round": "r1.py", "state": "running", "remote": RUNNING},
            {"experiment_id": "arm_one", "round": "r2.py", "state": "pending", "remote": {}},
            {"experiment_id": "arm_broken", "round": "r2.py", "state": "failed", "remote": {},
             "error": "dev copy failed (exit 1): dev:/personal_fast_storage/auto-trade/experiments/arm_broken/ /home/someone/x/"},
        ] if experiments is None else experiments,
    }
    path = root / REMOTE_STATUS
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def test_the_strip_names_what_is_not_here_as_of_the_pass_and_says_when_it_is_stale(tmp_path: Path) -> None:
    """Only the experiments whose copy is not here are named, with what the
    instance showed and no host path; the strip is current for an hour after
    the pass asked, then stale by age, and stale with the reason as soon as the
    latest pass did not reach the instance."""

    _write(tmp_path)
    strip = remote_status(tmp_path, now=NOW)
    assert strip is not None
    assert [(row["experiment_id"], row["state"]) for row in strip["experiments"]] == [
        ("alphaqcm_live", "running"), ("arm_one", "pending"), ("arm_broken", "failed"),
    ]
    assert strip["experiments"][0]["remote"] == RUNNING
    assert "/personal_fast_storage" not in strip["experiments"][2]["error"]
    assert "/home/someone" not in strip["experiments"][2]["error"]
    assert (strip["checked_at"], strip["stale"], strip["error"]) == (NOW.isoformat(timespec="seconds"), None, None)
    assert remote_status(tmp_path, now=NOW + timedelta(minutes=59))["stale"] is None
    assert remote_status(tmp_path, now=NOW + timedelta(minutes=61))["stale"] == "old"

    _write(tmp_path, error="instance mpo06t71crmmtdsrb98ckwk29 is STOPPED, not RUNNING: run `up` first")
    failed = remote_status(tmp_path, now=NOW)
    assert failed["stale"] == "failed"
    assert failed["error"].startswith("instance mpo06t71crmmtdsrb98ckwk29 is STOPPED")
    assert len(failed["experiments"]) == 3


COPYING = [
    {"experiment_id": "tabm_done", "round": "r1.py", "state": "ended", "remote": {"state": "completed"}},
    {"experiment_id": "arm_one", "round": "r2.py", "state": "pending", "remote": {}},
]


def test_a_copy_in_progress_holds_off_the_stale_mark_until_the_pass_limit(tmp_path: Path) -> None:
    """A pass that finds an experiment ended writes the file and then copies
    for an hour or more, holding off every newer pass: the strip says since
    when it copies and is not stale while that copy can still run (the pass
    limit), stale by age once it cannot or when no copy is named, and stale as
    soon as the latest pass failed."""

    _write(tmp_path, experiments=COPYING)
    copying = remote_status(tmp_path, now=NOW + timedelta(hours=2))
    assert (copying["stale"], copying["copying_since"]) == (None, NOW.isoformat(timespec="seconds"))
    assert [row["state"] for row in copying["experiments"]] == ["ended", "pending"]
    ended = remote_status(tmp_path, now=NOW + timedelta(hours=4, minutes=1))
    assert (ended["stale"], ended["copying_since"]) == ("old", None)

    _write(tmp_path, experiments=COPYING[1:])
    old = remote_status(tmp_path, now=NOW + timedelta(hours=2))
    assert (old["stale"], old["copying_since"]) == ("old", None)

    _write(tmp_path, error="instance mpo06t71crmmtdsrb98ckwk29 is STOPPED, not RUNNING: run `up` first", experiments=COPYING)
    failed = remote_status(tmp_path, now=NOW)
    assert (failed["stale"], failed["copying_since"]) == ("failed", None)


@pytest.mark.parametrize(
    "text",
    [
        None,  # no pass has run
        "{",
        "[]",
        json.dumps({"checked_at": "yesterday", "experiments": []}),
        json.dumps({"checked_at": NOW.isoformat(), "experiments": [{"experiment_id": "x"}]}),
        json.dumps({"checked_at": NOW.isoformat(), "experiments": ["x"]}),
        json.dumps({"checked_at": "2026-12-02T06:00:00", "experiments": [{"experiment_id": "x", "state": "running"}]}),
    ],
)
def test_a_missing_or_malformed_file_shows_no_strip_and_leaves_the_listing_whole(tmp_path: Path, text: str | None) -> None:
    (tmp_path / "experiments").mkdir()
    if text is not None:
        (tmp_path / REMOTE_STATUS).parent.mkdir(parents=True)
        (tmp_path / REMOTE_STATUS).write_text(text, encoding="utf-8")
    assert remote_status(tmp_path, now=NOW) is None
    listed = TestClient(create_app(tmp_path)).get("/api/experiments")
    assert listed.status_code == 200
    assert listed.json()["remote"] is None and listed.json()["experiments"] == []


def test_a_row_whose_state_the_pass_does_not_write_is_left_out(tmp_path: Path) -> None:
    """A state that is none of the pass's (a hand edit: a name every object of
    the page's script inherits, a number, a list, none at all) drops its own
    row; the rest of the strip stands."""

    _write(tmp_path, experiments=[
        {"experiment_id": "alphaqcm_live", "round": "r1.py", "state": "running", "remote": RUNNING},
        *({"experiment_id": f"odd_{index}", "round": "r1.py", "state": state}
          for index, state in enumerate(("constructor", "toString", "__proto__", 5, None, ["running"]))),
        {"experiment_id": "no_state", "round": "r1.py"},
    ])
    strip = remote_status(tmp_path, now=NOW)
    assert strip is not None
    assert [row["experiment_id"] for row in strip["experiments"]] == ["alphaqcm_live"]


def test_nothing_that_is_not_here_shows_no_strip(tmp_path: Path) -> None:
    _write(tmp_path, experiments=[{"experiment_id": "tabm_done", "round": "r1.py", "state": "synced"}])
    assert remote_status(tmp_path, now=NOW) is None
    _write(tmp_path, error="scripts/experiments/create_round_x.py is not a round file", experiments=[])
    assert remote_status(tmp_path, now=NOW) is None


def _node(harness: str) -> object:
    result = subprocess.run(["node", "-e", harness], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


DOM = """
const node = (tag) => ({
  tag, nodeType: 1, style: {}, children: [], attrs: {}, className: "",
  append(...nodes) { this.children.push(...nodes); },
  addEventListener() {}, setAttribute(key, value) { this.attrs[key] = value; },
});
const document = { createElement: node, createTextNode: (text) => ({ nodeType: 3, text }) };
const text = (item) => item.nodeType === 3 ? item.text : item.children.map(text).join("");
const fmtTs = (iso) => `at ${iso.slice(11, 16)}`;
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node required for the JS check")
def test_the_strip_reads_one_line_per_experiment_without_a_link(tmp_path: Path) -> None:
    """Each line is the experiment's name (not a link), its state and what the
    pass learned: a running one's stage, steps, validate calls, model calls and
    spend against their limits and its heartbeat's age when the pass asked; a
    pending one says it is not created yet, a failed one the pass's error. A
    stale strip says why, one whose pass is copying since when."""

    _write(tmp_path)
    strip = remote_status(tmp_path, now=NOW + timedelta(hours=2))
    _write(tmp_path, experiments=COPYING)
    copying = remote_status(tmp_path, now=NOW + timedelta(hours=2))
    script = APP_JS.read_text(encoding="utf-8")
    harness = "\n".join([
        DOM,
        *(js_const(script, name) for name in ("ENVIRONMENT_STAGE_LABELS", "REMOTE_STATES")),
        *(js_function(script, name) for name in (
            "el", "panelHead", "experimentName", "fmtSteps", "fmtAge", "remoteStrip", "remoteFacts")),
        f"const strip = remoteStrip({json.dumps(strip)});",
        "const rows = strip.children.filter((child) => child.className === 'remote-row');",
        "console.log(JSON.stringify({",
        "  head: text(strip.children[0]), stale: text(strip.children[1]),",
        "  rows: rows.map((row) => row.children.map(text)),",
        "  tags: rows.map((row) => row.children[0].tag), none: remoteStrip(null),",
        f"  copying: text(remoteStrip({json.dumps(copying)}).children[1]),",
        "}));",
    ])
    drawn = _node(harness)
    assert drawn["head"] == "在 ZGCA 实例上尚未同步回本机 · 截至 at 06:30"
    assert drawn["stale"] == "已过时：此后没有新的同步结果"
    assert drawn["rows"][0] == [
        "alphaqcm_live", "运行中",
        (
            "执行 test 回放 · 已测步数 10 / 12 · 本步 validate 0 / 3 · 模型调用 1234 / 19200 · "
            "API 花费 $12.35 / $150.00 · 同步时心跳 5 秒前"
        ),
    ]
    assert drawn["rows"][1] == ["arm_one", "待建", "实例上还没有建这个实验"]
    assert drawn["rows"][2][:2] == ["arm_broken", "同步出错"]
    assert drawn["rows"][2][2].startswith("dev copy failed (exit 1)")
    assert drawn["tags"] == ["span", "span", "span"]
    assert drawn["none"] is None
    assert drawn["copying"] == "at 06:30 起正在取回已结束的实验，取回完成之前同步不会更新这一栏"


@pytest.mark.skipif(shutil.which("node") is None, reason="node required for the JS check")
def test_a_failed_page_poll_shows_since_when_the_view_is_old_until_a_read_succeeds() -> None:
    """A page poll whose read fails keeps the view and shows one marker with the
    time of the last update; an expired login session (a 401, or the gate's
    redirect to its login page, which fetch follows) asks for a reload; the
    next successful read clears it. A read still in flight when the page
    changes (route() clears the poll's timer and the marker) leaves no marker
    on the next page, which may not poll at all."""

    script = APP_JS.read_text(encoding="utf-8")
    harness = "\n".join([
        """
const marker = { hidden: true, textContent: "" };
const document = { getElementById: (id) => (id === "poll-status" ? marker : null) };
const fmtTsTime = () => "12-02 14:03:05";
let answer = null;
let fetch = async () => answer;
let ticks = [];
const setInterval = (tick) => { ticks.push(tick); return ticks.length; };
let pollTimer = null;
""",
        *(js_function(script, name) for name in ("setPollInterval", "pagePoll", "pollMarker")),
        "async " + js_function(script, "api"),
        """
(async () => {
  const seen = [];
  const look = () => seen.push(marker.hidden ? null : marker.textContent);
  pollTimer = pagePoll(() => api("/api/experiments"), 5000);
  const tick = ticks[0];
  answer = { ok: false, status: 502, redirected: false, url: "http://x/api/experiments", json: async () => ({}) };
  await tick(); look();
  answer = { ok: true, status: 200, redirected: true, url: "https://x/login?next=%2F", json: async () => { throw new SyntaxError("html"); } };
  await tick(); look();
  answer = { ok: false, status: 401, redirected: false, url: "https://x/api/experiments", json: async () => ({}) };
  await tick(); look();
  answer = { ok: true, status: 200, redirected: false, url: "http://x/api/experiments", json: async () => ({ experiments: [] }) };
  await tick(); look();
  let release = null;
  fetch = () => new Promise((resolve) => { release = resolve; });
  const inFlight = tick();
  pollTimer = null; pollMarker(null);
  release({ ok: false, status: 502, redirected: false, url: "http://x/api/experiments", json: async () => ({}) });
  await inFlight; look();
  console.log(JSON.stringify(seen));
})();
""",
    ])
    assert _node(harness) == [
        "更新于 12-02 14:03:05 · 之后的更新失败，仍显示当时的内容",
        "更新于 12-02 14:03:05 · 登录已失效，请重新加载页面",
        "更新于 12-02 14:03:05 · 登录已失效，请重新加载页面",
        None,
        None,
    ]
