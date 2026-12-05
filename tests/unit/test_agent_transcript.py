"""The Agent-readable transcript beside the host trace.

The JSONL trace stays host-only (raw run id in its name, 0600); the writer
appends one text block per event to ``artifacts/transcripts/<run_ref>.txt``,
rotated into parts a ``read_file`` can hold, and the session reads it through
the ``trace`` root. The transcript carries what the Agent already saw, in a
shape ``read_file``'s line paging and ``grep`` land on.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autotrade.agent.runner import AgentSessionBudgetExhausted
from autotrade.environment import trace
from autotrade.environment.llm import ProviderResponse, ToolCall
from autotrade.environment.tools.base import ToolRegistry
from autotrade.environment.tools.search import GrepTool, ReadFileTool, SearchRoots
from autotrade.environment.tools.workspace import SafeWorkspace
from autotrade.environment.trace import (
    AgentTraceWriter,
    TraceEvent,
    TraceLimitReached,
    agent_trace_path,
    agent_transcript_dir,
    render_transcript_block,
)
from autotrade.pipelines.research_session import SessionBudgetLLM
from autotrade.pipelines.session_resume import resume_state
from tests.unit.support.agent_fixture import (
    DeclaredReadOnlyShell,
    make_runner,
    session_meter,
    shell_turns,
)
from tests.unit.support.llm_fixture import ScriptedLLM

REPO_ROOT = Path(__file__).resolve().parents[2]

IDS = {
    "experiment_id": "exp",
    "epoch_id": "research",
    "session_ref": "session_ref_ab",
    "run_id": "run_ref_x",
    "session_kind": "research",
}


def _writer(tmp_path: Path, **kwargs) -> AgentTraceWriter:
    artifacts = tmp_path / "artifacts"
    return AgentTraceWriter(
        artifacts / "traces" / "run_raw.jsonl",
        ids=IDS,
        transcript_dir=agent_transcript_dir(artifacts),
        **kwargs,
    )


def test_every_event_lands_as_one_readable_block_named_by_the_run_ref(tmp_path: Path):
    writer = _writer(tmp_path)
    writer.emit("session_start", {"system_prompt": "SYSTEM PROMPT TEXT", "instruction": "开始本研究会话"})
    writer.emit(
        "llm_call",
        {"call_index": 1, "status": "ok", "content": "先读数据\n再冒烟", "usage": {"prompt_tokens": 12}},
    )
    writer.emit(
        "tool_call",
        {
            "call_index": 1,
            "tool_call_id": "call_1",
            "tool": "shell",
            "arguments": {"argv": ["python", "notes/probe.py"]},
            "result": {"ok": True, "value": {"stdout": "ic=0.031\n", "exit_code": 0}},
        },
    )
    writer.emit("subagent_tool", {"task_id": "task_1", "turn": 2, "tool": "grep", "result": {"ok": True}})

    transcript = tmp_path / "artifacts" / "transcripts" / "run_ref_x.txt"
    text = transcript.read_text(encoding="utf-8")
    blocks = [block for block in text.split("\n\n") if block.strip()]
    assert [block.splitlines()[0].split()[2] for block in blocks] == [
        "session_start",
        "llm_call",
        "tool_call",
        "subagent_tool",
    ]
    # The system prompt is the Agent's own context already: not repeated.
    assert "SYSTEM PROMPT TEXT" not in text
    assert "instruction: 开始本研究会话" in text
    assert "content:\n先读数据\n再冒烟" in text
    assert "=== " in blocks[2] and " tool_call call=1 tool=shell id=call_1" in blocks[2].splitlines()[0]
    # Structured fields are indented JSON, one value per line.
    assert '"argv": [' in blocks[2] and '"stdout": "ic=0.031\\n"' in blocks[2]
    assert "subagent_tool tool=grep task=task_1 turn=2" in blocks[3].splitlines()[0]
    # Host bookkeeping stays in the JSONL: no raw run id, no event ids.
    assert "run_raw" not in text and "event_id" not in text and "session_ref_ab" not in text
    jsonl = (tmp_path / "artifacts" / "traces" / "run_raw.jsonl").read_text(encoding="utf-8")
    assert len(jsonl.splitlines()) == 4


def test_an_event_the_trace_does_not_declare_is_refused_before_anything_is_written(
    tmp_path: Path,
):
    writer = _writer(tmp_path)
    with pytest.raises(ValueError, match="is not a valid TraceEvent"):
        writer.emit("llm_cal", {"call_index": 1})
    assert not (tmp_path / "artifacts" / "traces").exists()
    assert not (tmp_path / "artifacts" / "transcripts").exists()

    # A declared event is written by its name, in the JSONL and the transcript.
    record = writer.emit(TraceEvent.LLM_CALL, {"call_index": 1})
    assert type(record["event_type"]) is str and record["event_type"] == "llm_call"
    line = (tmp_path / "artifacts" / "traces" / "run_raw.jsonl").read_text(encoding="utf-8")
    assert json.loads(line)["event_type"] == "llm_call"
    transcript = tmp_path / "artifacts" / "transcripts" / "run_ref_x.txt"
    assert transcript.read_text(encoding="utf-8").splitlines()[0].split()[2] == "llm_call"


def test_long_fields_are_clipped_and_the_transcript_rotates_into_readable_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(trace, "TRANSCRIPT_PART_MAX_BYTES", 2_000)
    writer = _writer(tmp_path, max_event_bytes=trace.TRACE_MAX_EVENT_BYTES)
    for index in range(6):
        writer.emit("llm_call", {"call_index": index, "content": f"turn {index} " + "x" * 600})
    parts = sorted((tmp_path / "artifacts" / "transcripts").glob("run_ref_x*.txt"))
    # A part is full once it passes the cap, so no part exceeds the cap by more
    # than one block, every block lands whole in one part, and the first part
    # keeps the run ref's plain name.
    assert parts[-1].name == "run_ref_x.txt" and len(parts) >= 2
    assert all(part.stat().st_size < 2_000 + 800 for part in parts)
    texts = [part.read_text(encoding="utf-8") for part in parts]
    assert sum(text.count("=== ") for text in texts) == 6
    assert all(text.startswith("=== ") and text.endswith("\n\n") for text in texts)
    # Every part is a whole number of blocks, so no event is cut in two.
    for part in parts:
        assert part.read_text(encoding="utf-8").startswith("=== ")
    huge = "y" * (trace.TRACE_CONTENT_PREVIEW_CHARS + 50)
    block = render_transcript_block({"ts": "t", "event_type": "llm_call", "content": huge})
    assert "[... 50 more characters in the host trace]" in block
    assert block.count("y") == trace.TRACE_CONTENT_PREVIEW_CHARS


def _attempt_failed(run_id: str) -> list[dict[str, object]]:
    return [{"record_type": "attempt_failed", "phase": "research", "run_id": run_id}]


def test_a_full_budget_session_keeps_its_whole_trace_and_resumes_from_it(tmp_path: Path):
    """The cap guards against a runaway writer, never against research: a
    session that spends the rounds' 19,200-call budget at the highest rate the
    2026-11 traces measured (about 9 KB per model call, sub-agent calls
    included) writes every event, and a resume reads its spend off the last
    one. Scaled down: the cap and the calls by the same factor."""

    scale = 1024
    calls = -(-19_200 // scale)
    path = agent_trace_path(tmp_path / "artifacts", "run_full")
    writer = AgentTraceWriter(
        path,
        ids=IDS,
        transcript_dir=agent_transcript_dir(tmp_path / "artifacts"),
        max_bytes=trace.TRACE_MAX_BYTES // scale,
        max_event_bytes=16_000,
    )
    for index in range(1, calls + 1):
        used = {"llm_calls": index * scale, "inference_seconds": float(index)}
        writer.emit("llm_call", {"call_index": index, "content": "先读数据" * 80, "budget_used": used})
        writer.emit(
            "tool_call",
            {"call_index": index, "tool": "shell", "result": {"stdout": "x" * 7_500}, "budget_used": used},
        )
        if index == 1:
            assert path.stat().st_size >= 9_000, "one call must weigh what the traces measured"

    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [event["call_index"] for event in events] == [index for index in range(1, calls + 1) for _ in "ab"]
    resume = resume_state(tmp_path, _attempt_failed("run_full"))
    assert resume is not None and resume.budget_used.llm_calls == calls * scale


def test_a_trace_at_its_cap_ends_on_its_marker_and_stops_the_session(tmp_path: Path):
    """One bounded record: the JSONL stops at ``max_bytes`` with its terminal
    marker, the transcript ends on the same marker, and the event that
    crossed the cap and every one after it raise, so the session stops instead
    of spending on unrecorded. A resume refuses the trace."""

    writer = _writer(tmp_path, max_bytes=6_000, max_event_bytes=3_000)
    with pytest.raises(TraceLimitReached, match="6000-byte cap"):
        for index in range(12):
            writer.emit("llm_call", {"call_index": index, "content": f"turn {index} " + "x" * 500})

    jsonl = (tmp_path / "artifacts" / "traces" / "run_raw.jsonl").read_text(encoding="utf-8")
    events = [json.loads(line) for line in jsonl.splitlines()]
    assert events[-1]["event_type"] == "trace_limit_reached"
    assert events[-1]["max_bytes"] == 6_000
    recorded = [event["call_index"] for event in events if event["event_type"] == "llm_call"]
    assert recorded == list(range(len(recorded))) and 0 < len(recorded) < 12

    parts = sorted((tmp_path / "artifacts" / "transcripts").glob("run_ref_x*.txt"))
    text = "".join(part.read_text(encoding="utf-8") for part in parts)
    assert text.count("=== ") == len(recorded) + 1
    assert "trace_limit_reached" in text
    assert f"turn {recorded[-1]} " in text
    assert f"turn {recorded[-1] + 1} " not in text
    # The marker is written once: a later event raises and changes neither record.
    with pytest.raises(TraceLimitReached):
        writer.emit("session_end", {"status": "ok"})
    assert (tmp_path / "artifacts" / "traces" / "run_raw.jsonl").read_text(encoding="utf-8") == jsonl
    assert "".join(part.read_text(encoding="utf-8") for part in parts) == text
    with pytest.raises(RuntimeError, match="reached its size cap"):
        resume_state(tmp_path, _attempt_failed("run_raw"))


def test_a_session_whose_trace_reaches_the_cap_stops_there(tmp_path: Path):
    """The writer's refusal is not swallowed into a tool observation: the
    session's run ends on it, no model call follows, and the trace ends on its
    one marker."""

    writer = _writer(tmp_path, max_bytes=8_000, max_event_bytes=4_000)
    llm = ScriptedLLM(shell_turns(40))
    runner = make_runner(
        llm=llm,
        tools=[DeclaredReadOnlyShell()],
        system_prompt="inspect",
        event_sink=writer.emit,
    )
    with pytest.raises(TraceLimitReached):
        runner.run("inspect")

    events = [
        json.loads(line)
        for line in (tmp_path / "artifacts" / "traces" / "run_raw.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [event["event_type"] for event in events].count("trace_limit_reached") == 1
    assert events[-1]["event_type"] == "trace_limit_reached"
    calls = [event for event in events if event["event_type"] == "llm_call"]
    assert 0 < len(llm.calls) <= len(calls) + 1 < 40


def test_a_replys_reasoning_is_recorded_in_the_host_trace_and_nowhere_else(tmp_path: Path):
    """Why the model did what it did: the reasoning text a reply carries is
    recorded on its ``llm_call`` event, redacted like the rest of the event
    and cut (marked) past the content preview size. A reply that carries none
    writes no field, and the Agent-readable transcript never shows it."""

    writer = _writer(tmp_path)
    key = "sk-" + "k" * 24
    long_reasoning = "长" * (trace.TRACE_CONTENT_PREVIEW_CHARS + 5)

    def turn(index: int, reasoning: str | None) -> ProviderResponse:
        call = ToolCall(f"s{index}", "shell", {"argv": ["rg", str(index)]})
        return ProviderResponse(tool_calls=(call,), reasoning_content=reasoning)

    llm = ScriptedLLM(
        [
            turn(0, f"换手率偏高，先查成本；示例 key {key}"),
            turn(1, None),
            turn(2, "  \n"),
            turn(3, long_reasoning),
        ]
    )
    meter = session_meter(4)
    runner = make_runner(
        llm=SessionBudgetLLM(llm, budget=meter),
        tools=[DeclaredReadOnlyShell()],
        system_prompt="inspect",
        session_budget=meter,
        event_sink=writer.emit,
    )
    with pytest.raises(AgentSessionBudgetExhausted):
        runner.run("inspect")

    events = [
        json.loads(line)
        for line in (tmp_path / "artifacts" / "traces" / "run_raw.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    calls = [
        event for event in events if event["event_type"] == "llm_call" and event["status"] == "ok"
    ]
    assert [call["call_index"] for call in calls] == [1, 2, 3, 4]
    assert calls[0]["reasoning_content"] == "换手率偏高，先查成本；示例 key sk-[redacted]"
    assert "reasoning_content" not in calls[1] and "reasoning_content" not in calls[2]
    assert calls[3]["reasoning_content"] == (
        "长" * trace.TRACE_CONTENT_PREVIEW_CHARS + "\n[... 5 more characters not recorded]"
    )
    transcript = (tmp_path / "artifacts" / "transcripts" / "run_ref_x.txt").read_text(encoding="utf-8")
    assert "换手率偏高" not in transcript and "长长" not in transcript
    assert "reasoning_content" not in transcript


def test_the_session_reads_its_transcript_through_the_trace_root(tmp_path: Path):
    writer = _writer(tmp_path)
    writer.emit("tool_call", {"call_index": 7, "tool": "validate", "result": {"active_excess": 0.041}})
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    roots = SearchRoots(SafeWorkspace(workspace), trace_root=agent_transcript_dir(tmp_path / "artifacts"))
    registry = ToolRegistry([ReadFileTool(roots), GrepTool(roots)])
    assert "trace" in roots.names
    read = registry.invoke("read_file", {"root": "trace", "path": "run_ref_x.txt"})
    assert read.ok, read.error
    assert "validate" in read.value["content"] and '"active_excess": 0.041' in read.value["content"]
    found = registry.invoke(
        "grep",
        {"root": "trace", "path": "run_ref_x.txt", "pattern": "active_excess", "output_mode": "content"},
    )
    assert found.ok, found.error
    assert "0.041" in json.dumps(found.value)
    # Without a transcript directory the root is simply not offered.
    assert "trace" not in SearchRoots(SafeWorkspace(workspace)).names


def test_a_transcript_needs_the_runs_opaque_ref(tmp_path: Path):
    with pytest.raises(ValueError, match="opaque ref"):
        AgentTraceWriter(
            tmp_path / "trace.jsonl",
            ids={"experiment_id": "exp"},
            transcript_dir=tmp_path / "transcripts",
        )


def test_host_paths_never_reach_the_transcript_and_its_files_stay_private(tmp_path: Path):
    """The transcript is the Agent-visible boundary of the trace: an exception
    or a result that names an absolute host path is redacted there while the
    host JSONL keeps it, sandbox mounts under /mnt stay, and the directory and
    its parts are private like the JSONL beside them."""

    import stat

    writer = _writer(tmp_path)
    # A real host path, under a root the host actually keeps its files under:
    # a pytest temp directory is not one, and would prove nothing.
    host_path = f"{REPO_ROOT}/experiments/exp/artifacts/run_raw/result.json"
    writer.emit(
        "session_error",
        {"status": "error", "error": f"FileNotFoundError: [Errno 2] No such file or directory: '{host_path}'"},
    )
    writer.emit(
        "tool_call",
        {
            "call_index": 2,
            "tool_call_id": "call_2",
            "tool": "read_file",
            "arguments": {"root": "output", "path": "main.py"},
            "result": {"ok": False, "error": f"host says {host_path}", "hint": "/mnt/agent/workspace/output/main.py"},
        },
    )
    transcript = tmp_path / "artifacts" / "transcripts" / "run_ref_x.txt"
    text = transcript.read_text(encoding="utf-8")
    assert host_path not in text
    assert str(REPO_ROOT) not in text
    assert "[host_path]" in text
    assert "/mnt/agent/workspace/output/main.py" in text
    # The host trace is untouched evidence.
    assert host_path in (tmp_path / "artifacts" / "traces" / "run_raw.jsonl").read_text(encoding="utf-8")
    assert stat.S_IMODE(transcript.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(transcript.stat().st_mode) == 0o600


def test_the_transcript_returns_the_agents_own_code_and_shell_verbatim(tmp_path: Path):
    """The transcript is what the Agent reads compacted work back from, so the
    redaction must not touch anything that merely contains a slash: division,
    globs, relative paths and ``2>/dev/null`` all came back as ``[host_path]``
    until the pattern required a real host root."""

    writer = _writer(tmp_path)
    code = (
        "score = (2.0 * C - H - L) / O\n"
        "ocf_ta = n_cashflow_act / total_assets\n"
        'np.save(context.state_dir + "/ranker.npz", w)\n'
        "pd.read_parquet(context.asof_dir + \"/daily\")\n"
    )
    shell = "grep -n 'def ' candidates/*/lib/*.py refs/starter/lib/*.py 2>/dev/null"
    writer.emit(
        "tool_call",
        {
            "call_index": 1,
            "tool_call_id": "call_1",
            "tool": "write_file",
            "arguments": {"root": "output", "path": "lib/face.py", "content": code},
            "result": {"ok": True, "stdout": shell},
        },
    )
    text = (tmp_path / "artifacts" / "transcripts" / "run_ref_x.txt").read_text(encoding="utf-8")
    assert "[host_path]" not in text
    # ``arguments`` renders as JSON, so the code reads back through the quoting
    # the Agent's own ``read_file`` undoes; every slash-bearing token survives.
    for fragment in (
        "(2.0 * C - H - L) / O",
        "n_cashflow_act / total_assets",
        "/ranker.npz",
        "/daily",
    ):
        assert fragment in text, fragment
    assert shell in text
