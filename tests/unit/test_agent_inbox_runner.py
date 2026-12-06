"""Phase 2B: Runner inbox safe points, interrupt pairing, session isolation."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

from fastapi.testclient import TestClient

from autotrade.agent.runner import (
    INBOX_SAFE_AFTER_LLM_BEFORE_TOOLS,
    INBOX_SAFE_AFTER_PARALLEL_READONLY,
    INBOX_SAFE_AFTER_TOOLS_BEFORE_LLM,
    INBOX_SAFE_BEFORE_LLM,
    INBOX_SAFE_BETWEEN_SERIAL_TOOLS,
)
from autotrade.common.records import HOST_PATH_MARKER
from autotrade.environment.artifacts import new_revision_id
from autotrade.environment.identity import AgentRefStore
from autotrade.environment.llm import ChatMessage, ProviderResponse, ToolCall
from autotrade.environment.step_tree import StepTree
from autotrade.environment.tools.base import ToolResult, ToolSpec
from autotrade.environment.trace import AgentTraceWriter
from autotrade.pipelines.agent_inbox import (
    bind_session_inbox,
    enqueue_inbox_message,
    inbox_path,
    list_unconsumed_messages,
)
from autotrade.pipelines.ledger import ExperimentLedger
from autotrade.webui.public_identity import PublicIdentity
from autotrade.webui.server import create_app
from tests.unit.support.agent_fixture import (
    TerminalTool,
    make_engine,
    make_runner,
)
from tests.unit.support.llm_fixture import ScriptedLLM

SESSION_A = "epoch_001/fold_2022Q2"
SESSION_B = "epoch_001/fold_2022Q1"


@dataclass
class FakeNotice:
    message_id: str
    text: str
    interrupt: bool = False


@dataclass
class FakeInbox:
    items: list[FakeNotice] = field(default_factory=list)
    consumed: list[str] = field(default_factory=list)

    def pending(self) -> tuple[FakeNotice, ...]:
        return tuple(self.items)

    def consume(self, message_id: str) -> str:
        self.items = [item for item in self.items if item.message_id != message_id]
        self.consumed.append(message_id)
        return "consumed"

    def push(self, notice: FakeNotice) -> None:
        self.items.append(notice)


class RecordingTool:
    def __init__(self, name: str, *, mutating: bool = False, on_invoke=None):
        self.spec = ToolSpec(
            name,
            "test tool",
            {"type": "object", "properties": {}, "required": []},
            mutating=mutating,
        )
        self.calls: list[object] = []
        self.on_invoke = on_invoke

    def invoke(self, arguments):
        self.calls.append(arguments)
        if self.on_invoke is not None:
            self.on_invoke(self, arguments)
        return ToolResult(True, value={"name": self.spec.name})


def _finish_tool(root: Path) -> tuple[TerminalTool, str]:
    output = root / "output"
    output.mkdir(parents=True, exist_ok=True)
    (output / "main.py").write_text(
        "def generate_orders(context):\n    return []\n", encoding="utf-8"
    )
    tree = StepTree(root / "steps")
    node_id = tree.record_step(
        output,
        epoch_id="epoch_001",
        session_ref="session_ref_ab",
        run_id="run_x",
        result_name="valid_000",
        revision_id=new_revision_id("revision"),
        metrics={"total_return": 0.01},
    )
    return TerminalTool(tree), node_id


def _user_texts(messages: list[ChatMessage]) -> list[str]:
    return [
        message.content or ""
        for message in messages
        if message.role == "user" and message.content
    ]


def test_before_llm_applies_guidance_without_system_or_manifest(tmp_path: Path) -> None:
    finish, node_id = _finish_tool(tmp_path)
    inbox = FakeInbox([FakeNotice("m1", "先看回撤", interrupt=False)])
    events: list[tuple[str, dict[str, object]]] = []
    llm = ScriptedLLM(
        [
            ProviderResponse(
                tool_calls=(ToolCall("f", "test", {"node_id": node_id}),)
            )
        ]
    )
    runner = make_runner(
        llm=llm,
        tools=[finish],
        system_prompt="daily JSON only",
        event_sink=lambda event, payload: events.append((event, payload)),
        inbox=inbox,
    )
    runner.run("finish the validated strategy")
    first = llm.calls[0]["messages"]
    assert first[0].role == "system"
    assert first[0].content == "daily JSON only"
    assert "先看回撤" in _user_texts(first)
    assert inbox.consumed == ["m1"]
    user_events = [payload for event, payload in events if event == "user_message"]
    assert user_events[0]["message_id"] == "m1"
    assert user_events[0]["interrupt"] is False
    assert user_events[0]["safe_point"] == INBOX_SAFE_BEFORE_LLM
    assert user_events[0]["content"] == "先看回撤"
    assert "applied_at" in user_events[0]


def test_interrupt_after_llm_skips_unstarted_tools_with_pairing(tmp_path: Path) -> None:
    finish, node_id = _finish_tool(tmp_path)
    write = RecordingTool("write_file", mutating=True)
    inbox = FakeInbox()
    events: list[tuple[str, dict[str, object]]] = []

    class InjectingLLM(ScriptedLLM):
        def complete(self, messages, **kwargs):
            if not self.calls:
                inbox.push(FakeNotice("int1", "立刻停手", interrupt=True))
            return super().complete(messages, **kwargs)

    llm = InjectingLLM(
        [
            ProviderResponse(
                tool_calls=(
                    ToolCall("w", "write_file", {"path": "output/main.py"}),
                    ToolCall("f", "test", {"node_id": node_id}),
                )
            ),
            ProviderResponse(
                tool_calls=(ToolCall("done", "test", {"node_id": node_id}),)
            ),
        ]
    )
    runner = make_runner(
        llm=llm,
        tools=[write, finish],
        system_prompt="daily JSON only",
        event_sink=lambda event, payload: events.append((event, payload)),
        inbox=inbox,
    )
    runner.run("write then finish")
    assert write.calls == []
    second = llm.calls[1]["messages"]
    tools = [message for message in second if message.role == "tool"]
    assert {message.tool_call_id for message in tools} == {"w", "f"}
    for message in tools:
        payload = json.loads(message.content or "{}")
        assert payload["ok"] is False
        assert payload["observation"] == "interrupted_by_user"
        assert payload["error"] == "interrupted_by_user"
    skipped = [payload for event, payload in events if event == "tool_skipped"]
    assert [item["tool"] for item in skipped] == ["write_file", "test"]
    assert all(item["reason"] == "interrupted_by_user" for item in skipped)
    assert all(item["safe_point"] == INBOX_SAFE_AFTER_LLM_BEFORE_TOOLS for item in skipped)
    user_events = [payload for event, payload in events if event == "user_message"]
    assert user_events[0]["interrupt"] is True
    assert user_events[0]["safe_point"] == INBOX_SAFE_AFTER_LLM_BEFORE_TOOLS
    assert "立刻停手" in _user_texts(second)


def test_started_mutating_tool_is_not_killed(tmp_path: Path) -> None:
    finish, node_id = _finish_tool(tmp_path)
    inbox = FakeInbox()
    started = threading.Event()
    release = threading.Event()
    later = RecordingTool("grep")

    def _write(_tool, _arguments) -> None:
        started.set()
        assert release.wait(timeout=2)

    write = RecordingTool("write_file", mutating=True, on_invoke=_write)

    def _pump() -> None:
        assert started.wait(timeout=2)
        inbox.push(FakeNotice("late", "打断后续", interrupt=True))
        release.set()

    pump = threading.Thread(target=_pump)
    pump.start()
    llm = ScriptedLLM(
        [
            ProviderResponse(
                tool_calls=(
                    ToolCall("w", "write_file", {}),
                    ToolCall("g", "grep", {}),
                    ToolCall("f", "test", {"node_id": node_id}),
                )
            ),
            ProviderResponse(
                tool_calls=(ToolCall("done", "test", {"node_id": node_id}),)
            ),
        ]
    )
    events: list[tuple[str, dict[str, object]]] = []
    runner = make_runner(
        llm=llm,
        tools=[write, later, finish],
        system_prompt="daily JSON only",
        event_sink=lambda event, payload: events.append((event, payload)),
        inbox=inbox,
    )
    runner.run("mutate then search")
    pump.join(timeout=2)
    assert write.calls
    assert later.calls == []
    second = llm.calls[1]["messages"]
    tools = [message for message in second if message.role == "tool"]
    by_id = {message.tool_call_id: json.loads(message.content or "{}") for message in tools}
    assert by_id["w"]["ok"] is True
    assert by_id["g"]["ok"] is False
    assert by_id["g"]["error"] == "interrupted_by_user"
    assert by_id["f"]["ok"] is False
    skipped = [payload for event, payload in events if event == "tool_skipped"]
    assert [item["tool"] for item in skipped] == ["grep", "test"]
    assert skipped[0]["safe_point"] == INBOX_SAFE_BETWEEN_SERIAL_TOOLS


def test_non_interrupt_after_llm_waits_for_tool_pairing(tmp_path: Path) -> None:
    finish, node_id = _finish_tool(tmp_path)
    inbox = FakeInbox()
    grep = RecordingTool("grep")

    class InjectingLLM(ScriptedLLM):
        def complete(self, messages, **kwargs):
            if not self.calls:
                inbox.push(FakeNotice("g1", "工具后再看", interrupt=False))
            return super().complete(messages, **kwargs)

    llm = InjectingLLM(
        [
            ProviderResponse(tool_calls=(ToolCall("g", "grep", {}),)),
            ProviderResponse(
                tool_calls=(ToolCall("f", "test", {"node_id": node_id}),)
            ),
        ]
    )
    events: list[tuple[str, dict[str, object]]] = []
    runner = make_runner(
        llm=llm,
        tools=[grep, finish],
        system_prompt="daily JSON only",
        event_sink=lambda event, payload: events.append((event, payload)),
        inbox=inbox,
    )
    runner.run("search then finish")
    assert grep.calls
    first_tools = [message for message in llm.calls[0]["messages"] if message.role == "user"]
    assert all("工具后再看" not in (message.content or "") for message in first_tools)
    assert "工具后再看" in _user_texts(llm.calls[1]["messages"])
    tool_then_user = [
        message.role for message in llm.calls[1]["messages"] if message.role in {"tool", "user"}
    ]
    assert tool_then_user[-2:] == ["tool", "user"] or "tool" in tool_then_user
    user_events = [payload for event, payload in events if event == "user_message"]
    assert user_events[0]["safe_point"] == INBOX_SAFE_AFTER_TOOLS_BEFORE_LLM
    assert user_events[0]["interrupt"] is False


def test_after_parallel_readonly_applies_before_next_llm(tmp_path: Path) -> None:
    finish, node_id = _finish_tool(tmp_path)
    inbox = FakeInbox()
    glob = RecordingTool("glob", on_invoke=lambda *_: inbox.push(FakeNotice("p1", "并行后看")))
    grep = RecordingTool("grep")
    llm = ScriptedLLM(
        [
            ProviderResponse(
                tool_calls=(ToolCall("a", "glob", {}), ToolCall("b", "grep", {}))
            ),
            ProviderResponse(
                tool_calls=(ToolCall("f", "test", {"node_id": node_id}),)
            ),
        ]
    )
    events: list[tuple[str, dict[str, object]]] = []
    runner = make_runner(
        llm=llm,
        tools=[glob, grep, finish],
        system_prompt="daily JSON only",
        event_sink=lambda event, payload: events.append((event, payload)),
        inbox=inbox,
    )
    runner.run("read then finish")
    assert glob.calls and grep.calls
    second = llm.calls[1]["messages"]
    assert "并行后看" in _user_texts(second)
    user_events = [payload for event, payload in events if event == "user_message"]
    assert user_events[0]["safe_point"] == INBOX_SAFE_AFTER_PARALLEL_READONLY


def test_subagent_does_not_consume_inbox_until_parent_returns(tmp_path: Path) -> None:
    finish, node_id = _finish_tool(tmp_path)
    inbox = FakeInbox()
    shell = RecordingTool("shell")

    class SubAgentLLM(ScriptedLLM):
        def complete(self, messages, **kwargs):
            inbox.push(FakeNotice("from_child", "子代理期间到达"))
            return super().complete(messages, **kwargs)

    subagent_llm = SubAgentLLM([ProviderResponse(content="探查完成")])
    parent_llm = ScriptedLLM(
        [
            ProviderResponse(
                tool_calls=(
                    ToolCall(
                        "e",
                        "agent",
                        {"agent": "Explore", "task": "inspect workspace"},
                    ),
                )
            ),
            ProviderResponse(
                tool_calls=(ToolCall("f", "test", {"node_id": node_id}),)
            ),
        ]
    )
    runner = make_runner(
        llm=parent_llm,
        tools=[finish],
        system_prompt="daily JSON only",
        subagent=make_engine(llm=subagent_llm, tools=[shell]),
        inbox=inbox,
    )
    runner.run("delegate then finish")
    subagent_seen = _user_texts(subagent_llm.calls[0]["messages"])
    assert all("子代理期间到达" not in text for text in subagent_seen)
    assert "子代理期间到达" in _user_texts(parent_llm.calls[1]["messages"])
    assert inbox.consumed == ["from_child"]


def test_session_inbox_hook_isolates_sessions_and_run_ids(tmp_path: Path) -> None:
    path = inbox_path(tmp_path)
    enqueue_inbox_message(path, session_key=SESSION_A, text="只给 A")
    enqueue_inbox_message(path, session_key=SESSION_B, text="只给 B")
    hook_a = bind_session_inbox(tmp_path, session_key=SESSION_A, run_id="run_a")
    hook_b = bind_session_inbox(tmp_path, session_key=SESSION_B, run_id="run_b")
    assert hook_a is not None and hook_b is not None
    assert [item.text for item in hook_a.pending()] == ["只给 A"]
    assert [item.text for item in hook_b.pending()] == ["只给 B"]
    finish, node_id = _finish_tool(tmp_path)
    llm = ScriptedLLM(
        [
            ProviderResponse(
                tool_calls=(ToolCall("f", "test", {"node_id": node_id}),)
            )
        ]
    )
    runner = make_runner(
        llm=llm,
        tools=[finish],
        system_prompt="daily JSON only",
        inbox=hook_a,
    )
    runner.run("finish")
    assert "只给 A" in _user_texts(llm.calls[0]["messages"])
    assert all("只给 B" not in text for text in _user_texts(llm.calls[0]["messages"]))
    assert list_unconsumed_messages(path, SESSION_A) == ()
    assert [item.text for item in list_unconsumed_messages(path, SESSION_B)] == ["只给 B"]


def test_bind_none_without_identity_and_a_recorded_run_does_not_repeat(tmp_path: Path) -> None:
    assert bind_session_inbox(tmp_path, session_key="", run_id="run") is None
    assert bind_session_inbox(tmp_path, session_key=SESSION_A, run_id="") is None
    path = inbox_path(tmp_path)
    queued = enqueue_inbox_message(path, session_key=SESSION_A, text="一次即可")
    hook = bind_session_inbox(tmp_path, session_key=SESSION_A, run_id="run_1")
    assert hook is not None
    assert hook.consume(str(queued["message_id"])) == "consumed"
    assert hook.pending() == ()
    # A run that never recorded its session gives the message back to the next
    # attempt; one whose session is in the ledger keeps it.
    retried = bind_session_inbox(tmp_path, session_key=SESSION_A, run_id="run_2")
    assert retried is not None
    assert [item.text for item in retried.pending()] == ["一次即可"]
    assert retried.consume(str(queued["message_id"])) == "consumed"
    ExperimentLedger(tmp_path / "ledgers" / "experiment_ledger.jsonl").append(
        {
            "record_type": "research_session",
            "experiment_id": "exp",
            "epoch_id": "research",
            "fold_id": SESSION_A,
            "run_id": "run_2",
            "session_key": SESSION_A,
        }
    )
    again = bind_session_inbox(tmp_path, session_key=SESSION_A, run_id="run_3")
    assert again is not None
    assert again.pending() == ()


def test_an_operator_message_reaches_the_console_block_without_its_host_path(
    tmp_path: Path,
) -> None:
    """The runner records the operator's message as it was sent: the host
    trace keeps a host path in it. The console's trace view projects it into
    a user block that keeps the sandbox path and drops the host path."""

    experiment = tmp_path / "experiments" / "demo"
    AgentRefStore(experiment)
    (experiment / "hitl").mkdir(parents=True)
    (experiment / "hitl" / "status.json").write_text(
        json.dumps({"schema_version": 1, "state": "created"}), encoding="utf-8"
    )
    trace = AgentTraceWriter(experiment / "artifacts" / "traces" / "run_001.jsonl", ids={})
    finish, node_id = _finish_tool(tmp_path / "session")
    text = "keep /mnt/agent/workspace/main.py drop /Data2/lzp/secret"
    runner = make_runner(
        ProviderResponse(tool_calls=(ToolCall("f", "test", {"node_id": node_id}),)),
        tools=[finish],
        event_sink=trace.emit,
        inbox=FakeInbox([FakeNotice("m9", text, interrupt=True)]),
    )
    runner.run("finish the validated strategy")
    assert text in trace.path.read_text(encoding="utf-8")

    client = TestClient(create_app(tmp_path))
    blocks = client.get(
        "/api/experiments/demo/trace/blocks",
        params={"run_id": PublicIdentity(experiment).trace_ref("run_001")},
    ).json()["blocks"]
    [user] = [block for block in blocks if block["kind"] == "user"]
    assert user["text"] == f"keep /mnt/agent/workspace/main.py drop {HOST_PATH_MARKER}"


def test_the_research_session_backend_binds_its_inbox_hook() -> None:
    source = Path("src/autotrade/pipelines/research_session.py").read_text(
        encoding="utf-8"
    )
    assert source.count("inbox=bind_session_inbox(") == 1
    assert "session_key=request.session_key" in source
