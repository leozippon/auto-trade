"""Invariants of what a research session reads that the byte comparison of
the exported prompts (``configs/prompts/PROMPTS.md``) cannot show: the
numbers the prompt renders from the run facts, the allowance the tools and
the prompt state alike, and the Forward/Held-out readings the contract never
quotes.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import pytest

from autotrade.agent import prompts
from tests.unit.support.agent_fixture import run_facts


def test_the_tools_state_the_validate_allowance_the_prompt_states() -> None:
    """validate and smoke_backtest name the allowance at its facts path, and
    the run section states the configured number over the same interval:
    validates_per_step calls before the first test and between tests."""

    from autotrade.pipelines.session_tools import SmokeBacktestTool, ValidateTool

    for tool in (ValidateTool, SmokeBacktestTool):
        assert "budgets.validates_per_step" in tool.spec.description
    assert "before the first test and between two tests" in ValidateTool.spec.description
    run = prompts.build_run_section(_run_facts())
    assert "- `validate`：第一次 `test` 之前、以及相邻两次 `test` 之间，各至多 6 次。" in run


# Forward and Held-out results never enter a session (agent-design §1.2): the
# prompt and the curated memory state rules about those periods, never a
# reading of them. A clause that names either period carries no figure.
FORWARD_MARKERS = ("前推", "Held-out", "heldout", "forward months", "会话看不到的")
FIGURE = re.compile(r"\d+\.\d+|\d\s*%")
# The row blocks the host builds; a path the contract names under them must
# exist on a real row, so a renamed field cannot leave the contract pointing
# at nothing (``raw_readings.last_two_years.return`` did).
ROW_BLOCKS = ("active", "book", "concentration", "versus_control")


def _contract_texts() -> dict[str, str]:
    from autotrade.pipelines.skills import SKILL_LIBRARY_PATH

    library = Path(__file__).resolve().parents[2] / SKILL_LIBRARY_PATH
    return {
        "system_prompt": prompts.PROTOCOL_INSTRUCTION,
        "default_instruction": prompts.SESSION_DEFAULT_INSTRUCTION,
        "wrap_up": prompts.WRAP_UP_PROMPT,
        **{
            f"memory:{path.parent.name}": path.read_text(encoding="utf-8")
            for path in sorted(library.glob("*/SKILL.md"))
        },
    }


def test_the_contract_quotes_no_forward_figure_and_names_only_real_row_fields() -> None:
    from tests.unit.support.validate_session_fixture import _Session, _strategy

    texts = _contract_texts()
    for name, text in texts.items():
        for clause in re.split(r"[。；\n]", text):
            if any(marker in clause for marker in FORWARD_MARKERS):
                assert not FIGURE.search(clause), (name, clause)

    with tempfile.TemporaryDirectory() as tmp:
        session = _Session(Path(tmp))
        session.candidate("a", _strategy("1"))
        session.candidate("plain", _strategy("2"))
        # Beside a control leg, so the row carries every block the contract names.
        row = session.call("a", "plain", controls=("plain",)).value["candidates"][0]
    named = {
        path
        for text in texts.values()
        for path in re.findall(r"`([a-z_]+(?:\.[a-z_0-9]+)+)`", text)
        if path.split(".")[0] in ROW_BLOCKS
    }
    assert named, "the contract names no row field"
    for path in sorted(named):
        node: object = row
        for key in path.split("."):
            assert isinstance(node, dict) and key in node, path
            node = node[key]


def _run_facts(**geometry: object) -> dict[str, object]:
    """The fixture's run facts at a five-year research and five-year
    validation geometry with quarterly steps; ``years`` lists the research
    years, as the facts do."""

    from autotrade.pipelines.verdict import residual_threshold

    facts = run_facts()
    facts["research_geometry"] = {
        "test_horizon": "20200731",
        "research_period": "20150801..20200731",
        "years": [{"label": f"Y{index}", "end": f"{2015 + index}0731"} for index in range(1, 6)],
        "validation_period": "20200801..20250731",
        "step": "quarter",
        "steps": 20,
        "steps_tested": 0,
        **geometry,
    }
    facts["artifact_contract"]["acceptance_rules"]["significance"] = {  # type: ignore[index]
        "alpha": 0.05,
        "threshold_over_one_year": round(residual_threshold(1.0, 0.05), 3),
        "threshold_over_validation_period": round(residual_threshold(5.0, 0.05), 3),
    }
    return facts


def test_the_run_section_states_this_runs_view_steps_and_threshold() -> None:
    """The environment tells the session, concretely, that its data ends at
    the research years' end for the whole session, the research years, the
    number and length of the steps, the threshold and the validate allowance, read
    off the facts the prompt also carries."""

    facts = _run_facts()
    prompt = prompts.build_system_prompt(experiment_facts=facts)
    section = prompt[prompt.index("## 本次运行") : prompt.index("## 运行事实")]
    assert prompt.index("# 环境") < prompt.index("## 本次运行")
    for clause in (
        "- 数据：会话挂载的数据止于研究年末 20200731，整个会话都不变；验证期只通过 `test` 的结果揭开。",
        "- 研究年：5 个，20150801..20200731。",
        "- 验证期：20200801..20250731，共 20 步，每步一个季度；本次尝试开始时已测试 0 步。",
        "- 门槛：α = 0.05；一年区间约 1.645，整个验证期约 0.736；达标还要主动超额为正。",
        "- `validate`：第一次 `test` 之前、以及相邻两次 `test` 之间，各至多 6 次。",
    ):
        assert clause in section, clause
    # A resumed attempt reads where its predecessor stopped on the same data
    # view; monthly steps read as months.
    later = prompts.build_run_section(
        _run_facts(test_horizon="20211031", step="month", steps=60, steps_tested=15)
    )
    assert "止于研究年末 20200731，" in later
    assert "共 60 步，每步一个月；本次尝试开始时已测试 15 步，测到 20211031。" in later
    # A geometry that states a test horizon must state the rest: a missing key or
    # an unknown step length fails the prompt instead of dropping the line.
    broken = _run_facts()
    del broken["budgets"]["validates_per_step"]  # type: ignore[attr-defined]
    with pytest.raises(KeyError):
        prompts.build_run_section(broken)
    with pytest.raises(KeyError):
        prompts.build_run_section(_run_facts(step="week"))


def test_the_run_section_states_the_session_budgets() -> None:
    """The three session budgets in words, with what inference time counts,
    that no token budget exists, and the used fractions at which the runner
    sends its notices (the tuple it reads), so a session never has to guess its
    use."""

    from autotrade.agent.runner import BUDGET_NOTICE_FRACTIONS

    assert BUDGET_NOTICE_FRACTIONS is prompts.BUDGET_NOTICE_FRACTIONS
    clock = "推理时间 166 小时 40 分钟（会话的墙钟时间，回放与随机对照的等待不计）"
    rules = (
        "；没有 token 预算，上下文靠压缩（`compact`）管理。"
        "每项用到 50%、75%、90% 时宿主各提醒一次（`budget_notice`，或最后一档的收尾提示），没收到提醒就是还没用到 50%。"
    )
    facts = _run_facts()
    facts["budgets"].update(  # type: ignore[attr-defined]
        deadline_seconds=600_000.0, max_llm_calls=6400, max_api_spend_usd=50.0
    )
    assert (
        f"\n- 预算（整个会话共用）：{clock}、模型调用 6400 次、API 花费 50 美元{rules}\n"
        in prompts.build_run_section(facts)
    )


def test_the_run_section_states_the_workspace_storage_allowance() -> None:
    """The owner's 20 GiB in words, after the session budgets: what counts
    toward it, how to measure it, and that the session keeps to it itself,
    since the host does not check it."""

    from autotrade.pipelines.config import WORKSPACE_STORAGE_ALLOWANCE_BYTES

    facts = _run_facts()
    facts["budgets"]["workspace_storage_bytes"] = WORKSPACE_STORAGE_ALLOWANCE_BYTES  # type: ignore[index]
    run = prompts.build_run_section(facts)
    assert run.endswith(
        "\n- 工作区存储：额度 20 GiB，工作区里的全部文件都算，缓存、中间数组与留下的模型文件在内"
        "（用 `du -sh` 量）；宿主不检查，由你守住，不再需要的文件及时删。"
    )
    assert run.index("- 预算（整个会话共用）") < run.index("- 工作区存储")


# The session prompt is a stable contract followed by this run's context,
# which starts at this heading: the split is what a provider's prompt cache
# keys on and what tells the Agent what is fixed from what changed this
# session, so each injectable appears, is omitted when empty, and sits in its
# half.
ENVIRONMENT_HEADING = "# 环境"


def test_the_step_tree_section_is_part_of_the_static_contract() -> None:
    prompt = prompts.build_system_prompt(experiment_facts=run_facts())
    assert "根 `steps` 的 Step 树（`tree.txt`）" in prompt
    assert prompt.index("Step 树") < prompt.index(ENVIRONMENT_HEADING)


def test_the_session_directive_is_optional_and_framed_as_a_hypothesis() -> None:
    facts = run_facts()
    without = prompts.build_system_prompt(experiment_facts=facts)
    assert "研究者本会话指令" not in without
    with_directive = prompts.build_system_prompt(
        experiment_facts=facts, session_directive="优先检验行业中性化后的动量残差。"
    )
    assert "研究者本会话指令" in with_directive
    assert "优先检验行业中性化后的动量残差。" in with_directive
    # A directive never relaxes the hard contract; it enters as a hypothesis
    # inside the dynamic half.
    assert with_directive.index("研究者本会话指令") > with_directive.index(ENVIRONMENT_HEADING)
    # Whitespace-only directives collapse to the no-section prompt.
    assert prompts.build_system_prompt(experiment_facts=facts, session_directive="  \n") == without


def test_the_experiment_level_exploration_direction_is_additive() -> None:
    facts = run_facts()
    prompt = prompts.build_system_prompt(
        experiment_facts=facts,
        exploration_directive="持续检验事件冲击的图传播。",
        session_directive="本会话先做行业边消融。",
    )
    # The standing experiment direction precedes the per-session hypothesis.
    assert prompt.index("持续检验事件冲击的图传播。") < prompt.index("本会话先做行业边消融。")
    assert prompts.build_system_prompt(
        experiment_facts=facts, exploration_directive="   "
    ) == prompts.build_system_prompt(experiment_facts=facts)


def test_the_static_contract_is_byte_identical_across_two_different_sessions() -> None:
    first = prompts.build_system_prompt(
        experiment_facts=run_facts(run_id="run_1"),
        exploration_directive="长期假设 A",
        session_directive="当前假设 A",
    )
    second = prompts.build_system_prompt(
        experiment_facts=run_facts(run_id="run_2"),
        exploration_directive="长期假设 B",
        session_directive="当前假设 B",
    )
    first_prefix, first_context = first.split(ENVIRONMENT_HEADING, 1)
    second_prefix, second_context = second.split(ENVIRONMENT_HEADING, 1)
    assert first_prefix == second_prefix
    assert first_context != second_context
    # Opening paragraph, how the session advances, research orientation,
    # readings, boundaries, how to work -- then the environment.
    order = [
        first.index("你是本研究框架的 AI 首席量化研究官"),
        first.index("# 会话怎样推进"),
        first.index("# 研究取向"),
        first.index("# 读数"),
        first.index("# 不可越过的边界"),
        first.index("# 工作方式"),
        first.index(ENVIRONMENT_HEADING),
    ]
    assert order == sorted(order)
